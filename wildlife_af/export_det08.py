# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Static PTQ calibration (MSE), TVX1 export, and hardware compile gate for FurNet-Wild-Det v5 (#08).

Imports `WildlifeDagBuilder`, `QParams`, `calc_u8_qparams_mse`, and `simulate_tvx1_wildlife_reference`
read-only from `wildlife_af.export_quant` (never modifies `export_quant.py`).

Guarantees exact Slot #08 21-output contract (`SLOT08_SPEC`):
  - `IN[0]`        : `[320, 320, 3, 1]` WHCN RGB, `scale=1/127.5, zp=128`
  - `OUT[0,7,14]`  : `[1, 1, 6, 1]` zero stubs (`scale=1/256, zp=0`)
  - `OUT[1..6]`    : `[S, S, 30, 1]` anchor-major `(6,5)` Softmax logits (`scale=0.046875, zp=128`)
  - `OUT[8..13]`   : `[S, S, 24, 1]` anchor-major `(6,4)` SSD deltas (per-scale `SLOT08_SPEC` `scale, zp`)
  - `OUT[15..19]`  : `[6, S, S, 1]` (`OP_SIGMOID -> OP_TRANSPOSE([2,0,1,3])`, `scale=1/256, zp=0`)
  - `OUT[20]`      : `[1, 1, 6, 1]` (`OP_SIGMOID`, `scale=1/256, zp=0`)
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fursuit_pose.timvx_bridge import compile_dag, run_nbg_batch
from wildlife_af.export_quant import (
    ATTR_INPUT,
    ATTR_OUTPUT,
    DTYPE_UINT8,
    QTYPE_ASYMM,
    QTYPE_PER_CH,
    QParams,
    WildlifeDagBuilder,
    calc_u8_qparams,
    calc_u8_qparams_mse,
    fold_conv_like,
    simulate_tvx1_wildlife_reference,
)
from wildlife_af.model_det import FurNetWildDetv5, build_det_v5
from wildlife_af.schema import SLOT08_SCALES, SLOT08_SPEC, SlotContract


def _calibrate_det_activations(
    model: FurNetWildDetv5,
    calib_batches: list[torch.Tensor],
    *,
    use_mse: bool = True,
) -> tuple[dict[str, QParams], dict[str, dict[str, float]]]:
    """Collect activations for every exported tensor in FurNetWildDetv5 and compute QParams."""
    model.eval()
    bufs: dict[str, list[np.ndarray]] = {}
    device = next(model.parameters()).device

    def rec(key: str, t: torch.Tensor) -> None:
        bufs.setdefault(key, []).append(t.detach().cpu().float().numpy())

    with torch.no_grad():
        for x in calib_batches:
            xd = x.to(device=device)
            h = model.stem(xd); rec("stem", h)
            h = model.s2(h); rec("s2", h)

            h = model.pool2(h)
            h = model.s3(h); rec("s3", h)
            for i, blk in enumerate(model.s3_ext):
                h = blk(h); rec(f"s3_ext_{i}", h)

            h = model.pool3(h)
            c4 = model.s4(h); rec("s4", c4)
            for i, blk in enumerate(model.s4_ext):
                c4 = blk(c4); rec(f"s4_ext_{i}", c4)

            h = model.pool4(c4)
            c5 = model.s5(h); rec("s5", c5)
            for i, blk in enumerate(model.s5_ext):
                c5 = blk(c5); rec(f"s5_ext_{i}", c5)

            h = model.pool5(c5)
            c6 = model.s6(h); rec("s6", c6)
            for i, blk in enumerate(model.s6_ext):
                c6 = blk(c6); rec(f"s6_ext_{i}", c6)

            c7 = model.s7(model.pool6(c6)); rec("s7", c7)

            l4 = model.lat4(c4); rec("lat4", l4)
            l5 = model.lat5(c5); rec("lat5", l5)
            l6 = model.lat6(c6); rec("lat6", l6)
            l7 = model.lat7(c7); rec("lat7", l7)

            u7 = model.up7(l7); rec("up7", u7)
            ct6 = torch.cat([u7, l6], dim=1); rec("cat_td6", ct6)
            td6 = model.td6(ct6); rec("td6", td6)

            u6 = model.up6(td6); rec("up6", u6)
            ct5 = torch.cat([u6, l5], dim=1); rec("cat_td5", ct5)
            td5 = model.td5(ct5); rec("td5", td5)

            u5 = model.up5(td5); rec("up5", u5)
            ct4 = torch.cat([u5, l4], dim=1); rec("cat_td4", ct4)
            td4 = model.td4(ct4); rec("td4", td4)

            bp4 = model.bu_pool4(td4)
            cb5 = torch.cat([bp4, td5], dim=1); rec("cat_bu5", cb5)
            bu5 = model.bu5(cb5); rec("bu5", bu5)

            bp5 = model.bu_pool5(bu5)
            cb6 = torch.cat([bp5, td6], dim=1); rec("cat_bu6", cb6)
            bu6 = model.bu6(cb6); rec("bu6", bu6)

            bp6 = model.bu_pool6(bu6)
            cb7 = torch.cat([bp6, l7], dim=1); rec("cat_bu7", cb7)
            bu7 = model.bu7(cb7); rec("bu7", bu7)

            s8 = model.s8(bu7); rec("s8", s8)
            s9 = model.s9_pool(s8); rec("s9_pool", s9)

            feats = (td4, bu5, bu6, bu7, s8, s9)
            for k, (f, oh) in enumerate(zip(feats, model.obj_heads)):
                rec(f"obj_head_{k}", oh(f))

    signed_keys = {f"obj_head_{k}" for k in range(6)}
    qps: dict[str, QParams] = {}
    stats: dict[str, dict[str, float]] = {}
    for k, arrs in bufs.items():
        merged = np.concatenate(arrs, axis=0)
        force_nonneg = k not in signed_keys
        if use_mse:
            qp, st = calc_u8_qparams_mse(merged, force_nonneg=force_nonneg)
        else:
            mn = 0.0 if force_nonneg else min(float(merged.min()), 0.0)
            mx = max(float(merged.max()), 0.0)
            qp = calc_u8_qparams(mn, mx, force_nonneg=force_nonneg)
            st = {
                "naive_mse": 0.0,
                "best_mse": 0.0,
                "naive_min": mn,
                "naive_max": mx,
                "best_min": mn,
                "best_max": mx,
            }
        qps[k] = qp
        stats[k] = st
    return qps, stats


def build_det_dag(
    model: FurNetWildDetv5,
    calib_batches: list[torch.Tensor],
    *,
    slot_spec: SlotContract = SLOT08_SPEC,
    weight_qtype: str = "per_channel",
    deconv_weight_qtype: str = "auto_per_channel",
    per_ch_bias_qtype: int = QTYPE_PER_CH,
    use_mse_calib: bool = True,
) -> tuple[WildlifeDagBuilder, dict[str, dict[str, float]]]:
    """Fold QARepDBB/BN, strip training-only heads, calibrate activations, and emit Slot #08 TVX1 DAG.

    Terminal `ATTR_OUTPUT` tensors and ops are emitted in exact index order `OUT[0]..OUT[20]`.
    """
    model.eval()
    qps, calib_stats = _calibrate_det_activations(model, calib_batches, use_mse=use_mse_calib)

    in_qp = QParams(scale=slot_spec.in_scale, zp=slot_spec.in_zp)
    obj_qp = QParams(scale=slot_spec.out_tensors[15].scale, zp=slot_spec.out_tensors[15].zp)

    dag = WildlifeDagBuilder(
        network_name=slot_spec.network_name,
        default_weight_qtype=weight_qtype,
        deconv_weight_qtype=deconv_weight_qtype,
        per_ch_bias_qtype=per_ch_bias_qtype,
    )
    in_id = dag.add_tensor(
        slot_spec.in_name,
        ATTR_INPUT,
        DTYPE_UINT8,
        QTYPE_ASYMM,
        (slot_spec.in_w, slot_spec.in_h, 3, 1),
        scales=[in_qp.scale],
        zps=[in_qp.zp],
    )
    in_shape = (1, 3, slot_spec.in_h, slot_spec.in_w)

    def _conv(
        name: str,
        x_id: int,
        x_qp: QParams,
        x_sh: tuple[int, int, int, int],
        mod: nn.Module,
        *,
        stride: int = 1,
        pad: int | None = None,
        has_relu: bool = True,
        out_attr: int = 0,
        out_name: str | None = None,
        out_qp_override: QParams | None = None,
    ) -> tuple[int, QParams, tuple[int, int, int, int]]:
        w, b = fold_conv_like(mod)
        if pad is None:
            pad = int(w.shape[3]) // 2
        o_qp = out_qp_override if out_qp_override is not None else qps[name]
        o_id, o_sh = dag.add_conv2d(
            name,
            x_id,
            x_qp,
            x_sh,
            w,
            b,
            o_qp,
            stride=stride,
            pad=pad,
            has_relu=has_relu,
            out_attr=out_attr,
            out_name=out_name,
        )
        return o_id, o_qp, o_sh

    # Zero-pool stem + Stage 2
    h_id, h_q, h_s = _conv("stem", in_id, in_qp, in_shape, model.stem, stride=2, pad=1, has_relu=model.stem.has_relu)
    h_id, h_q, h_s = _conv("s2", h_id, h_q, h_s, model.s2, stride=1, pad=1, has_relu=model.s2.has_relu)

    # Backbone pyramid: 160 -> 80 -> 40 -> 20 -> 10 -> 5
    h_id, h_s = dag.add_maxpool2d("pool2", h_id, h_q, h_s, k=2, stride=2, pad=0)
    h_id, h_q, h_s = _conv("s3", h_id, h_q, h_s, model.s3)
    for i, blk in enumerate(model.s3_ext):
        h_id, h_q, h_s = _conv(f"s3_ext_{i}", h_id, h_q, h_s, blk)

    h_id, h_s = dag.add_maxpool2d("pool3", h_id, h_q, h_s, k=2, stride=2, pad=0)
    c4_id, c4_q, c4_s = _conv("s4", h_id, h_q, h_s, model.s4)
    for i, blk in enumerate(model.s4_ext):
        c4_id, c4_q, c4_s = _conv(f"s4_ext_{i}", c4_id, c4_q, c4_s, blk)

    h_id, h_s = dag.add_maxpool2d("pool4", c4_id, c4_q, c4_s, k=2, stride=2, pad=0)
    c5_id, c5_q, c5_s = _conv("s5", h_id, c4_q, h_s, model.s5)
    for i, blk in enumerate(model.s5_ext):
        c5_id, c5_q, c5_s = _conv(f"s5_ext_{i}", c5_id, c5_q, c5_s, blk)

    h_id, h_s = dag.add_maxpool2d("pool5", c5_id, c5_q, c5_s, k=2, stride=2, pad=0)
    c6_id, c6_q, c6_s = _conv("s6", h_id, c5_q, h_s, model.s6)
    for i, blk in enumerate(model.s6_ext):
        c6_id, c6_q, c6_s = _conv(f"s6_ext_{i}", c6_id, c6_q, c6_s, blk)

    h_id, h_s = dag.add_maxpool2d("pool6", c6_id, c6_q, c6_s, k=2, stride=2, pad=0)
    c7_id, c7_q, c7_s = _conv("s7", h_id, c6_q, h_s, model.s7)

    # RepBiFPN laterals (1x1 ConvBNReLU)
    l4_id, l4_q, l4_s = _conv("lat4", c4_id, c4_q, c4_s, model.lat4, pad=0, has_relu=model.lat4.has_relu)
    l5_id, l5_q, l5_s = _conv("lat5", c5_id, c5_q, c5_s, model.lat5, pad=0, has_relu=model.lat5.has_relu)
    l6_id, l6_q, l6_s = _conv("lat6", c6_id, c6_q, c6_s, model.lat6, pad=0, has_relu=model.lat6.has_relu)
    l7_id, l7_q, l7_s = _conv("lat7", c7_id, c7_q, c7_s, model.lat7, pad=0, has_relu=model.lat7.has_relu)

    # Top-down pathway (5 -> 10 -> 20 -> 40)
    w_u7, b_u7 = model.up7.get_equivalent_kernel_bias()
    u7_q = qps["up7"]
    u7_id, u7_s = dag.add_deconv2d("up7", l7_id, l7_q, l7_s, w_u7, b_u7, u7_q, stride=2, pad=0, has_relu=model.up7.has_relu)
    ct6_q = qps["cat_td6"]
    ct6_id, ct6_s = dag.add_concat("cat_td6", [u7_id, l6_id], ct6_q, [u7_s, l6_s])
    td6_id, td6_q, td6_s = _conv("td6", ct6_id, ct6_q, ct6_s, model.td6)

    w_u6, b_u6 = model.up6.get_equivalent_kernel_bias()
    u6_q = qps["up6"]
    u6_id, u6_s = dag.add_deconv2d("up6", td6_id, td6_q, td6_s, w_u6, b_u6, u6_q, stride=2, pad=0, has_relu=model.up6.has_relu)
    ct5_q = qps["cat_td5"]
    ct5_id, ct5_s = dag.add_concat("cat_td5", [u6_id, l5_id], ct5_q, [u6_s, l5_s])
    td5_id, td5_q, td5_s = _conv("td5", ct5_id, ct5_q, ct5_s, model.td5)

    w_u5, b_u5 = model.up5.get_equivalent_kernel_bias()
    u5_q = qps["up5"]
    u5_id, u5_s = dag.add_deconv2d("up5", td5_id, td5_q, td5_s, w_u5, b_u5, u5_q, stride=2, pad=0, has_relu=model.up5.has_relu)
    ct4_q = qps["cat_td4"]
    ct4_id, ct4_s = dag.add_concat("cat_td4", [u5_id, l4_id], ct4_q, [u5_s, l4_s])
    td4_id, td4_q, td4_s = _conv("td4", ct4_id, ct4_q, ct4_s, model.td4)

    # Bottom-up pathway (40 -> 20 -> 10 -> 5)
    bp4_id, bp4_s = dag.add_maxpool2d("bu_pool4", td4_id, td4_q, td4_s, k=2, stride=2, pad=0)
    cb5_q = qps["cat_bu5"]
    cb5_id, cb5_s = dag.add_concat("cat_bu5", [bp4_id, td5_id], cb5_q, [bp4_s, td5_s])
    bu5_id, bu5_q, bu5_s = _conv("bu5", cb5_id, cb5_q, cb5_s, model.bu5)

    bp5_id, bp5_s = dag.add_maxpool2d("bu_pool5", bu5_id, bu5_q, bu5_s, k=2, stride=2, pad=0)
    cb6_q = qps["cat_bu6"]
    cb6_id, cb6_s = dag.add_concat("cat_bu6", [bp5_id, td6_id], cb6_q, [bp5_s, td6_s])
    bu6_id, bu6_q, bu6_s = _conv("bu6", cb6_id, cb6_q, cb6_s, model.bu6)

    bp6_id, bp6_s = dag.add_maxpool2d("bu_pool6", bu6_id, bu6_q, bu6_s, k=2, stride=2, pad=0)
    cb7_q = qps["cat_bu7"]
    cb7_id, cb7_s = dag.add_concat("cat_bu7", [bp6_id, l7_id], cb7_q, [bp6_s, l7_s])
    bu7_id, bu7_q, bu7_s = _conv("bu7", cb7_id, cb7_q, cb7_s, model.bu7)

    # Coarse SSD stages: 5x5 -> 3x3 -> 1x1
    s8_id, s8_q, s8_s = _conv("s8", bu7_id, bu7_q, bu7_s, model.s8, stride=2, pad=1, has_relu=model.s8.has_relu)
    s9_q = qps["s9_pool"]
    s9_id, s9_s = dag.add_avgpool2d("s9_pool", s8_id, s9_q, s8_s, k=3, stride=1, pad=0)

    feat_nodes = (
        (td4_id, td4_q, td4_s),
        (bu5_id, bu5_q, bu5_s),
        (bu6_id, bu6_q, bu6_s),
        (bu7_id, bu7_q, bu7_s),
        (s8_id, s8_q, s8_s),
        (s9_id, s9_q, s9_s),
    )

    # Pre-terminal transient ops (training-only dino_proj and fg_aux omitted!)
    obj_logit_ids: list[int] = []
    obj_sig_ids: list[int] = []
    for k, (S, (fid, fq, fs)) in enumerate(zip(SLOT08_SCALES, feat_nodes)):
        ol_id, _, _ = _conv(f"obj_head_{k}", fid, fq, fs, model.obj_heads[k], pad=0, has_relu=False)
        obj_logit_ids.append(ol_id)
        if k < 5:
            sg_id = dag.add_sigmoid(f"obj_sig_{k}", ol_id, obj_qp, (S, S, 6, 1))
            obj_sig_ids.append(sg_id)

    # Shared frozen zero stub for OUT[0], OUT[7], OUT[14]
    z_qp = QParams(scale=slot_spec.out_tensors[0].scale, zp=slot_spec.out_tensors[0].zp)
    w_zero = np.zeros((6, model.c9, 1, 1), dtype=np.float32)
    b_zero = np.zeros((6,), dtype=np.float32)
    z_id, _ = dag.add_conv2d(
        "zero_stub",
        s9_id,
        s9_q,
        s9_s,
        w_zero,
        b_zero,
        z_qp,
        stride=1,
        pad=0,
        has_relu=False,
        weight_qtype="asymmetric",
    )

    # ------------------------------------------------------------------
    # Emit ALL 21 terminal ATTR_OUTPUT tensors & ops in EXACT order 0..20
    # ------------------------------------------------------------------
    # OUT[0]: dummy zero stub
    dag.add_reshape(
        slot_spec.out_tensors[0].name,
        z_id,
        z_qp,
        slot_spec.out_tensors[0].dims_whcn,
        out_attr=ATTR_OUTPUT,
    )
    # OUT[1..6]: class logits [S, S, 30, 1]
    for k, (fid, fq, fs) in enumerate(feat_nodes):
        spec_k = slot_spec.out_tensors[1 + k]
        _conv(
            f"cls_head_{k}",
            fid,
            fq,
            fs,
            model.cls_heads[k],
            has_relu=False,
            out_attr=ATTR_OUTPUT,
            out_name=spec_k.name,
            out_qp_override=QParams(scale=spec_k.scale, zp=spec_k.zp),
        )
    # OUT[7]: dummy zero stub
    dag.add_reshape(
        slot_spec.out_tensors[7].name,
        z_id,
        z_qp,
        slot_spec.out_tensors[7].dims_whcn,
        out_attr=ATTR_OUTPUT,
    )
    # OUT[8..13]: box deltas [S, S, 24, 1]
    for k, (fid, fq, fs) in enumerate(feat_nodes):
        spec_k = slot_spec.out_tensors[8 + k]
        _conv(
            f"box_head_{k}",
            fid,
            fq,
            fs,
            model.box_heads[k],
            has_relu=False,
            out_attr=ATTR_OUTPUT,
            out_name=spec_k.name,
            out_qp_override=QParams(scale=spec_k.scale, zp=spec_k.zp),
        )
    # OUT[14]: dummy zero stub
    dag.add_reshape(
        slot_spec.out_tensors[14].name,
        z_id,
        z_qp,
        slot_spec.out_tensors[14].dims_whcn,
        out_attr=ATTR_OUTPUT,
    )
    # OUT[15..19]: objectness Sigmoid -> Transpose([2, 0, 1, 3]) => [6, S, S, 1]
    for k in range(5):
        spec_k = slot_spec.out_tensors[15 + k]
        dag.add_transpose(
            spec_k.name,
            obj_sig_ids[k],
            QParams(scale=spec_k.scale, zp=spec_k.zp),
            spec_k.dims_whcn,
            (2, 0, 1, 3),
            out_attr=ATTR_OUTPUT,
        )
    # OUT[20]: objectness S=1 Sigmoid => [1, 1, 6, 1]
    spec_20 = slot_spec.out_tensors[20]
    dag.add_sigmoid(
        spec_20.name,
        obj_logit_ids[5],
        QParams(scale=spec_20.scale, zp=spec_20.zp),
        spec_20.dims_whcn,
        out_attr=ATTR_OUTPUT,
    )

    return dag, calib_stats


def export_det_to_nbg(
    model: FurNetWildDetv5,
    out_nb: Path | str,
    calib_batches: list[torch.Tensor],
    *,
    slot_spec: SlotContract = SLOT08_SPEC,
    save_dag: Path | str | None = None,
    weight_qtype: str = "per_channel",
    deconv_weight_qtype: str = "auto_per_channel",
    per_ch_bias_qtype: int = QTYPE_PER_CH,
    use_mse_calib: bool = True,
    validate: bool = True,
) -> tuple[WildlifeDagBuilder, dict[str, dict[str, float]], str]:
    dag, calib_stats = build_det_dag(
        model,
        calib_batches,
        slot_spec=slot_spec,
        weight_qtype=weight_qtype,
        deconv_weight_qtype=deconv_weight_qtype,
        per_ch_bias_qtype=per_ch_bias_qtype,
        use_mse_calib=use_mse_calib,
    )
    dag_bytes = dag.serialize()
    out_nb = Path(out_nb).resolve()
    out_nb.parent.mkdir(parents=True, exist_ok=True)
    if save_dag is not None:
        dp = Path(save_dag).resolve()
        dp.parent.mkdir(parents=True, exist_ok=True)
        dp.write_bytes(dag_bytes)
        log = compile_dag(dp, out_nb, validate=validate)
    else:
        with tempfile.TemporaryDirectory() as td:
            dp = Path(td) / f"slot_{slot_spec.slot_id:02d}.tvx1"
            dp.write_bytes(dag_bytes)
            log = compile_dag(dp, out_nb, validate=validate)
    return dag, calib_stats, log


def _make_folded_det_conv(mod: nn.Module, *, stride: int | None = None, pad: int | None = None) -> nn.Module:
    """Fold ConvBNReLU / QARepDBBBlock / FusedQATConv2d into plain Conv2d (+ ReLU)."""
    w_f, b_f = fold_conv_like(mod)
    oc, ic, kh, kw = w_f.shape
    st = int(stride) if stride is not None else int(getattr(mod, "stride", 1))
    if pad is not None:
        pd = int(pad)
    elif hasattr(mod, "conv") and hasattr(mod.conv, "padding"):
        pd = int(mod.conv.padding[0])
    else:
        pd = kh // 2
    conv = nn.Conv2d(ic, oc, kernel_size=(kh, kw), stride=st, padding=pd, bias=True)
    with torch.no_grad():
        conv.weight.copy_(torch.from_numpy(w_f))
        assert conv.bias is not None
        conv.bias.copy_(torch.from_numpy(b_f))
    return nn.Sequential(conv, nn.ReLU(inplace=False)) if bool(getattr(mod, "has_relu", False)) else conv


def _make_folded_det_deconv(mod: nn.Module) -> nn.Module:
    """Fold DeconvBNReLU into plain ConvTranspose2d (+ ReLU)."""
    w_f, b_f = mod.get_equivalent_kernel_bias()
    ic, oc, kh, kw = w_f.shape
    deconv = nn.ConvTranspose2d(
        ic,
        oc,
        kernel_size=(kh, kw),
        stride=mod.deconv.stride,
        padding=mod.deconv.padding,
        output_padding=mod.deconv.output_padding,
        bias=True,
    )
    with torch.no_grad():
        deconv.weight.copy_(torch.from_numpy(w_f))
        assert deconv.bias is not None
        deconv.bias.copy_(torch.from_numpy(b_f))
    return nn.Sequential(deconv, nn.ReLU(inplace=False)) if bool(getattr(mod, "has_relu", False)) else deconv


class FoldedWildDetv5(nn.Module):
    """Inference-only folded Slot #08 detector (zero BN, zero multi-branch QARepDBB, zero aux heads)."""

    def __init__(self, src: FurNetWildDetv5):
        super().__init__()
        self.stem = _make_folded_det_conv(src.stem, stride=2, pad=1)
        self.s2 = _make_folded_det_conv(src.s2, stride=1, pad=1)

        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.s3 = _make_folded_det_conv(src.s3, stride=1, pad=1)
        self.s3_ext = nn.Sequential(*[_make_folded_det_conv(b, stride=1, pad=1) for b in src.s3_ext])

        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.s4 = _make_folded_det_conv(src.s4, stride=1, pad=1)
        self.s4_ext = nn.Sequential(*[_make_folded_det_conv(b, stride=1, pad=1) for b in src.s4_ext])

        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.s5 = _make_folded_det_conv(src.s5, stride=1, pad=1)
        self.s5_ext = nn.Sequential(*[_make_folded_det_conv(b, stride=1, pad=1) for b in src.s5_ext])

        self.pool5 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.s6 = _make_folded_det_conv(src.s6, stride=1, pad=1)
        self.s6_ext = nn.Sequential(*[_make_folded_det_conv(b, stride=1, pad=1) for b in src.s6_ext])

        self.pool6 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.s7 = _make_folded_det_conv(src.s7, stride=1, pad=1)

        self.lat4 = _make_folded_det_conv(src.lat4, stride=1, pad=0)
        self.lat5 = _make_folded_det_conv(src.lat5, stride=1, pad=0)
        self.lat6 = _make_folded_det_conv(src.lat6, stride=1, pad=0)
        self.lat7 = _make_folded_det_conv(src.lat7, stride=1, pad=0)

        self.up7 = _make_folded_det_deconv(src.up7)
        self.td6 = _make_folded_det_conv(src.td6, stride=1, pad=1)
        self.up6 = _make_folded_det_deconv(src.up6)
        self.td5 = _make_folded_det_conv(src.td5, stride=1, pad=1)
        self.up5 = _make_folded_det_deconv(src.up5)
        self.td4 = _make_folded_det_conv(src.td4, stride=1, pad=1)

        self.bu_pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bu5 = _make_folded_det_conv(src.bu5, stride=1, pad=1)
        self.bu_pool5 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bu6 = _make_folded_det_conv(src.bu6, stride=1, pad=1)
        self.bu_pool6 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bu7 = _make_folded_det_conv(src.bu7, stride=1, pad=1)

        self.s8 = _make_folded_det_conv(src.s8, stride=2, pad=1)
        self.s9_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=0)

        self.cls_heads = nn.ModuleList([_make_folded_det_conv(h, stride=1) for h in src.cls_heads])
        self.box_heads = nn.ModuleList([_make_folded_det_conv(h, stride=1) for h in src.box_heads])
        self.obj_heads = nn.ModuleList([_make_folded_det_conv(h, stride=1, pad=0) for h in src.obj_heads])

        self.zero_stub = nn.Conv2d(src.zero_stub.in_channels, src.zero_stub.out_channels, kernel_size=1, bias=True)
        with torch.no_grad():
            self.zero_stub.weight.copy_(src.zero_stub.weight.detach().cpu().float())
            assert self.zero_stub.bias is not None and src.zero_stub.bias is not None
            self.zero_stub.bias.copy_(src.zero_stub.bias.detach().cpu().float())

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        h = self.s2(self.stem(x))
        h = self.s3_ext(self.s3(self.pool2(h)))
        c4 = self.s4_ext(self.s4(self.pool3(h)))
        c5 = self.s5_ext(self.s5(self.pool4(c4)))
        c6 = self.s6_ext(self.s6(self.pool5(c5)))
        c7 = self.s7(self.pool6(c6))

        l4, l5, l6, l7 = self.lat4(c4), self.lat5(c5), self.lat6(c6), self.lat7(c7)
        td6 = self.td6(torch.cat([self.up7(l7), l6], dim=1))
        td5 = self.td5(torch.cat([self.up6(td6), l5], dim=1))
        td4 = self.td4(torch.cat([self.up5(td5), l4], dim=1))

        bu5 = self.bu5(torch.cat([self.bu_pool4(td4), td5], dim=1))
        bu6 = self.bu6(torch.cat([self.bu_pool5(bu5), td6], dim=1))
        bu7 = self.bu7(torch.cat([self.bu_pool6(bu6), l7], dim=1))

        s8 = self.s8(bu7)
        s9 = self.s9_pool(s8)
        feats = [td4, bu5, bu6, bu7, s8, s9]

        zero = self.zero_stub(s9)
        cls_l = [head(f) for head, f in zip(self.cls_heads, feats)]
        box_l = [head(f) for head, f in zip(self.box_heads, feats)]
        obj_p = [torch.sigmoid(head(f)) for head, f in zip(self.obj_heads, feats)]
        obj_nhwc = [p.permute(0, 2, 3, 1).contiguous() for p in obj_p[:5]] + [obj_p[5]]
        return (zero, *cls_l, zero, *box_l, zero, *obj_nhwc)


def export_det08_folded_onnx(
    model: FurNetWildDetv5,
    out_onnx: str | Path,
    *,
    slot_spec: SlotContract = SLOT08_SPEC,
    opset: int = 13,
    verify_parity: bool = True,
) -> tuple[Path, float]:
    """Export folded, inference-only 21-output FP32 ONNX graph for Slot #08 (`FurNetWildDetv5`)."""
    out_p = Path(out_onnx).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    was_dev = next(model.parameters()).device
    src_cpu = model.cpu().eval()
    folded = FoldedWildDetv5(src_cpu).eval()

    g = torch.Generator().manual_seed(42)
    dummy = torch.randn(1, 3, slot_spec.in_h, slot_spec.in_w, generator=g, dtype=torch.float32) * 0.5
    max_diff = 0.0
    if verify_parity:
        with torch.no_grad():
            ref21 = src_cpu.forward_contract21(dummy)
            fld21 = folded(dummy)
        max_diff = max(float((a - b).abs().max().item()) for a, b in zip(ref21, fld21))
        if max_diff > 1e-4:
            model.to(was_dev)
            raise RuntimeError(f"Slot #08 ONNX folding parity failed: max_abs_diff={max_diff:.3e} > 1e-4")

    out_names = [t.name for t in slot_spec.out_tensors]
    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": opset,
        "do_constant_folding": True,
        "input_names": [slot_spec.in_name],
        "output_names": out_names,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(folded, (dummy,), str(out_p), **export_kwargs)
    model.to(was_dev)

    try:
        import onnx

        onnx_model = onnx.load(str(out_p))
        onnx.checker.check_model(onnx_model)
    except ImportError:
        pass
    return out_p, max_diff


def run_nbg_batch_wsl(
    nb_path: Path,
    stimuli_u8: list[np.ndarray],
    output_shapes: list[tuple[int, ...]],
    *,
    shards: int = 2,
    tag: str = "smoke_s08",
) -> list[list[np.ndarray]]:
    """Run NCHW uint8 stimuli through nbg_runner --batch via shared timvx_bridge."""
    return run_nbg_batch(nb_path, stimuli_u8, output_shapes, shards=shards, tag=tag)


def _load_4_real_stimuli_320(coco_val_dir: Path) -> tuple[list[np.ndarray], list[str]]:
    """Load 4 deterministic real 320x320 RGB NCHW uint8 stimuli from COCO val2017."""
    cands = sorted(coco_val_dir.glob("*.jpg"))
    # Prefer verified wildlife/bird images if present, else evenly spaced
    preferred = ["000000100489.jpg", "000000001503.jpg", "000000002153.jpg", "000000005586.jpg"]
    picked: list[Path] = []
    for name in preferred:
        p = coco_val_dir / name
        if p.is_file():
            picked.append(p)
    if len(picked) < 4:
        step = max(1, len(cands) // 10)
        for p in cands[::step]:
            if p not in picked:
                picked.append(p)
            if len(picked) == 4:
                break
    stims: list[np.ndarray] = []
    names: list[str] = []
    for p in picked[:4]:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(cv2.resize(bgr, (320, 320), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        stims.append(np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.uint8))
        names.append(p.name)
    assert len(stims) == 4, f"Expected 4 stimuli from {coco_val_dir}, got {len(stims)}"
    return stims, names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Build smoke_s08.{tvx1,nb}, verify contract & 4-stim NPU parity.")
    ap.add_argument("--out-nb", default=str(REPO_ROOT / "work" / "phase5" / "smoke_s08.nb"))
    ap.add_argument("--out-dag", default=str(REPO_ROOT / "work" / "phase5" / "smoke_s08.tvx1"))
    ap.add_argument("--out-onnx", default="", help="Optional folded 21-output FP32 ONNX output path.")
    ap.add_argument("--report-json", default=str(REPO_ROOT / "work" / "phase5" / "smoke_s08_report.json"))
    ap.add_argument("--ckpt", default="", help="Optional .pt checkpoint to export.")
    ap.add_argument("--stock-nb", default=str(REPO_ROOT / "work" / "slots" / "slot_08.nb"))
    ap.add_argument("--coco-val", default=str(REPO_ROOT / "work" / "coco" / "val2017"))
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--skip-npu", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--s3-extra", type=int, default=1)
    ap.add_argument("--s4-extra", type=int, default=0)
    ap.add_argument("--s5-extra", type=int, default=0)
    ap.add_argument("--s6-extra", type=int, default=0)
    ap.add_argument("--head-k", type=int, default=3)
    ap.add_argument("--neck-ch", type=int, default=112)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.ckpt:
        sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg = dict(sd.get("config") or sd.get("model_config") or sd.get("model_cfg") or {})
        state = sd.get("model_state_dict", sd.get("state_dict", sd.get("model", sd)))
        model = FurNetWildDetv5(**cfg) if cfg else build_det_v5(
            s3_extra=args.s3_extra,
            s4_extra=args.s4_extra,
            s5_extra=args.s5_extra,
            s6_extra=args.s6_extra,
            head_k=args.head_k,
            neck_ch=args.neck_ch,
        )
        is_qat = isinstance(state, dict) and any(("act_min" in k or "range_initialized" in k) for k in state.keys())
        if is_qat:
            from wildlife_af.blocks import convert_model_to_folded_qat

            convert_model_to_folded_qat(
                model,
                weight_qtype="per_channel",
                fold_conv_bn_blocks=any(k == "stem.act_min" for k in state.keys()),
            )
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f"Checkpoint {args.ckpt} missing expected parameters: {missing[:10]}")
    else:
        is_qat = False
        model = build_det_v5(
            s3_extra=args.s3_extra,
            s4_extra=args.s4_extra,
            s5_extra=args.s5_extra,
            s6_extra=args.s6_extra,
            head_k=args.head_k,
            neck_ch=args.neck_ch,
        )
        # Random-init smoke: initialize BN running stats via a couple eval/train forwards with realistic inputs
        stims_u8, stim_names = _load_4_real_stimuli_320(Path(args.coco_val))
        x_cal = (torch.from_numpy(np.stack(stims_u8)).float() - float(SLOT08_SPEC.in_zp)) * float(SLOT08_SPEC.in_scale)
        model.train()
        with torch.no_grad():
            _ = model.forward_train(x_cal)
            _ = model.forward_train(x_cal * 0.8 + 0.05 * torch.randn_like(x_cal))
        model.eval()
        # Verify fold_imagenet_stem works cleanly with zero errors
        model.fold_imagenet_stem()
    if args.ckpt:
        stims_u8, stim_names = _load_4_real_stimuli_320(Path(args.coco_val))
        x_cal = (torch.from_numpy(np.stack(stims_u8)).float() - float(SLOT08_SPEC.in_zp)) * float(SLOT08_SPEC.in_scale)

    if args.out_onnx:
        onnx_p, onnx_diff = export_det08_folded_onnx(
            model, args.out_onnx, slot_spec=SLOT08_SPEC, verify_parity=not is_qat
        )
        print(f"[export_det08] Exported folded ONNX -> {onnx_p} ({onnx_p.stat().st_size:,} B, max_diff={onnx_diff:.3e})", flush=True)

    t0 = time.time()
    dag, calib_stats, compile_log = export_det_to_nbg(
        model,
        args.out_nb,
        [x_cal],
        slot_spec=SLOT08_SPEC,
        save_dag=args.out_dag,
        validate=True,
    )
    compile_s = time.time() - t0

    from tools.nab_tool import parse_vpmn_info, validate_replacement_contract

    stock_info = parse_vpmn_info(Path(args.stock_nb).read_bytes())
    cand_bytes = Path(args.out_nb).read_bytes()
    cand_info = parse_vpmn_info(cand_bytes)
    validate_replacement_contract(8, stock_info, cand_info)

    summary: dict[str, Any] = {
        "model_config": model.config_dict(),
        "deploy_params": model.count_deploy_params(),
        "total_train_params": int(sum(p.numel() for p in model.parameters())),
        "out_nb": str(Path(args.out_nb).resolve()),
        "out_nb_bytes": len(cand_bytes),
        "stock_nb_bytes": int(SLOT08_SPEC.stock_vpmn_size),
        "size_margin_bytes": int(SLOT08_SPEC.stock_vpmn_size) - len(cand_bytes),
        "compile_sec": round(compile_s, 3),
        "vpmn_header": {
            "version_str": cand_info["version_str"],
            "hw_target": hex(cand_info["hw_target"]),
            "core_count": cand_info["core_count"],
            "pool_size": hex(cand_info["pool_size"]),
            "axi_sram_size": hex(cand_info["axi_sram_size"]),
            "vip_sram_size": hex(cand_info["vip_sram_size"]),
            "layer_count": cand_info["layer_count"],
            "op_count": cand_info["op_count"],
        },
        "contract_check": "PASS",
        "dag_num_tensors": len(dag.tensors),
        "dag_num_ops": len(dag.ops),
        "dag_num_outputs": dag.num_outputs,
        "stim_names": stim_names,
    }
    print(json.dumps(summary, indent=2), flush=True)

    assert cand_info["pool_size"] == 0, f"FAIL: pool_size={hex(cand_info['pool_size'])} != 0x0!"
    assert cand_info["hw_target"] == 0xD4, f"FAIL: hw_target={hex(cand_info['hw_target'])} != 0xd4!"
    assert cand_info["core_count"] == 1, f"FAIL: core_count={cand_info['core_count']} != 1!"
    assert len(cand_bytes) <= SLOT08_SPEC.stock_vpmn_size, (
        f"FAIL: nb size {len(cand_bytes)} > stock limit {SLOT08_SPEC.stock_vpmn_size}"
    )

    if not args.skip_npu:
        t1 = time.time()
        npu_outs = run_nbg_batch_wsl(
            Path(args.out_nb),
            stims_u8,
            SLOT08_SPEC.output_shapes_nchw,
            shards=args.shards,
            tag="smoke_s08",
        )
        npu_s = time.time() - t1

        per_out_le2: list[dict[str, Any]] = []
        tot_elem = 0
        tot_le2 = 0
        tot_exact = 0
        max_abs_all = 0
        max_dummy = 0
        for oi in range(21):
            c_el = 0
            c_le2 = 0
            c_ex = 0
            c_mx = 0
            per_out_le2.append({"idx": oi, "name": SLOT08_SPEC.out_tensors[oi].name})
        for si, stim in enumerate(stims_u8):
            ref = simulate_tvx1_wildlife_reference(dag, [stim])
            hw = npu_outs[si]
            for oi in range(21):
                diff = np.abs(hw[oi].astype(np.int32) - ref[oi].astype(np.int32))
                if oi in (0, 7, 14):
                    max_dummy = max(max_dummy, int(hw[oi].max()), int(ref[oi].max()))
                d_el = int(diff.size)
                d_le2 = int((diff <= 2).sum())
                d_ex = int((diff == 0).sum())
                d_mx = int(diff.max())
                tot_elem += d_el
                tot_le2 += d_le2
                tot_exact += d_ex
                max_abs_all = max(max_abs_all, d_mx)
                entry = per_out_le2[oi]
                entry["n"] = entry.get("n", 0) + d_el
                entry["le2"] = entry.get("le2", 0) + d_le2
                entry["exact"] = entry.get("exact", 0) + d_ex
                entry["max_diff"] = max(entry.get("max_diff", 0), d_mx)

        for entry in per_out_le2:
            entry["pct_le2"] = round(100.0 * entry["le2"] / max(1, entry["n"]), 4)
            entry["pct_exact"] = round(100.0 * entry["exact"] / max(1, entry["n"]), 4)

        summary["npu_parity"] = {
            "npu_wall_sec": round(npu_s, 2),
            "shards": args.shards,
            "total_elements": tot_elem,
            "pct_exact_0lsb": round(100.0 * tot_exact / max(1, tot_elem), 4),
            "pct_le_2lsb": round(100.0 * tot_le2 / max(1, tot_elem), 4),
            "max_abs_diff_lsb": max_abs_all,
            "max_dummy_stub": max_dummy,
            "per_output": per_out_le2,
        }
        print("[NPU PARITY]", json.dumps({k: v for k, v in summary["npu_parity"].items() if k != "per_output"}, indent=2), flush=True)
        for e in per_out_le2:
            print(f"  OUT[{e['idx']:2d}] {e['name']:<14} exact={e['pct_exact']:7.3f}%  <=2LSB={e['pct_le2']:7.3f}%  max={e['max_diff']}", flush=True)

    Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
