# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Per-channel INT8 (`qtype=2`) + MSE TVX1/NBG/ONNX exporter for FurNet v5.0 (`#12 / #13`).

Hardware safety rule for `TIM-VX v1.1.34`:
  - ALL `Conv2d` layers use `qtype=2` (`SYMMETRIC_PER_CHANNEL` INT8 weights + `qtype=2` INT32 bias).
  - `DeConv2d` layers use `deconv_weight_qtype="auto_per_channel"` because `TIM-VX v1.1.34` crashes
    when `DeConv2d` has `qtype=2` with `Ic != Oc` (`p5_up: 64->32`, `fpn_up: 96->48`).
  - Terminal outputs are emitted strictly as:
      OUT[0] = PAF     (`slot_spec.paf_name`, `paf_scale`, `paf_zp`, `(W/8, H/8, 40, 1)`)
      OUT[1] = Heatmap (`slot_spec.hm_name`,  `hm_scale`,  `hm_zp`,  `(W/8, H/8, 19, 1)`)
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fursuit_pose.model_v5 import (
    FurNetPoseV5,
    FusedQATLinearHead,
    graft_v4_1_into_v5,
    load_v5_checkpoint,
)
from fursuit_pose.schema import SLOT_SPECS, SlotSpec
from fursuit_pose.timvx_bridge import compile_dag, run_nbg_raw
from wildlife_af.blocks import ConvBNReLU, DeconvBNReLU, FusedQATConv2d, QARepDBBBlock
from wildlife_af.export_quant import (
    ATTR_INPUT,
    ATTR_OUTPUT,
    ATTR_TRANSIENT,
    DTYPE_UINT8,
    QTYPE_ASYMM,
    QTYPE_PER_CH,
    QParams,
    WildlifeDagBuilder,
    calc_u8_qparams,
    calc_u8_qparams_mse,
    simulate_tvx1_wildlife_reference,
)


def _fold_pose_v5_conv(mod: nn.Module) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(mod, (ConvBNReLU, QARepDBBBlock, FusedQATConv2d, FusedQATLinearHead)):
        return mod.get_equivalent_kernel_bias()
    raise TypeError(f"Unsupported conv-like module in FurNetPoseV5: {type(mod)}")


def _conv_pad(mod: nn.Module) -> int:
    if isinstance(mod, (ConvBNReLU, FusedQATConv2d, FusedQATLinearHead)):
        return int(mod.conv.padding[0])
    if isinstance(mod, QARepDBBBlock):
        return 1
    raise TypeError(f"Unsupported conv-like module for pad lookup: {type(mod)}")


def _calibrate_pose_v5_activations(
    model: FurNetPoseV5,
    calib_batches: list[torch.Tensor],
    *,
    use_mse: bool = True,
) -> tuple[dict[str, QParams], dict[str, dict[str, float]]]:
    model.eval()
    dev = next(model.parameters()).device
    bufs: dict[str, list[np.ndarray]] = {}
    force_nonneg_map: dict[str, bool] = {}

    def rec(key: str, t: torch.Tensor, *, force_nonneg: bool) -> None:
        bufs.setdefault(key, []).append(t.detach().cpu().float().numpy())
        force_nonneg_map[key] = force_nonneg

    with torch.no_grad():
        for x in calib_batches:
            cur = x.to(device=dev)
            for i, m in enumerate(model.backbone):
                cur = m(cur)
                nn_flag = bool(getattr(m, "has_relu", True)) if not isinstance(m, nn.MaxPool2d) else True
                rec(f"backbone.{i}", cur, force_nonneg=nn_flag)
            feat = cur

            p4 = model.fpn_pool(feat)
            rec("fpn.pool", p4, force_nonneg=True)
            p4 = model.fpn_down1(p4)
            rec("fpn.down1", p4, force_nonneg=bool(model.fpn_down1.has_relu))
            p4 = model.fpn_down2(p4)
            rec("fpn.down2", p4, force_nonneg=bool(model.fpn_down2.has_relu))

            if (p4.shape[2] % 2 == 0) and (p4.shape[3] % 2 == 0):
                p5 = model.p5_pool(p4)
                rec("fpn.p5_pool", p5, force_nonneg=True)
                p5 = model.p5_down1(p5)
                rec("fpn.p5_down1", p5, force_nonneg=bool(model.p5_down1.has_relu))
                p5 = model.p5_down2(p5)
                rec("fpn.p5_down2", p5, force_nonneg=bool(model.p5_down2.has_relu))
                p5_up = model.p5_up(p5)
                rec("fpn.p5_up", p5_up, force_nonneg=bool(model.p5_up.has_relu))
                p4_cat = torch.cat([p4, p5_up], dim=1)
                rec("fpn.p4_concat", p4_cat, force_nonneg=True)
                p4 = model.p4_fuse(p4_cat)
                rec("fpn.p4_fuse", p4, force_nonneg=bool(model.p4_fuse.has_relu))
            else:
                zeros_p5 = torch.zeros(
                    (p4.shape[0], model.p5_up_ch, p4.shape[2], p4.shape[3]),
                    dtype=p4.dtype,
                    device=p4.device,
                )
                p4 = model.p4_fuse(torch.cat([p4, zeros_p5], dim=1))
                rec("fpn.p4_fuse", p4, force_nonneg=bool(model.p4_fuse.has_relu))

            p4_up = model.fpn_up(p4)
            rec("fpn.up", p4_up, force_nonneg=bool(model.fpn_up.has_relu))
            fcat = torch.cat([feat, p4_up], dim=1)
            rec("fpn.concat", fcat, force_nonneg=True)
            feat = model.fpn_fuse(fcat)
            rec("fpn.fuse", feat, force_nonneg=bool(model.fpn_fuse.has_relu))

            prev_paf = prev_hm = None
            for s, stage in enumerate(model.stages):
                if s == 0:
                    inp = feat
                else:
                    assert prev_paf is not None and prev_hm is not None
                    inp = torch.cat([feat, prev_paf, prev_hm], dim=1)
                    rec(f"stage.{s}.concat", inp, force_nonneg=False)
                for bname, branch in (("paf", stage.paf_branch), ("hm", stage.hm_branch)):
                    bc = inp
                    for j, layer in enumerate(branch.net):
                        bc = layer(bc)
                        rec(f"stage.{s}.{bname}.{j}", bc, force_nonneg=bool(layer.has_relu))
                    if bname == "paf":
                        prev_paf = bc
                    else:
                        prev_hm = bc

    qps: dict[str, QParams] = {}
    stats: dict[str, dict[str, float]] = {}
    for k, arrs in bufs.items():
        merged = np.concatenate(arrs, axis=0)
        fnn = force_nonneg_map[k]
        if use_mse:
            qp, st = calc_u8_qparams_mse(merged, force_nonneg=fnn)
        else:
            mn = 0.0 if fnn else min(float(merged.min()), 0.0)
            mx = max(float(merged.max()), 0.0)
            qp = calc_u8_qparams(mn, mx, force_nonneg=fnn)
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


def build_pose_v5_dag(
    model: FurNetPoseV5,
    slot_spec: SlotSpec,
    calib_batches: list[torch.Tensor],
    *,
    default_weight_qtype: str = "per_channel",
    deconv_weight_qtype: str = "auto_per_channel",
    per_ch_bias_qtype: int = QTYPE_PER_CH,
    use_mse_calib: bool = True,
) -> tuple[WildlifeDagBuilder, dict[str, dict[str, float]]]:
    """Fold FurNetPoseV5 and build a TVX1 DAG matching `slot_spec` with OUT[0]=PAF, OUT[1]=HM."""
    model.eval()
    qps, calib_stats = _calibrate_pose_v5_activations(model, calib_batches, use_mse=use_mse_calib)

    in_h, in_w = slot_spec.in_h, slot_spec.in_w
    in_shape = (1, 3, in_h, in_w)
    in_qp = QParams(scale=slot_spec.in_scale, zp=slot_spec.in_zp)
    out_paf_qp = QParams(scale=slot_spec.paf_scale, zp=slot_spec.paf_zp)
    out_hm_qp = QParams(scale=slot_spec.hm_scale, zp=slot_spec.hm_zp)

    dag = WildlifeDagBuilder(
        network_name=slot_spec.network_name,
        default_weight_qtype=default_weight_qtype,
        deconv_weight_qtype=deconv_weight_qtype,
        per_ch_bias_qtype=per_ch_bias_qtype,
    )
    cur_id = dag.add_tensor(
        slot_spec.in_name,
        ATTR_INPUT,
        DTYPE_UINT8,
        QTYPE_ASYMM,
        (in_w, in_h, 3, 1),
        scales=[in_qp.scale],
        zps=[in_qp.zp],
    )
    cur_qp = in_qp
    cur_shape = in_shape

    for i, m in enumerate(model.backbone):
        key = f"backbone.{i}"
        if isinstance(m, (ConvBNReLU, QARepDBBBlock, FusedQATConv2d)):
            w_f, b_f = _fold_pose_v5_conv(m)
            o_qp = qps[key]
            cur_id, cur_shape = dag.add_conv2d(
                key,
                cur_id,
                cur_qp,
                cur_shape,
                w_f,
                b_f,
                o_qp,
                stride=1,
                pad=_conv_pad(m),
                has_relu=bool(m.has_relu),
            )
            cur_qp = o_qp
        elif isinstance(m, nn.MaxPool2d):
            cur_id, cur_shape = dag.add_maxpool2d(key, cur_id, cur_qp, cur_shape, k=2, stride=2, pad=0)
        else:
            raise TypeError(f"Unsupported backbone module: {type(m)}")

    feat_id, feat_qp, feat_shape = cur_id, cur_qp, cur_shape

    p4_id, p4_shape = dag.add_maxpool2d("fpn.pool", feat_id, feat_qp, feat_shape, k=2, stride=2, pad=0)
    p4_qp = feat_qp

    for fname, fmod in (("fpn.down1", model.fpn_down1), ("fpn.down2", model.fpn_down2)):
        w_f, b_f = _fold_pose_v5_conv(fmod)
        o_qp = qps[fname]
        p4_id, p4_shape = dag.add_conv2d(
            fname,
            p4_id,
            p4_qp,
            p4_shape,
            w_f,
            b_f,
            o_qp,
            stride=1,
            pad=_conv_pad(fmod),
            has_relu=bool(fmod.has_relu),
        )
        p4_qp = o_qp

    if (p4_shape[2] % 2 == 0) and (p4_shape[3] % 2 == 0):
        p5_id, p5_shape = dag.add_maxpool2d("fpn.p5_pool", p4_id, p4_qp, p4_shape, k=2, stride=2, pad=0)
        p5_qp = p4_qp
        for p5_name, p5_mod in (("fpn.p5_down1", model.p5_down1), ("fpn.p5_down2", model.p5_down2)):
            w_f, b_f = _fold_pose_v5_conv(p5_mod)
            o_qp = qps[p5_name]
            p5_id, p5_shape = dag.add_conv2d(
                p5_name,
                p5_id,
                p5_qp,
                p5_shape,
                w_f,
                b_f,
                o_qp,
                stride=1,
                pad=_conv_pad(p5_mod),
                has_relu=bool(p5_mod.has_relu),
            )
            p5_qp = o_qp

        w_dc5, b_dc5 = model.p5_up.get_equivalent_kernel_bias()
        p5_up_qp = qps["fpn.p5_up"]
        p5_up_id, p5_up_shape = dag.add_deconv2d(
            "fpn.p5_up",
            p5_id,
            p5_qp,
            p5_shape,
            w_dc5,
            b_dc5,
            p5_up_qp,
            stride=2,
            pad=0,
            out_pad=0,
            group=1,
            has_relu=bool(model.p5_up.has_relu),
        )
        p4_cat_qp = qps["fpn.p4_concat"]
        p4_cat_id, p4_cat_shape = dag.add_concat(
            "fpn.p4_concat",
            [p4_id, p5_up_id],
            p4_cat_qp,
            [p4_shape, p5_up_shape],
        )
        w_f4, b_f4 = _fold_pose_v5_conv(model.p4_fuse)
        o4_qp = qps["fpn.p4_fuse"]
        p4_id, p4_shape = dag.add_conv2d(
            "fpn.p4_fuse",
            p4_cat_id,
            p4_cat_qp,
            p4_cat_shape,
            w_f4,
            b_f4,
            o4_qp,
            stride=1,
            pad=_conv_pad(model.p4_fuse),
            has_relu=bool(model.p4_fuse.has_relu),
        )
        p4_qp = o4_qp
    else:
        w_f4, b_f4 = _fold_pose_v5_conv(model.p4_fuse)
        w_f4_sliced = np.ascontiguousarray(w_f4[:, : model.fpn_ch, :, :], dtype=np.float32)
        o4_qp = qps["fpn.p4_fuse"]
        p4_id, p4_shape = dag.add_conv2d(
            "fpn.p4_fuse",
            p4_id,
            p4_qp,
            p4_shape,
            w_f4_sliced,
            b_f4,
            o4_qp,
            stride=1,
            pad=_conv_pad(model.p4_fuse),
            has_relu=bool(model.p4_fuse.has_relu),
        )
        p4_qp = o4_qp

    w_dc, b_dc = model.fpn_up.get_equivalent_kernel_bias()
    up_qp = qps["fpn.up"]
    up_id, up_shape = dag.add_deconv2d(
        "fpn.up",
        p4_id,
        p4_qp,
        p4_shape,
        w_dc,
        b_dc,
        up_qp,
        stride=2,
        pad=0,
        out_pad=0,
        group=1,
        has_relu=bool(model.fpn_up.has_relu),
    )
    cat_qp = qps["fpn.concat"]
    cat_id, cat_shape = dag.add_concat("fpn.concat", [feat_id, up_id], cat_qp, [feat_shape, up_shape])
    w_fu, b_fu = _fold_pose_v5_conv(model.fpn_fuse)
    feat_qp = qps["fpn.fuse"]
    feat_id, feat_shape = dag.add_conv2d(
        "fpn.fuse",
        cat_id,
        cat_qp,
        cat_shape,
        w_fu,
        b_fu,
        feat_qp,
        stride=1,
        pad=_conv_pad(model.fpn_fuse),
        has_relu=bool(model.fpn_fuse.has_relu),
    )

    prev_paf_id = prev_hm_id = None
    prev_paf_qp = prev_hm_qp = None
    prev_paf_shape = prev_hm_shape = None
    num_stages = len(model.stages)

    for s, stage in enumerate(model.stages):
        is_last = s == num_stages - 1
        if s == 0:
            inp_id, inp_qp, inp_shape = feat_id, feat_qp, feat_shape
        else:
            assert prev_paf_id is not None and prev_hm_id is not None
            assert prev_paf_qp is not None and prev_hm_qp is not None
            assert prev_paf_shape is not None and prev_hm_shape is not None
            inp_qp = qps[f"stage.{s}.concat"]
            inp_id, inp_shape = dag.add_concat(
                f"stage.{s}.concat",
                [feat_id, prev_paf_id, prev_hm_id],
                inp_qp,
                [feat_shape, prev_paf_shape, prev_hm_shape],
            )

        # CRITICAL: emit PAF (OUT[0]) FIRST, then Heatmap (OUT[1]) SECOND
        for bname, branch in (("paf", stage.paf_branch), ("hm", stage.hm_branch)):
            bid, bqp, bshape = inp_id, inp_qp, inp_shape
            layers = list(branch.net)
            for j, layer in enumerate(layers):
                key = f"stage.{s}.{bname}.{j}"
                is_head = j == len(layers) - 1
                w_f, b_f = _fold_pose_v5_conv(layer)
                if is_last and is_head:
                    o_qp = out_paf_qp if bname == "paf" else out_hm_qp
                    o_attr = ATTR_OUTPUT
                    o_name = slot_spec.paf_name if bname == "paf" else slot_spec.hm_name
                else:
                    o_qp = qps[key]
                    o_attr = ATTR_TRANSIENT
                    o_name = key
                bid, bshape = dag.add_conv2d(
                    key,
                    bid,
                    bqp,
                    bshape,
                    w_f,
                    b_f,
                    o_qp,
                    stride=1,
                    pad=_conv_pad(layer),
                    has_relu=bool(layer.has_relu),
                    out_attr=o_attr,
                    out_name=o_name,
                )
                bqp = o_qp
            if bname == "paf":
                prev_paf_id, prev_paf_qp, prev_paf_shape = bid, bqp, bshape
            else:
                prev_hm_id, prev_hm_qp, prev_hm_shape = bid, bqp, bshape

    out_tensors = [t for t in dag.tensors if t["attr"] == ATTR_OUTPUT]
    assert len(out_tensors) == 2
    assert out_tensors[0]["name"] == slot_spec.paf_name and out_tensors[0]["dims"][2] == 40
    assert out_tensors[1]["name"] == slot_spec.hm_name and out_tensors[1]["dims"][2] == 19
    return dag, calib_stats


def _make_folded_conv_module(mod: nn.Module) -> nn.Module:
    w_f, b_f = _fold_pose_v5_conv(mod)
    oc, ic, kh, kw = w_f.shape
    pad = _conv_pad(mod)
    conv = nn.Conv2d(ic, oc, kernel_size=(kh, kw), stride=1, padding=pad, bias=True)
    with torch.no_grad():
        conv.weight.copy_(torch.from_numpy(w_f))
        assert conv.bias is not None
        conv.bias.copy_(torch.from_numpy(b_f))
    if bool(mod.has_relu):
        return nn.Sequential(conv, nn.ReLU(inplace=False))
    return conv


def _make_folded_deconv_module(mod: DeconvBNReLU) -> nn.Module:
    w_f, b_f = mod.get_equivalent_kernel_bias()
    ic, oc, kh, kw = w_f.shape
    dc = nn.ConvTranspose2d(ic, oc, kernel_size=(kh, kw), stride=2, padding=0, output_padding=0, bias=True)
    with torch.no_grad():
        dc.weight.copy_(torch.from_numpy(w_f))
        assert dc.bias is not None
        dc.bias.copy_(torch.from_numpy(b_f))
    if bool(mod.has_relu):
        return nn.Sequential(dc, nn.ReLU(inplace=False))
    return dc


class _FoldedPoseV5ExportNet(nn.Module):
    """Pure single-branch Conv2d/ReLU/MaxPool2d/ConvTranspose2d/Concat graph for ONNX export."""

    def __init__(self, model: FurNetPoseV5, *, use_p5: bool = True):
        super().__init__()
        self.use_p5 = bool(use_p5)
        self.fpn_ch = int(model.fpn_ch)
        bb: list[nn.Module] = []
        for m in model.backbone:
            if isinstance(m, nn.MaxPool2d):
                bb.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                bb.append(_make_folded_conv_module(m))
        self.backbone = nn.Sequential(*bb)

        self.fpn_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fpn_down1 = _make_folded_conv_module(model.fpn_down1)
        self.fpn_down2 = _make_folded_conv_module(model.fpn_down2)
        if self.use_p5:
            self.p5_pool: nn.MaxPool2d | None = nn.MaxPool2d(kernel_size=2, stride=2)
            self.p5_down1: nn.Module | None = _make_folded_conv_module(model.p5_down1)
            self.p5_down2: nn.Module | None = _make_folded_conv_module(model.p5_down2)
            self.p5_up: nn.Module | None = _make_folded_deconv_module(model.p5_up)
            self.p4_fuse: nn.Module = _make_folded_conv_module(model.p4_fuse)
        else:
            self.p5_pool = None
            self.p5_down1 = None
            self.p5_down2 = None
            self.p5_up = None
            w_f4, b_f4 = _fold_pose_v5_conv(model.p4_fuse)
            w_s = np.ascontiguousarray(w_f4[:, : self.fpn_ch, :, :], dtype=np.float32)
            conv4 = nn.Conv2d(self.fpn_ch, w_s.shape[0], kernel_size=3, stride=1, padding=1, bias=True)
            with torch.no_grad():
                conv4.weight.copy_(torch.from_numpy(w_s))
                assert conv4.bias is not None
                conv4.bias.copy_(torch.from_numpy(b_f4))
            self.p4_fuse = nn.Sequential(conv4, nn.ReLU(inplace=False)) if model.p4_fuse.has_relu else conv4

        self.fpn_up = _make_folded_deconv_module(model.fpn_up)
        self.fpn_fuse = _make_folded_conv_module(model.fpn_fuse)

        stages_paf = []
        stages_hm = []
        for st in model.stages:
            stages_paf.append(nn.Sequential(*[_make_folded_conv_module(l) for l in st.paf_branch.net]))
            stages_hm.append(nn.Sequential(*[_make_folded_conv_module(l) for l in st.hm_branch.net]))
        self.stages_paf = nn.ModuleList(stages_paf)
        self.stages_hm = nn.ModuleList(stages_hm)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat_s8 = self.backbone(x)
        p4 = self.fpn_down2(self.fpn_down1(self.fpn_pool(feat_s8)))
        if self.use_p5:
            assert self.p5_pool is not None and self.p5_down1 is not None
            assert self.p5_down2 is not None and self.p5_up is not None
            p5 = self.p5_down2(self.p5_down1(self.p5_pool(p4)))
            p5_up = self.p5_up(p5)
            p4 = self.p4_fuse(torch.cat([p4, p5_up], dim=1))
        else:
            p4 = self.p4_fuse(p4)
        feat = self.fpn_fuse(torch.cat([feat_s8, self.fpn_up(p4)], dim=1))
        paf, hm = self.stages_paf[0](feat), self.stages_hm[0](feat)
        for p_net, h_net in zip(self.stages_paf[1:], self.stages_hm[1:]):
            fused = torch.cat([feat, paf, hm], dim=1)
            paf = p_net(fused)
            hm = h_net(fused)
        return paf, hm


def build_folded_pose_v5_net(
    model: FurNetPoseV5,
    slot_spec: SlotSpec,
    *,
    width: int | None = None,
    height: int | None = None,
) -> _FoldedPoseV5ExportNet:
    in_w = int(width) if (width is not None and width > 0) else slot_spec.in_w
    in_h = int(height) if (height is not None and height > 0) else slot_spec.in_h
    use_p5 = ((in_h // 16) % 2 == 0) and ((in_w // 16) % 2 == 0)
    folded = _FoldedPoseV5ExportNet(model.cpu().eval(), use_p5=use_p5).eval()
    return folded


def export_pose_v5_folded_onnx(
    model: FurNetPoseV5,
    slot_spec: SlotSpec,
    onnx_path: str | Path,
    *,
    opset_version: int = 13,
    width: int | None = None,
    height: int | None = None,
    dynamic_hw: bool = False,
) -> Path:
    """Export a clean single-branch folded ONNX graph (`input[0] -> paf, hm`)."""
    import onnx

    in_w = int(width) if (width is not None and width > 0) else slot_spec.in_w
    in_h = int(height) if (height is not None and height > 0) else slot_spec.in_h
    if (in_h % 16 != 0) or (in_w % 16 != 0):
        raise ValueError(f"Input size {in_w}x{in_h} must be divisible by 16.")

    onnx_path = Path(onnx_path).resolve()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    was_dev = next(model.parameters()).device
    folded = build_folded_pose_v5_net(model, slot_spec, width=in_w, height=in_h)
    dummy = torch.zeros(1, 3, in_h, in_w, dtype=torch.float32)

    dynamic_axes = None
    if dynamic_hw:
        dynamic_axes = {
            slot_spec.in_name: {0: "batch", 2: "height", 3: "width"},
            slot_spec.paf_name: {0: "batch", 2: "out_h", 3: "out_w"},
            slot_spec.hm_name: {0: "batch", 2: "out_h", 3: "out_w"},
        }

    export_kwargs: dict[str, Any] = {
        "input_names": [slot_spec.in_name],
        "output_names": [slot_spec.paf_name, slot_spec.hm_name],
        "opset_version": opset_version,
        "do_constant_folding": True,
        "dynamic_axes": dynamic_axes,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(folded, (dummy,), str(onnx_path), **export_kwargs)
    model.to(was_dev)

    g = onnx.load(str(onnx_path))
    onnx.checker.check_model(g)
    return onnx_path


def _load_calib_images(calib_dir: Path | None, spec: SlotSpec, limit: int = 16) -> list[torch.Tensor]:
    if calib_dir is None:
        return []
    from PIL import Image

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = sorted(p for p in calib_dir.iterdir() if p.suffix.lower() in exts)[:limit]
    batches: list[torch.Tensor] = []
    for p in files:
        img = Image.open(p).convert("RGB")
        src_w, src_h = img.size
        scale = min(spec.in_w / max(1, src_w), spec.in_h / max(1, src_h))
        nw, nh = max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))
        pad_x = int(round((spec.in_w - nw) * 0.5))
        pad_y = int(round((spec.in_h - nh) * 0.5))
        canvas = Image.new("RGB", (spec.in_w, spec.in_h), (114, 114, 114))
        canvas.paste(img.resize((nw, nh), Image.BILINEAR), (pad_x, pad_y))
        arr = np.asarray(canvas, dtype=np.float32) * np.float32(spec.in_scale)
        if spec.color_order == "BGR":
            arr = arr[:, :, ::-1].copy()
        batches.append(torch.from_numpy(np.transpose(arr, (2, 0, 1))[None, ...]))
    return batches


def compute_quant_report(
    model: FurNetPoseV5,
    slot_spec: SlotSpec,
    calib_batches: list[torch.Tensor],
    *,
    eval_limit: int = 8,
    sim_device: str = "cuda:0",
) -> dict[str, Any]:
    """Compare folded FP32 vs v5 (`qtype=2 + MSE`) vs naive `UINT8 ASYMM` PTQ MAE."""
    model_eval = model.eval()
    use_dev = sim_device if (sim_device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    folded_fp32 = build_folded_pose_v5_net(model_eval, slot_spec).to(use_dev).eval()

    dag_v5, stats_v5 = build_pose_v5_dag(
        model_eval,
        slot_spec,
        calib_batches,
        default_weight_qtype="per_channel",
        deconv_weight_qtype="auto_per_channel",
        per_ch_bias_qtype=QTYPE_PER_CH,
        use_mse_calib=True,
    )
    dag_u8, _ = build_pose_v5_dag(
        model_eval,
        slot_spec,
        calib_batches,
        default_weight_qtype="asymmetric",
        deconv_weight_qtype="asymmetric",
        use_mse_calib=False,
    )

    eval_batches = calib_batches[: max(1, min(eval_limit, len(calib_batches)))]
    fp_pafs, fp_hms, u8_ins = [], [], []
    with torch.no_grad():
        for xb in eval_batches:
            xb_d = xb.to(use_dev)
            p_fp, h_fp = folded_fp32(xb_d)
            fp_pafs.append(p_fp.cpu().numpy())
            fp_hms.append(h_fp.cpu().numpy())
            inp_u8 = np.clip(np.rint(xb.numpy() / np.float32(slot_spec.in_scale) + np.float32(slot_spec.in_zp)), 0, 255).astype(np.uint8)
            u8_ins.append(inp_u8)

    fp_paf = np.concatenate(fp_pafs, axis=0)
    fp_hm = np.concatenate(fp_hms, axis=0)
    inp_stack = np.concatenate(u8_ins, axis=0)

    def _eval_dag(dag: WildlifeDagBuilder) -> dict[str, float]:
        if use_dev.startswith("cuda"):
            p_q, h_q = simulate_tvx1_wildlife_reference(dag, [inp_stack], device=use_dev, batch_size=8)
        else:
            ps, hs = [], []
            for i in range(inp_stack.shape[0]):
                pq_i, hq_i = simulate_tvx1_wildlife_reference(dag, [inp_stack[i : i + 1]], device="cpu")
                ps.append(pq_i)
                hs.append(hq_i)
            p_q = np.concatenate(ps, axis=0)
            h_q = np.concatenate(hs, axis=0)
        p_f = (p_q.astype(np.float32) - np.float32(slot_spec.paf_zp)) * np.float32(slot_spec.paf_scale)
        h_f = (h_q.astype(np.float32) - np.float32(slot_spec.hm_zp)) * np.float32(slot_spec.hm_scale)
        p_mae = float(np.mean(np.abs(p_f - fp_paf)))
        h_mae = float(np.mean(np.abs(h_f - fp_hm)))
        p_max = float(np.max(np.abs(p_f - fp_paf)))
        h_max = float(np.max(np.abs(h_f - fp_hm)))
        return {
            "paf_mae": p_mae,
            "hm_mae": h_mae,
            "combined_mae": 0.5 * (p_mae + h_mae),
            "paf_max_abs": p_max,
            "hm_max_abs": h_max,
        }

    m_v5 = _eval_dag(dag_v5)
    m_u8 = _eval_dag(dag_u8)
    mse_improved = sum(1 for st in stats_v5.values() if st["best_mse"] < st["naive_mse"] - 1e-12)
    return {
        "slot": slot_spec.slot_id,
        "eval_images": int(inp_stack.shape[0]),
        "calib_images": int(len(calib_batches)),
        "v5_per_ch_mse": m_v5,
        "naive_u8_asymm": m_u8,
        "paf_mae_reduction_factor": m_u8["paf_mae"] / max(m_v5["paf_mae"], 1e-12),
        "hm_mae_reduction_factor": m_u8["hm_mae"] / max(m_v5["hm_mae"], 1e-12),
        "combined_mae_reduction_factor": m_u8["combined_mae"] / max(m_v5["combined_mae"], 1e-12),
        "mse_improved_tensors": mse_improved,
        "mse_total_tensors": len(stats_v5),
    }


def export_pose_v5_to_nbg(
    model: FurNetPoseV5,
    slot_id: int,
    out_nb: str | Path,
    calib_batches: list[torch.Tensor] | None = None,
    *,
    save_dag: str | Path | None = None,
    validate: bool = True,
) -> tuple[WildlifeDagBuilder, dict[str, dict[str, float]], str]:
    spec = SLOT_SPECS[slot_id]
    if not calib_batches:
        g = torch.Generator().manual_seed(0)
        calib_batches = [torch.rand(1, 3, spec.in_h, spec.in_w, generator=g) for _ in range(4)]

    dag, calib_stats = build_pose_v5_dag(
        model,
        spec,
        calib_batches,
        default_weight_qtype="per_channel",
        deconv_weight_qtype="auto_per_channel",
        per_ch_bias_qtype=QTYPE_PER_CH,
        use_mse_calib=True,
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
            dp = Path(td) / f"slot_{slot_id:02d}_v5.tvx1"
            dp.write_bytes(dag_bytes)
            log = compile_dag(dp, out_nb, validate=validate)
    return dag, calib_stats, log


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, help="FurNetPoseV5 checkpoint .pt (or v4.1 .pt with --graft-v4)")
    ap.add_argument("--graft-v4", action="store_true", help="Treat --ckpt as a v4.1 FursuitPoseNet checkpoint and graft into v5")
    ap.add_argument("--slot", type=int, required=True, choices=sorted(SLOT_SPECS), help="Target Sony slot (#12 or #13)")
    ap.add_argument("--calib-dir", help="Optional calibration image directory")
    ap.add_argument("--calib-count", type=int, default=16)
    ap.add_argument("--out-nb", help="Output compiled VPMN .nb path")
    ap.add_argument("--out-tvx1", help="Optional output TVX1 DAG path")
    ap.add_argument("--out-onnx", help="Optional output folded ONNX path")
    ap.add_argument("--out-report", help="Optional output JSON quantization & parity report")
    ap.add_argument("--skip-nbg-parity", action="store_true", help="Skip live nbg_runner parity check")
    args = ap.parse_args()

    spec = SLOT_SPECS[args.slot]
    if args.graft_v4:
        model = FurNetPoseV5(use_dino_distill=False)
        info = graft_v4_1_into_v5(model, args.ckpt)
        model.eval()
        print(f"[export_v5] Grafted v4.1 -> v5: {info}")
    else:
        model, ckpt = load_v5_checkpoint(args.ckpt)
        print(f"[export_v5] Loaded v5 ckpt {args.ckpt} (qat_mode={model.qat_mode}, extra={ckpt.get('extra', {})})")

    calib_dir = Path(args.calib_dir) if args.calib_dir else None
    calib = _load_calib_images(calib_dir, spec, limit=args.calib_count)
    if not calib:
        g = torch.Generator().manual_seed(0)
        calib = [torch.rand(1, 3, spec.in_h, spec.in_w, generator=g) for _ in range(4)]

    report: dict[str, Any] = {"ckpt": str(args.ckpt), "slot": args.slot, "qat_mode": model.qat_mode}

    if args.out_onnx:
        onnx_p = export_pose_v5_folded_onnx(model, spec, args.out_onnx)
        print(f"[export_v5] Exported folded ONNX -> {onnx_p} ({onnx_p.stat().st_size:,} B)")
        report["onnx_path"] = str(onnx_p)
        report["onnx_bytes"] = onnx_p.stat().st_size

    dag: WildlifeDagBuilder | None = None
    if args.out_nb:
        dag, calib_stats, log = export_pose_v5_to_nbg(
            model,
            args.slot,
            args.out_nb,
            calib,
            save_dag=args.out_tvx1,
            validate=True,
        )
        print(f"[export_v5] Compiled slot #{args.slot} -> {args.out_nb}\n{log.strip()}")
        report["nb_path"] = str(Path(args.out_nb).resolve())
        report["nb_bytes"] = Path(args.out_nb).stat().st_size
        report["compile_log"] = log.strip()
        report["mse_improved_tensors"] = sum(1 for st in calib_stats.values() if st["best_mse"] < st["naive_mse"] - 1e-12)
        report["mse_total_tensors"] = len(calib_stats)

        if not args.skip_nbg_parity:
            inp_u8 = np.clip(
                np.rint(calib[0].numpy() / np.float32(spec.in_scale) + np.float32(spec.in_zp)), 0, 255
            ).astype(np.uint8)
            ref_paf, ref_hm = simulate_tvx1_wildlife_reference(dag, [inp_u8], device="cpu")
            got_paf, got_hm = run_nbg_raw(args.out_nb, [inp_u8], [ref_paf.shape, ref_hm.shape])
            p_diff = np.abs(got_paf.astype(np.int32) - ref_paf.astype(np.int32))
            h_diff = np.abs(got_hm.astype(np.int32) - ref_hm.astype(np.int32))
            p_w2 = float((p_diff <= 2).mean() * 100.0)
            h_w2 = float((h_diff <= 2).mean() * 100.0)
            all_w2 = float(((p_diff <= 2).sum() + (h_diff <= 2).sum()) / (p_diff.size + h_diff.size) * 100.0)
            parity = {
                "paf_max_lsb": int(p_diff.max()),
                "paf_mae_lsb": float(p_diff.mean()),
                "paf_within_2lsb_pct": p_w2,
                "hm_max_lsb": int(h_diff.max()),
                "hm_mae_lsb": float(h_diff.mean()),
                "hm_within_2lsb_pct": h_w2,
                "combined_within_2lsb_pct": all_w2,
            }
            report["nbg_parity"] = parity
            print(
                f"[export_v5] NBG parity: PAF <=2LSB={p_w2:.4f}% (max={parity['paf_max_lsb']}), "
                f"HM <=2LSB={h_w2:.4f}% (max={parity['hm_max_lsb']}), combined={all_w2:.4f}%"
            )

    if args.out_report:
        qrep = compute_quant_report(model, spec, calib)
        report["quant_report"] = qrep
        rp = Path(args.out_report).resolve()
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            f"[export_v5] Quant report -> {rp} | combined MAE reduction="
            f"{qrep['combined_mae_reduction_factor']:.2f}x "
            f"(PAF={qrep['paf_mae_reduction_factor']:.2f}x, HM={qrep['hm_mae_reduction_factor']:.2f}x)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
