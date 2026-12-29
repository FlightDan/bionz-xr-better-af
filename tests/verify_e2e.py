#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""End-to-end verification suite for the a7cr-fursuit-af Plan-A engineering prototype.

Checks (matching plan):
  1. default.nab unpack + repack round-trip SHA-256 equals official α7CR 2.01 stock digest
  2. Stock slot_12.nb executes cleanly on bin/nbg_runner and produces meaningful heatmap peaks
  3. Compiled Conv2d+ReLU, MaxPool2d, Concat match PyTorch/NumPy integer reference (<= 2 LSB, MAE < 1.5)
  4. Short synthetic train -> export -> compile slots #12, #13, #1 -> VPMN/SRAM/I/O contract checks + run
  5. nab_tool.py replace (#1, #12, #13) -> inspect -> re-extract #12 -> run on bin/nbg_runner -> clean temp files

Note: Never writes Sony firmware files into the repository directory.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from fursuit_pose.dataset import SyntheticPoseDataset
from fursuit_pose.export_quant import (
    ATTR_INPUT,
    ATTR_OUTPUT,
    DTYPE_UINT8,
    QTYPE_ASYMM,
    DagBuilder,
    QParams,
    build_pose_dag,
    export_model_to_nbg,
    simulate_tvx1_reference,
)
from fursuit_pose.model import RepBlock, build_tiny_pose_net, build_tiny_v4_pose_net, count_parameters
from fursuit_pose.schema import SLOT_SPECS
from fursuit_pose.timvx_bridge import compile_dag, run_nbg_raw
from fursuit_pose.train import save_checkpoint, train_loop
from tools.nab_tool import (
    build_nab,
    parse_nab,
    parse_vpmn_info,
    sha256_bytes,
    validate_replacement_contract,
)
from tools.probe_stock_pose import draw_person

STOCK_NAB_SHA256 = "d2c8ccb36347c6daa661a56935c36de810d9939d27370e913878e8e25bb81bbe"


def check1_nab_roundtrip(stock_nab: Path) -> bytes:
    print("\n[Check 1] default.nab unpack/repack byte-exact round-trip")
    data = stock_nab.read_bytes()
    orig_sha = sha256_bytes(data)
    assert orig_sha == STOCK_NAB_SHA256, f"Unexpected stock SHA-256: {orig_sha}"
    parsed = parse_nab(data)
    assert parsed["n_models"] == 17, f"Expected 17 models, got {parsed['n_models']}"
    for e in parsed["entries"]:
        assert e["vpmn"]["ocb_remap_op_clobbers"] == 0, f"Stock slot #{e['model_id']} had OCB_REMAP clobbers"
    rebuilt = build_nab(parsed, None, strict=True)
    rebuilt_sha = sha256_bytes(rebuilt)
    assert rebuilt_sha == STOCK_NAB_SHA256, f"Round-trip SHA mismatch: {rebuilt_sha}"
    print(f"  PASS: {len(rebuilt)} B, sha256={rebuilt_sha}")
    return data


def check2_stock_slot12_run(stock_data: bytes, tmp: Path) -> None:
    print("\n[Check 2] Stock slot_12.nb execution on TIM-VX emulator")
    parsed = parse_nab(stock_data)
    slot12 = next(e for e in parsed["entries"] if e["model_id"] == 12)
    s12_path = tmp / "stock_slot_12.nb"
    s12_path.write_bytes(slot12["bytes"])

    spec = SLOT_SPECS[12]
    img, _pts = draw_person(spec.in_w, spec.in_h, flip=False)
    arr = np.asarray(img, dtype=np.uint8)
    if spec.color_order == "BGR":
        arr = arr[:, :, ::-1].copy()
    inp = np.transpose(arr, (2, 0, 1))[None, ...]
    paf_u8, hm_u8 = run_nbg_raw(
        s12_path,
        [inp],
        [(1, 40, spec.in_h // 8, spec.in_w // 8), (1, 19, spec.in_h // 8, spec.in_w // 8)],
    )
    hm = (hm_u8[0].astype(np.float32) - spec.hm_zp) * spec.hm_scale
    paf = (paf_u8[0].astype(np.float32) - spec.paf_zp) * spec.paf_scale
    fg_peaks = hm[:18].max(axis=(1, 2))
    print(
        f"  PASS: paf_u8=[{paf_u8.min()},{paf_u8.max()}] hm_u8=[{hm_u8.min()},{hm_u8.max()}] "
        f"paf_max_abs={np.abs(paf).max():.3f} hm_max={fg_peaks.max():.3f} "
        f"peaks>0.15={int((fg_peaks > 0.15).sum())}/18"
    )
    assert np.isfinite(hm).all() and np.isfinite(paf).all()
    assert hm_u8.max() > hm_u8.min(), "Heatmap output is flat!"


def check3_op_parity(tmp: Path) -> None:
    print("\n[Check 3] Compiled Conv2d+ReLU, MaxPool2d, Concat parity vs integer reference")
    rng = np.random.default_rng(7)
    dag = DagBuilder("parity_check3")
    in_qp = QParams(1.0 / 255.0, 0)
    in_id = dag.add_tensor(
        "input[0]", ATTR_INPUT, DTYPE_UINT8, QTYPE_ASYMM, (16, 16, 3, 1),
        [in_qp.scale], [in_qp.zp],
    )
    w1 = rng.normal(0, 0.2, (8, 3, 3, 3)).astype(np.float32)
    b1 = rng.normal(0, 0.05, (8,)).astype(np.float32)
    o1_qp = QParams(0.01, 0)
    c1_id, s1 = dag.add_conv2d("c1", in_id, in_qp, (1, 3, 16, 16), w1, b1, o1_qp, pad=1, has_relu=True)
    p1_id, sp1 = dag.add_maxpool2d("p1", c1_id, o1_qp, s1, k=2, stride=2, pad=0)
    w2 = rng.normal(0, 0.2, (4, 8, 3, 3)).astype(np.float32)
    b2 = rng.normal(0, 0.05, (4,)).astype(np.float32)
    o2_qp = QParams(0.012, 0)
    c2_id, s2 = dag.add_conv2d("c2", p1_id, o1_qp, sp1, w2, b2, o2_qp, pad=1, has_relu=True)
    cat_qp = QParams(0.012, 0)
    cat_id, scat = dag.add_concat("cat", [p1_id, c2_id], cat_qp, [sp1, s2])
    w3 = rng.normal(0, 0.2, (6, 12, 1, 1)).astype(np.float32)
    b3 = rng.normal(0, 0.05, (6,)).astype(np.float32)
    out_qp = QParams(0.008, 127)
    dag.add_conv2d(
        "head", cat_id, cat_qp, scat, w3, b3, out_qp, pad=0, has_relu=False,
        out_attr=ATTR_OUTPUT, out_name="out[0]",
    )

    x = rng.integers(0, 256, size=(1, 3, 16, 16), dtype=np.uint8)
    ref = simulate_tvx1_reference(dag, [x])[0]
    dag_path = tmp / "parity.tvx1"
    nb_path = tmp / "parity.nb"
    dag_path.write_bytes(dag.serialize())
    compile_dag(dag_path, nb_path, validate=True)
    assert parse_vpmn_info(nb_path.read_bytes())["ocb_remap_op_clobbers"] == 0
    got = run_nbg_raw(nb_path, [x], [ref.shape])[0]
    diff = np.abs(got.astype(np.int32) - ref.astype(np.int32))
    max_abs = int(diff.max())
    mae = float(diff.mean())
    print(f"  PASS: max_abs={max_abs} LSB, MAE={mae:.4f} (< 1.5), within_2LSB={(diff <= 2).mean() * 100:.2f}%")
    assert max_abs <= 2, f"max_abs={max_abs} > 2"
    assert mae < 1.5, f"MAE={mae} >= 1.5"


def check4_train_export_compile(stock_data: bytes, tmp: Path) -> dict[int, bytes]:
    print("\n[Check 4] Synthetic train -> PTQ export -> compile slots #12, #13, #1 -> run")
    torch.manual_seed(42)
    np.random.seed(42)
    model = build_tiny_pose_net()
    print(f"  Model: tiny FursuitPoseNet ({count_parameters(model):,} params)")
    s12 = SLOT_SPECS[12]
    ds = SyntheticPoseDataset(num_samples=8, in_h=s12.in_h, in_w=s12.in_w, color_order=s12.color_order)
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    hist, _ema = train_loop(model, loader, epochs=2, lr=2e-3, distill_weight=0.0, device="cpu")
    assert hist[-1]["total"] < hist[0]["total"] or hist[-1]["total"] < 1.0, "Training did not progress"

    parsed = parse_nab(stock_data)
    stock_by_id = {e["model_id"]: e["vpmn"] for e in parsed["entries"]}

    built_nbs: dict[int, bytes] = {}
    for sid in (12, 13, 1):
        spec = SLOT_SPECS[sid]
        calib_ds = SyntheticPoseDataset(num_samples=2, in_h=spec.in_h, in_w=spec.in_w, color_order=spec.color_order)
        calib = [calib_ds[i]["image"][None, ...] for i in range(2)]
        out_nb = tmp / f"custom_slot_{sid:02d}.nb"
        _dag, log = export_model_to_nbg(model, sid, out_nb, calib)
        nb_bytes = out_nb.read_bytes()
        info = parse_vpmn_info(nb_bytes)
        assert info["ocb_remap_op_clobbers"] == 0, f"Compiled slot #{sid} still has OCB_REMAP clobbers"
        validate_replacement_contract(sid, stock_by_id[sid], info)
        built_nbs[sid] = nb_bytes
        print(f"  Slot #{sid:2d}: {len(nb_bytes)} B | {log.splitlines()[0]}")

    sample12 = ds[0]["image"].numpy()
    inp_u8 = np.clip(np.rint(sample12 * 255.0), 0, 255).astype(np.uint8)[None, ...]
    paf_u8, hm_u8 = run_nbg_raw(
        tmp / "custom_slot_12.nb",
        [inp_u8],
        [(1, 40, s12.in_h // 8, s12.in_w // 8), (1, 19, s12.in_h // 8, s12.in_w // 8)],
    )
    print(
        f"  PASS: custom slot #12 executed -> paf_u8=[{paf_u8.min()},{paf_u8.max()}] "
        f"hm_u8=[{hm_u8.min()},{hm_u8.max()}]"
    )
    return built_nbs


def check5_replace_and_rerun(stock_data: bytes, built_nbs: dict[int, bytes], tmp: Path) -> None:
    print("\n[Check 5] Replace slots #1, #12, #13 in default.nab -> re-extract #12 -> run")
    parsed = parse_nab(stock_data)
    new_nab = build_nab(parsed, built_nbs, strict=True)
    rep_path = tmp / "custom_default.nab"
    rep_path.write_bytes(new_nab)

    re_parsed = parse_nab(rep_path.read_bytes())
    assert re_parsed["n_models"] == 17
    for sid in (1, 12, 13):
        entry = next(e for e in re_parsed["entries"] if e["model_id"] == sid)
        assert entry["bytes"][: len(built_nbs[sid])] == built_nbs[sid]
    slot12 = next(e for e in re_parsed["entries"] if e["model_id"] == 12)
    ext12 = tmp / "reextracted_slot_12.nb"
    ext12.write_bytes(slot12["bytes"])

    s12 = SLOT_SPECS[12]
    dummy = np.full((1, 3, s12.in_h, s12.in_w), 128, dtype=np.uint8)
    paf_u8, hm_u8 = run_nbg_raw(
        ext12,
        [dummy],
        [(1, 40, s12.in_h // 8, s12.in_w // 8), (1, 19, s12.in_h // 8, s12.in_w // 8)],
    )
    print(
        f"  PASS: custom default.nab={len(new_nab)} B sha256={sha256_bytes(new_nab)[:16]}... "
        f"| re-extracted #12 ran OK (paf_u8=[{paf_u8.min()},{paf_u8.max()}], hm_u8=[{hm_u8.min()},{hm_u8.max()}])"
    )


def check6_v4_repvgg_fpn_parity(stock_data: bytes, tmp: Path) -> None:
    print("\n[Check 6] v4 RepBlock fold equivalence + OP_DECONV2D FPN parity + EMA export")
    torch.manual_seed(123)
    np.random.seed(123)

    # 6a. Algebraic equivalence of RepBlock vs folded single Conv3x3+ReLU
    blk = RepBlock(16, 16, k=3, relu=True, bn=True)
    with torch.no_grad():
        for m in blk.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.weight.normal_(1.0, 0.25)
                m.bias.normal_(0.0, 0.1)
                m.running_mean.normal_(0.0, 0.3)
                m.running_var.uniform_(0.5, 2.0)
    blk.eval()
    folded = blk.fold_to_conv3x3().eval()
    x_rep = torch.randn(2, 16, 18, 26)
    with torch.no_grad():
        y_live = blk(x_rep)
        y_fold = folded(x_rep)
    rep_diff = float((y_live - y_fold).abs().max().item())
    assert rep_diff < 1e-5, f"RepBlock fold mismatch: {rep_diff}"
    print(f"  6a RepBlock fold max_diff={rep_diff:.2e} (< 1e-5) PASS")

    # 6b. Standalone OP_DECONV2D parity on TIM-VX emulator (vs TVX1 int ref AND PyTorch F.conv_transpose2d)
    rng = np.random.default_rng(19)
    dag_dc = DagBuilder("deconv_parity_check6")
    in_qp = QParams(1.0 / 255.0, 0)
    in_id = dag_dc.add_tensor("input[0]", ATTR_INPUT, DTYPE_UINT8, QTYPE_ASYMM, (12, 8, 6, 1), [in_qp.scale], [in_qp.zp])
    w_dc = rng.normal(0, 0.15, (6, 4, 2, 2)).astype(np.float32)  # native PyTorch (Ic, Oc, kH, kW)
    b_dc = rng.normal(0, 0.05, (4,)).astype(np.float32)
    out_qp = QParams(0.015, 0)
    dag_dc.add_deconv2d(
        "dc", in_id, in_qp, (1, 6, 8, 12), w_dc, b_dc, out_qp,
        stride=2, pad=0, out_pad=0, group=1, has_relu=True,
        out_attr=ATTR_OUTPUT, out_name="out[0]",
    )
    x_dc = rng.integers(0, 256, size=(1, 6, 8, 12), dtype=np.uint8)
    ref_dc = simulate_tvx1_reference(dag_dc, [x_dc])[0]
    dc_dag_path = tmp / "deconv_p.tvx1"
    dc_nb_path = tmp / "deconv_p.nb"
    dc_dag_path.write_bytes(dag_dc.serialize())
    compile_dag(dc_dag_path, dc_nb_path, validate=True)
    assert parse_vpmn_info(dc_nb_path.read_bytes())["ocb_remap_op_clobbers"] == 0
    got_dc = run_nbg_raw(dc_nb_path, [x_dc], [ref_dc.shape])[0]
    diff_dc = np.abs(got_dc.astype(np.int32) - ref_dc.astype(np.int32))
    w2_dc = float((diff_dc <= 2).mean() * 100.0)
    # Direct PyTorch ground-truth check (using the exact quantized input tensor)
    x_f32 = in_qp.dequantize(x_dc)
    y_pt = F.relu(F.conv_transpose2d(torch.from_numpy(x_f32), torch.from_numpy(w_dc), torch.from_numpy(b_dc), stride=2)).numpy()
    y_pt_u8 = out_qp.quantize_u8(y_pt)
    diff_pt = np.abs(got_dc.astype(np.int32) - y_pt_u8.astype(np.int32))
    w2_pt = float((diff_pt <= 2).mean() * 100.0)
    print(
        f"  6b OP_DECONV2D vs int_ref: max_abs={int(diff_dc.max())} LSB, MAE={float(diff_dc.mean()):.4f}, within_2LSB={w2_dc:.2f}% | "
        f"vs PyTorch: max_abs={int(diff_pt.max())} LSB, within_2LSB={w2_pt:.2f}%"
    )
    assert w2_dc >= 99.5, f"OP_DECONV2D within_2LSB={w2_dc:.2f}% < 99.5%"
    assert w2_pt >= 99.5, f"OP_DECONV2D vs PyTorch within_2LSB={w2_pt:.2f}% < 99.5%"

    # 6c. Tiny v4 model (RepVGG + stride-16->8 FPN Deconv) train + EMA -> export -> compile #12 -> run
    m_v4 = build_tiny_v4_pose_net()
    s12 = SLOT_SPECS[12]
    ds = SyntheticPoseDataset(num_samples=8, in_h=s12.in_h, in_w=s12.in_w, color_order=s12.color_order)
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    _hist, ema_sd = train_loop(
        m_v4, loader, epochs=2, lr=2e-3, distill_weight=0.0, device="cpu", use_ema=True, ema_decay=0.9, warmup_epochs=1
    )
    assert ema_sd is not None
    m_v4.load_state_dict(ema_sd)
    m_v4.eval()
    ckpt_v4 = tmp / "tiny_v4.pt"
    save_checkpoint(ckpt_v4, m_v4, extra={"slot": 12, "ema": True})

    calib = [ds[i]["image"][None, ...] for i in range(4)]
    out_nb = tmp / "v4_slot_12.nb"
    dag_v4, log_v4 = export_model_to_nbg(m_v4, 12, out_nb, calib)
    parsed = parse_nab(stock_data)
    stock12 = next(e["vpmn"] for e in parsed["entries"] if e["model_id"] == 12)
    v4_info = parse_vpmn_info(out_nb.read_bytes())
    assert v4_info["ocb_remap_op_clobbers"] == 0
    validate_replacement_contract(12, stock12, v4_info)

    inp_t = ds[0]["image"][None, ...]
    inp_u8 = np.clip(np.rint(inp_t.numpy() * 255.0), 0, 255).astype(np.uint8)
    ref_paf, ref_hm = simulate_tvx1_reference(dag_v4, [inp_u8])
    got_paf, got_hm = run_nbg_raw(out_nb, [inp_u8], [ref_paf.shape, ref_hm.shape])
    hm_d = np.abs(got_hm.astype(np.int32) - ref_hm.astype(np.int32))
    paf_d = np.abs(got_paf.astype(np.int32) - ref_paf.astype(np.int32))
    assert float((hm_d <= 2).mean() * 100.0) >= 99.5
    assert float((paf_d <= 2).mean() * 100.0) >= 99.5

    with torch.no_grad():
        f_paf, f_hm = m_v4(inp_t)
    hm_mae = float(np.mean(np.abs(f_hm[0].numpy() - (got_hm[0].astype(np.float32) - s12.hm_zp) * s12.hm_scale)))
    print(
        f"  6c Tiny v4 ({count_parameters(m_v4):,} params): {log_v4.splitlines()[0]} | "
        f"hm<=2LSB={(hm_d<=2).mean()*100:.2f}% paf<=2LSB={(paf_d<=2).mean()*100:.2f}% | FP32 hm_MAE={hm_mae:.4f} PASS"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stock-nab", required=True, help="Path to stock α7CR 2.01 default.nab (kept outside repo)")
    ap.add_argument("--skip-stock-run", action="store_true", help="Skip slow full stock slot_12 emulator run")
    args = ap.parse_args()

    stock_nab = Path(args.stock_nab).expanduser().resolve()
    if stock_nab.is_relative_to(REPO_ROOT):
        raise SystemExit("Refusing to read stock default.nab from inside the repository directory")

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        stock_data = check1_nab_roundtrip(stock_nab)
        if not args.skip_stock_run:
            check2_stock_slot12_run(stock_data, tmp)
        else:
            print("\n[Check 2] SKIPPED (--skip-stock-run)")
        check3_op_parity(tmp)
        built_nbs = check4_train_export_compile(stock_data, tmp)
        check5_replace_and_rerun(stock_data, built_nbs, tmp)
        check6_v4_repvgg_fpn_parity(stock_data, tmp)

    print("\nALL REQUESTED CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
