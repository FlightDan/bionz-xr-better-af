#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Smoke verification suite for FurNet v5.0 (`#12 / #13`).

Verifies:
  1. `render_targets_gpu` vs CPU `fursuit_pose.dataset.render_targets` (`max_abs_diff < 1e-4`)
  2. `QARepDBBBlock` algebraic fold parity (`max_abs_diff < 1e-5`)
  3. `graft_v4_1_into_v5` step-0 forward equivalence on BOTH `v4_1_human_s12_best.pt` and `v4_1_human_s13_best.pt` (`< 5e-3`)
  4. `v5` `qtype=2 + MSE` vs naive `UINT8 ASYMM` PTQ FP32-vs-INT8 MAE reduction on `v4_1_human_s12_best.pt`
  5. Category isolation redline raising `RuntimeError("CATEGORY ISOLATION REDLINE VIOLATION")`
  6. `train_v5.py` 2-step Phase A (with DINOv2-Large + RGBA obstacle aug) + 1-step Phase B QAT (with OHEM) smoke
  7. WSL2 `compile_dag` for BOTH slot #12 and slot #13 into `work/phase6_v5_pose/smoke/` verifying:
     `pool_size == 0x0`, `L/O`, `validate_replacement_contract`, `simulate_tvx1_wildlife_reference`
     vs live `nbg_runner` (`>= 99.9% <= 2 LSB`), and clean folded ONNX export.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fursuit_pose.dataset import render_targets as render_targets_cpu
from fursuit_pose.export_v5 import (
    _load_calib_images,
    build_folded_pose_v5_net,
    compute_quant_report,
    export_pose_v5_folded_onnx,
    export_pose_v5_to_nbg,
)
from fursuit_pose.model import FursuitPoseNet
from fursuit_pose.model_v5 import (
    FurNetPoseV5,
    graft_v4_1_into_v5,
    load_v5_checkpoint,
)
from fursuit_pose.schema import SLOT_SPECS
from fursuit_pose.timvx_bridge import run_nbg_raw
from fursuit_pose.train_v5 import (
    assert_category_isolation,
    render_targets_gpu,
)
from tools.nab_tool import parse_nab, parse_vpmn_info, validate_replacement_contract
from wildlife_af.blocks import QARepDBBBlock
from wildlife_af.export_quant import simulate_tvx1_wildlife_reference

SMOKE_DIR = REPO_ROOT / "work" / "phase6_v5_pose" / "smoke"
V4_S12 = REPO_ROOT / "work" / "v4_1_human" / "v4_1_human_s12_best.pt"
V4_S13 = REPO_ROOT / "work" / "v4_1_human" / "v4_1_human_s13_best.pt"
STOCK_NAB = REPO_ROOT / "work" / "stock" / "default.nab"
COCO_JSON = REPO_ROOT / "work" / "v4_1_human" / "coco_fullrecall_24k.json"
COCO_TRAIN_DIR = REPO_ROOT / "work" / "coco" / "train2017"
COCO_VAL_DIR = REPO_ROOT / "work" / "coco" / "val2017"
HARD_NEG_JSON = REPO_ROOT / "work" / "v4_1_human" / "coco_hard_negs_6000.json"
FURSUIT_JSON = REPO_ROOT / "work" / "v4_1_fursuit" / "p2_v4_1_merged.json"
FURSUIT_IMG_DIR = REPO_ROOT / "work" / "v4_1_fursuit" / "p2_v4_1_images"


def test_1_render_targets_parity() -> None:
    print("\n[1] render_targets_gpu vs CPU render_targets")
    rng = np.random.default_rng(123)
    in_h, in_w = 288, 416
    inst_list = []
    kps_pad = np.zeros((16, 19, 3), dtype=np.float32)
    for m in range(3):
        k = np.zeros((19, 3), dtype=np.float32)
        k[:, 0] = rng.uniform(30, in_w - 30, size=19)
        k[:, 1] = rng.uniform(30, in_h - 30, size=19)
        k[:, 2] = rng.choice([0, 1, 2], size=19, p=[0.15, 0.15, 0.70])
        inst_list.append(k)
        kps_pad[m] = k

    paf_cpu, hm_cpu = render_targets_cpu(inst_list, in_h, in_w)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    paf_gpu, hm_gpu, mask_gpu = render_targets_gpu(
        torch.from_numpy(kps_pad[None]).to(dev),
        torch.tensor([3], device=dev, dtype=torch.int64),
        torch.zeros((1, 16, 4), device=dev, dtype=torch.float32),
        in_h,
        in_w,
    )
    paf_diff = float(np.max(np.abs(paf_cpu - paf_gpu[0].cpu().numpy())))
    hm_diff = float(np.max(np.abs(hm_cpu - hm_gpu[0].cpu().numpy())))
    assert paf_diff < 1e-4, f"PAF target diff {paf_diff} >= 1e-4"
    assert hm_diff < 1e-4, f"HM target diff {hm_diff} >= 1e-4"
    assert float(mask_gpu.min().item()) == 1.0
    print(f"  PASS: paf_max_diff={paf_diff:.2e}, hm_max_diff={hm_diff:.2e} (< 1e-4)")


def test_2_qarepdbb_fold_parity() -> None:
    print("\n[2] QARepDBBBlock fold parity")
    torch.manual_seed(7)
    blk = QARepDBBBlock(32, 32, k=3, relu=True)
    with torch.no_grad():
        for m in blk.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.weight.normal_(1.0, 0.25)
                m.bias.normal_(0.0, 0.1)
                m.running_mean.normal_(0.0, 0.3)
                m.running_var.uniform_(0.5, 2.0)
    blk.eval()
    folded = blk.fold_to_conv3x3().eval()
    x = torch.randn(2, 32, 18, 26)
    with torch.no_grad():
        diff = float((blk(x) - folded(x)).abs().max().item())
    assert diff < 1e-5, f"QARepDBBBlock fold diff {diff} >= 1e-5"
    print(f"  PASS: max_abs_diff={diff:.2e} (< 1e-5)")


def test_3_graft_equivalence(
    backbone_channels: tuple[int, int, int, int] | None = None,
    fpn_ch: int | None = None,
    p5_ch: int | None = None,
    stage_ch: int | None = None,
    width_preset: str = "",
) -> FurNetPoseV5:
    print("\n[3] graft_v4_1_into_v5 & graft_v5_into_wider_v5 step-0 forward equivalence (#12 & #13)")
    from fursuit_pose.model_v5 import graft_v5_into_wider_v5

    kwargs: dict = {"use_fg_aux": True, "use_dino_distill": True}
    if width_preset:
        kwargs["width_preset"] = width_preset
    if backbone_channels is not None:
        kwargs["backbone_channels"] = backbone_channels
    if fpn_ch is not None:
        kwargs["fpn_ch"] = fpn_ch
    if p5_ch is not None:
        kwargs["p5_ch"] = p5_ch
    if stage_ch is not None:
        kwargs["stage_ch"] = stage_ch

    s12_v5 = None
    for slot_id, ckpt_path in ((12, V4_S12), (13, V4_S13)):
        spec = SLOT_SPECS[slot_id]
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        v4_m = FursuitPoseNet(**ck["config"])
        v4_m.load_state_dict(ck["state_dict"], strict=True)
        v4_m.eval()

        v5_m = FurNetPoseV5(**kwargs)
        info = graft_v4_1_into_v5(v5_m, ckpt_path)
        v5_m.eval()

        g = torch.Generator().manual_seed(100 + slot_id)
        x = torch.rand(2, 3, spec.in_h, spec.in_w, generator=g)
        with torch.no_grad():
            p4, h4 = v4_m(x)
            p5, h5 = v5_m(x)
        p_diff = float((p4 - p5).abs().max().item())
        h_diff = float((h4 - h5).abs().max().item())
        mx = max(p_diff, h_diff)
        print(
            f"  slot #{slot_id} v4.1->v5({v5_m.backbone_channels}, fpn={v5_m.fpn_ch}, p5={v5_m.p5_ch}, st={v5_m.stage_ch}): "
            f"grafted={info['grafted_qarepdbb_blocks']} blocks, offset_mapped={len(info['offset_mapped_layers'])} | "
            f"paf_max_diff={p_diff:.4e}, hm_max_diff={h_diff:.4e}"
        )
        assert mx < 5e-3, f"slot #{slot_id} v4.1->v5 graft diff {mx:.4e} >= 5e-3"

        # Also test narrow v5 -> wider v5 graft (covers rbr_id fold on backbone[9,11] + concat offsets + deconv + dino_proj)
        narrow_v5 = FurNetPoseV5(
            backbone_channels=(32, 64, 96, 96),
            stage_ch=64,
            fpn_ch=96,
            p5_ch=64,
            use_fg_aux=True,
            use_dino_distill=True,
        )
        graft_v4_1_into_v5(narrow_v5, ckpt_path)
        narrow_v5.eval()
        wider_v5 = FurNetPoseV5(**kwargs)
        info_w = graft_v5_into_wider_v5(wider_v5, narrow_v5)
        wider_v5.eval()
        with torch.no_grad():
            pn, hn = narrow_v5(x)
            pw, hw = wider_v5(x)
        wd_p = float((pn - pw).abs().max().item())
        wd_h = float((hn - hw).abs().max().item())
        print(
            f"  slot #{slot_id} v5->wider_v5: folded_id={info_w['folded_id_layers']} "
            f"offset_mapped={len(info_w['offset_mapped_layers'])} | "
            f"paf_max_diff={wd_p:.4e}, hm_max_diff={wd_h:.4e}"
        )
        assert max(wd_p, wd_h) < 5e-3, f"slot #{slot_id} v5->wider_v5 graft diff {max(wd_p, wd_h):.4e} >= 5e-3"
        if slot_id == 12:
            s12_v5 = v5_m
    print("  PASS: both #12 and #13 v4.1->v5 and v5->wider_v5 < 5e-3")
    assert s12_v5 is not None
    return s12_v5


def test_4_quant_mae_reduction(s12_v5: FurNetPoseV5) -> dict:
    print("\n[4] v5 (qtype=2 + MSE) vs naive UINT8 ASYMM PTQ MAE on v4_1_human_s12")
    spec = SLOT_SPECS[12]
    calib = _load_calib_images(COCO_VAL_DIR, spec, limit=12)
    assert len(calib) >= 8
    qrep = compute_quant_report(s12_v5, spec, calib, eval_limit=8, sim_device="cuda:0")
    print(
        f"  v5   MAE: PAF={qrep['v5_per_ch_mse']['paf_mae']:.6f}, HM={qrep['v5_per_ch_mse']['hm_mae']:.6f}, "
        f"comb={qrep['v5_per_ch_mse']['combined_mae']:.6f}\n"
        f"  u8   MAE: PAF={qrep['naive_u8_asymm']['paf_mae']:.6f}, HM={qrep['naive_u8_asymm']['hm_mae']:.6f}, "
        f"comb={qrep['naive_u8_asymm']['combined_mae']:.6f}\n"
        f"  factor:   PAF={qrep['paf_mae_reduction_factor']:.2f}x, HM={qrep['hm_mae_reduction_factor']:.2f}x, "
        f"comb={qrep['combined_mae_reduction_factor']:.2f}x | MSE improved {qrep['mse_improved_tensors']}/{qrep['mse_total_tensors']}"
    )
    assert qrep["combined_mae_reduction_factor"] > 1.0, "Expected v5 qtype=2+MSE to reduce MAE vs naive UINT8"
    print("  PASS")
    return qrep


def test_5_category_isolation() -> None:
    print("\n[5] Category isolation redline check")
    for bad in ("e:/a7cr/work/datasets/wildlife_s07/x.json", "NABIRDS_train", "cub_200", "ap10k", "animal_pose", "birds", "CAT_DATASET_01"):
        raised = False
        try:
            assert_category_isolation([bad])
        except RuntimeError as e:
            if "CATEGORY ISOLATION REDLINE VIOLATION" in str(e):
                raised = True
        assert raised, f"Redline did not trigger for {bad!r}"

    # Verify CLI rejects forbidden --coco-json
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "fursuit_pose" / "train_v5.py"),
            "--coco-json",
            "e:/fake/wildlife_coco.json",
            "--image-dir",
            str(COCO_TRAIN_DIR),
            "--out-prefix",
            str(SMOKE_DIR / "bad"),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0 and "CATEGORY ISOLATION REDLINE VIOLATION" in (proc.stdout + proc.stderr)
    print("  PASS: all forbidden tokens + CLI rejected with RuntimeError")


def test_6_train_v5_smoke(out_dir: Path = SMOKE_DIR, extra_train_args: list[str] | None = None) -> tuple[Path, Path, dict]:
    print("\n[6] train_v5.py 2-step Phase A (DINOv2 + RGBA occ) + 1-step Phase B QAT (OHEM) smoke (#12 & #13 QAT)")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Build tiny schema-compatibility check on p2_v4_1_merged.json too
    from fursuit_pose.train_v5 import FastPoseV5Dataset

    fs_ds = FastPoseV5Dataset(FURSUIT_JSON, FURSUIT_IMG_DIR, 288, 416, max_samples=4)
    sample_fs = fs_ds[0]
    assert sample_fs["image_u8"].shape == (3, 288, 416) and sample_fs["kps"].shape == (16, 19, 3)

    prefix = out_dir / "smoke_s12"
    extra = list(extra_train_args or [])
    cmd = [
        sys.executable,
        str(REPO_ROOT / "fursuit_pose" / "train_v5.py"),
        "--coco-json", str(COCO_JSON),
        "--image-dir", str(COCO_TRAIN_DIR),
        "--neg-list-json", str(HARD_NEG_JSON),
        "--slot", "12",
        "--init-from-v4", str(V4_S12),
        "--device", "cuda:0",
        "--batch-size", "8",
        "--num-workers", "0",
        "--max-samples", "32",
        "--epochs-main", "1",
        "--epochs-qat", "1",
        "--max-steps", "2",
        "--out-prefix", str(prefix),
        *extra,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"train_v5 s12 smoke failed rc={proc.returncode}")

    # Also run 1-step Phase B QAT on slot #13 (grafted from v4_1_human_s13_best.pt) so both compiled slots are QAT-folded
    prefix13 = out_dir / "smoke_s13"
    cmd13 = [
        sys.executable,
        str(REPO_ROOT / "fursuit_pose" / "train_v5.py"),
        "--coco-json", str(COCO_JSON),
        "--image-dir", str(COCO_TRAIN_DIR),
        "--neg-list-json", str(HARD_NEG_JSON),
        "--slot", "13",
        "--init-from-v4", str(V4_S13),
        "--device", "cuda:0",
        "--batch-size", "8",
        "--num-workers", "0",
        "--max-samples", "32",
        "--epochs-main", "0",
        "--epochs-qat", "1",
        "--max-steps", "2",
        "--out-prefix", str(prefix13),
        *extra,
    ]
    proc13 = subprocess.run(cmd13, capture_output=True, text=True)
    print(proc13.stdout)
    if proc13.returncode != 0:
        print(proc13.stderr, file=sys.stderr)
        raise RuntimeError(f"train_v5 s13 smoke failed rc={proc13.returncode}")

    qat_ckpt_12 = out_dir / "smoke_s12_qat_best.pt"
    qat_ckpt_13 = out_dir / "smoke_s13_qat_best.pt"
    hist_json = out_dir / "smoke_s12_history.json"
    assert qat_ckpt_12.is_file() and qat_ckpt_13.is_file() and hist_json.is_file()
    hist = json.loads(hist_json.read_text(encoding="utf-8"))
    assert len(hist["history"]) == 2
    assert hist["history"][0]["phase"] == "main" and hist["history"][1]["phase"] == "qat"
    assert hist["history"][0]["dino"] > 0.0, "Expected active DINOv2 MGD loss in Phase A"
    assert "val_gate_loss" in hist["history"][0], "Expected frozen val_gate_loss gating metric in history"
    print(
        f"  PASS: main={hist['history'][0]['img_per_s']:.1f} img/s, "
        f"qat={hist['history'][1]['img_per_s']:.1f} img/s, "
        f"val_gate={hist['history'][0]['val_gate_loss']:.5f}, "
        f"clean_feat={hist['history'][0].get('clean_feat', 0.0):.4f}, fursuit_json_ok=True"
    )
    return qat_ckpt_12, qat_ckpt_13, hist


def test_7_compile_slots_and_parity(qat_ckpt_s12: Path, qat_ckpt_s13: Path, out_dir: Path = SMOKE_DIR) -> dict:
    print("\n[7] Compile slot #12 & slot #13 via WSL2 + contract + nbg_runner parity + ONNX")
    stock_parsed = parse_nab(STOCK_NAB.read_bytes())
    stock_by_id = {e["model_id"]: e["vpmn"] for e in stock_parsed["entries"]}

    m12, _ = load_v5_checkpoint(qat_ckpt_s12)
    m13, _ = load_v5_checkpoint(qat_ckpt_s13)

    results = {}
    for slot_id, model in ((12, m12), (13, m13)):
        spec = SLOT_SPECS[slot_id]
        calib = _load_calib_images(COCO_VAL_DIR, spec, limit=8)
        out_nb = out_dir / f"smoke_slot_{slot_id:02d}.nb"
        out_dag = out_dir / f"smoke_slot_{slot_id:02d}.tvx1"
        out_onnx = out_dir / f"smoke_slot_{slot_id:02d}.onnx"

        dag, _stats, log = export_pose_v5_to_nbg(model, slot_id, out_nb, calib, save_dag=out_dag, validate=True)
        nb_bytes = out_nb.read_bytes()
        info = parse_vpmn_info(nb_bytes)
        validate_replacement_contract(slot_id, stock_by_id[slot_id], info)
        print(
            f"  slot #{slot_id}: {len(nb_bytes):,} B | L={info['layer_count']} O={info['op_count']} "
            f"pool={info['pool_size']:#x} axi={info['axi_sram_size']:#x} vip={info['vip_sram_size']:#x}"
        )
        assert info["pool_size"] == 0, f"slot #{slot_id} pool_size={info['pool_size']:#x} != 0"
        assert info["layer_count"] == 47, f"slot #{slot_id} L={info['layer_count']} != 47"
        assert info["op_count"] == 120, f"slot #{slot_id} O={info['op_count']} != 120"

        # Parity check vs live nbg_runner
        inp_u8 = np.clip(np.rint(calib[0].numpy() / np.float32(spec.in_scale) + np.float32(spec.in_zp)), 0, 255).astype(np.uint8)
        ref_paf, ref_hm = simulate_tvx1_wildlife_reference(dag, [inp_u8], device="cpu")
        got_paf, got_hm = run_nbg_raw(out_nb, [inp_u8], [ref_paf.shape, ref_hm.shape])
        p_diff = np.abs(got_paf.astype(np.int32) - ref_paf.astype(np.int32))
        h_diff = np.abs(got_hm.astype(np.int32) - ref_hm.astype(np.int32))
        comb_w2 = float(((p_diff <= 2).sum() + (h_diff <= 2).sum()) / (p_diff.size + h_diff.size) * 100.0)
        p_w2 = float((p_diff <= 2).mean() * 100.0)
        h_w2 = float((h_diff <= 2).mean() * 100.0)
        print(
            f"    parity: PAF<=2LSB={p_w2:.4f}% (max={int(p_diff.max())}), "
            f"HM<=2LSB={h_w2:.4f}% (max={int(h_diff.max())}), combined={comb_w2:.4f}%"
        )
        assert comb_w2 >= 99.9, f"slot #{slot_id} combined parity {comb_w2:.4f}% < 99.9%"

        # Folded ONNX export & check
        export_pose_v5_folded_onnx(model, spec, out_onnx)
        g = onnx.load(str(out_onnx))
        onnx.checker.check_model(g)
        out_names = [o.name for o in g.graph.output]
        assert out_names == [spec.paf_name, spec.hm_name], f"Unexpected ONNX outputs: {out_names}"
        print(f"    ONNX OK: {out_onnx.stat().st_size:,} B, outputs={out_names}")

        results[f"slot_{slot_id}"] = {
            "nb_bytes": len(nb_bytes),
            "layer_count": info["layer_count"],
            "op_count": info["op_count"],
            "pool_size": info["pool_size"],
            "axi_sram_size": info["axi_sram_size"],
            "vip_sram_size": info["vip_sram_size"],
            "paf_within_2lsb_pct": p_w2,
            "hm_within_2lsb_pct": h_w2,
            "combined_within_2lsb_pct": comb_w2,
            "paf_max_lsb": int(p_diff.max()),
            "hm_max_lsb": int(h_diff.max()),
            "onnx_bytes": out_onnx.stat().st_size,
        }
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(SMOKE_DIR), help="Output directory for smoke artifacts")
    ap.add_argument("--width-preset", default="", choices=["", "wide", "narrow", "v50"])
    ap.add_argument("--backbone-channels", default="", help="Optional comma-separated (c1,c2,c3,c4)")
    ap.add_argument("--fpn-ch", type=int, default=None)
    ap.add_argument("--p5-ch", type=int, default=None)
    ap.add_argument("--stage-ch", type=int, default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bb_ch = tuple(int(v) for v in args.backbone_channels.split(",") if v.strip()) if args.backbone_channels else None
    extra_train_args: list[str] = []
    if args.width_preset:
        extra_train_args.extend(["--width-preset", args.width_preset])
    if args.backbone_channels:
        extra_train_args.extend(["--backbone-channels", args.backbone_channels])
    if args.fpn_ch is not None:
        extra_train_args.extend(["--fpn-ch", str(args.fpn_ch)])
    if args.p5_ch is not None:
        extra_train_args.extend(["--p5-ch", str(args.p5_ch)])
    if args.stage_ch is not None:
        extra_train_args.extend(["--stage-ch", str(args.stage_ch)])

    test_1_render_targets_parity()
    test_2_qarepdbb_fold_parity()
    s12_v5 = test_3_graft_equivalence(bb_ch, args.fpn_ch, args.p5_ch, args.stage_ch, args.width_preset)
    qrep = test_4_quant_mae_reduction(s12_v5)
    test_5_category_isolation()
    qat_ckpt_s12, qat_ckpt_s13, train_hist = test_6_train_v5_smoke(out_dir=out_dir, extra_train_args=extra_train_args)
    nb_results = test_7_compile_slots_and_parity(qat_ckpt_s12, qat_ckpt_s13, out_dir=out_dir)

    summary = {
        "channels": {
            "backbone_channels": list(s12_v5.backbone_channels),
            "fpn_ch": s12_v5.fpn_ch,
            "p5_ch": s12_v5.p5_ch,
            "stage_ch": s12_v5.stage_ch,
        },
        "quant_report_v4_1_s12": qrep,
        "train_smoke": {
            "main_img_per_s": train_hist["history"][0]["img_per_s"],
            "qat_img_per_s": train_hist["history"][1]["img_per_s"],
            "val_gate_loss_main": train_hist["history"][0].get("val_gate_loss"),
            "val_gate_loss_qat": train_hist["history"][1].get("val_gate_loss"),
            "clean_feat_main": train_hist["history"][0].get("clean_feat"),
            "ohem": train_hist["ohem"],
        },
        "compiled_slots": nb_results,
    }
    (out_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nALL FURNET V5.0 SMOKE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
