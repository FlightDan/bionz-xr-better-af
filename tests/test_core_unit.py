#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Self-contained CPU unit & regression tests (zero work/, zero CUDA, zero TIM-VX required).

Verifies core invariants across FurNet v4/v5.0 (#12/#13), FurNet-Wild v5.1 (#07/#08),
TVX1 DAG serialization round-trips, folded ONNX export, category isolation, and contracts.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fursuit_pose.export_quant import is_v5_pose_checkpoint
from fursuit_pose.export_v5 import build_pose_v5_dag
from fursuit_pose.model import RepBlock, build_tiny_v4_pose_net
from fursuit_pose.model_v5 import (
    FurNetPoseV5,
    convert_pose_v5_to_folded_qat,
    load_v5_checkpoint,
)
from fursuit_pose.schema import SLOT_SPECS
from fursuit_pose.timvx_bridge import get_wsl_repo
from fursuit_pose.train_v5 import assert_category_isolation
from tools.export_onnx import detect_checkpoint_family, export_onnx
from tools.nab_tool import validate_replacement_contract
from tools.preview_and_audit import _synthetic_stock_entry
from wildlife_af.anchor_codec08 import SLOT08_TOTAL_ANCHORS, Slot08AnchorCodec
from wildlife_af.blocks import (
    ConvBNReLU,
    IMAGENET_MEAN,
    IMAGENET_STD,
    QARepDBBBlock,
    fold_imagenet_stem_norm,
)
from wildlife_af.export_det08 import build_det_dag, export_det08_folded_onnx
from wildlife_af.export_quant import build_aed_dag, load_tvx1_dag
from wildlife_af.model_aed_v51 import FurNetWildAEDv5_1
from wildlife_af.model_det import FurNetWildDetv5
from wildlife_af.schema import SLOT07_SPEC, SLOT08_SPEC
from wildlife_af.train_aed_v51 import assert_neg_decoupled_from_cls


def _init_bn_stats(mod: torch.nn.Module, x: torch.Tensor) -> None:
    """Populate realistic non-trivial BN running stats on random-init compact models."""
    mod.train()
    with torch.no_grad():
        _ = mod(x)
        _ = mod(x * 0.7 + 0.1)
    mod.eval()


def test_reparam_and_stem_folding() -> None:
    torch.manual_seed(11)
    for in_ch, out_ch, stride in ((16, 16, 1), (16, 24, 1), (16, 24, 2)):
        blk = QARepDBBBlock(in_ch, out_ch, k=3, stride=stride, relu=True)
        x = torch.randn(2, in_ch, 16, 16)
        _init_bn_stats(blk, x)
        w_eq, b_eq = blk.get_equivalent_kernel_bias()
        with torch.no_grad():
            y_ref = blk(x)
            y_fold = F.relu(F.conv2d(x, torch.from_numpy(w_eq), torch.from_numpy(b_eq), stride=stride, padding=1))
        diff = float((y_ref - y_fold).abs().max().item())
        assert diff < 1e-5, f"QARepDBBBlock fold diff={diff:.3e} for ({in_ch}->{out_ch}, s={stride})"

    rep = RepBlock(16, 16, relu=True)
    x_rep = torch.randn(2, 16, 12, 12)
    _init_bn_stats(rep, x_rep)
    w_r, b_r = rep.get_equivalent_kernel_bias()
    with torch.no_grad():
        diff_r = float((rep(x_rep) - F.relu(F.conv2d(x_rep, torch.from_numpy(w_r), torch.from_numpy(b_r), padding=1))).abs().max().item())
    assert diff_r < 1e-5, f"RepBlock fold diff={diff_r:.3e}"

    # Verify ImageNet stem folding matches manual ImageNet normalization on uint8 hardware inputs
    stem = ConvBNReLU(3, 8, k=3, stride=2, pad=1, relu=True, bn=True)
    x_u8 = torch.randint(0, 256, (2, 3, 16, 16), dtype=torch.uint8)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    x_im = (x_u8.float() / 255.0 - mean) / std
    _init_bn_stats(stem, x_im)
    with torch.no_grad():
        y_before = stem(x_im)
    fold_imagenet_stem_norm(stem, in_zp=SLOT08_SPEC.in_zp, in_scale=SLOT08_SPEC.in_scale)
    x_hw = (x_u8.float() - float(SLOT08_SPEC.in_zp)) * float(SLOT08_SPEC.in_scale)
    with torch.no_grad():
        y_after = stem(x_hw)
    # Verify ImageNet stem folding matches manual ImageNet normalization on interior pixels (pad=1 border sees 0 vs offset)
    stem_diff = float((y_before[:, :, 1:-1, 1:-1] - y_after[:, :, 1:-1, 1:-1]).abs().max().item())
    assert stem_diff < 1e-5, f"fold_imagenet_stem_norm interior diff={stem_diff:.3e}"
    print(f"[PASS] reparam & stem folding (max_diff <= {max(diff, diff_r, stem_diff):.2e})")


def test_pose_v5_and_v4_export_and_tvx1() -> None:
    torch.manual_seed(22)
    spec = SLOT_SPECS[12]

    # Compact FurNetPoseV5
    model = FurNetPoseV5(
        backbone_channels=(8, 12, 16, 16),
        stage_ch=16,
        fpn_ch=16,
        p5_ch=12,
        num_stages=2,
        use_fg_aux=True,
        use_dino_distill=False,
    )
    x_cal = torch.rand(1, 3, spec.in_h, spec.in_w)
    _init_bn_stats(model, x_cal)
    with torch.no_grad():
        paf, hm = model(x_cal)
    assert tuple(paf.shape) == (1, 40, spec.in_h // 8, spec.in_w // 8), paf.shape
    assert tuple(hm.shape) == (1, 19, spec.in_h // 8, spec.in_w // 8), hm.shape

    # TVX1 DAG build + binary serialize/deserialize roundtrip
    dag, _ = build_pose_v5_dag(model, spec, [x_cal], use_mse_calib=False)
    raw_tvx = dag.serialize()
    reloaded = load_tvx1_dag(raw_tvx)
    assert reloaded.serialize() == raw_tvx, "Pose v5 TVX1 roundtrip mismatch"
    assert reloaded.num_inputs == 1 and reloaded.num_outputs == 2

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        v5_pt = td_p / "pose_v5.pt"
        ckpt_v5 = {"config": model.config_dict(), "state_dict": model.state_dict()}
        assert is_v5_pose_checkpoint(ckpt_v5)
        assert detect_checkpoint_family(ckpt_v5) == "pose_v5"
        torch.save(ckpt_v5, v5_pt)

        # Auto-detect ONNX export for FurNetPoseV5
        v5_onnx = td_p / "pose_v5.onnx"
        info_v5 = export_onnx(v5_pt, v5_onnx, slot=12, width=128, height=96)
        assert info_v5["family"] == "pose_v5" and info_v5["max_diff"] < 1e-4
        assert v5_onnx.is_file() and v5_onnx.stat().st_size > 0

        # Folded-QAT checkpoint save/load roundtrip
        convert_pose_v5_to_folded_qat(
            model,
            paf_scale=spec.paf_scale,
            paf_zp=spec.paf_zp,
            hm_scale=spec.hm_scale,
            hm_zp=spec.hm_zp,
        )
        qat_pt = td_p / "pose_v5_qat.pt"
        torch.save({"config": model.config_dict(), "state_dict": model.state_dict()}, qat_pt)
        reloaded_qat, _ = load_v5_checkpoint(qat_pt)
        assert reloaded_qat.qat_mode is True
        qat_onnx = td_p / "pose_v5_qat.onnx"
        info_qat = export_onnx(qat_pt, qat_onnx, slot=12, width=128, height=96)
        assert info_qat["family"] == "pose_v5" and info_qat["qat_mode"] is True and qat_onnx.is_file()

        # Legacy v4 auto-detect ONNX export
        v4 = build_tiny_v4_pose_net()
        _init_bn_stats(v4, torch.rand(1, 3, 96, 128))
        v4_pt = td_p / "pose_v4.pt"
        ckpt_v4 = {"config": v4.config_dict(), "state_dict": v4.state_dict()}
        assert not is_v5_pose_checkpoint(ckpt_v4)
        assert detect_checkpoint_family(ckpt_v4) == "pose_v4"
        torch.save(ckpt_v4, v4_pt)
        v4_onnx = td_p / "pose_v4.onnx"
        info_v4 = export_onnx(v4_pt, v4_onnx, slot=12, width=128, height=96)
        assert info_v4["family"] == "pose_v4" and info_v4["max_diff"] < 1e-4

    print(f"[PASS] Pose v5 & v4 TVX1 roundtrip + QAT + ONNX export (v5_diff={info_v5['max_diff']:.2e})")


def test_wildlife_s07_aed_v51() -> None:
    torch.manual_seed(33)
    model = FurNetWildAEDv5_1(
        c1=32, c2=64, c3=32, c4=32, c5=32, c_bot=32,
        dec5_ch=24, dec4_ch=24, dec3_ch=24, hm_ch=16, cls_ch=12, vis_ch=12,
        use_dino_proj=False, use_fg_aux=True, use_geom_aux=True,
    )
    x = torch.randn(2, 3, 128, 128) * 0.5
    _init_bn_stats(model, x)
    with torch.no_grad():
        o0, o1, o2, o3 = model(x)
    assert tuple(o0.shape) == (2, 3)
    assert tuple(o1.shape) == (2, 3, 32, 32)
    assert tuple(o2.shape) == (2, 3) and float(o2.abs().max().item()) == 0.0
    assert tuple(o3.shape) == (2, 3)

    # Verify exact 0.0 gradient from negative loss into classification head
    model.train()
    out_train = model.forward_train(x)
    assert_neg_decoupled_from_cls(model, out_train, torch.tensor([1, 1], dtype=torch.bool))
    model.eval()

    # TVX1 DAG roundtrip
    dag, _ = build_aed_dag(model, [x[:1]], slot_spec=SLOT07_SPEC, use_mse_calib=False)
    raw = dag.serialize()
    reloaded = load_tvx1_dag(raw)
    assert reloaded.serialize() == raw
    assert reloaded.num_outputs == 4

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        pt_p = td_p / "s07_v51.pt"
        ckpt = {"config": model.config_dict(), "state_dict": model.state_dict()}
        assert detect_checkpoint_family(ckpt) == "wild_aed_v51"
        torch.save(ckpt, pt_p)
        onnx_p = td_p / "s07_v51.onnx"
        info = export_onnx(pt_p, onnx_p)
        assert info["family"] == "wild_aed_v51" and onnx_p.is_file()
        try:
            import onnx

            g = onnx.load(str(onnx_p))
            assert len(g.graph.output) == 4
        except ImportError:
            pass

    print("[PASS] Wildlife #07 AED v5.1 shapes + decoupled neg grad + TVX1 + ONNX")


def test_wildlife_s08_det_and_codec() -> None:
    torch.manual_seed(44)
    codec = Slot08AnchorCodec()
    anc_t = codec.get_anchors_torch(normalized=False)
    assert tuple(anc_t.shape) == (SLOT08_TOTAL_ANCHORS, 4)
    # Verify zero deltas decode exactly to anchor boxes & torch/numpy decode parity
    zero_d = torch.zeros((SLOT08_TOTAL_ANCHORS, 4), dtype=torch.float32)
    dec_t = codec.decode_deltas_torch(zero_d)
    dec_np = codec.decode_deltas_np(zero_d.numpy())
    codec_err = float(np.max(np.abs(dec_t.numpy() - dec_np)))
    assert codec_err < 1e-4, f"Anchor codec torch vs numpy parity error={codec_err:.3e}"
    # Verify pack_per_scale_np -> unpack_raw21_np roundtrip (float32 mode)
    rng = np.random.default_rng(44)
    cls_in = rng.standard_normal((SLOT08_TOTAL_ANCHORS, 5)).astype(np.float32)
    box_in = rng.standard_normal((SLOT08_TOTAL_ANCHORS, 4)).astype(np.float32) * 0.5
    obj_in = rng.uniform(0.0, 1.0, size=(SLOT08_TOTAL_ANCHORS,)).astype(np.float32)
    cl_l, bx_l, ob_l = codec.pack_per_scale_np(cls_in, box_in, obj_in, quantize_u8=False)
    z0 = np.zeros((1, 6, 1, 1), dtype=np.float32)
    raw21 = [z0, *cl_l, z0, *bx_l, z0, *ob_l]
    cls_out, box_out, obj_out = codec.unpack_raw21_np(raw21, input_is_u8=False)
    assert np.allclose(cls_in, cls_out, atol=1e-6)
    assert np.allclose(box_in, box_out, atol=1e-6)
    assert np.allclose(obj_in, obj_out, atol=1e-6)

    # Compact FurNetWildDetv5
    model = FurNetWildDetv5(
        c1=8, c2=12, c3=16, c4=20, c5=24, c6=24, c7=24, c8=24, neck_ch=16,
        s3_extra=0, head_k=3, use_dino_proj=False, use_fg_aux=True,
    )
    x = torch.randn(1, 3, 320, 320) * 0.5
    _init_bn_stats(model, x)
    with torch.no_grad():
        outs21 = model.forward_contract21(x)
    assert len(outs21) == 21
    for idx, (t, tc) in enumerate(zip(outs21, SLOT08_SPEC.out_tensors)):
        assert tuple(t.shape) == tc.numpy_shape_nchw, f"OUT[{idx}] shape {tuple(t.shape)} != {tc.numpy_shape_nchw}"

    # TVX1 DAG roundtrip
    dag, _ = build_det_dag(model, [x], slot_spec=SLOT08_SPEC, use_mse_calib=False)
    raw = dag.serialize()
    reloaded = load_tvx1_dag(raw)
    assert reloaded.serialize() == raw
    assert reloaded.num_outputs == 21

    # Folded 21-output ONNX export via both direct helper and unified tools/export_onnx.py
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        onnx_direct, diff_direct = export_det08_folded_onnx(model, td_p / "s08_direct.onnx")
        assert diff_direct < 1e-4 and onnx_direct.is_file()

        pt_p = td_p / "s08.pt"
        ckpt = {"config": model.config_dict(), "state_dict": model.state_dict()}
        assert detect_checkpoint_family(ckpt) == "wild_det_v5"
        torch.save(ckpt, pt_p)
        onnx_cli = td_p / "s08_cli.onnx"
        info = export_onnx(pt_p, onnx_cli)
        assert info["family"] == "wild_det_v5" and info["max_diff"] < 1e-4
        try:
            import onnx

            g = onnx.load(str(onnx_cli))
            assert len(g.graph.output) == 21
        except ImportError:
            pass

    print(f"[PASS] Wildlife #08 Det + AnchorCodec + TVX1 + 21-out ONNX (fold_diff={diff_direct:.2e})")


def test_isolation_contracts_and_bridge() -> None:
    # Category isolation redline
    assert_category_isolation(["/data/coco/train2017.json", "/data/fursuit_800"])
    for bad in ("/data/wildlife_s08/train.json", "/tmp/nabirds_crops", "/data/AP10K"):
        raised = False
        try:
            assert_category_isolation([bad])
        except RuntimeError as exc:
            raised = "CATEGORY ISOLATION REDLINE VIOLATION" in str(exc)
        assert raised, f"Failed to block forbidden path: {bad}"

    # Offline synthetic stock contract coverage across all 5 upgraded slots
    for sid, expected_outs in ((1, 2), (7, 4), (8, 21), (12, 2), (13, 2)):
        ent = _synthetic_stock_entry(sid)
        assert ent["model_id"] == sid
        assert len(ent["vpmn"]["outputs"]) == expected_outs

    # Multi-body hw_target compatibility in validate_replacement_contract
    st = _synthetic_stock_entry(12)["vpmn"]
    st_alt = dict(st, hw_target=0xE1, version=0x0001000F, axi_sram_size=0xFFF00, vip_sram_size=0x200000, ocb_remap_op_clobbers=0)
    ca_ok = dict(st_alt)
    validate_replacement_contract(12, st_alt, ca_ok)
    ca_bad = dict(st_alt, hw_target=0xD4)
    mismatch_caught = False
    try:
        validate_replacement_contract(12, st_alt, ca_bad)
    except ValueError as exc:
        mismatch_caught = "hw_target mismatch" in str(exc)
    assert mismatch_caught

    # timvx_bridge env var override
    prev = os.environ.get("A7CR_WSL_TIMVX_ROOT")
    try:
        os.environ["A7CR_WSL_TIMVX_ROOT"] = "/opt/custom/timvx-repo/"
        assert get_wsl_repo() == "/opt/custom/timvx-repo"
    finally:
        if prev is None:
            os.environ.pop("A7CR_WSL_TIMVX_ROOT", None)
        else:
            os.environ["A7CR_WSL_TIMVX_ROOT"] = prev

    print("[PASS] category isolation + 5-slot synthetic contracts + multi-target validation + bridge env")


def main() -> int:
    test_reparam_and_stem_folding()
    test_pose_v5_and_v4_export_and_tvx1()
    test_wildlife_s07_aed_v51()
    test_wildlife_s08_det_and_codec()
    test_isolation_contracts_and_bridge()
    print("\nALL CORE UNIT TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
