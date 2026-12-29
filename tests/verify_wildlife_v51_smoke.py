# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Comprehensive smoke & contract test suite for FurNet-Wild-AED v5.1 (Slot #07).

Verifies:
  1. Forward shapes (`OUT[0..3]` + `forward_with_feats` incl. `geom_hm [B,4,32,32]`)
  2. `graft_v50_into_v51` from pre-QAT `best_multibranch_ema.pt` (Step-0 max_abs_diff < 3e-3)
  3. EXACT 0.0 gradient from `l_neg` into `cls_fc2` / `cls_fc1`
  4. `OUT[3]` all-3-channel negative deadzone gradient (`margin=0.04`)
  5. Self-EMA 6x boost on `0.15 <= pupil_occ_frac < 0.88` & masking on erased / `>=0.88`
  6. `dataset_aed_v51` flip/geom equivariance, paired views, `target_geom_hm`, & 44/42/14 sampler
  7. Stripped ONNX export (exact 4 outputs, zero aux head leakage)
  8. VPMN compile (`pool_size == 0x0`, `nb <= 1,950,000 B`, `validate_replacement_contract(7)`)
  9. WSL2 `nbg_runner` vs `simulate_tvx1_wildlife_reference` parity (`>= 99.9% <= 2 LSB`, `OUT[2]==0`)
 10. Dual-decoder (`decode_argmax_4px` vs `decode_subpixel_taylor_soft5x5`) subpixel gain check
"""
from __future__ import annotations

import json
import math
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

from tools.nab_tool import parse_nab, parse_vpmn_info, validate_replacement_contract
from wildlife_af.dataset_aed_v51 import (
    Slot07DatasetV51,
    Slot07GPUAugmentorV51,
    derive_geom_256_fallback,
)
from wildlife_af.eval_aed_v51 import (
    decode_argmax_4px,
    decode_soft5x5,
    decode_subpixel_taylor_soft5x5,
    run_nbg_batch_v51,
)
from wildlife_af.export_quant import (
    QTYPE_PER_CH,
    export_aed_to_nbg,
    simulate_tvx1_wildlife_reference,
)
from wildlife_af.model_aed_v51 import (
    SELECTED_V51_PRESET,
    SLOT07_V51_MAX_NB_BYTES,
    build_aed_v51,
    count_model_params,
    export_stripped_onnx,
    graft_v50_into_v51,
    load_v50_multibranch_ckpt,
    verify_graft_parity,
)
from wildlife_af.schema import SLOT07_HM_OFFSET, SLOT07_SPEC, SLOT07_STRIDE
from wildlife_af.train_aed_v51 import (
    assert_neg_decoupled_from_cls,
    compute_decoupled_neg_loss,
    compute_self_ema_clean_to_twig_loss,
)


def _flip_kpts(k: np.ndarray, w: float = 256.0) -> np.ndarray:
    kf = k.copy()
    kf[:, 0] = w - kf[:, 0]
    kf[[0, 1]] = kf[[1, 0]]
    return kf


def _flip_geom(g: np.ndarray, w: float = 256.0) -> np.ndarray:
    gf = g.copy()
    gf[:, 0] = w - gf[:, 0]
    gf[[0, 1]] = gf[[1, 0]]
    return gf


def test_shapes_and_graft() -> tuple[dict[str, float], dict[str, int]]:
    src_ckpt = REPO_ROOT / "work" / "phase3" / "train_run" / "best_multibranch_ema.pt"
    src = load_v50_multibranch_ckpt(src_ckpt, map_location="cpu")
    dst = build_aed_v51(preset=SELECTED_V51_PRESET)
    pcounts = count_model_params(dst)

    ginfo = graft_v50_into_v51(src, dst, seed=2026)
    assert ginfo["grafted_dino_proj"] and ginfo["grafted_fg_aux"] and ginfo["geom_aux_fresh"]
    pdiff = verify_graft_parity(src, dst, batch_size=4, tol=3e-3, seed=77)

    dst.eval()
    x = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        o0, o1, o2, o3 = dst(x)
        assert tuple(o0.shape) == (2, 3), o0.shape
        assert tuple(o1.shape) == (2, 3, 32, 32), o1.shape
        assert tuple(o2.shape) == (2, 3), o2.shape
        assert float(o2.abs().max().item()) == 0.0
        assert tuple(o3.shape) == (2, 3), o3.shape
        out_d, _, feats = dst.forward_with_feats(x, apply_dino=True, mgd_mask_ratio=0.0)
        assert out_d["geom_hm"] is not None and tuple(out_d["geom_hm"].shape) == (2, 4, 32, 32)
        assert out_d["fg_logits"] is not None and tuple(out_d["fg_logits"].shape) == (2, 1, 32, 32)
        assert out_d["dino_feat"] is not None and tuple(out_d["dino_feat"].shape) == (2, 1024, 16, 16)
        assert feats["d3"].shape[2:] == (32, 32) and feats["d4"].shape[2:] == (16, 16)
    print(f"[PASS] shapes & graft (preset={SELECTED_V51_PRESET}, npu_params={pcounts['npu_active']:,}, step0_max_diff={pdiff['max_abs_diff']:.3e})")
    return pdiff, pcounts


def test_neg_decoupled_and_vis3_deadzone() -> None:
    m = build_aed_v51(preset=SELECTED_V51_PRESET)
    m.train()
    x = torch.randn(4, 3, 128, 128)
    is_neg = torch.tensor([1, 1, 0, 0], dtype=torch.long)
    out, _, _ = m.forward_with_feats(x, apply_dino=False)
    g_max = assert_neg_decoupled_from_cls(m, out, is_neg, vis_margin=0.04)
    assert g_max == 0.0
    l_neg, parts = compute_decoupled_neg_loss(
        out["hm"].float(), out["vis_logits"].float(), out["fg_logits"], is_neg, vis_margin=0.04  # type: ignore[union-attr]
    )
    assert float(parts["neg_cls"].item()) == 0.0
    g_fc1, g_fc2_b = torch.autograd.grad(l_neg, [m.cls_fc1.conv.weight, m.cls_fc2.conv.bias], retain_graph=True, allow_unused=True)
    assert g_fc1 is None or float(g_fc1.abs().max().item()) == 0.0
    assert g_fc2_b is None or float(g_fc2_b.abs().max().item()) == 0.0

    # All 3 channels [v0, v1, v2] deadzone check:
    hm_zero = torch.zeros(2, 3, 32, 32)
    is_neg2 = torch.tensor([1, 1], dtype=torch.long)
    # Above margin (sigmoid(0)=0.5 > 0.04 on ALL 3 channels)
    vl_hi = torch.zeros(2, 3, requires_grad=True)
    ln_hi, _ = compute_decoupled_neg_loss(hm_zero, vl_hi, None, is_neg2, vis_margin=0.04)
    ln_hi.backward()
    assert vl_hi.grad is not None
    assert (vl_hi.grad > 0.0).all(), f"Expected positive grad on all 3 vis channels, got {vl_hi.grad}"
    # Below margin (sigmoid(-5)=0.0067 < 0.04 on ALL 3 channels -> EXACT 0 deadzone!)
    vl_lo = torch.full((2, 3), -5.0, requires_grad=True)
    ln_lo, _ = compute_decoupled_neg_loss(hm_zero, vl_lo, None, is_neg2, vis_margin=0.04)
    ln_lo.backward()
    assert vl_lo.grad is not None
    assert float(vl_lo.grad.abs().max().item()) == 0.0, f"Expected 0 deadzone grad, got {vl_lo.grad}"
    print("[PASS] l_neg decoupled (cls_fc2 grad=0.0) & OUT[3] all-3-ch margin=0.04 deadzone verified")


def test_self_ema_6x_boost() -> None:
    def _grad_for_occ(occ_val: float, erased: bool = False) -> float:
        s_hm = torch.full((1, 3, 32, 32), 0.2, requires_grad=True)
        t_hm = torch.full((1, 3, 32, 32), 0.7)
        s_f = {"d3": torch.zeros(1, 8, 32, 32), "d4": torch.zeros(1, 8, 16, 16)}
        t_f = {"d3": torch.zeros(1, 8, 32, 32), "d4": torch.zeros(1, 8, 16, 16)}
        _, _, l_hm = compute_self_ema_clean_to_twig_loss(
            s_f, s_hm, t_f, t_hm,
            is_neg=torch.tensor([0]),
            vis_clean=torch.tensor([[1.0, 1.0, 1.0]]),
            pupil_occ_frac=torch.tensor([[occ_val, 0.0, 0.0]]),
            erased_mask=torch.tensor([[erased, False, False]]),
            hide_thresh=0.88,
            partial_boost=6.0,
        )
        l_hm.backward()
        assert s_hm.grad is not None
        return float(s_hm.grad[0, 0].abs().sum().item())

    g_clean = _grad_for_occ(0.05)
    g_part = _grad_for_occ(0.45)
    g_block = _grad_for_occ(0.92)
    g_erase = _grad_for_occ(0.45, erased=True)
    # ch0 weight goes 1 -> 6 while ch1, ch2 remain 1 (total denom 3 -> 8):
    expected_ratio = (6.0 / 8.0) / (1.0 / 3.0)
    assert abs((g_part / g_clean) - expected_ratio) < 1e-4, (g_part / g_clean, expected_ratio)
    assert g_block == 0.0 and g_erase == 0.0
    print(f"[PASS] Self-EMA 6x boost ratio={g_part/g_clean:.3f} (expected {expected_ratio:.3f}), blocked=0, erased=0")


def test_dataset_flip_and_geom() -> None:
    # 1. Exact flip equivariance of derive_geom_256_fallback on BOTH mammal (swap 0<->1) & bird (NO swap!)
    cases = [
        np.array([[100.0, 118.0, 1.0], [156.0, 120.0, 1.0], [128.0, 152.0, 1.0]], dtype=np.float32),
        np.array([[120.0, 122.0, 1.0], [0.0, 0.0, 0.0], [168.0, 140.0, 1.0]], dtype=np.float32),
        np.array([[0.0, 0.0, 0.0], [136.0, 122.0, 1.0], [88.0, 140.0, 1.0]], dtype=np.float32),
    ]
    for k in cases:
        # Mammal (cls=1): swap g0 <-> g1
        g1_m = derive_geom_256_fallback(k, 100.0, is_neg=0, cls_label=1)
        g2_m = derive_geom_256_fallback(_flip_kpts(k), 100.0, is_neg=0, cls_label=1)
        diff_m = float(np.abs(_flip_geom(g1_m) - g2_m).max())
        assert diff_m < 1e-4, f"Mammal geom flip equivariance broken: max_diff={diff_m}"
        # Bird (cls=2): midline sagittal -> NO swap (x' = 256 - x only!)
        g1_b = derive_geom_256_fallback(k, 100.0, is_neg=0, cls_label=2)
        g2_b = derive_geom_256_fallback(_flip_kpts(k), 100.0, is_neg=0, cls_label=2)
        g1_bf = g1_b.copy()
        g1_bf[:, 0] = 256.0 - g1_bf[:, 0]
        diff_b = float(np.abs(g1_bf - g2_b).max())
        assert diff_b < 1e-4, f"Bird geom flip equivariance broken: max_diff={diff_b}"

    # 2. Real dataset + augmentor check (manifest_val.jsonl fallback geom)
    man_val = REPO_ROOT / "work" / "datasets" / "wildlife_s07" / "manifest_val.jsonl"
    twig_dir = REPO_ROOT / "work" / "datasets" / "anti_twig" / "patches_rgba"
    ds = Slot07DatasetV51(man_val)
    assert len(ds) > 0
    sampler = ds.make_balanced_sampler(bird_fraction=0.44, mammal_fraction=0.42, neg_fraction=0.14, num_samples=10000)
    picks = list(sampler)
    cls_p = ds.cls_labels[picks]
    r_b, r_m, r_n = float((cls_p == 2).mean()), float((cls_p == 1).mean()), float((cls_p == 0).mean())
    assert abs(r_b - 0.44) < 0.03 and abs(r_m - 0.42) < 0.03 and abs(r_n - 0.14) < 0.03, (r_b, r_m, r_n)

    items = [ds[i] for i in range(12)]
    iu = torch.stack([t[0] for t in items])
    k = torch.stack([t[1] for t in items])
    g = torch.stack([t[2] for t in items])
    c = torch.stack([t[3] for t in items])
    hs = torch.stack([t[4] for t in items])
    neg = torch.stack([t[5] for t in items])

    aug = Slot07GPUAugmentorV51(patch_dir=twig_dir, device="cpu", training=True)
    out = aug(iu, k, g, c, hs, neg)
    assert tuple(out["clean_student_128"].shape) == (12, 3, 128, 128)
    assert tuple(out["clean_teacher_224"].shape) == (12, 3, 224, 224)
    assert tuple(out["occluded_student_128"].shape) == (12, 3, 128, 128)
    assert tuple(out["target_geom_hm"].shape) == (12, 4, 32, 32)
    assert tuple(out["pupil_occ_frac"].shape) == (12, 3)

    # Check augmentor flip_prob=1.0 class-conditional geom flip (swap ONLY when cls==1, NEVER when cls==2)
    aug_f1 = Slot07GPUAugmentorV51(
        patch_dir=None, device="cpu", flip_prob=1.0, rot_deg=0.0, scale_range=(1.0, 1.0),
        shift_frac=0.0, photometric_prob=0.0, noise_prob=0.0, gray_prob=0.0,
        flat_neg_frac=0.0, eye_erase_prob=0.0, training=True,
    )
    # Use deterministic eval zoom by checking internal flip via direct test: s=0.62 matches eval when scale_range=(1,1)!
    aug_nf = Slot07GPUAugmentorV51(
        patch_dir=None, device="cpu", flip_prob=0.0, rot_deg=0.0, scale_range=(1.0, 1.0),
        shift_frac=0.0, photometric_prob=0.0, noise_prob=0.0, gray_prob=0.0,
        flat_neg_frac=0.0, eye_erase_prob=0.0, training=False,
    )
    o_nf = aug_nf(iu, k, g, c, hs, neg)
    # Verify bird (cls=2) does NOT swap g0<->g1 under flip_prob=1.0 while mammal (cls=1) DOES swap g0<->g1
    o_f1 = aug_f1(iu, k, g, c, hs, neg)
    for bi in range(len(items)):
        if int(neg[bi]) == 1:
            continue
        exp_g = o_nf["geom_128"][bi].clone()
        exp_g[:, 0] = 128.0 - exp_g[:, 0]
        if int(c[bi]) == 1:
            exp_g[[0, 1]] = exp_g[[1, 0]]
        vis_m = exp_g[:, 2] > 0.5
        if vis_m.any():
            cd = float((exp_g[vis_m, :2] - o_f1["geom_128"][bi, vis_m, :2]).abs().max().item())
            assert cd < 1e-3, f"Sample {bi} cls={int(c[bi])} geom flip mismatch: {cd}"
    print(f"[PASS] dataset class-cond flip/geom (sampler b={r_b:.3f}/m={r_m:.3f}/n={r_n:.3f}, mam=swap, bird=noswap)")


def test_onnx_vpmn_and_parity() -> dict[str, object]:
    src_ckpt = REPO_ROOT / "work" / "phase3" / "train_run" / "best_multibranch_ema.pt"
    src = load_v50_multibranch_ckpt(src_ckpt, map_location="cpu")
    m = build_aed_v51(preset=SELECTED_V51_PRESET)
    graft_v50_into_v51(src, m, seed=2026)
    m.fold_imagenet_stem()
    m.strip_training_heads()
    m.eval()

    dev = torch.device("cpu")
    if torch.cuda.is_available():
        infos = [(i, torch.cuda.mem_get_info(i)[0]) for i in range(torch.cuda.device_count())]
        infos.sort(key=lambda x: x[1], reverse=True)
        dev = torch.device(f"cuda:{infos[0][0]}")
    m_cal = m.to(dev)

    stim_dir = REPO_ROOT / "work" / "phase1" / "stimuli"
    man = json.loads((stim_dir / "manifest.json").read_text(encoding="utf-8"))
    by_name = {it["name"]: it for it in man["stimuli"]}
    picked_names = ["bird_01_toucan_left", "mam_01_cat_ginger_front", "neg_01_bark_knot", "occ_eagle_twig_partial"]
    picked_entries = [by_name[n] for n in picked_names if n in by_name]
    if len(picked_entries) < 4:
        picked_entries = man["stimuli"][:4]
    stims_u8 = []
    stims_hw = []
    for entry in picked_entries:
        arr = np.transpose(np.asarray(Image.open(stim_dir / entry["file"]).convert("RGB"), dtype=np.uint8), (2, 0, 1)).copy()
        stims_u8.append(arr)
        hw = (arr.astype(np.float32) - float(SLOT07_SPEC.in_zp)) * float(SLOT07_SPEC.in_scale)
        stims_hw.append(torch.from_numpy(hw))
    calib = [torch.stack(stims_hw[:2]), torch.stack(stims_hw[2:4])]

    stock_nab = parse_nab((REPO_ROOT / "work" / "stock" / "default.nab").read_bytes())
    stock_s07 = {e["model_id"]: e for e in stock_nab["entries"]}[7]["vpmn"]

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        onnx_p = export_stripped_onnx(m_cal.cpu(), td_p / "s07_v51.onnx")
        om = onnx.load(str(onnx_p))
        assert len(om.graph.output) == 4, f"Expected 4 ONNX outputs, got {len(om.graph.output)}"
        out_names = [o.name for o in om.graph.output]
        exp_names = [t.name for t in SLOT07_SPEC.out_tensors]
        assert out_names == exp_names, (out_names, exp_names)
        all_names = [n.name for n in om.graph.node] + [i.name for i in om.graph.initializer] + [o.name for o in om.graph.output]
        for bad in ("dino", "fg_aux", "geom_aux"):
            assert not any(bad in nm for nm in all_names), f"Aux head '{bad}' leaked into ONNX!"

        m_cal = m_cal.to(dev)
        nb_p = td_p / "s07_v51.nb"
        dag_p = td_p / "s07_v51.tvx1"
        dag, _, _ = export_aed_to_nbg(
            m_cal, nb_p, calib,
            slot_spec=SLOT07_SPEC,
            save_dag=dag_p,
            weight_qtype="per_channel",
            deconv_weight_qtype="auto_per_channel",
            per_ch_bias_qtype=QTYPE_PER_CH,
            use_mse_calib=True,
            validate=True,
        )
        t_names = [t["name"] for t in dag.tensors]
        for bad in ("dino", "fg_aux", "geom_aux"):
            assert not any(bad in nm for nm in t_names), f"Aux head '{bad}' leaked into TVX1!"

        nb_bytes = nb_p.read_bytes()
        vpmn = parse_vpmn_info(nb_bytes)
        validate_replacement_contract(7, stock_s07, vpmn)
        assert vpmn["pool_size"] == 0, f"pool_size != 0x0: {vpmn['pool_size']:#x}"
        assert len(nb_bytes) <= SLOT07_V51_MAX_NB_BYTES, f"nb={len(nb_bytes)} > {SLOT07_V51_MAX_NB_BYTES}"

        hw_outs = run_nbg_batch_v51(nb_p, stims_u8, SLOT07_SPEC.output_shapes_nchw, shards=2, tag="v51_smoke")
        ref_outs = [simulate_tvx1_wildlife_reference(dag, [arr], device=str(dev)) for arr in stims_u8]
        parity = {}
        for k, tc in enumerate(SLOT07_SPEC.out_tensors):
            all_d = np.concatenate([np.abs(h[k].astype(np.int32) - r[k].astype(np.int32)).ravel() for h, r in zip(hw_outs, ref_outs)])
            pct2 = float((all_d <= 2).mean() * 100.0)
            pct0 = float((all_d == 0).mean() * 100.0)
            assert pct2 >= 99.9, f"OUT[{k}] <=2 LSB parity {pct2:.3f}% < 99.9%"
            if k == 2:
                assert all(int(np.max(np.abs(h[k]))) == 0 for h in hw_outs), "OUT[2] not all zero!"
            parity[f"out{k}"] = {"max_lsb": int(all_d.max()), "pct_le_2lsb": pct2, "pct_exact": pct0}

    print(
        f"[PASS] ONNX(4 outs) + VPMN(nb={len(nb_bytes):,} B, pool=0x0) + "
        f"parity={ {k: v['pct_le_2lsb'] for k, v in parity.items()} }"
    )
    return {"nb_bytes": len(nb_bytes), "pool_size": vpmn["pool_size"], "parity": parity}


def test_dual_decoders() -> None:
    gx = np.arange(32, dtype=np.float64)[None, :] * SLOT07_STRIDE + SLOT07_HM_OFFSET
    gy = np.arange(32, dtype=np.float64)[:, None] * SLOT07_STRIDE + SLOT07_HM_OFFSET
    tx, ty, sig = 63.7, 41.3, 5.2
    hm = np.exp(-((gx - tx) ** 2 + (gy - ty) ** 2) / (2.0 * sig * sig))
    hm_u8 = np.clip(np.rint(hm * 240.0), 0, 255).astype(np.uint8)
    ax, ay, _, _ = decode_argmax_4px(hm_u8)
    sx, sy, _, _ = decode_soft5x5(hm_u8)
    hx, hy, _, _ = decode_subpixel_taylor_soft5x5(hm_u8)
    ea = math.hypot(ax - tx, ay - ty)
    es = math.hypot(sx - tx, sy - ty)
    eh = math.hypot(hx - tx, hy - ty)
    assert eh < ea and eh < 0.35, (ea, es, eh)
    print(f"[PASS] dual-decoder err: argmax4={ea:.3f}px, soft5x5={es:.3f}px, taylor_soft5x5={eh:.3f}px")


def main() -> int:
    test_shapes_and_graft()
    test_neg_decoupled_and_vis3_deadzone()
    test_self_ema_6x_boost()
    test_dataset_flip_and_geom()
    test_dual_decoders()
    test_onnx_vpmn_and_parity()
    print("[SMOKE ALL PASS] FurNet-Wild-AED v5.1 verified!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
