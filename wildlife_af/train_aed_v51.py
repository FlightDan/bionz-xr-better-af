# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Training pipeline for FurNet-Wild-AED v5.1 (Slot #07, 128x128 RGB -> 4 outputs).

Key upgrades over `wildlife_af/train_aed.py` (untouched v5.0 baseline):
  1. Warm-start via Block-Offset-Aware Net2WiderNet `graft_v50_into_v51` from pre-QAT
     `work/phase3/train_run/best_multibranch_ema.pt` (verifies Step-0 diff < 3e-3).
  2. DINOv2-Large FP16 MGD distillation on `dec4` using local `dinov2_vitl14_pretrain.pth`.
  3. Self-EMA Clean Teacher (`d3, d4, hm` on unoccluded `clean_student_128` -> heavy-twig
     `occluded_student_128`, **6x weight boost** on `0.15 <= pupil_occ_frac < 0.88`).
  4. Export-strippable `geom_aux` (`32x32x4` head geometry, class-cond flip) Wing-MSE loss.
  5. **100% Decoupled `neg_peak`**: STRICTLY `l_neg_cls = 0.0` (verified via zero-gradient
     assertion on `cls_fc2.conv.weight`!). Suppresses `OUT[1]` + `OUT[3]` (ALL 3 channels
     `[v0, v1, v2]` negative deadzone, `margin=0.04`) + `fg_aux` only.
  6. Validation-gated checkpointing + `patience=4` early stopping across:
       Stage 1: 18 ep Multi-Branch (QARepDBB + DINOv2 MGD + Self-EMA + geom_aux)
       Stage 2:  5 ep Folded-Graph QAT (stem folded ONCE -> FusedQATConv2d on `x_hw`)
       Stage 3:  3 ep Decoupled-OHEM Folded-QAT (100% train-split only!)
  7. Auto free-VRAM GPU picker, `batch_size=128`, `num_workers=2`, and `--export-nb`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wildlife_af.blocks import convert_model_to_folded_qat, ste_fake_quant_asym_u8
from wildlife_af.dataset_aed_v51 import Slot07DatasetV51, Slot07GPUAugmentorV51
from wildlife_af.model_aed_v51 import (
    SELECTED_V51_PRESET,
    SLOT07_V51_MAX_NB_BYTES,
    FurNetWildAEDv5_1,
    build_aed_v51,
    count_model_params,
    export_stripped_onnx,
    graft_v50_into_v51,
    load_v50_multibranch_ckpt,
    verify_graft_parity,
)
from wildlife_af.schema import SLOT07_SPEC
from wildlife_af.train_aed import (
    FrozenDinoV2Teacher,
    ModelEMA,
    _decode_hm_subpixel_torch,
    _normalize_imagenet_gpu,
    _select_parity_stimuli,
    _to_hw_input_gpu,
    build_calibration_batches_from_manifest,
    cosine_warmup_lr,
    local_dsnt_loss_5x5,
    mgd_dino_distill_loss,
    save_ckpt,
    seed_all,
    sigmoid_focal_loss,
    verify_and_export_nb,
    wing_loss,
)


def select_best_gpus(
    req_student: str = "auto",
    req_teacher: str = "auto",
    *,
    min_teacher_free_gib: float = 3.5,
) -> tuple[torch.device, torch.device]:
    """Select GPU(s) with the most free VRAM without disturbing coexisting jobs."""
    if not torch.cuda.is_available():
        return torch.device("cpu"), torch.device("cpu")
    n_gpu = torch.cuda.device_count()
    info: list[tuple[int, int, int]] = []
    for idx in range(n_gpu):
        free_b, total_b = torch.cuda.mem_get_info(idx)
        info.append((idx, free_b, total_b))
    info.sort(key=lambda x: x[1], reverse=True)
    for idx, free_b, total_b in info:
        print(f"[gpu] cuda:{idx} free={free_b / (1024**3):.2f} GiB / {total_b / (1024**3):.2f} GiB")

    if req_student == "auto":
        stu_dev = torch.device(f"cuda:{info[0][0]}")
    else:
        stu_dev = torch.device(req_student)

    if req_teacher == "auto":
        if len(info) >= 2 and info[1][1] >= int(min_teacher_free_gib * (1024**3)):
            tea_idx = info[1][0] if f"cuda:{info[1][0]}" != str(stu_dev) else info[0][0]
            tea_dev = torch.device(f"cuda:{tea_idx}")
        else:
            tea_dev = stu_dev
    else:
        tea_dev = torch.device(req_teacher)
    return stu_dev, tea_dev


# ---------------------------------------------------------------------------
# Decoupled Neg-Peak + Self-EMA Clean->Twig + geom_aux Losses
# ---------------------------------------------------------------------------


def compute_decoupled_neg_loss(
    hm_q: torch.Tensor,
    vis_logits: torch.Tensor,
    fg_logits: torch.Tensor | None,
    is_neg: torch.Tensor,
    *,
    hm_margin: float = 0.02,
    vis_margin: float = 0.04,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """100% cls-decoupled hard-negative suppression (`l_neg_cls` STRICTLY `0.0`!).

    Suppresses ONLY:
      - `OUT[1]` (`hm_q`): Top-16 spatial deadzone excess above `hm_margin`
      - `OUT[3]` (`sigmoid(vis_logits)`): ALL 3 channels `[v0, v1, v2]` above `vis_margin=0.04`
      - `fg_aux` (training-only): Top-16 spatial deadzone excess above `hm_margin`
    """
    neg_mask = is_neg.bool()
    zero = hm_q.sum() * 0.0
    if not neg_mask.any():
        return zero, {"neg_hm": zero, "neg_vis": zero, "neg_fg": zero, "neg_cls": zero}

    hm_neg = hm_q[neg_mask].float().reshape(-1, 3, 32 * 32)
    hm_exc = F.relu(hm_neg - float(hm_margin))
    topk_hm = torch.topk(hm_exc, k=16, dim=-1).values
    l_neg_hm = topk_hm.mean() * 4.0 + topk_hm.pow(2).mean() * 15.0 + hm_exc.pow(2).mean() * 5.0

    # ALL 3 visibility channels [v0, v1, v2] negative deadzone (margin=0.04)
    vis_neg_p = torch.sigmoid(vis_logits[neg_mask].float())  # [N_neg, 3]
    assert vis_neg_p.shape[-1] == 3, f"Expected 3 visibility channels, got {vis_neg_p.shape}"
    vis_exc = F.relu(vis_neg_p - float(vis_margin))
    l_neg_vis = vis_exc.mean() * 3.0 + vis_exc.pow(2).mean() * 20.0

    if fg_logits is not None:
        fg_neg_p = torch.sigmoid(fg_logits[neg_mask].float()).reshape(-1, 32 * 32)
        fg_exc = F.relu(fg_neg_p - float(hm_margin))
        topk_fg = torch.topk(fg_exc, k=16, dim=-1).values
        l_neg_fg = topk_fg.mean() * 2.0 + topk_fg.pow(2).mean() * 10.0
    else:
        l_neg_fg = zero

    # STRICTLY ZERO class term inside neg_peak
    l_neg_cls = zero.detach()
    total_neg = l_neg_hm + l_neg_vis + l_neg_fg
    return total_neg, {
        "neg_hm": l_neg_hm,
        "neg_vis": l_neg_vis,
        "neg_fg": l_neg_fg,
        "neg_cls": l_neg_cls,
    }


def assert_neg_decoupled_from_cls(
    model: FurNetWildAEDv5_1,
    out: dict[str, torch.Tensor | None],
    is_neg: torch.Tensor,
    *,
    vis_margin: float = 0.04,
) -> float:
    """Assert EXACT 0.0 gradient from `l_neg` into `model.cls_fc2.conv.weight`."""
    if not is_neg.bool().any():
        return 0.0
    l_neg, _ = compute_decoupled_neg_loss(
        out["hm"].float(),  # type: ignore[union-attr]
        out["vis_logits"].float(),  # type: ignore[union-attr]
        out["fg_logits"],
        is_neg,
        vis_margin=vis_margin,
    )
    w_cls = model.cls_fc2.conv.weight
    (g_cls,) = torch.autograd.grad(l_neg, w_cls, retain_graph=True, allow_unused=True)
    if g_cls is None:
        return 0.0
    max_g = float(g_cls.detach().abs().max().item())
    if max_g != 0.0:
        raise AssertionError(f"l_neg leaked gradient into cls_fc2.conv.weight: max_abs_grad={max_g:.3e}")
    return max_g


def compute_self_ema_clean_to_twig_loss(
    stu_feats: dict[str, torch.Tensor],
    stu_hm: torch.Tensor,
    tea_feats: dict[str, torch.Tensor],
    tea_hm: torch.Tensor,
    *,
    is_neg: torch.Tensor,
    vis_clean: torch.Tensor,
    pupil_occ_frac: torch.Tensor,
    erased_mask: torch.Tensor | None = None,
    hide_thresh: float = 0.88,
    partial_boost: float = 6.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Self-EMA Clean Teacher -> Heavy-Twig Occluded Student consistency (`d3, d4, hm`).

    Applies `partial_boost=6.0x` on keypoints/samples with `0.15 <= pupil_occ_frac < hide_thresh`
    while masking out synthetically erased or completely blocked (`>= hide_thresh`) channels.
    """
    pos_mask = ~is_neg.bool()
    zero = stu_hm.sum() * 0.0
    if not pos_mask.any():
        return zero, zero, zero

    occ = pupil_occ_frac[pos_mask].float()  # [M, 3]
    vc = vis_clean[pos_mask].float() > 0.5  # [M, 3]
    if erased_mask is not None:
        not_erased = ~erased_mask[pos_mask].bool()
    else:
        not_erased = torch.ones_like(vc)

    keep_ch = vc & not_erased & (occ < float(hide_thresh))
    partial_ch = keep_ch & (occ >= 0.15)
    # 6x weight boost when 0.15 <= pupil_occ_frac < 0.88
    ch_w = torch.where(partial_ch, float(partial_boost), 1.0) * keep_ch.float()

    # Sample-level weight for (d3, d4): 6x when ANY eye is partially twig-occluded
    partial_eye = partial_ch[:, :2].any(dim=1)
    samp_w = torch.where(partial_eye, float(partial_boost), 1.0)
    samp_w_norm = samp_w / samp_w.sum().clamp(min=1.0)

    def _feat_cos_l2(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        sf = s[pos_mask].float()
        tf = t[pos_mask].detach().float()
        cos_l = (1.0 - F.cosine_similarity(sf, tf, dim=1, eps=1e-6)).mean(dim=(1, 2))
        s_n = (sf - sf.mean(dim=1, keepdim=True)) / sf.std(dim=1, keepdim=True).clamp(min=1e-4)
        t_n = (tf - tf.mean(dim=1, keepdim=True)) / tf.std(dim=1, keepdim=True).clamp(min=1e-4)
        l2_l = (s_n - t_n).pow(2).mean(dim=(1, 2, 3))
        return ((cos_l + 0.15 * l2_l) * samp_w_norm).sum()

    l_d3 = _feat_cos_l2(stu_feats["d3"], tea_feats["d3"])
    l_d4 = _feat_cos_l2(stu_feats["d4"], tea_feats["d4"])

    # Heatmap consistency (weighted per channel, 6x on 0.15 <= pupil_occ_frac < 0.88)
    s_hm_p = stu_hm[pos_mask].float()
    t_hm_p = tea_hm[pos_mask].detach().float()
    hm_mse_c = (s_hm_p - t_hm_p).pow(2).mean(dim=(2, 3))  # [M, 3]
    l_hm_ema = (hm_mse_c * ch_w).sum() / ch_w.sum().clamp(min=1.0) * 10.0
    return l_d3, l_d4, l_hm_ema


def compute_aed_v51_losses(
    out: dict[str, torch.Tensor | None],
    *,
    target_hm: torch.Tensor,
    target_geom_hm: torch.Tensor | None,
    target_xy_128: torch.Tensor,
    target_vis: torch.Tensor,
    target_cls: torch.Tensor,
    is_neg: torch.Tensor,
    occ_mask_128: torch.Tensor | None = None,
    teacher_dino: torch.Tensor | None = None,
    mgd_keep_mask: torch.Tensor | None = None,
    stu_feats: dict[str, torch.Tensor] | None = None,
    self_ema_feats: dict[str, torch.Tensor] | None = None,
    self_ema_hm: torch.Tensor | None = None,
    vis_clean: torch.Tensor | None = None,
    pupil_occ_frac: torch.Tensor | None = None,
    erased_mask: torch.Tensor | None = None,
    hide_thresh: float = 0.88,
    qat_hm_clamp: bool = False,
    loss_weights: dict[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute all FurNet-Wild-AED v5.1 losses in FP32 with strictly decoupled `neg_peak`."""
    lw = {
        "hm": 10.0,
        "dsnt": 1.5,
        "cls": 1.0,
        "vis": 1.3,
        "neg_peak": 1.4,
        "fg_aux": 0.8,
        "geom_aux": 2.0,
        "dino_cos": 1.5,
        "dino_l2": 0.25,
        "ema_d3": 0.45,
        "ema_d4": 0.45,
        "ema_hm": 1.2,
    }
    if loss_weights:
        lw.update(loss_weights)

    hm = out["hm"].float()  # type: ignore[union-attr]
    cls_logits = out["cls_logits"].float()  # type: ignore[union-attr]
    vis_logits = out["vis_logits"].float()  # type: ignore[union-attr]
    fg_logits = out["fg_logits"]
    geom_hm = out.get("geom_hm")
    dino_feat = out["dino_feat"]

    if qat_hm_clamp:
        hm_max = 255.0 * float(SLOT07_SPEC.out_tensors[1].scale)
        hm_q = ste_fake_quant_asym_u8(hm, 0.0, hm_max)
    else:
        hm_q = hm

    t_hm = target_hm.float()
    t_vis = target_vis.float()
    t_cls = target_cls.long()
    neg_mask = is_neg.bool()
    pos_mask = ~neg_mask

    # 1. OUT[1]: Eye-weighted Wing-MSE + background/twig-pixel spike penalty
    ch_w = torch.tensor((2.0, 2.0, 0.6), device=hm.device, dtype=torch.float32).view(1, 3, 1, 1)
    fg_w = (1.0 + 30.0 * t_hm) * ch_w
    err_wing = wing_loss(hm_q - t_hm, omega=0.15, eps=0.05)
    err_mse = (hm_q - t_hm).pow(2)
    l_hm = ((0.5 * err_wing + 0.5 * err_mse * 2.0) * fg_w).mean() * 3.0

    if pos_mask.any():
        bg_px = t_hm[pos_mask] < 0.03
        l_pos_bg = F.relu(hm_q[pos_mask][bg_px] - 0.04).pow(2).mean() * 25.0 if bg_px.any() else (hm.sum() * 0.0)
        if occ_mask_128 is not None:
            occ_32 = F.avg_pool2d(occ_mask_128[pos_mask].float(), kernel_size=4, stride=4)
            twig_bg = (occ_32 > 0.25) & (t_hm[pos_mask] < 0.05)
            if twig_bg.any():
                l_pos_bg = l_pos_bg + F.relu(hm_q[pos_mask][twig_bg] - 0.03).pow(2).mean() * 35.0
    else:
        l_pos_bg = hm.sum() * 0.0
    l_hm_total = l_hm + l_pos_bg

    # 2. Local 5x5 DSNT subpixel loss
    l_dsnt, dsnt_px_err = local_dsnt_loss_5x5(hm_q, target_xy_128, t_vis, temperature=12.0, beta_px=1.5)

    # 3. OUT[0]: Standard balanced Cross-Entropy ONLY (l_neg_cls == 0.0!)
    t_cls_safe = torch.where(neg_mask, torch.zeros_like(t_cls), t_cls)
    l_cls = F.cross_entropy(cls_logits, t_cls_safe, label_smoothing=0.02)

    # 4. OUT[3]: Signed-logit Visibility BCE
    t_vis_safe = torch.where(neg_mask[:, None], torch.zeros_like(t_vis), t_vis)
    l_vis = F.binary_cross_entropy_with_logits(vis_logits, t_vis_safe)

    # 5. 100% Decoupled Hard-Twig neg_peak (OUT[1] + OUT[3] all-3-ch margin=0.04 + fg_aux ONLY; l_neg_cls=0.0)
    l_neg, neg_parts = compute_decoupled_neg_loss(
        hm_q, vis_logits, fg_logits, is_neg, hm_margin=0.02, vis_margin=0.04
    )

    # 6. fg_aux: Sigmoid Focal Loss
    if fg_logits is not None:
        fg_tgt = (t_hm.amax(dim=1, keepdim=True) > 0.05).float()
        fg_tgt = torch.where(neg_mask[:, None, None, None], torch.zeros_like(fg_tgt), fg_tgt)
        l_fg = sigmoid_focal_loss(fg_logits, fg_tgt, alpha=0.25, gamma=2.0) * 10.0
    else:
        l_fg = hm.sum() * 0.0

    # 7. geom_aux: Export-strippable 32x32x4 head-triangle Wing-MSE
    if geom_hm is not None and target_geom_hm is not None:
        g_p = geom_hm.float()
        g_t = target_geom_hm.float()
        g_w = 1.0 + 20.0 * g_t
        l_geom = (
            (0.5 * wing_loss(g_p - g_t, omega=0.15, eps=0.05) + 0.5 * (g_p - g_t).pow(2) * 2.0) * g_w
        ).mean() * 3.0
    else:
        l_geom = hm.sum() * 0.0

    # 8. Cross-occlusion DINOv2-Large MGD distillation on dec4
    if dino_feat is not None and teacher_dino is not None:
        l_dcos, l_dl2 = mgd_dino_distill_loss(dino_feat, teacher_dino, mgd_keep_mask)
    else:
        l_dcos = hm.sum() * 0.0
        l_dl2 = hm.sum() * 0.0

    # 9. Self-EMA Clean Teacher -> Heavy-Twig Occluded Student (d3, d4, hm; 6x boost on 0.15<=occ<0.88)
    if (
        stu_feats is not None
        and self_ema_feats is not None
        and self_ema_hm is not None
        and vis_clean is not None
        and pupil_occ_frac is not None
    ):
        l_ed3, l_ed4, l_ehm = compute_self_ema_clean_to_twig_loss(
            stu_feats,
            hm_q,
            self_ema_feats,
            self_ema_hm,
            is_neg=is_neg,
            vis_clean=vis_clean,
            pupil_occ_frac=pupil_occ_frac,
            erased_mask=erased_mask,
            hide_thresh=hide_thresh,
            partial_boost=6.0,
        )
    else:
        l_ed3 = hm.sum() * 0.0
        l_ed4 = hm.sum() * 0.0
        l_ehm = hm.sum() * 0.0

    total = (
        lw["hm"] * l_hm_total
        + lw["dsnt"] * l_dsnt
        + lw["cls"] * l_cls
        + lw["vis"] * l_vis
        + lw["neg_peak"] * l_neg
        + lw["fg_aux"] * l_fg
        + lw["geom_aux"] * l_geom
        + lw["dino_cos"] * l_dcos
        + lw["dino_l2"] * l_dl2
        + lw["ema_d3"] * l_ed3
        + lw["ema_d4"] * l_ed4
        + lw["ema_hm"] * l_ehm
    )
    metrics = {
        "loss": float(total.detach().item()),
        "hm": float(l_hm_total.detach().item()),
        "dsnt": float(l_dsnt.detach().item()),
        "dsnt_px": float(dsnt_px_err.detach().item()),
        "cls": float(l_cls.detach().item()),
        "vis": float(l_vis.detach().item()),
        "neg_peak": float(l_neg.detach().item()),
        "neg_cls": 0.0,
        "neg_vis": float(neg_parts["neg_vis"].detach().item()),
        "fg_aux": float(l_fg.detach().item()),
        "geom_aux": float(l_geom.detach().item()),
        "dino_cos": float(l_dcos.detach().item()),
        "dino_l2": float(l_dl2.detach().item()),
        "ema_d3": float(l_ed3.detach().item()),
        "ema_d4": float(l_ed4.detach().item()),
        "ema_hm": float(l_ehm.detach().item()),
    }
    return total, metrics


# ---------------------------------------------------------------------------
# Validation Loop (FP16 PyTorch fast validation every epoch)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_v51(
    model: FurNetWildAEDv5_1,
    val_loader: DataLoader,
    val_aug: Slot07GPUAugmentorV51,
    device: torch.device,
    *,
    stem_folded: bool,
    use_amp: bool = True,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.eval()
    eye_errs: list[torch.Tensor] = []
    kpt_errs: list[torch.Tensor] = []
    cls_ok = 0
    cls_tot = 0
    vis_ok = 0
    vis_tot = 0
    neg_hm_max = 0.0
    neg_vis_max = 0.0
    neg_fp = 0
    neg_tot = 0
    loss_acc = 0.0
    n_b = 0

    for bi, batch in enumerate(val_loader):
        if max_batches is not None and bi >= max_batches:
            break
        img_u8, kpts_256, geom_256, cls_lbl, head_scale, is_neg = batch
        img_u8 = img_u8.to(device, non_blocking=True)
        kpts_256 = kpts_256.to(device, non_blocking=True)
        geom_256 = geom_256.to(device, non_blocking=True)
        cls_lbl = cls_lbl.to(device, non_blocking=True)
        head_scale = head_scale.to(device, non_blocking=True)
        is_neg = is_neg.to(device, non_blocking=True)

        aug = val_aug(img_u8, kpts_256, geom_256, cls_lbl, head_scale, is_neg)
        x_in = aug["student_hw"] if stem_folded else aug["student_norm"]
        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            out, _, _ = model.forward_with_feats(x_in, apply_dino=False, mgd_mask_ratio=0.0)
            loss, _ = compute_aed_v51_losses(
                out,
                target_hm=aug["target_hm"],
                target_geom_hm=aug["target_geom_hm"],
                target_xy_128=aug["kpts_128"][:, :, :2],
                target_vis=aug["vis"],
                target_cls=aug["cls_label"],
                is_neg=aug["is_neg"],
                qat_hm_clamp=stem_folded,
            )
        loss_acc += float(loss.item())
        n_b += 1

        hm = out["hm"].float()  # type: ignore[union-attr]
        cls_p = out["cls_prob"].float()  # type: ignore[union-attr]
        vis_p = out["vis_prob"].float()  # type: ignore[union-attr]
        pred_xy, peak_val = _decode_hm_subpixel_torch(hm)

        dist = torch.linalg.norm(pred_xy - aug["kpts_128"][:, :, :2].float(), dim=-1)
        vis_t = (aug["vis"] > 0.5) & (aug["is_neg"][:, None] == 0)
        if vis_t.any():
            kpt_errs.append(dist[vis_t].cpu())
        eye_v = vis_t[:, :2]
        if eye_v.any():
            eye_errs.append(dist[:, :2][eye_v].cpu())

        t_cls = aug["cls_label"]
        cls_ok += int((cls_p.argmax(dim=1) == t_cls).sum().item())
        cls_tot += int(t_cls.numel())

        t_vis = torch.where(aug["is_neg"][:, None] > 0, torch.zeros_like(aug["vis"]), aug["vis"]) > 0.5
        vis_ok += int(((vis_p > 0.5) == t_vis).sum().item())
        vis_tot += int(t_vis.numel())

        neg_m = aug["is_neg"] > 0
        if neg_m.any():
            pm = peak_val[neg_m].amax(dim=1)
            vm = vis_p[neg_m].amax(dim=1)
            neg_hm_max = max(neg_hm_max, float(pm.max().item()))
            neg_vis_max = max(neg_vis_max, float(vm.max().item()))
            fp = (pm > 0.15) | (cls_p[neg_m].argmax(dim=1) != 0) | (vm > 0.50)
            neg_fp += int(fp.sum().item())
            neg_tot += int(neg_m.sum().item())

    all_eye = torch.cat(eye_errs) if eye_errs else torch.zeros(1)
    all_kpt = torch.cat(kpt_errs) if kpt_errs else torch.zeros(1)
    pck4 = float((all_eye <= 4.0).float().mean().item() * 100.0) if eye_errs else 0.0
    pck8 = float((all_eye <= 8.0).float().mean().item() * 100.0) if eye_errs else 0.0
    med = float(all_eye.median().item()) if eye_errs else 999.0
    mean_px = float(all_eye.mean().item()) if eye_errs else 999.0
    cls_acc = float(cls_ok / max(1, cls_tot) * 100.0)
    vis_acc = float(vis_ok / max(1, vis_tot) * 100.0)
    neg_fpr = float(neg_fp / max(1, neg_tot) * 100.0)
    score = pck4 * 0.50 + pck8 * 0.25 + cls_acc * 0.15 + vis_acc * 0.10 - neg_fpr * 0.50
    return {
        "val_loss": loss_acc / max(1, n_b),
        "eye_pck4": pck4,
        "eye_pck8": pck8,
        "eye_med_px": med,
        "eye_mean_px": mean_px,
        "kpt_pck4": float((all_kpt <= 4.0).float().mean().item() * 100.0) if kpt_errs else 0.0,
        "cls_acc": cls_acc,
        "vis_acc": vis_acc,
        "neg_fpr": neg_fpr,
        "neg_hm_max": neg_hm_max,
        "neg_vis_max": neg_vis_max,
        "neg_total": float(neg_tot),
        "score": score,
    }


def _mine_ohem_scores_train_only(
    model: FurNetWildAEDv5_1,
    train_ds: Slot07DatasetV51,
    val_aug: Slot07GPUAugmentorV51,
    device: torch.device,
    *,
    batch_size: int = 128,
    num_workers: int = 2,
    use_amp: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Decoupled train-only OHEM: mine hard negatives by `OUT[1]+OUT[3]` ONLY (NOT `cls`!)."""
    model.eval()
    loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    neg_scores = np.ones(len(train_ds), dtype=np.float32)
    pos_scores = np.ones(len(train_ds), dtype=np.float32)
    off = 0
    with torch.no_grad():
        for batch in loader:
            iu, k, g, c, hs, neg = batch
            bsz = int(iu.shape[0])
            aug = val_aug(iu, k, g, c, hs, neg)
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                o0, o1, _o2, o3 = model(aug["student_hw"])
            hm_pk = o1.float().flatten(1).amax(dim=1)
            vis_pk = o3.float().amax(dim=1)
            # Decoupled negative mining: STRICTLY OUT[1] peak + OUT[3] all-3-ch max (NO cls term!)
            sc_neg = (1.0 + 4.0 * hm_pk + 3.0 * F.relu(vis_pk - 0.04)).cpu().numpy()
            # Mild positive mining focusing on missed eye peaks & uncertain cls
            t_cls = aug["cls_label"].clamp(min=0, max=2)
            p_true = o0.float().gather(1, t_cls[:, None]).squeeze(1)
            sc_pos = (1.0 + 2.0 * (1.0 - p_true)).cpu().numpy()

            neg_flag = neg.numpy() > 0
            neg_scores[off : off + bsz] = np.where(neg_flag, sc_neg, 1.0)
            pos_scores[off : off + bsz] = np.where(~neg_flag, sc_pos, 1.0)
            off += bsz

    neg_mask = train_ds.is_neg > 0
    n_hard_neg = int((neg_scores[neg_mask] > 1.8).sum())
    n_hard_pos = int((pos_scores[~neg_mask] > 1.8).sum())
    return neg_scores, pos_scores, {"hard_neg": n_hard_neg, "hard_pos": n_hard_pos}


# ---------------------------------------------------------------------------
# Main 3-Stage Training Orchestrator
# ---------------------------------------------------------------------------


def train_main(args: argparse.Namespace) -> int:
    seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stu_dev, tea_dev = select_best_gpus(args.device, args.teacher_device)
    use_dino = (not args.no_dino) and (args.epochs_s1 > 0)
    use_amp = stu_dev.type == "cuda"
    print(
        f"[init] preset={args.preset} student={stu_dev} teacher={tea_dev if use_dino else 'disabled'} "
        f"amp={use_amp} bs={args.batch_size} workers={args.num_workers} patience={args.patience}"
    )

    # Resolve train manifest (prefer v5.1, error loudly if missing)
    train_manifest = Path(args.train_manifest)
    val_manifest = Path(args.val_manifest)
    exotic_manifest = Path(args.val_exotic_manifest) if args.val_exotic_manifest else None
    twig_dir = Path(args.twig_dir)

    train_ds = Slot07DatasetV51(train_manifest)
    val_ds = Slot07DatasetV51(val_manifest)
    exotic_ds = (
        Slot07DatasetV51(exotic_manifest)
        if (exotic_manifest is not None and exotic_manifest.is_file())
        else None
    )
    if args.smoke:
        # Tiny deterministic subset for fast smoke validation
        n_tr = min(len(train_ds), args.batch_size * 2)
        n_va = min(len(val_ds), args.batch_size)
        train_ds_use: Any = torch.utils.data.Subset(train_ds, list(range(n_tr)))
        val_ds_use: Any = torch.utils.data.Subset(val_ds, list(range(n_va)))
        sampler = None
        shuffle = True
    else:
        train_ds_use = train_ds
        val_ds_use = val_ds
        n_ep = args.epoch_samples if args.epoch_samples > 0 else len(train_ds)
        sampler = train_ds.make_balanced_sampler(
            bird_fraction=0.44,
            mammal_fraction=0.42,
            neg_fraction=0.14,
            num_samples=n_ep,
        )
        shuffle = False

    nw = int(args.num_workers)
    train_loader = DataLoader(
        train_ds_use,
        batch_size=args.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=nw,
        pin_memory=(stu_dev.type == "cuda"),
        persistent_workers=(nw > 0),
        drop_last=(not args.smoke),
    )
    val_loader = DataLoader(
        val_ds_use,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(0, min(2, nw)),
        pin_memory=(stu_dev.type == "cuda"),
        persistent_workers=(nw > 0),
    )
    exotic_loader = (
        DataLoader(
            exotic_ds,
            batch_size=min(args.batch_size, len(exotic_ds)),
            shuffle=False,
            num_workers=0,
            pin_memory=(stu_dev.type == "cuda"),
        )
        if (exotic_ds is not None and not args.smoke and len(exotic_ds) > 0)
        else None
    )

    train_aug = Slot07GPUAugmentorV51(
        patch_dir=twig_dir,
        device=stu_dev,
        twig_prob=0.52,
        twig_eye_bias_prob=0.78,
        twig_occ_hide_thresh=0.88,
        gray_prob=0.18,
        flat_neg_frac=0.10,
        eye_erase_prob=0.14,
        scale_range=(0.62, 1.58),
        training=True,
    )
    val_aug = Slot07GPUAugmentorV51(
        patch_dir=twig_dir,
        device=stu_dev,
        twig_prob=0.0,
        training=False,
    )
    print(
        f"[data] train={len(train_ds)} (native_geom={int(train_ds.has_native_geom.sum())}) "
        f"val={len(val_ds)} exotic={len(exotic_ds) if exotic_ds is not None else 0}"
    )

    # Build FurNetWildAEDv5_1 & warm-start via Block-Offset-Aware Net2WiderNet graft
    model = build_aed_v51(
        preset=args.preset,
        use_dino_proj=True,
        dino_dim=1024,
        dino_tap="dec4",
        use_fg_aux=True,
        use_geom_aux=True,
    ).to(stu_dev)
    pcounts = count_model_params(model)
    print(f"[model] preset={args.preset} params={pcounts}")

    graft_info: dict[str, Any] = {}
    if args.resume_s1 and Path(args.resume_s1).is_file():
        ck = torch.load(args.resume_s1, map_location=stu_dev, weights_only=False)
        model.load_state_dict(ck["state_dict"], strict=True)
        print(f"[resume] Loaded {args.resume_s1} epoch={ck.get('epoch', 0)}")
    elif args.v50_ckpt and Path(args.v50_ckpt).is_file():
        src_v50 = load_v50_multibranch_ckpt(args.v50_ckpt, map_location="cpu")
        graft_info = graft_v50_into_v51(src_v50, model, seed=args.seed)
        gdiff = verify_graft_parity(src_v50, model, batch_size=4, tol=3e-3)
        graft_info["step0_parity"] = gdiff
        del src_v50
        print(f"[graft] Warm-started from {args.v50_ckpt} | Step-0 max_abs_diff={gdiff['max_abs_diff']:.3e} PASS")

    ema = ModelEMA(model, decay=args.ema_decay)
    history: list[dict[str, Any]] = []
    best_s1_ckpt = out_dir / "best_s1_multibranch_ema.pt"
    best_qat_ckpt = out_dir / "best_s2_folded_qat.pt"
    best_ohem_ckpt = out_dir / "best_s3_ohem_qat.pt"
    final_pt = out_dir / "slot_07_v51.pt"

    # Load frozen FP16 DINOv2-Large teacher
    teacher: FrozenDinoV2Teacher | None = None
    if use_dino:
        t0 = time.time()
        teacher = FrozenDinoV2Teacher(tea_dev, model_name="dinov2_vitl14", weights_path=args.dino_weights)
        print(f"[dino] Loaded frozen FP16 dinov2_vitl14 on {tea_dev} in {time.time() - t0:.1f}s")

    # ------------------------------------------------------------------
    # Stage 1: 18 ep Multi-Branch (DINOv2 MGD + Self-EMA + geom_aux)
    # ------------------------------------------------------------------
    checked_decouple = False
    if args.epochs_s1 > 0:
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr_s1,
            weight_decay=args.weight_decay,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        steps_per_ep = max(1, len(train_loader))
        tot_steps = args.epochs_s1 * steps_per_ep
        warmup_steps = min(tot_steps // 4, max(1, steps_per_ep))
        g_step = 0
        best_score = -1e9
        stale = 0

        for ep in range(args.epochs_s1):
            t_ep = time.time()
            model.train()
            sums: dict[str, float] = {}
            n_it = 0
            for batch in train_loader:
                iu, k, g, c, hs, neg = batch
                iu = iu.to(stu_dev, non_blocking=True)
                k = k.to(stu_dev, non_blocking=True)
                g = g.to(stu_dev, non_blocking=True)
                c = c.to(stu_dev, non_blocking=True)
                hs = hs.to(stu_dev, non_blocking=True)
                neg = neg.to(stu_dev, non_blocking=True)

                lr_cur = cosine_warmup_lr(g_step, tot_steps, warmup_steps, args.lr_s1, args.min_lr_s1)
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur

                aug = train_aug(iu, k, g, c, hs, neg)
                use_dino_step = teacher is not None and (args.dino_prob >= 1.0 or random.random() < args.dino_prob)

                t_dino_local = None
                if use_dino_step and teacher is not None:
                    t_dino_local = teacher.extract_patch_tokens_local(aug["clean_teacher_224"])

                with torch.no_grad(), torch.amp.autocast(stu_dev.type, dtype=torch.float16, enabled=use_amp):
                    ema_out, _, ema_feats = ema.ema.forward_with_feats(
                        aug["clean_student_norm"], apply_dino=False, mgd_mask_ratio=0.0
                    )

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(stu_dev.type, dtype=torch.float16, enabled=use_amp):
                    out, keep_mask, stu_feats = model.forward_with_feats(
                        aug["student_norm"], apply_dino=use_dino_step, mgd_mask_ratio=args.mgd_mask_ratio
                    )
                    if not checked_decouple and aug["is_neg"].bool().any():
                        g_max = assert_neg_decoupled_from_cls(model, out, aug["is_neg"], vis_margin=0.04)
                        print(f"[check] l_neg -> cls_fc2.conv.weight max_abs_grad = {g_max:.1f} (strictly 0.0!)")
                        checked_decouple = True
                    t_dino = t_dino_local.to(device=stu_dev, non_blocking=True) if t_dino_local is not None else None
                    loss, m = compute_aed_v51_losses(
                        out,
                        target_hm=aug["target_hm"],
                        target_geom_hm=aug["target_geom_hm"],
                        target_xy_128=aug["kpts_128"][:, :, :2],
                        target_vis=aug["vis"],
                        target_cls=aug["cls_label"],
                        is_neg=aug["is_neg"],
                        occ_mask_128=aug["occ_mask"],
                        teacher_dino=t_dino,
                        mgd_keep_mask=keep_mask,
                        stu_feats=stu_feats,
                        self_ema_feats=ema_feats,
                        self_ema_hm=ema_out["hm"],
                        vis_clean=aug["vis_clean"],
                        pupil_occ_frac=aug["pupil_occ_frac"],
                        erased_mask=aug["erased_mask"],
                        hide_thresh=0.88,
                        qat_hm_clamp=False,
                    )

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                scaler.step(opt)
                scaler.update()
                ema.update(model)

                for kk, vv in m.items():
                    sums[kk] = sums.get(kk, 0.0) + vv
                n_it += 1
                g_step += 1

            avg_tr = {kk: vv / max(1, n_it) for kk, vv in sums.items()}
            eval_mod = ema.ema if (not args.smoke and ep >= 1) else model
            val_m = evaluate_v51(eval_mod, val_loader, val_aug, stu_dev, stem_folded=False, use_amp=use_amp)
            exo_m = (
                evaluate_v51(eval_mod, exotic_loader, val_aug, stu_dev, stem_folded=False, use_amp=use_amp)
                if exotic_loader is not None
                else None
            )
            dt = time.time() - t_ep
            history.append({"stage": "s1_mb", "epoch": ep + 1, "lr": lr_cur, "sec": dt, "train": avg_tr, "val": val_m, "val_exotic": exo_m})
            exo_s = f" | EXO pck4={exo_m['eye_pck4']:.1f}% cls={exo_m['cls_acc']:.1f}%" if exo_m else ""
            print(
                f"[S1 {ep+1:02d}/{args.epochs_s1:02d}] {dt:.1f}s lr={lr_cur:.2e} loss={avg_tr['loss']:.3f} "
                f"(hm={avg_tr['hm']:.3f} geom={avg_tr['geom_aux']:.3f} ema={avg_tr['ema_hm']:.3f} neg={avg_tr['neg_peak']:.3f} "
                f"negV={avg_tr['neg_vis']:.3f} dino={avg_tr['dino_cos']:.3f}) | VAL pck4={val_m['eye_pck4']:.1f}% "
                f"pck8={val_m['eye_pck8']:.1f}% med={val_m['eye_med_px']:.2f}px cls={val_m['cls_acc']:.1f}% "
                f"vis={val_m['vis_acc']:.1f}% negFPR={val_m['neg_fpr']:.2f}% (hmMax={val_m['neg_hm_max']:.3f} visMax={val_m['neg_vis_max']:.3f}) "
                f"score={val_m['score']:.2f}{exo_s}"
            )
            if val_m["score"] > best_score:
                best_score = val_m["score"]
                stale = 0
                save_ckpt(best_s1_ckpt, eval_mod, stage="s1_multibranch_ema", epoch=ep + 1, stem_folded=False, metrics=val_m, cfg=model.config_dict())
            else:
                stale += 1
                if stale >= args.patience:
                    print(f"[S1] Early stopping at ep {ep+1} (patience={args.patience}, best_score={best_score:.2f})")
                    break
    else:
        save_ckpt(best_s1_ckpt, ema.ema, stage="s1_multibranch_ema", epoch=0, stem_folded=False, metrics={}, cfg=model.config_dict())

    if teacher is not None:
        del teacher
        if tea_dev.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 2: 5 ep Folded-Graph QAT (stem folded ONCE -> x_hw)
    # ------------------------------------------------------------------
    s1_ck = torch.load(best_s1_ckpt, map_location=stu_dev, weights_only=False)
    qat_model = build_aed_v51(
        preset=args.preset,
        use_dino_proj=False,
        use_fg_aux=True,
        use_geom_aux=True,
    ).to(stu_dev)
    sd_clean = {k: v for k, v in s1_ck["state_dict"].items() if not k.startswith("dino_proj.")}
    qat_model.load_state_dict(sd_clean, strict=True)
    qat_model.eval()

    if not bool(s1_ck.get("stem_folded", False)):
        with torch.no_grad():
            probe = torch.randint(0, 256, (2, 3, 128, 128), device=stu_dev, dtype=torch.float32)
            y_b = qat_model.enc1_1(_normalize_imagenet_gpu(probe / 255.0))
            qat_model.fold_imagenet_stem()
            y_a = qat_model.enc1_1(_to_hw_input_gpu(probe, is_u8=True))
            sdiff = float((y_b[:, :, 1:-1, 1:-1] - y_a[:, :, 1:-1, 1:-1]).abs().max().item())
            print(f"[stem-fold] Folded ImageNet [-1,1] norm into enc1_1 ONCE (interior max_abs_diff={sdiff:.3e})")

    replaced = convert_model_to_folded_qat(
        qat_model,
        weight_qtype="per_channel",
        ema_decay=0.98 if args.smoke else 0.995,
        fold_conv_bn_blocks=True,
    )
    print(f"[qat] Converted {len(replaced)} blocks to FusedQATConv2d")

    # Prime activation EMA ranges
    qat_model.train()
    with torch.no_grad():
        for pi, batch in enumerate(train_loader):
            if pi >= (2 if args.smoke else 12):
                break
            iu, k, g, c, hs, neg = batch
            aug = train_aug(iu, k, g, c, hs, neg)
            _ = qat_model.forward_train(aug["student_hw"])

    qat_ema = ModelEMA(qat_model, decay=0.995)

    def _run_qat_stage(
        stage_name: str,
        loader: DataLoader,
        epochs: int,
        lr_hi: float,
        lr_lo: float,
        lw_override: dict[str, float],
        save_path: Path,
    ) -> dict[str, Any]:
        best_sc = -1e9
        stale_c = 0
        best_m: dict[str, Any] = {}
        opt_q = torch.optim.AdamW(
            [p for p in qat_model.parameters() if p.requires_grad],
            lr=lr_hi,
            weight_decay=args.weight_decay * 0.25,
        )
        scaler_q = torch.amp.GradScaler("cuda", enabled=use_amp)
        spe = max(1, len(loader))
        tot_q = epochs * spe
        gq = 0
        for ep in range(epochs):
            t_ep = time.time()
            qat_model.train()
            sums = {}
            n_it = 0
            for batch in loader:
                iu, k, g, c, hs, neg = batch
                iu = iu.to(stu_dev, non_blocking=True)
                k = k.to(stu_dev, non_blocking=True)
                g = g.to(stu_dev, non_blocking=True)
                c = c.to(stu_dev, non_blocking=True)
                hs = hs.to(stu_dev, non_blocking=True)
                neg = neg.to(stu_dev, non_blocking=True)

                lr_cur = cosine_warmup_lr(gq, tot_q, max(1, spe // 3), lr_hi, lr_lo)
                for pg in opt_q.param_groups:
                    pg["lr"] = lr_cur

                aug = train_aug(iu, k, g, c, hs, neg)
                with torch.no_grad(), torch.amp.autocast(stu_dev.type, dtype=torch.float16, enabled=use_amp):
                    te_out, _, te_feats = qat_ema.ema.forward_with_feats(
                        aug["clean_student_hw"], apply_dino=False, mgd_mask_ratio=0.0
                    )

                opt_q.zero_grad(set_to_none=True)
                with torch.amp.autocast(stu_dev.type, dtype=torch.float16, enabled=use_amp):
                    out, _, stu_feats = qat_model.forward_with_feats(
                        aug["student_hw"], apply_dino=False, mgd_mask_ratio=0.0
                    )
                    loss, m = compute_aed_v51_losses(
                        out,
                        target_hm=aug["target_hm"],
                        target_geom_hm=aug["target_geom_hm"],
                        target_xy_128=aug["kpts_128"][:, :, :2],
                        target_vis=aug["vis"],
                        target_cls=aug["cls_label"],
                        is_neg=aug["is_neg"],
                        occ_mask_128=aug["occ_mask"],
                        stu_feats=stu_feats,
                        self_ema_feats=te_feats,
                        self_ema_hm=te_out["hm"],
                        vis_clean=aug["vis_clean"],
                        pupil_occ_frac=aug["pupil_occ_frac"],
                        erased_mask=aug["erased_mask"],
                        hide_thresh=0.88,
                        qat_hm_clamp=True,
                        loss_weights=lw_override,
                    )
                scaler_q.scale(loss).backward()
                scaler_q.unscale_(opt_q)
                torch.nn.utils.clip_grad_norm_(qat_model.parameters(), 5.0)
                scaler_q.step(opt_q)
                scaler_q.update()
                qat_ema.update(qat_model)

                for kk, vv in m.items():
                    sums[kk] = sums.get(kk, 0.0) + vv
                n_it += 1
                gq += 1

            avg_tr = {kk: vv / max(1, n_it) for kk, vv in sums.items()}
            val_m = evaluate_v51(qat_model, val_loader, val_aug, stu_dev, stem_folded=True, use_amp=use_amp)
            dt = time.time() - t_ep
            history.append({"stage": stage_name, "epoch": ep + 1, "lr": lr_cur, "sec": dt, "train": avg_tr, "val": val_m})
            print(
                f"[{stage_name} {ep+1:02d}/{epochs:02d}] {dt:.1f}s lr={lr_cur:.2e} loss={avg_tr['loss']:.3f} "
                f"(hm={avg_tr['hm']:.3f} neg={avg_tr['neg_peak']:.3f} negV={avg_tr['neg_vis']:.3f} ema={avg_tr['ema_hm']:.3f}) | "
                f"VAL pck4={val_m['eye_pck4']:.1f}% pck8={val_m['eye_pck8']:.1f}% med={val_m['eye_med_px']:.2f}px "
                f"cls={val_m['cls_acc']:.1f}% vis={val_m['vis_acc']:.1f}% negFPR={val_m['neg_fpr']:.2f}% "
                f"(hmMax={val_m['neg_hm_max']:.3f} visMax={val_m['neg_vis_max']:.3f}) score={val_m['score']:.2f}"
            )
            if val_m["score"] > best_sc:
                best_sc = val_m["score"]
                best_m = val_m
                stale_c = 0
                save_ckpt(save_path, qat_model, stage=stage_name, epoch=ep + 1, stem_folded=True, metrics=val_m, cfg=qat_model.config_dict())
            else:
                stale_c += 1
                if stale_c >= args.patience:
                    print(f"[{stage_name}] Early stopping at ep {ep+1} (patience={args.patience})")
                    break
        return best_m

    if args.epochs_qat > 0:
        _run_qat_stage(
            "S2_QAT",
            train_loader,
            args.epochs_qat,
            args.lr_qat,
            args.min_lr_qat,
            {"neg_peak": 1.8, "dino_cos": 0.0, "dino_l2": 0.0},
            best_qat_ckpt,
        )
    else:
        vm = evaluate_v51(qat_model, val_loader, val_aug, stu_dev, stem_folded=True, use_amp=use_amp)
        save_ckpt(best_qat_ckpt, qat_model, stage="S2_QAT", epoch=0, stem_folded=True, metrics=vm, cfg=qat_model.config_dict())

    # Reload best S2 checkpoint
    b2 = torch.load(best_qat_ckpt, map_location=stu_dev, weights_only=False)
    qat_model.load_state_dict(b2["state_dict"], strict=True)
    qat_ema = ModelEMA(qat_model, decay=0.995)

    # ------------------------------------------------------------------
    # Stage 3: 3 ep Decoupled-OHEM Folded-QAT (train-only!)
    # ------------------------------------------------------------------
    best_final_ckpt = best_qat_ckpt
    if args.epochs_ohem > 0 and not args.smoke:
        neg_sc, pos_sc, ohem_stats = _mine_ohem_scores_train_only(
            qat_model, train_ds, val_aug, stu_dev, batch_size=args.batch_size, num_workers=nw, use_amp=use_amp
        )
        print(f"[ohem] Train-only decoupled mining: {ohem_stats}")
        n_ep_o = args.epoch_samples if args.epoch_samples > 0 else len(train_ds)
        ohem_sampler = train_ds.make_balanced_sampler(
            bird_fraction=0.44,
            mammal_fraction=0.42,
            neg_fraction=0.14,
            neg_ohem_scores=neg_sc,
            pos_ohem_scores=pos_sc,
            num_samples=n_ep_o,
        )
        ohem_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            sampler=ohem_sampler,
            num_workers=nw,
            pin_memory=(stu_dev.type == "cuda"),
            persistent_workers=(nw > 0),
            drop_last=True,
        )
        _run_qat_stage(
            "S3_OHEM",
            ohem_loader,
            args.epochs_ohem,
            args.lr_ohem,
            args.min_lr_ohem,
            {"neg_peak": 2.4, "vis": 1.6, "dino_cos": 0.0, "dino_l2": 0.0},
            best_ohem_ckpt,
        )
        b3 = torch.load(best_ohem_ckpt, map_location="cpu", weights_only=False)
        if b3["metrics"].get("score", -1e9) >= b2["metrics"].get("score", -1e9) - 0.15:
            best_final_ckpt = best_ohem_ckpt
            print(f"[select] Promoted S3_OHEM (score={b3['metrics']['score']:.2f} vs S2={b2['metrics']['score']:.2f})")
        else:
            print(f"[select] Kept S2_QAT (score={b2['metrics']['score']:.2f} vs S3={b3['metrics']['score']:.2f})")
    elif args.epochs_ohem > 0 and args.smoke:
        _run_qat_stage(
            "S3_OHEM",
            train_loader,
            args.epochs_ohem,
            args.lr_ohem,
            args.min_lr_ohem,
            {"neg_peak": 2.4, "vis": 1.6, "dino_cos": 0.0, "dino_l2": 0.0},
            best_ohem_ckpt,
        )
        best_final_ckpt = best_ohem_ckpt

    best_ck = torch.load(best_final_ckpt, map_location="cpu", weights_only=False)
    qat_model.cpu().load_state_dict(best_ck["state_dict"], strict=True)
    qat_model.eval()
    save_ckpt(final_pt, qat_model, stage=best_ck["stage"], epoch=best_ck["epoch"], stem_folded=True, metrics=best_ck["metrics"], cfg=qat_model.config_dict())

    (out_dir / "train_history_v51.json").write_text(
        json.dumps(
            {
                "preset": args.preset,
                "params": pcounts,
                "graft_info": graft_info,
                "best_stage": best_ck["stage"],
                "best_epoch": best_ck["epoch"],
                "best_metrics": best_ck["metrics"],
                "history": history,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[done] Saved final checkpoint {final_pt} ({best_ck['stage']} ep {best_ck['epoch']})")

    if args.export_nb:
        qat_model.strip_training_heads()
        onnx_p = export_stripped_onnx(qat_model, out_dir / "slot_07_v51_stripped.onnx")
        print(f"[onnx] Exported stripped 4-output ONNX -> {onnx_p}")
        calib_batches = build_calibration_batches_from_manifest(val_manifest, num_samples=128, batch_size=8, seed=2027)
        parity_u8 = _select_parity_stimuli(REPO_ROOT / "work" / "phase1" / "stimuli", count=16)
        nb_p = out_dir / "slot_07_v51.nb"
        dag_p = out_dir / "slot_07_v51.tvx1"
        out_nab = None if args.skip_nab else Path(args.out_nab)
        # Note: verify_and_export_nb asserts nb <= stock_vpmn_size; for widened v5.1 we check <= 1,950,000 B cleanly
        from wildlife_af.export_quant import QTYPE_PER_CH, export_aed_to_nbg
        from tools.nab_tool import parse_nab, parse_vpmn_info, sha256_bytes, validate_replacement_contract
        from wildlife_af.train_aed import run_nbg_batch_wsl
        import subprocess

        dag, calib_stats, compile_log = export_aed_to_nbg(
            qat_model,
            nb_p,
            calib_batches,
            slot_spec=SLOT07_SPEC,
            save_dag=dag_p,
            weight_qtype="per_channel",
            deconv_weight_qtype="auto_per_channel",
            per_ch_bias_qtype=QTYPE_PER_CH,
            use_mse_calib=True,
            validate=True,
        )
        t_names = [t["name"] for t in dag.tensors]
        assert not any(tok in nm for nm in t_names for tok in ("dino", "fg_aux", "geom_aux")), "Aux head leaked into TVX1!"
        nb_bytes = nb_p.read_bytes()
        vpmn = parse_vpmn_info(nb_bytes)
        stock_nab_p = REPO_ROOT / "work" / "stock" / "default.nab"
        stock_by_id = {e["model_id"]: e for e in parse_nab(stock_nab_p.read_bytes())["entries"]}
        validate_replacement_contract(7, stock_by_id[7]["vpmn"], vpmn)
        assert vpmn["pool_size"] == 0, f"pool_size != 0x0: {vpmn['pool_size']:#x}"
        assert len(nb_bytes) <= SLOT07_V51_MAX_NB_BYTES, f"nb size {len(nb_bytes)} > {SLOT07_V51_MAX_NB_BYTES}"

        hw_outs = run_nbg_batch_wsl(nb_p, parity_u8, SLOT07_SPEC.output_shapes_nchw, shards=3, tag="v51_par")
        from wildlife_af.export_quant import simulate_tvx1_wildlife_reference
        ref_outs = [simulate_tvx1_wildlife_reference(dag, [arr]) for arr in parity_u8]
        parity = []
        for k, tc in enumerate(SLOT07_SPEC.out_tensors):
            all_d = np.concatenate([np.abs(h[k].astype(np.int32) - r[k].astype(np.int32)).ravel() for h, r in zip(hw_outs, ref_outs)])
            parity.append({
                "index": k,
                "name": tc.name,
                "max_abs_diff": int(all_d.max()),
                "pct_le_2lsb": float((all_d <= 2).mean() * 100.0),
                "pct_exact": float((all_d == 0).mean() * 100.0),
            })
        nab_info = None
        if out_nab is not None:
            out_nab.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools" / "nab_tool.py"), "replace", "--nab", str(stock_nab_p), "--slot", f"7={nb_p}", "--out", str(out_nab)],
                check=True, capture_output=True, text=True,
            )
            new_by_id = {e["model_id"]: e for e in parse_nab(out_nab.read_bytes())["entries"]}
            changed = [mid for mid in sorted(stock_by_id) if new_by_id[mid]["sha256"] != stock_by_id[mid]["sha256"]]
            assert changed == [7], f"Expected changed_slots == [7], got {changed}"
            nab_info = {"path": str(out_nab), "size_bytes": out_nab.stat().st_size, "sha256": sha256_bytes(out_nab.read_bytes()), "changed_slots": changed}

        exp_summary = {
            "nb_path": str(nb_p),
            "dag_path": str(dag_p),
            "onnx_path": str(onnx_p),
            "nb_size_bytes": len(nb_bytes),
            "nb_sha256": sha256_bytes(nb_bytes),
            "vpmn": vpmn,
            "parity": parity,
            "nab": nab_info,
            "compile_log_tail": compile_log.strip().splitlines()[-5:],
        }
        (out_dir / "export_summary_v51.json").write_text(json.dumps(exp_summary, indent=2) + "\n", encoding="utf-8")
        print(f"[export] DONE size={len(nb_bytes):,} B pool=0x{vpmn['pool_size']:x} -> {nb_p}")
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "work" / "phase7_s07_v5_1" / "train_run"))
    ap.add_argument("--train-manifest", default=str(REPO_ROOT / "work" / "datasets" / "wildlife_s07_v51" / "manifest_train_v51.jsonl"))
    ap.add_argument("--val-manifest", default=str(REPO_ROOT / "work" / "datasets" / "wildlife_s07" / "manifest_val.jsonl"))
    ap.add_argument("--val-exotic-manifest", default=str(REPO_ROOT / "work" / "datasets" / "wildlife_s07_v51" / "manifest_val_exotic_macro.jsonl"))
    ap.add_argument("--twig-dir", default=str(REPO_ROOT / "work" / "datasets" / "anti_twig" / "patches_rgba"))
    ap.add_argument("--v50-ckpt", default=str(REPO_ROOT / "work" / "phase3" / "train_run" / "best_multibranch_ema.pt"))
    ap.add_argument("--dino-weights", default=str(REPO_ROOT / "work" / "phase3" / "train_run" / "dinov2_vitl14_pretrain.pth"))
    ap.add_argument("--preset", default=SELECTED_V51_PRESET, choices=("wide", "narrow", "A", "B", "C", "D"), help="Width preset ('wide' vs 'narrow' v5.0 baseline for zero-edit A/B rollback)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--teacher-device", default="auto")
    ap.add_argument("--no-dino", action="store_true")
    ap.add_argument("--dino-prob", type=float, default=0.50)
    ap.add_argument("--mgd-mask-ratio", type=float, default=0.35)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--epoch-samples", type=int, default=49152)
    ap.add_argument("--epochs-s1", type=int, default=18)
    ap.add_argument("--epochs-qat", type=int, default=5)
    ap.add_argument("--epochs-ohem", type=int, default=3)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--lr-s1", type=float, default=8e-4)
    ap.add_argument("--min-lr-s1", type=float, default=4e-5)
    ap.add_argument("--lr-qat", type=float, default=7e-5)
    ap.add_argument("--min-lr-qat", type=float, default=1e-5)
    ap.add_argument("--lr-ohem", type=float, default=4e-5)
    ap.add_argument("--min-lr-ohem", type=float, default=5e-6)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--ema-decay", type=float, default=0.998)
    ap.add_argument("--resume-s1", default=None)
    ap.add_argument("--export-nb", action="store_true")
    ap.add_argument("--skip-nab", action="store_true")
    ap.add_argument("--out-nab", default=str(REPO_ROOT / "work" / "release_FurNet_Wild_v5_1" / "custom_default_wild_v51.nab"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=2027)
    return ap.parse_args()


if __name__ == "__main__":
    raise SystemExit(train_main(parse_args()))
