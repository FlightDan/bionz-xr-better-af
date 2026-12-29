# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Dual-2080 Ti training pipeline for FurNet-Wild-Det v5 (Slot #08, 320x320 RGB -> 21 outputs).

Task-parallel dual-GPU design (NO nn.DataParallel):
  - cuda:1: Frozen FP16 DINOv2-Large (`dinov2_vitl14`, 1024-dim) at 280x280 -> 20x20x1024 clean
            patch tokens for Cross-Occlusion Cosine + MGD distillation into FurNetWildDetv5's
            20x20 `dino_proj`.
  - cuda:0: FurNetWildDetv5 student trained with FP16 AMP, cudnn.benchmark=True, ModelEMA(0.999):
              * GPU-vectorized Task-Aligned Learning (TAL) + force-best-anchor assignment across
                Slot08AnchorCodec's 12,810 anchors (40^2..1^2 x 6)
              * Exact partial-label marginalized Softmax Focal Loss (`has_head_gt`, `has_body_gt`)
                so COCO (body-only) and CAT_DATASET (head-only) contribute zero false-negative noise
              * 5-class Softmax logit range regularization (cleanly inside Sony [-6.0, +5.953125])
              * Decoded-box FP32 GIoU + anchor-delta L1 stabilizer + per-scale delta range guard
              * Consistent Objectness VFL/BCE on OUT[15..20] aligned with foreground IoU / -bg_logit
                driving hard-twig negatives < 0.05
              * Hard-Twig Top-K `neg_peak` suppression on empty forest/twig/bark frames
              * `fg_aux` Sigmoid Focal Loss on 40x40 neck
              * Tail Folded-Graph QAT (fold ImageNet stem ONCE -> QARepDBB+BN -> FusedQATConv2d)
                with optional OHEM hard-twig negative mining and fixed Sony output quant clamping
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.nab_tool import parse_nab, parse_vpmn_info, sha256_bytes, validate_replacement_contract
from wildlife_af.anchor_codec08 import (
    CLASS_NAMES_S08,
    SLOT08_BOX_SCALES,
    SLOT08_BOX_ZPS,
    SLOT08_CLS_SCALE,
    SLOT08_CLS_ZP,
    SLOT08_IMG_SIZE,
    SLOT08_NUM_CLASSES,
    SLOT08_OBJ_SCALE,
    SLOT08_OBJ_ZP,
    SLOT08_SCALES,
    SLOT08_SIGMA_WH,
    SLOT08_SIGMA_XY,
    SLOT08_TOTAL_ANCHORS,
    Slot08AnchorCodec,
    box_iou_xyxy_torch,
)
from wildlife_af.blocks import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    convert_model_to_folded_qat,
    ste_fake_quant_asym_u8,
)
from wildlife_af.train_aed import (
    FrozenDinoV2Teacher,
    ModelEMA,
    cosine_warmup_lr,
    mgd_dino_distill_loss,
    seed_all,
    sigmoid_focal_loss,
)
from wildlife_af.schema import SLOT08_SPEC

try:
    from torchvision.ops import batched_nms as _tv_batched_nms
except Exception:  # pragma: no cover
    _tv_batched_nms = None


# ---------------------------------------------------------------------------
# Constants & Input Normalization Helpers
# ---------------------------------------------------------------------------

CLS_MIN_HW = (0.0 - float(SLOT08_CLS_ZP)) * float(SLOT08_CLS_SCALE)  # -6.0
CLS_MAX_HW = (255.0 - float(SLOT08_CLS_ZP)) * float(SLOT08_CLS_SCALE)  # +5.953125
BOX_MIN_HW = tuple((0.0 - float(z)) * float(s) for s, z in zip(SLOT08_BOX_SCALES, SLOT08_BOX_ZPS))
BOX_MAX_HW = tuple((255.0 - float(z)) * float(s) for s, z in zip(SLOT08_BOX_SCALES, SLOT08_BOX_ZPS))


def normalize_imagenet_gpu(x_01: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=x_01.device, dtype=x_01.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x_01.device, dtype=x_01.dtype).view(1, 3, 1, 1)
    return (x_01 - mean) / std


def to_hw_input_gpu(x: torch.Tensor, *, is_u8: bool = False) -> torch.Tensor:
    u = x.float() if is_u8 else (x.float() * 255.0)
    return (u - float(SLOT08_SPEC.in_zp)) * float(SLOT08_SPEC.in_scale)


def _ste_fixed_quant_u8(x: torch.Tensor, scale: float, zp: int) -> torch.Tensor:
    """STE fake-quant matching an exact fixed Sony VPMN uint8 (scale, zp) contract."""
    xf = x.float()
    q = xf / float(scale) + float(zp)
    q_r = q + (torch.round(q) - q).detach()
    q_c = q_r.clamp(0.0, 255.0)
    return ((q_c - float(zp)) * float(scale)).to(dtype=x.dtype)


def _ste_fake_quant_s08_outputs(
    cls_flat: torch.Tensor,
    box_flat: torch.Tensor,
    obj_prob: torch.Tensor,
    codec: Slot08AnchorCodec,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cls_q = _ste_fixed_quant_u8(cls_flat, codec.cls_scale, codec.cls_zp)
    box_chunks: list[torch.Tensor] = []
    for k in range(len(codec.scales)):
        sl = codec.scale_slice(k)
        box_chunks.append(_ste_fixed_quant_u8(box_flat[:, sl, :], codec.box_scales[k], codec.box_zps[k]))
    box_q = torch.cat(box_chunks, dim=1)
    obj_q = _ste_fixed_quant_u8(obj_prob, codec.obj_scale, codec.obj_zp)
    return cls_q, box_q, obj_q


# ---------------------------------------------------------------------------
# Precomputed Anchor Geometry Cache on GPU
# ---------------------------------------------------------------------------


class AnchorGeometry:
    """Cached flat (12810, ...) anchor geometry and per-scale box bounds on a device."""

    def __init__(self, codec: Slot08AnchorCodec, device: torch.device):
        self.codec = codec
        self.device = device
        self.anc_cxcywh_n = codec.get_anchors_torch(device=device, dtype=torch.float32, normalized=True)  # (M, 4)
        self.anc_cxcywh_px = self.anc_cxcywh_n * float(codec.img_size)  # (M, 4)
        self.anc_cx = self.anc_cxcywh_px[:, 0]
        self.anc_cy = self.anc_cxcywh_px[:, 1]
        self.anc_w = self.anc_cxcywh_px[:, 2]
        self.anc_h = self.anc_cxcywh_px[:, 3]
        self.anc_area = self.anc_w * self.anc_h
        self.anc_xyxy_px = torch.stack(
            [
                self.anc_cx - 0.5 * self.anc_w,
                self.anc_cy - 0.5 * self.anc_h,
                self.anc_cx + 0.5 * self.anc_w,
                self.anc_cy + 0.5 * self.anc_h,
            ],
            dim=-1,
        )  # (M, 4)
        bmin = torch.empty((codec.total_anchors,), dtype=torch.float32, device=device)
        bmax = torch.empty((codec.total_anchors,), dtype=torch.float32, device=device)
        for k in range(len(codec.scales)):
            sl = codec.scale_slice(k)
            bmin[sl] = BOX_MIN_HW[k]
            bmax[sl] = BOX_MAX_HW[k]
        self.box_min = bmin  # (M,)
        self.box_max = bmax  # (M,)

    def decode_deltas_safe(self, deltas: torch.Tensor) -> torch.Tensor:
        """Differentiable FP32 decode `(B, M, 4)` -> xyxy px with overflow-safe exp clamp."""
        df = deltas.float()
        cxa, cya, wa, ha = (
            self.anc_cxcywh_n[:, 0],
            self.anc_cxcywh_n[:, 1],
            self.anc_cxcywh_n[:, 2],
            self.anc_cxcywh_n[:, 3],
        )
        tx = df[..., 0].clamp(-30.0, 30.0)
        ty = df[..., 1].clamp(-30.0, 30.0)
        # Clamp log-ratio to [-3.0, +3.0] (~0.05x .. 20x anchor prior) to guarantee finite GIoU grads
        tw_s = (self.codec.sigma_wh * df[..., 2]).clamp(-3.0, 3.0)
        th_s = (self.codec.sigma_wh * df[..., 3]).clamp(-3.0, 3.0)
        pcx = cxa + self.codec.sigma_xy * wa * tx
        pcy = cya + self.codec.sigma_xy * ha * ty
        pw = wa * torch.exp(tw_s)
        ph = ha * torch.exp(th_s)
        scale = float(self.codec.img_size)
        return torch.stack(
            [
                (pcx - 0.5 * pw) * scale,
                (pcy - 0.5 * ph) * scale,
                (pcx + 0.5 * pw) * scale,
                (pcy + 0.5 * ph) * scale,
            ],
            dim=-1,
        )

    def encode_deltas_batch(self, gt_xyxy_px: torch.Tensor) -> torch.Tensor:
        """Encode `(N, 4)` matched GT xyxy px paired with `(N, 4)` anchor priors -> wait, pass anc_idx."""
        raise NotImplementedError

    def encode_deltas_at_indices(self, gt_xyxy_px: torch.Tensor, anc_idx: torch.Tensor) -> torch.Tensor:
        """Encode `(N, 4)` GT boxes at flat anchor indices `(N,)` -> `(N, 4)` `(tx, ty, tw, th)`."""
        s = float(self.codec.img_size)
        anc = self.anc_cxcywh_n[anc_idx]
        gf = gt_xyxy_px.float()
        gcx = 0.5 * (gf[:, 0] + gf[:, 2]) / s
        gcy = 0.5 * (gf[:, 1] + gf[:, 3]) / s
        gw = (gf[:, 2] - gf[:, 0]).clamp(min=1e-3) / s
        gh = (gf[:, 3] - gf[:, 1]).clamp(min=1e-3) / s
        tx = (gcx - anc[:, 0]) / (self.codec.sigma_xy * anc[:, 2])
        ty = (gcy - anc[:, 1]) / (self.codec.sigma_xy * anc[:, 3])
        tw = torch.log(gw / anc[:, 2]) / self.codec.sigma_wh
        th = torch.log(gh / anc[:, 3]) / self.codec.sigma_wh
        return torch.stack([tx, ty, tw, th], dim=-1)


# ---------------------------------------------------------------------------
# GPU-Vectorized Pairwise IoU & GIoU
# ---------------------------------------------------------------------------


def _pairwise_iou_bgm(gt_boxes: torch.Tensor, anc_boxes: torch.Tensor) -> torch.Tensor:
    """Compute IoU `(B, G, M)` between `gt_boxes (B, G, 4)` and `anc_boxes (M, 4)`."""
    ix0 = torch.maximum(gt_boxes[:, :, None, 0], anc_boxes[None, None, :, 0])
    iy0 = torch.maximum(gt_boxes[:, :, None, 1], anc_boxes[None, None, :, 1])
    ix1 = torch.minimum(gt_boxes[:, :, None, 2], anc_boxes[None, None, :, 2])
    iy1 = torch.minimum(gt_boxes[:, :, None, 3], anc_boxes[None, None, :, 3])
    inter = (ix1 - ix0).clamp(min=0.0) * (iy1 - iy0).clamp(min=0.0)
    area_g = (gt_boxes[:, :, 2] - gt_boxes[:, :, 0]).clamp(min=0.0) * (
        gt_boxes[:, :, 3] - gt_boxes[:, :, 1]
    ).clamp(min=0.0)
    area_a = (anc_boxes[:, 2] - anc_boxes[:, 0]).clamp(min=0.0) * (
        anc_boxes[:, 3] - anc_boxes[:, 1]
    ).clamp(min=0.0)
    return inter / (area_g[:, :, None] + area_a[None, None, :] - inter + 1e-6)


def _pairwise_iou_bgmm(gt_boxes: torch.Tensor, pred_boxes: torch.Tensor) -> torch.Tensor:
    """Compute IoU `(B, G, M)` between `gt_boxes (B, G, 4)` and `pred_boxes (B, M, 4)`."""
    ix0 = torch.maximum(gt_boxes[:, :, None, 0], pred_boxes[:, None, :, 0])
    iy0 = torch.maximum(gt_boxes[:, :, None, 1], pred_boxes[:, None, :, 1])
    ix1 = torch.minimum(gt_boxes[:, :, None, 2], pred_boxes[:, None, :, 2])
    iy1 = torch.minimum(gt_boxes[:, :, None, 3], pred_boxes[:, None, :, 3])
    inter = (ix1 - ix0).clamp(min=0.0) * (iy1 - iy0).clamp(min=0.0)
    area_g = (gt_boxes[:, :, 2] - gt_boxes[:, :, 0]).clamp(min=0.0) * (
        gt_boxes[:, :, 3] - gt_boxes[:, :, 1]
    ).clamp(min=0.0)
    area_p = (pred_boxes[:, :, 2] - pred_boxes[:, :, 0]).clamp(min=0.0) * (
        pred_boxes[:, :, 3] - pred_boxes[:, :, 1]
    ).clamp(min=0.0)
    return inter / (area_g[:, :, None] + area_p[:, None, :] - inter + 1e-6)


def giou_loss_aligned(pred_xyxy: torch.Tensor, gt_xyxy: torch.Tensor) -> torch.Tensor:
    """Element-wise `1 - GIoU` for aligned `(N, 4)` xyxy boxes in FP32."""
    p = pred_xyxy.float()
    g = gt_xyxy.float()
    ix0 = torch.maximum(p[:, 0], g[:, 0])
    iy0 = torch.maximum(p[:, 1], g[:, 1])
    ix1 = torch.minimum(p[:, 2], g[:, 2])
    iy1 = torch.minimum(p[:, 3], g[:, 3])
    inter = (ix1 - ix0).clamp(min=0.0) * (iy1 - iy0).clamp(min=0.0)

    pw = (p[:, 2] - p[:, 0]).clamp(min=1e-4)
    ph = (p[:, 3] - p[:, 1]).clamp(min=1e-4)
    gw = (g[:, 2] - g[:, 0]).clamp(min=1e-4)
    gh = (g[:, 3] - g[:, 1]).clamp(min=1e-4)
    union = pw * ph + gw * gh - inter + 1e-6
    iou = inter / union

    cx0 = torch.minimum(p[:, 0], g[:, 0])
    cy0 = torch.minimum(p[:, 1], g[:, 1])
    cx1 = torch.maximum(p[:, 2], g[:, 2])
    cy1 = torch.maximum(p[:, 3], g[:, 3])
    c_area = (cx1 - cx0).clamp(min=1e-4) * (cy1 - cy0).clamp(min=1e-4)
    giou = iou - (c_area - union) / c_area
    return (1.0 - giou).clamp(min=0.0, max=2.0)


# ---------------------------------------------------------------------------
# GPU-Vectorized TAL Assigner + Partial-Label Marginalized Ignore Masks
# ---------------------------------------------------------------------------


@torch.no_grad()
def tal_assign_and_build_masks(
    pred_probs: torch.Tensor,
    pred_boxes: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    gt_valid: torch.Tensor,
    has_body_gt: torch.Tensor,
    has_head_gt: torch.Tensor,
    geom: AnchorGeometry,
    *,
    ignore_boxes: torch.Tensor | None = None,
    ignore_kinds: torch.Tensor | None = None,
    topk: int = 10,
    alpha: float = 0.5,
    beta: float = 6.0,
    anchor_warmup: bool = False,
    head_ignore_pad: float = 0.12,
    # Note: default chunk_size=32 uses < 65 MB VRAM even at G=40 on 22 GB RTX 2080 Ti
    chunk_size: int = 32,
) -> dict[str, torch.Tensor]:
    """Assign 12,810 SSD anchors via GPU-vectorized TAL + force-best-anchor & build partial-label masks.

    Returns dict of tensors on `geom.device`:
      - `pos_mask`  (B, M) bool
      - `neg_mode`  (B, M) uint8:
            0 = positive
            1 = full background negative (`target = bg`, `obj_target = 0`)
            2 = head_ignore (`has_head_gt=False` inside expanded body box: suppress body only, ignore obj_neg)
            3 = body_ignore (`has_body_gt=False` unmatched: suppress head only, ignore obj_neg)
            4 = ignore_all  (both flags False)
      - `pos_cls`   (B, M) long (`0` for non-pos, `1..4` for pos)
      - `pos_q`     (B, M) float32 normalized TAL quality in `[0, 1]`
      - `pos_iou`   (B, M) float32 predicted IoU with assigned GT in `[0, 1]`
      - `pos_boxes` (B, M, 4) float32 assigned GT xyxy box
    """
    bsz, n_anc, _ = pred_probs.shape
    device = geom.device
    g_max = gt_boxes.shape[1]

    pos_mask = torch.zeros((bsz, n_anc), dtype=torch.bool, device=device)
    neg_mode = torch.ones((bsz, n_anc), dtype=torch.uint8, device=device)
    pos_cls = torch.zeros((bsz, n_anc), dtype=torch.long, device=device)
    pos_q = torch.zeros((bsz, n_anc), dtype=torch.float32, device=device)
    pos_iou = torch.zeros((bsz, n_anc), dtype=torch.float32, device=device)
    pos_boxes = torch.zeros((bsz, n_anc, 4), dtype=torch.float32, device=device)

    # Set default negative mode from per-image partial-label flags
    hb = has_body_gt.bool()
    hh = has_head_gt.bool()
    both_false = (~hb) & (~hh)
    body_false_only = (~hb) & hh
    neg_mode[both_false] = 4
    neg_mode[body_false_only] = 3

    if g_max == 0 or not bool(gt_valid.any().item()):
        return {
            "pos_mask": pos_mask,
            "neg_mode": neg_mode,
            "pos_cls": pos_cls,
            "pos_q": pos_q,
            "pos_iou": pos_iou,
            "pos_boxes": pos_boxes,
        }

    anc_cx = geom.anc_cx[None, None, :]  # (1, 1, M)
    anc_cy = geom.anc_cy[None, None, :]  # (1, 1, M)
    anc_w = geom.anc_w[None, None, :]
    anc_h = geom.anc_h[None, None, :]
    anc_xyxy = geom.anc_xyxy_px  # (M, 4)
    k_eff = min(topk, n_anc)

    for b0 in range(0, bsz, chunk_size):
        b1 = min(bsz, b0 + chunk_size)
        cb = b1 - b0
        gv = gt_valid[b0:b1]  # (cb, G)
        if bool(gv.any().item()):
            gb = gt_boxes[b0:b1].float()  # (cb, G, 4)
            gl = gt_labels[b0:b1].long().clamp(0, SLOT08_NUM_CLASSES - 1)  # (cb, G)
            pp = pred_probs[b0:b1].float()  # (cb, M, 5)
            pb = pred_boxes[b0:b1].float()  # (cb, M, 4)

            iou_anc = _pairwise_iou_bgm(gb, anc_xyxy)  # (cb, G, M)
            iou_pred = _pairwise_iou_bgmm(gb, pb)  # (cb, G, M)

            # Anchor center inside GT box OR anchor prior IoU >= 0.35
            in_gt = (
                (anc_cx >= gb[:, :, None, 0])
                & (anc_cx <= gb[:, :, None, 2])
                & (anc_cy >= gb[:, :, None, 1])
                & (anc_cy <= gb[:, :, None, 3])
            )
            cand = (in_gt | (iou_anc >= 0.35)) & gv[:, :, None]

            # Gather predicted probability for each GT's class -> (cb, G, M)
            gl_exp = gl[:, :, None].expand(-1, -1, n_anc)
            p_gt = torch.gather(pp.transpose(1, 2), 1, gl_exp)

            if anchor_warmup:
                iou_mix = 0.5 * iou_pred.clamp(min=0.0) + 0.5 * iou_anc.clamp(min=0.0)
                align = (p_gt.clamp(min=1e-6).pow(0.25)) * (iou_mix.pow(2.0)) + 1e-4 * iou_anc
            else:
                align = (p_gt.clamp(min=1e-6).pow(alpha)) * (iou_pred.clamp(min=0.0).pow(beta)) + 1e-4 * iou_anc
            align_cand = torch.where(cand, align, torch.zeros_like(align))

            # Top-k candidate anchors per GT
            _, tk_idx = torch.topk(align_cand, k=k_eff, dim=-1)
            selected = torch.zeros_like(cand)
            selected.scatter_(2, tk_idx, True)
            selected = selected & cand

            # Guarantee >= 1 positive anchor per valid GT (best anchor by prior+pred IoU)
            force_score = iou_anc + 0.35 * iou_pred
            best_anc = force_score.argmax(dim=-1, keepdim=True)  # (cb, G, 1)
            force_mask = torch.zeros_like(selected)
            force_mask.scatter_(2, best_anc, True)
            selected = selected | (force_mask & gv[:, :, None])

            # Also keep high-prior-IoU anchors (>= 0.55) during warmup for rapid initial recall
            if anchor_warmup:
                selected = selected | ((iou_anc >= 0.55) & gv[:, :, None])

            # Conflict resolution: anchor assigned to >1 GT picks highest (iou_pred + 0.2 * iou_anc)
            conf_score = torch.where(selected, iou_pred + 0.20 * iou_anc, torch.full_like(iou_pred, -1.0))
            max_conf, best_g = conf_score.max(dim=1)  # (cb, M)
            pm = max_conf >= 0.0

            # Compute TAL-normalized target quality per (cb, G, M)
            sel_f = selected.float()
            align_pos = align * sel_f
            max_align_g = align_pos.amax(dim=-1, keepdim=True).clamp(min=1e-6)
            max_iou_g = (iou_pred * sel_f).amax(dim=-1, keepdim=True).clamp(min=0.0)
            if anchor_warmup:
                max_anc_g = (iou_anc * sel_f).amax(dim=-1, keepdim=True).clamp(min=0.1)
                q_all = (align_pos / max_align_g) * torch.maximum(max_iou_g, 0.7 * max_anc_g)
            else:
                q_all = (align_pos / max_align_g) * max_iou_g
            q_all = q_all.clamp(0.0, 1.0)

            bg_exp = best_g[:, None, :]  # (cb, 1, M)
            g_q = torch.gather(q_all, 1, bg_exp).squeeze(1)
            g_iou = torch.gather(iou_pred, 1, bg_exp).squeeze(1)
            g_cls = torch.gather(gl, 1, best_g)
            g_box = torch.gather(gb, 1, best_g[:, :, None].expand(-1, -1, 4))

            pos_mask[b0:b1] = pm
            pos_cls[b0:b1] = torch.where(pm, g_cls, torch.zeros_like(g_cls))
            pos_q[b0:b1] = torch.where(pm, g_q.clamp(min=0.15), torch.zeros_like(g_q))
            pos_iou[b0:b1] = torch.where(pm, g_iou.clamp(min=0.0, max=1.0), torch.zeros_like(g_iou))
            pos_boxes[b0:b1] = torch.where(pm[:, :, None], g_box, torch.zeros_like(g_box))

            # Fallback body-box head ignore for frames with has_head_gt=False (if ignore_boxes wasn't supplied)
            head_miss_mask = hb[b0:b1] & (~hh[b0:b1])
            if bool(head_miss_mask.any().item()) and ignore_boxes is None:
                is_body = gv & ((gl == 1) | (gl == 3))
                bw = (gb[:, :, 2] - gb[:, :, 0]).clamp(min=1.0)
                bh = (gb[:, :, 3] - gb[:, :, 1]).clamp(min=1.0)
                ex0 = gb[:, :, 0] - head_ignore_pad * bw
                ey0 = gb[:, :, 1] - head_ignore_pad * bh
                ex1 = gb[:, :, 2] + head_ignore_pad * bw
                ey1 = gb[:, :, 3] + head_ignore_pad * bh
                inside_body = (
                    (anc_cx >= ex0[:, :, None])
                    & (anc_cx <= ex1[:, :, None])
                    & (anc_cy >= ey0[:, :, None])
                    & (anc_cy <= ey1[:, :, None])
                    & (anc_w <= 1.05 * bw[:, :, None])
                    & (anc_h <= 1.05 * bh[:, :, None])
                    & is_body[:, :, None]
                )
                any_head_ign = inside_body.any(dim=1) & head_miss_mask[:, None] & (~pm)
                nm_slice = neg_mode[b0:b1]
                nm_slice[any_head_ign] = 2

            neg_mode[b0:b1][pm] = 0
        else:
            pm = pos_mask[b0:b1]

        # Exact per-instance ignore regions from dataset_det.py (`1=ign_bird_head, 2=ign_animal_head, 3=ign_crowd`)
        if ignore_boxes is not None and ignore_kinds is not None:
            ib = ignore_boxes[b0:b1].float()  # (cb, I, 4)
            ik = ignore_kinds[b0:b1].long()   # (cb, I)
            if bool((ik > 0).any().item()):
                iw = (ib[:, :, 2] - ib[:, :, 0]).clamp(min=1.0)
                ih = (ib[:, :, 3] - ib[:, :, 1]).clamp(min=1.0)
                # Head-ignore regions (per-instance AP-10K missing head & COCO body boxes)
                is_hi = (ik == 1) | (ik == 2)
                if bool(is_hi.any().item()):
                    ex0 = ib[:, :, 0] - head_ignore_pad * iw
                    ey0 = ib[:, :, 1] - head_ignore_pad * ih
                    ex1 = ib[:, :, 2] + head_ignore_pad * iw
                    ey1 = ib[:, :, 3] + head_ignore_pad * ih
                    in_hi = (
                        (anc_cx >= ex0[:, :, None])
                        & (anc_cx <= ex1[:, :, None])
                        & (anc_cy >= ey0[:, :, None])
                        & (anc_cy <= ey1[:, :, None])
                        & (anc_w <= 1.05 * iw[:, :, None])
                        & (anc_h <= 1.05 * ih[:, :, None])
                        & is_hi[:, :, None]
                    )
                    any_hi = in_hi.any(dim=1) & (~pm)
                    nm_slice = neg_mode[b0:b1]
                    # Do not downgrade ignore_all(4) or body_ignore(3)
                    nm_slice[any_hi & (nm_slice == 1)] = 2
                # Crowd regions (COCO iscrowd): suppress ALL negative penalties inside
                is_cr = ik == 3
                if bool(is_cr.any().item()):
                    in_cr = (
                        (anc_cx >= ib[:, :, None, 0])
                        & (anc_cx <= ib[:, :, None, 2])
                        & (anc_cy >= ib[:, :, None, 1])
                        & (anc_cy <= ib[:, :, None, 3])
                        & is_cr[:, :, None]
                    )
                    any_cr = in_cr.any(dim=1) & (~pm)
                    neg_mode[b0:b1][any_cr] = 4

    return {
        "pos_mask": pos_mask,
        "neg_mode": neg_mode,
        "pos_cls": pos_cls,
        "pos_q": pos_q,
        "pos_iou": pos_iou,
        "pos_boxes": pos_boxes,
    }


# ---------------------------------------------------------------------------
# Multi-Head Loss Function (Partial-Label Softmax Focal + GIoU + Obj + Twig)
# ---------------------------------------------------------------------------


def build_fg_aux_targets(
    gt_boxes: torch.Tensor,
    gt_valid: torch.Tensor,
    has_body_gt: torch.Tensor,
    has_head_gt: torch.Tensor,
    size: int = 40,
    img_size: int = SLOT08_IMG_SIZE,
    ignore_boxes: torch.Tensor | None = None,
    ignore_kinds: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `(B, 1, S, S)` binary foreground mask and valid supervision weight mask on GPU."""
    bsz, g_max, _ = gt_boxes.shape
    device = gt_boxes.device
    fg = torch.zeros((bsz, 1, size, size), dtype=torch.float32, device=device)
    scale = float(size) / float(img_size)
    ys = (torch.arange(size, device=device, dtype=torch.float32) + 0.5).view(1, 1, size, 1)
    xs = (torch.arange(size, device=device, dtype=torch.float32) + 0.5).view(1, 1, 1, size)
    if g_max > 0 and bool(gt_valid.any().item()):
        gx0 = (gt_boxes[:, :, 0] * scale).view(bsz, g_max, 1, 1)
        gy0 = (gt_boxes[:, :, 1] * scale).view(bsz, g_max, 1, 1)
        gx1 = (gt_boxes[:, :, 2] * scale).view(bsz, g_max, 1, 1)
        gy1 = (gt_boxes[:, :, 3] * scale).view(bsz, g_max, 1, 1)
        inside = (xs >= gx0) & (xs <= gx1) & (ys >= gy0) & (ys <= gy1) & gt_valid.view(bsz, g_max, 1, 1)
        fg = inside.any(dim=1, keepdim=True).float()

    # On `has_body_gt=False` (CAT_DATASET), only supervise pixels inside labeled heads as 1.0
    # (unlabeled cat body pixels outside head must NOT be penalized as 0.0!).
    hb = has_body_gt.bool().view(bsz, 1, 1, 1)
    hh = has_head_gt.bool().view(bsz, 1, 1, 1)
    valid_w = torch.where(hb, torch.ones_like(fg), torch.where(hh, fg, torch.zeros_like(fg)))

    # Exclude COCO iscrowd ignore regions from fg_aux supervision
    if ignore_boxes is not None and ignore_kinds is not None:
        is_cr = ignore_kinds == 3
        if bool(is_cr.any().item()):
            i_max = ignore_boxes.shape[1]
            ix0 = (ignore_boxes[:, :, 0] * scale).view(bsz, i_max, 1, 1)
            iy0 = (ignore_boxes[:, :, 1] * scale).view(bsz, i_max, 1, 1)
            ix1 = (ignore_boxes[:, :, 2] * scale).view(bsz, i_max, 1, 1)
            iy1 = (ignore_boxes[:, :, 3] * scale).view(bsz, i_max, 1, 1)
            in_cr = (xs >= ix0) & (xs <= ix1) & (ys >= iy0) & (ys <= iy1) & is_cr.view(bsz, i_max, 1, 1)
            valid_w = torch.where(in_cr.any(dim=1, keepdim=True) & (fg < 0.5), torch.zeros_like(valid_w), valid_w)
    return fg, valid_w


def compute_det_v5_losses(
    cls_flat: torch.Tensor,
    box_flat: torch.Tensor,
    obj_logits_flat: torch.Tensor,
    *,
    fg_logits: torch.Tensor | None,
    dino_feat: torch.Tensor | None,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    gt_valid: torch.Tensor,
    has_body_gt: torch.Tensor,
    has_head_gt: torch.Tensor,
    is_neg: torch.Tensor,
    geom: AnchorGeometry,
    ignore_boxes: torch.Tensor | None = None,
    ignore_kinds: torch.Tensor | None = None,
    teacher_dino: torch.Tensor | None = None,
    mgd_keep_mask: torch.Tensor | None = None,
    anchor_warmup: bool = False,
    qat_fake_quant_heads: bool = False,
    loss_weights: dict[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute all FurNet-Wild-Det v5 losses strictly in FP32 for numerical stability."""
    lw = {
        "cls": 1.5,
        "giou": 3.5,
        "delta_l1": 0.15,
        "obj": 1.5,
        "obj_consist": 0.12,
        "neg_peak": 4.0,
        "logit_reg": 0.20,
        "box_reg": 0.10,
        "fg_aux": 0.60,
        "dino_cos": 1.50,
        "dino_l2": 0.25,
    }
    if loss_weights:
        lw.update(loss_weights)

    cls_l = cls_flat.float()
    box_d = box_flat.float()
    obj_l = obj_logits_flat.float()
    obj_p = torch.sigmoid(obj_l)

    if qat_fake_quant_heads:
        cls_l, box_d, obj_p_q = _ste_fake_quant_s08_outputs(cls_l, box_d, obj_p, geom.codec)
    else:
        obj_p_q = obj_p

    # Decode predicted boxes in FP32 (with grad for GIoU)
    pred_boxes = geom.decode_deltas_safe(box_d)
    probs = F.softmax(cls_l, dim=-1)

    assign = tal_assign_and_build_masks(
        probs.detach(),
        pred_boxes.detach(),
        gt_boxes,
        gt_labels,
        gt_valid,
        has_body_gt,
        has_head_gt,
        geom,
        ignore_boxes=ignore_boxes,
        ignore_kinds=ignore_kinds,
        topk=10,
        alpha=0.5,
        beta=6.0,
        anchor_warmup=anchor_warmup,
    )
    pos_mask = assign["pos_mask"]
    neg_mode = assign["neg_mode"]
    pos_cls = assign["pos_cls"]
    pos_q = assign["pos_q"]
    pos_iou = assign["pos_iou"]
    pos_gt_boxes = assign["pos_boxes"]

    norm_denom = pos_q.sum().clamp(min=1.0)
    n_pos_raw = int(pos_mask.sum().item())

    # ------------------------------------------------------------------
    # 1. Partial-Label Marginalized Softmax Focal Loss on OUT[1..6]
    # ------------------------------------------------------------------
    log_z = torch.logsumexp(cls_l, dim=-1)  # (B, M)
    l_cls_pos = cls_l.sum() * 0.0
    if n_pos_raw > 0:
        b_p, m_p = torch.where(pos_mask)
        tgt_c = pos_cls[b_p, m_p]
        logits_pos = cls_l[b_p, m_p]
        ce_pos = F.cross_entropy(logits_pos, tgt_c, reduction="none")
        # TAL quality-weighted positive loss (asymmetric VFL style keeps high-IoU confident)
        l_cls_pos = (ce_pos * pos_q[b_p, m_p]).sum() / norm_denom

    # Standard background negatives (neg_mode == 1)
    gamma = 2.0
    alpha_neg = 0.25
    l_cls_neg = cls_l.sum() * 0.0

    m_full_neg = neg_mode == 1
    if bool(m_full_neg.any().item()):
        ce_bg = log_z[m_full_neg] - cls_l[..., 0][m_full_neg]
        p_bg = torch.exp(-ce_bg.detach()).clamp(0.0, 1.0)
        focal = alpha_neg * (1.0 - p_bg).pow(gamma)
        l_cls_neg = l_cls_neg + (focal * ce_bg).sum() / norm_denom

    # Marginalized head-ignore negatives (COCO body-only frames, inside expanded body GT)
    # Valid non-body set = {0: bg, 2: bird_head, 4: animal_head}
    m_head_ign = neg_mode == 2
    if bool(m_head_ign.any().item()):
        lse_nonbody = torch.logsumexp(cls_l[..., [0, 2, 4]][m_head_ign], dim=-1)
        ce_marg = (log_z[m_head_ign] - lse_nonbody).clamp(min=0.0)
        p_valid = torch.exp(-ce_marg.detach()).clamp(0.0, 1.0)
        focal = alpha_neg * (1.0 - p_valid).pow(gamma)
        l_cls_neg = l_cls_neg + (focal * ce_marg).sum() / norm_denom

    # Marginalized body-ignore negatives (CAT_DATASET head-only frames, unmatched anchors)
    # Valid non-head set = {0: bg, 1: bird_body, 3: animal_body}
    m_body_ign = neg_mode == 3
    if bool(m_body_ign.any().item()):
        lse_nonhead = torch.logsumexp(cls_l[..., [0, 1, 3]][m_body_ign], dim=-1)
        ce_marg = (log_z[m_body_ign] - lse_nonhead).clamp(min=0.0)
        p_valid = torch.exp(-ce_marg.detach()).clamp(0.0, 1.0)
        focal = alpha_neg * (1.0 - p_valid).pow(gamma)
        l_cls_neg = l_cls_neg + (focal * ce_marg).sum() / norm_denom

    l_cls = l_cls_pos + l_cls_neg

    # Logit Range Regularizer: keep OUT[1..6] cleanly inside Sony [-6.0, +5.953125]
    l_logit_reg = F.relu(cls_flat.float().abs() - 5.2).pow(2).mean()

    # ------------------------------------------------------------------
    # 2. Decoded-Box GIoU + Anchor-Delta L1 Stabilizer on OUT[8..13]
    # ------------------------------------------------------------------
    l_giou = box_d.sum() * 0.0
    l_delta = box_d.sum() * 0.0
    l_box_reg = box_d.sum() * 0.0
    mean_pos_iou = 0.0
    if n_pos_raw > 0:
        b_p, m_p = torch.where(pos_mask)
        pw = pos_q[b_p, m_p]
        p_box = pred_boxes[b_p, m_p]
        g_box = pos_gt_boxes[b_p, m_p]
        g_err = giou_loss_aligned(p_box, g_box)
        l_giou = (g_err * pw).sum() / norm_denom

        gt_deltas = geom.encode_deltas_at_indices(g_box, m_p)
        d_pred = box_d[b_p, m_p]
        d_err = F.smooth_l1_loss(d_pred, gt_deltas, beta=0.5, reduction="none").mean(dim=-1)
        l_delta = (d_err * pw).sum() / norm_denom

        # Keep deltas strictly inside per-scale Sony asymmetric uint8 limits (margin 0.25)
        raw_d = box_flat.float()[b_p, m_p]
        bmin_p = geom.box_min[m_p][:, None] + 0.25
        bmax_p = geom.box_max[m_p][:, None] - 0.25
        l_box_reg = (F.relu(raw_d - bmax_p).pow(2) + F.relu(bmin_p - raw_d).pow(2)).mean()
        mean_pos_iou = float(pos_iou[b_p, m_p].mean().item())

    # ------------------------------------------------------------------
    # 3. Consistent Objectness Focal/VFL Loss on OUT[15..20]
    # ------------------------------------------------------------------
    l_obj_pos = obj_l.sum() * 0.0
    l_obj_neg = obj_l.sum() * 0.0
    l_obj_consist = obj_l.sum() * 0.0

    if n_pos_raw > 0:
        b_p, m_p = torch.where(pos_mask)
        if anchor_warmup:
            tgt_obj = (0.5 * pos_iou[b_p, m_p] + 0.5 * 0.85).clamp(0.45, 0.98)
        else:
            tgt_obj = pos_iou[b_p, m_p].clamp(0.20, 0.98)
        obj_lp = obj_l[b_p, m_p]
        bce_p = F.binary_cross_entropy_with_logits(obj_lp, tgt_obj, reduction="none")
        # Weight by quality so crisp boxes drive strong obj (>0.80)
        l_obj_pos = (bce_p * pos_q[b_p, m_p]).sum() / norm_denom

        # Soft alignment between obj_logit and -bg_logit on positive anchors
        neg_bg_det = (-cls_l[b_p, m_p, 0]).detach().clamp(-4.0, 5.2)
        l_obj_consist = F.smooth_l1_loss(obj_lp, neg_bg_det, beta=0.5)

    if bool(m_full_neg.any().item()):
        obj_ln = obj_l[m_full_neg]
        bce_n = F.binary_cross_entropy_with_logits(obj_ln, torch.zeros_like(obj_ln), reduction="none")
        p_n = obj_p[m_full_neg].detach()
        focal_n = 0.75 * p_n.pow(2.0)
        l_obj_neg = (focal_n * bce_n).sum() / norm_denom

    l_obj = l_obj_pos + l_obj_neg

    # ------------------------------------------------------------------
    # 4. Hard-Twig Top-K `neg_peak` Suppression on Empty Frames
    # ------------------------------------------------------------------
    neg_frame_mask = is_neg.bool()
    l_neg_peak = cls_l.sum() * 0.0
    neg_max_fg = 0.0
    neg_max_obj = 0.0
    if bool(neg_frame_mask.any().item()):
        fg_p_neg = probs[neg_frame_mask, :, 1:].amax(dim=-1)  # (B_neg, M)
        obj_p_neg = obj_p_q[neg_frame_mask]  # (B_neg, M)
        top_fg, _ = torch.topk(fg_p_neg, k=16, dim=-1)
        top_obj, _ = torch.topk(obj_p_neg, k=16, dim=-1)
        # Deadzone hinge-squared driving hard-twig peaks < 0.03..0.05
        pen_fg = F.relu(top_fg - 0.025).pow(2).mean()
        pen_obj = F.relu(top_obj - 0.030).pow(2).mean()
        l_neg_peak = (pen_fg + pen_obj) * 10.0
        with torch.no_grad():
            neg_max_fg = float(fg_p_neg.max().item())
            neg_max_obj = float(obj_p_neg.max().item())

    # ------------------------------------------------------------------
    # 5. Training-Only `fg_aux` 40x40 Sigmoid Focal Loss
    # ------------------------------------------------------------------
    l_fg_aux = cls_l.sum() * 0.0
    if fg_logits is not None:
        aux_s = fg_logits.shape[-1]
        fg_tgt, fg_w = build_fg_aux_targets(
            gt_boxes,
            gt_valid,
            has_body_gt,
            has_head_gt,
            size=aux_s,
            ignore_boxes=ignore_boxes,
            ignore_kinds=ignore_kinds,
        )
        fgl = fg_logits.float()
        bce = F.binary_cross_entropy_with_logits(fgl, fg_tgt, reduction="none")
        pr = torch.sigmoid(fgl)
        pt = torch.where(fg_tgt > 0.5, pr, 1.0 - pr)
        at = torch.where(fg_tgt > 0.5, 0.25, 0.75)
        foc = at * (1.0 - pt).pow(2.0) * bce
        l_fg_aux = (foc * fg_w).sum() / fg_w.sum().clamp(min=1.0)

    # ------------------------------------------------------------------
    # 6. Cross-Occlusion DINOv2-Large Cosine + MGD Distillation (20x20)
    # ------------------------------------------------------------------
    l_dino_cos = cls_l.sum() * 0.0
    l_dino_l2 = cls_l.sum() * 0.0
    if dino_feat is not None and teacher_dino is not None:
        l_dino_cos, l_dino_l2 = mgd_dino_distill_loss(
            dino_feat,
            teacher_dino.to(device=dino_feat.device, dtype=torch.float32),
            mgd_keep_mask=mgd_keep_mask,
        )

    total = (
        lw["cls"] * l_cls
        + lw["giou"] * l_giou
        + lw["delta_l1"] * l_delta
        + lw["obj"] * l_obj
        + lw["obj_consist"] * l_obj_consist
        + lw["neg_peak"] * l_neg_peak
        + lw["logit_reg"] * l_logit_reg
        + lw["box_reg"] * l_box_reg
        + lw["fg_aux"] * l_fg_aux
        + lw["dino_cos"] * l_dino_cos
        + lw["dino_l2"] * l_dino_l2
    )

    metrics = {
        "loss": float(total.detach().item()),
        "cls": float(l_cls.detach().item()),
        "cls_pos": float(l_cls_pos.detach().item()),
        "cls_neg": float(l_cls_neg.detach().item()),
        "giou": float(l_giou.detach().item()),
        "delta": float(l_delta.detach().item()),
        "obj": float(l_obj.detach().item()),
        "neg_peak": float(l_neg_peak.detach().item()),
        "neg_max_fg": neg_max_fg,
        "neg_max_obj": neg_max_obj,
        "fg_aux": float(l_fg_aux.detach().item()),
        "dino_cos": float(l_dino_cos.detach().item()),
        "dino_l2": float(l_dino_l2.detach().item()),
        "pos_iou": mean_pos_iou,
        "pos_per_img": float(n_pos_raw) / max(1.0, float(cls_l.shape[0])),
    }
    return total, metrics


# ---------------------------------------------------------------------------
# Flexible Output Adapter & Cross-Occlusion MGD Pre-Hook
# ---------------------------------------------------------------------------


def _unpack_model_train_outputs(
    out: Any,
    codec: Slot08AnchorCodec,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Normalize FurNetWildDetv5.forward_train() output to flat `(B, 12810, ...)` tensors.

    Supports either dict keys (`cls_outputs/cls_outs/cls`, `box_outputs/box_outs/box`,
    `obj_logits/obj_outputs/obj_outs/obj`, `fg_logits/fg_aux`, `dino_feat`) or tuple `(cls, box, obj)`.
    """
    if isinstance(out, dict):
        cls_o = out.get("cls_logits")
        if cls_o is None:
            cls_o = out.get("cls_outputs", out.get("cls_outs", out.get("cls")))
        box_o = out.get("box_deltas")
        if box_o is None:
            box_o = out.get("box_outputs", out.get("box_outs", out.get("box")))

        obj_logits_o = out.get("obj_logits")
        if obj_logits_o is None:
            obj_logits_o = out.get("obj_logit_outputs", out.get("obj_raw"))
        obj_probs_o = out.get("obj_probs")
        if obj_probs_o is None:
            obj_probs_o = out.get("obj_outputs", out.get("obj_outs", out.get("obj")))

        fg_logits = out.get("fg_logits")
        if fg_logits is None:
            fg_logits = out.get("fg_aux")
        dino_feat = out.get("dino_feat")

        if isinstance(cls_o, torch.Tensor) and cls_o.ndim == 3:
            cls_flat = cls_o
            box_flat = box_o
            if obj_logits_o is not None and isinstance(obj_logits_o, torch.Tensor):
                obj_logits_flat = obj_logits_o
            else:
                obj_logits_flat = torch.logit(obj_probs_o.float().clamp(1e-5, 1.0 - 1e-5))
        else:
            use_obj = obj_logits_o if obj_logits_o is not None else obj_probs_o
            cls_flat, box_flat, obj_flat = codec.unpack_per_scale_torch(
                cls_o, box_o, use_obj, input_is_u8=False
            )
            if obj_logits_o is not None:
                obj_logits_flat = obj_flat
            else:
                obj_logits_flat = torch.logit(obj_flat.float().clamp(1e-5, 1.0 - 1e-5))
        return cls_flat, box_flat, obj_logits_flat, fg_logits, dino_feat

    # Tuple/list fallback: (cls_list, box_list, obj_list)
    cls_flat, box_flat, obj_flat = codec.unpack_per_scale_torch(out[0], out[1], out[2], input_is_u8=False)
    obj_logits_flat = torch.logit(obj_flat.float().clamp(1e-5, 1.0 - 1e-5))
    return cls_flat, box_flat, obj_logits_flat, None, None


class _DinoMgdContext:
    """Forward pre-hook on `model.dino_proj` to apply 35% spatial token masking cleanly."""

    def __init__(self, model: nn.Module):
        self.active = False
        self.mask_ratio = 0.0
        self.keep_mask: torch.Tensor | None = None
        self.handle = None
        proj = getattr(model, "dino_proj", None)
        if proj is not None:
            self.handle = proj.register_forward_pre_hook(self._pre_hook)

    def _pre_hook(self, _mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        if not self.active or self.mask_ratio <= 0.0 or not inputs:
            self.keep_mask = None
            return inputs
        feat = inputs[0]
        bsz, _ch, h, w = feat.shape
        # Masked tokens set to 0 -> student must reconstruct clean 20x20 DINOv2-Large tokens from context!
        km = (torch.rand((bsz, 1, h, w), device=feat.device) >= self.mask_ratio).to(dtype=feat.dtype)
        self.keep_mask = km
        return (feat * km,) + inputs[1:]

    def remove(self) -> None:
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


def _adapt_batch_for_gpu(batch: Any, device: torch.device) -> dict[str, torch.Tensor]:
    """Accept dict or tuple batches from Slot08Dataset DataLoader cleanly."""
    if isinstance(batch, dict):
        img_u8 = batch.get("img_u8", batch.get("image"))
        gt_boxes = batch.get("boxes", batch.get("gt_boxes"))
        gt_labels = batch.get("labels", batch.get("gt_labels"))
        gt_valid = batch.get("valid", batch.get("gt_valid"))
        if gt_valid is None:
            gt_valid = gt_labels > 0
        has_body = batch.get("has_body_gt", torch.ones((img_u8.shape[0],), dtype=torch.bool))
        has_head = batch.get("has_head_gt", torch.ones((img_u8.shape[0],), dtype=torch.bool))
        is_neg = batch.get("is_neg", gt_valid.sum(dim=1) == 0)
        res = {
            "img_u8": img_u8.to(device, non_blocking=True),
            "gt_boxes": gt_boxes.to(device, dtype=torch.float32, non_blocking=True),
            "gt_labels": gt_labels.to(device, dtype=torch.long, non_blocking=True),
            "gt_valid": gt_valid.to(device, dtype=torch.bool, non_blocking=True),
            "has_body_gt": has_body.to(device, dtype=torch.bool, non_blocking=True),
            "has_head_gt": has_head.to(device, dtype=torch.bool, non_blocking=True),
            "is_neg": is_neg.to(device, dtype=torch.bool, non_blocking=True),
        }
        # Preserve native Slot08GPUAugmentor fields (`boxes`, `labels`, `ignore_boxes`, `ignore_kinds`, `orig_wh`)
        if "boxes" in batch:
            res["boxes"] = res["gt_boxes"]
        if "labels" in batch:
            res["labels"] = res["gt_labels"]
        if "ignore_boxes" in batch:
            res["ignore_boxes"] = batch["ignore_boxes"].to(device, dtype=torch.float32, non_blocking=True)
        if "ignore_kinds" in batch:
            res["ignore_kinds"] = batch["ignore_kinds"].to(device, dtype=torch.long, non_blocking=True)
        if "orig_wh" in batch:
            res["orig_wh"] = batch["orig_wh"].to(device, dtype=torch.float32, non_blocking=True)
        return res
    else:
        # Tuple convention: (img_u8, gt_boxes, gt_labels, gt_valid, has_body_gt, has_head_gt, is_neg)
        img_u8, gt_boxes, gt_labels = batch[0], batch[1], batch[2]
        gt_valid = batch[3] if len(batch) > 3 else (gt_labels > 0)
        has_body = batch[4] if len(batch) > 4 else torch.ones((img_u8.shape[0],), dtype=torch.bool)
        has_head = batch[5] if len(batch) > 5 else torch.ones((img_u8.shape[0],), dtype=torch.bool)
        is_neg = batch[6] if len(batch) > 6 else (gt_valid.sum(dim=1) == 0)
        return {
            "img_u8": img_u8.to(device, non_blocking=True),
            "gt_boxes": gt_boxes.to(device, dtype=torch.float32, non_blocking=True),
            "gt_labels": gt_labels.to(device, dtype=torch.long, non_blocking=True),
            "gt_valid": gt_valid.to(device, dtype=torch.bool, non_blocking=True),
            "has_body_gt": has_body.to(device, dtype=torch.bool, non_blocking=True),
            "has_head_gt": has_head.to(device, dtype=torch.bool, non_blocking=True),
            "is_neg": is_neg.to(device, dtype=torch.bool, non_blocking=True),
        }


def _adapt_aug_out(aug_out: dict[str, torch.Tensor], fallback: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    stu_01 = aug_out.get("student_01")
    if stu_01 is None and "student_u8" in aug_out:
        stu_01 = aug_out["student_u8"].float() / 255.0
    if stu_01 is None:
        stu_01 = fallback["img_u8"].float() / 255.0
    stu_hw = aug_out.get("student_x", aug_out.get("student_hw"))
    if stu_hw is None:
        stu_hw = to_hw_input_gpu(stu_01, is_u8=False)
    tea_norm = aug_out.get("teacher_x", aug_out.get("teacher_norm"))
    if tea_norm is None and "teacher_01" in aug_out:
        tea_norm = normalize_imagenet_gpu(aug_out["teacher_01"])
    elif tea_norm is None and "teacher_280" in aug_out:
        t = aug_out["teacher_280"].float()
        if t.max() > 1.5:
            t = t / 255.0
        tea_norm = normalize_imagenet_gpu(t)
    elif tea_norm is None:
        clean_01 = aug_out.get("clean_01", fallback["img_u8"].float() / 255.0)
        tea_norm = normalize_imagenet_gpu(F.interpolate(clean_01, size=(280, 280), mode="bilinear", align_corners=False))

    gt_boxes = aug_out.get("boxes_320", aug_out.get("gt_boxes", aug_out.get("boxes", fallback["gt_boxes"])))
    gt_labels = aug_out.get("labels", aug_out.get("gt_labels", fallback["gt_labels"])).long()
    gt_valid = aug_out.get("gt_valid", aug_out.get("valid"))
    if gt_valid is None:
        gt_valid = gt_labels > 0
    ign_b = aug_out.get("ignore_boxes_320", aug_out.get("ignore_boxes", fallback.get("ignore_boxes")))
    ign_k = aug_out.get("ignore_kinds", fallback.get("ignore_kinds"))
    has_body = aug_out.get("has_body_gt", fallback["has_body_gt"])
    has_head = aug_out.get("has_head_gt", fallback["has_head_gt"])
    is_neg = aug_out.get("is_neg", fallback["is_neg"])
    out_d = {
        "student_01": stu_01,
        "student_hw": stu_hw,
        "teacher_norm": tea_norm,
        "gt_boxes": gt_boxes.float(),
        "gt_labels": gt_labels,
        "gt_valid": gt_valid.bool(),
        "has_body_gt": has_body.bool(),
        "has_head_gt": has_head.bool(),
        "is_neg": is_neg.bool(),
    }
    if ign_b is not None:
        out_d["ignore_boxes"] = ign_b.float()
    if ign_k is not None:
        out_d["ignore_kinds"] = ign_k.long()
    return out_d


def _collate_det_padded(items: list[Any]) -> dict[str, torch.Tensor]:
    """Collate variable-length GT boxes into padded fixed-rank tensors."""
    bsz = len(items)
    imgs = []
    boxes_list = []
    labels_list = []
    has_body = []
    has_head = []
    is_neg = []
    for it in items:
        if isinstance(it, dict):
            imgs.append(it.get("img_u8", it.get("image")))
            b = torch.as_tensor(it.get("boxes", it.get("gt_boxes")), dtype=torch.float32).reshape(-1, 4)
            l = torch.as_tensor(it.get("labels", it.get("gt_labels")), dtype=torch.long).reshape(-1)
            hb = bool(it.get("has_body_gt", True))
            hh = bool(it.get("has_head_gt", True))
            ng = bool(it.get("is_neg", b.shape[0] == 0))
        else:
            imgs.append(it[0])
            b = torch.as_tensor(it[1], dtype=torch.float32).reshape(-1, 4)
            l = torch.as_tensor(it[2], dtype=torch.long).reshape(-1)
            hb = bool(it[3]) if len(it) > 3 else True
            hh = bool(it[4]) if len(it) > 4 else True
            ng = bool(it[5]) if len(it) > 5 else (b.shape[0] == 0)
        # Filter invalid/degenerate boxes
        if b.shape[0] > 0:
            keep = (l > 0) & ((b[:, 2] - b[:, 0]) >= 1.0) & ((b[:, 3] - b[:, 1]) >= 1.0)
            b, l = b[keep], l[keep]
        boxes_list.append(b)
        labels_list.append(l)
        has_body.append(hb)
        has_head.append(hh)
        is_neg.append(ng)
    g_max = max(1, max(int(b.shape[0]) for b in boxes_list))
    gt_boxes = torch.zeros((bsz, g_max, 4), dtype=torch.float32)
    gt_labels = torch.zeros((bsz, g_max), dtype=torch.long)
    gt_valid = torch.zeros((bsz, g_max), dtype=torch.bool)
    for i, (b, l) in enumerate(zip(boxes_list, labels_list)):
        n = int(b.shape[0])
        if n > 0:
            gt_boxes[i, :n] = b
            gt_labels[i, :n] = l
            gt_valid[i, :n] = True
    return {
        "img_u8": torch.stack(imgs, dim=0),
        "gt_boxes": gt_boxes,
        "gt_labels": gt_labels,
        "gt_valid": gt_valid,
        "has_body_gt": torch.tensor(has_body, dtype=torch.bool),
        "has_head_gt": torch.tensor(has_head, dtype=torch.bool),
        "is_neg": torch.tensor(is_neg, dtype=torch.bool),
    }


# ---------------------------------------------------------------------------
# Fast GPU Evaluation (Per-Class VOC AP@50, Recall, Median IoU, Hard-Twig FPR)
# ---------------------------------------------------------------------------


def _nms_single_class_torch(boxes: torch.Tensor, scores: torch.Tensor, iou_thr: float = 0.45, top_k: int = 50) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.zeros((0,), dtype=torch.long, device=boxes.device)
    if _tv_batched_nms is not None:
        return _tv_batched_nms(boxes, scores, torch.zeros_like(scores, dtype=torch.long), iou_thr)[:top_k]
    order = scores.argsort(descending=True)
    keep: list[int] = []
    while order.numel() > 0 and len(keep) < top_k:
        i = int(order[0].item())
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        ious = box_iou_xyxy_torch(boxes[i : i + 1], boxes[rest])[0]
        order = rest[ious <= iou_thr]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def _compute_voc_ap(scores: list[float], tps: list[int], n_gt: int) -> float:
    if n_gt <= 0 or not scores:
        return 0.0
    order = np.argsort(-np.asarray(scores, dtype=np.float64))
    tp_arr = np.asarray(tps, dtype=np.float64)[order]
    fp_arr = 1.0 - tp_arr
    tp_cum = np.cumsum(tp_arr)
    fp_cum = np.cumsum(fp_arr)
    rec = tp_cum / float(n_gt)
    prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
    # Continuous all-point VOC AP interpolation
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    for i in range(mpre.size - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    chg = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[chg + 1] - mrec[chg]) * mpre[chg + 1]))


@torch.no_grad()
def evaluate_det_gpu(
    model: nn.Module,
    val_loader: DataLoader,
    val_aug: Any | None,
    device: torch.device,
    geom: AnchorGeometry,
    *,
    stem_folded: bool = False,
    use_amp: bool = True,
    qat_sim_u8: bool = False,
    score_thresh_eval: float = 0.05,
    score_thresh_op: float = 0.35,
    obj_thresh_op: float = 0.50,
    nms_iou: float = 0.45,
    max_batches: int = 0,
) -> dict[str, Any]:
    """Fast GPU validation returning per-class AP@50, Recall@50, median IoU, and Hard-Twig FPR."""
    was_training = model.training
    model.eval()
    codec = geom.codec

    # Per-class accumulators for classes 1..4
    det_scores: dict[int, list[float]] = {c: [] for c in range(1, 5)}
    det_tps: dict[int, list[int]] = {c: [] for c in range(1, 5)}
    n_gt_cls: dict[int, int] = {c: 0 for c in range(1, 5)}
    op_tp_cls: dict[int, int] = {c: 0 for c in range(1, 5)}
    op_fp_cls: dict[int, int] = {c: 0 for c in range(1, 5)}
    op_ious: dict[int, list[float]] = {c: [] for c in range(1, 5)}

    neg_total = 0
    neg_fp_frames = 0
    neg_max_fg_list: list[float] = []
    neg_max_obj_list: list[float] = []

    for bi, raw_batch in enumerate(val_loader):
        if max_batches > 0 and bi >= max_batches:
            break
        fb = _adapt_batch_for_gpu(raw_batch, device)
        if val_aug is not None:
            batch = _adapt_aug_out(val_aug(fb), fb)
        else:
            batch = _adapt_aug_out({}, fb)

        x_in = batch["student_hw"] if stem_folded else normalize_imagenet_gpu(batch["student_01"])
        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            out = model.forward_train(x_in) if hasattr(model, "forward_train") else model(x_in)
        cls_f, box_f, obj_lf, _, _ = _unpack_model_train_outputs(out, codec)
        cls_f = cls_f.float()
        box_f = box_f.float()
        obj_p = torch.sigmoid(obj_lf.float())

        if qat_sim_u8:
            cls_f, box_f, obj_p = _ste_fake_quant_s08_outputs(cls_f, box_f, obj_p, codec)

        probs = F.softmax(cls_f, dim=-1)
        boxes = geom.decode_deltas_safe(box_f).clamp(0.0, float(codec.img_size))

        # Move entire batch detections + GT to CPU NumPy ONCE (eliminates ~900k CUDA .item() syncs!)
        gt_boxes_np = batch["gt_boxes"].cpu().numpy()
        gt_labels_np = batch["gt_labels"].cpu().numpy()
        gt_valid_np = batch["gt_valid"].cpu().numpy()
        hb_np = batch["has_body_gt"].cpu().numpy()
        hh_np = batch["has_head_gt"].cpu().numpy()
        is_neg_np = batch["is_neg"].cpu().numpy()

        bsz = probs.shape[0]
        # Compute per-image negative maxes in one batched GPU call
        neg_mfg_all = probs[:, :, 1:].amax(dim=(1, 2)).cpu().numpy()
        neg_mobj_all = obj_p.amax(dim=1).cpu().numpy()
        neg_hit_all = ((probs[:, :, 1:].amax(dim=-1) >= score_thresh_op) & (obj_p >= obj_thresh_op)).any(dim=1).cpu().numpy()

        # Pre-filter top-K candidates per (image, class) on GPU, then batched NMS + single .cpu().numpy()
        for i in range(bsz):
            if bool(is_neg_np[i]):
                neg_total += 1
                neg_max_fg_list.append(float(neg_mfg_all[i]))
                neg_max_obj_list.append(float(neg_mobj_all[i]))
                if bool(neg_hit_all[i]):
                    neg_fp_frames += 1

        # Batched per-class candidate collection -> GPU NMS -> NumPy matching
        # (Use top-160 per class per image above score_thresh_eval to stay ultra-fast even at epoch 0)
        for c in range(1, 5):
            is_head_c = c in (2, 4)
            is_body_c = c in (1, 3)
            sc_c = probs[:, :, c]  # (B, M)
            k_cand = min(160, sc_c.shape[1])
            top_sc, top_idx = torch.topk(sc_c, k=k_cand, dim=1)  # (B, k)
            valid_c = top_sc >= score_thresh_eval
            if not bool(valid_c.any().item()):
                for i in range(bsz):
                    n_gt_cls[c] += int((gt_valid_np[i] & (gt_labels_np[i] == c)).sum())
                continue

            idx_exp = top_idx[:, :, None].expand(-1, -1, 4)
            bx_c = torch.gather(boxes, 1, idx_exp)  # (B, k, 4)
            ob_c = torch.gather(obj_p, 1, top_idx)  # (B, k)

            if _tv_batched_nms is not None:
                b_ids, k_ids = torch.where(valid_c)
                flat_bx = bx_c[b_ids, k_ids]
                flat_sc = top_sc[b_ids, k_ids]
                flat_ob = ob_c[b_ids, k_ids]
                keep_f = _tv_batched_nms(flat_bx, flat_sc, b_ids, nms_iou)
                kb_np = b_ids[keep_f].cpu().numpy()
                kbx_np = flat_bx[keep_f].cpu().numpy()
                ksc_np = flat_sc[keep_f].cpu().numpy()
                kob_np = flat_ob[keep_f].cpu().numpy()
                per_img_dets: list[list[int]] = [[] for _ in range(bsz)]
                for pos_j, bi_val in enumerate(kb_np):
                    if len(per_img_dets[int(bi_val)]) < 50:
                        per_img_dets[int(bi_val)].append(pos_j)
            else:
                per_img_dets = [[] for _ in range(bsz)]
                kbx_list, ksc_list, kob_list = [], [], []
                for i in range(bsz):
                    vm = valid_c[i]
                    if not bool(vm.any().item()):
                        continue
                    bi_bx, bi_sc, bi_ob = bx_c[i][vm], top_sc[i][vm], ob_c[i][vm]
                    kp = _nms_single_class_torch(bi_bx, bi_sc, iou_thr=nms_iou, top_k=50)
                    base_j = len(ksc_list)
                    kbx_list.extend(bi_bx[kp].cpu().numpy().tolist())
                    ksc_list.extend(bi_sc[kp].cpu().numpy().tolist())
                    kob_list.extend(bi_ob[kp].cpu().numpy().tolist())
                    per_img_dets[i] = list(range(base_j, len(ksc_list)))
                kbx_np = np.asarray(kbx_list, dtype=np.float32) if kbx_list else np.zeros((0, 4), dtype=np.float32)
                ksc_np = np.asarray(ksc_list, dtype=np.float32)
                kob_np = np.asarray(kob_list, dtype=np.float32)

            for i in range(bsz):
                gv_i = gt_valid_np[i]
                gb_i = gt_boxes_np[i][gv_i]
                gl_i = gt_labels_np[i][gv_i]
                has_b = bool(hb_np[i])
                has_h = bool(hh_np[i])
                body_gt_i = gb_i[(gl_i == 1) | (gl_i == 3)]
                gt_c = gb_i[gl_i == c]
                n_gc = int(gt_c.shape[0])
                n_gt_cls[c] += n_gc
                det_idxs = per_img_dets[i]
                if not det_idxs:
                    continue
                matched = np.zeros((n_gc,), dtype=bool)
                for pos_j in det_idxs:
                    sc_j = float(ksc_np[pos_j])
                    ob_j = float(kob_np[pos_j])
                    is_op = (sc_j >= score_thresh_op) and (ob_j >= obj_thresh_op)
                    bx_j = kbx_np[pos_j]
                    if n_gc > 0:
                        ix0 = np.maximum(bx_j[0], gt_c[:, 0])
                        iy0 = np.maximum(bx_j[1], gt_c[:, 1])
                        ix1 = np.minimum(bx_j[2], gt_c[:, 2])
                        iy1 = np.minimum(bx_j[3], gt_c[:, 3])
                        inter = np.maximum(0.0, ix1 - ix0) * np.maximum(0.0, iy1 - iy0)
                        ba = max(0.0, bx_j[2] - bx_j[0]) * max(0.0, bx_j[3] - bx_j[1])
                        ga = np.maximum(0.0, gt_c[:, 2] - gt_c[:, 0]) * np.maximum(0.0, gt_c[:, 3] - gt_c[:, 1])
                        ious = inter / (ba + ga - inter + 1e-9)
                        best_k = int(ious.argmax())
                        best_iou = float(ious[best_k])
                        if best_iou >= 0.50 and not matched[best_k]:
                            matched[best_k] = True
                            det_scores[c].append(sc_j)
                            det_tps[c].append(1)
                            if is_op:
                                op_tp_cls[c] += 1
                                op_ious[c].append(best_iou)
                            continue
                    ignore_fp = False
                    if is_body_c and not has_b:
                        ignore_fp = True
                    elif is_head_c and not has_h and body_gt_i.shape[0] > 0:
                        cx_j = 0.5 * (bx_j[0] + bx_j[2])
                        cy_j = 0.5 * (bx_j[1] + bx_j[3])
                        inside = (
                            (cx_j >= body_gt_i[:, 0] - 8.0)
                            & (cx_j <= body_gt_i[:, 2] + 8.0)
                            & (cy_j >= body_gt_i[:, 1] - 8.0)
                            & (cy_j <= body_gt_i[:, 3] + 8.0)
                        )
                        if bool(inside.any()):
                            ignore_fp = True
                    if not ignore_fp:
                        det_scores[c].append(sc_j)
                        det_tps[c].append(0)
                        if is_op:
                            op_fp_cls[c] += 1

    per_cls: dict[str, dict[str, float]] = {}
    ap_vals: list[float] = []
    rec_vals: list[float] = []
    for c in range(1, 5):
        nm = CLASS_NAMES_S08[c]
        ap50 = _compute_voc_ap(det_scores[c], det_tps[c], n_gt_cls[c]) * 100.0
        rec = (100.0 * op_tp_cls[c] / n_gt_cls[c]) if n_gt_cls[c] > 0 else 0.0
        prec = (100.0 * op_tp_cls[c] / max(1, op_tp_cls[c] + op_fp_cls[c])) if (op_tp_cls[c] + op_fp_cls[c]) > 0 else 0.0
        med_iou = float(np.median(op_ious[c])) if op_ious[c] else 0.0
        per_cls[nm] = {
            "n_gt": n_gt_cls[c],
            "ap50": round(ap50, 2),
            "recall": round(rec, 2),
            "precision": round(prec, 2),
            "med_iou": round(med_iou, 4),
        }
        if n_gt_cls[c] > 0:
            ap_vals.append(ap50)
            rec_vals.append(rec)

    mAP50 = float(np.mean(ap_vals)) if ap_vals else 0.0
    mRec = float(np.mean(rec_vals)) if rec_vals else 0.0
    neg_fpr = (100.0 * neg_fp_frames / neg_total) if neg_total > 0 else 0.0
    neg_fg_max = float(np.max(neg_max_fg_list)) if neg_max_fg_list else 0.0
    neg_fg_med = float(np.median(neg_max_fg_list)) if neg_max_fg_list else 0.0
    neg_obj_max = float(np.max(neg_max_obj_list)) if neg_max_obj_list else 0.0
    neg_obj_med = float(np.median(neg_max_obj_list)) if neg_max_obj_list else 0.0
    # Composite selection score: reward mAP50 + recall, strongly penalize hard-twig FPR
    score = mAP50 + 0.15 * mRec - 0.60 * neg_fpr

    if was_training:
        model.train()
    return {
        "mAP50": round(mAP50, 2),
        "mRecall": round(mRec, 2),
        "per_class": per_cls,
        "neg_total": neg_total,
        "neg_fpr": round(neg_fpr, 2),
        "neg_fg_med": round(neg_fg_med, 4),
        "neg_fg_max": round(neg_fg_max, 4),
        "neg_obj_med": round(neg_obj_med, 4),
        "neg_obj_max": round(neg_obj_max, 4),
        "score": round(score, 3),
    }


# ---------------------------------------------------------------------------
# OHEM Hard-Twig Mining Helper (for Tail Folded-Graph QAT)
# ---------------------------------------------------------------------------


@torch.no_grad()
def mine_hard_twig_weights(
    model: nn.Module,
    train_ds: Dataset,
    device: torch.device,
    geom: AnchorGeometry,
    *,
    stem_folded: bool = True,
    max_scan: int = 6000,
    oversample_boost: float = 3.0,
) -> dict[str, Any]:
    """Score train-split empty hard-twig frames and compute per-sample OHEM weights."""
    is_neg_arr = np.asarray(getattr(train_ds, "is_neg", np.zeros((len(train_ds),))), dtype=np.int64)
    neg_indices = np.where(is_neg_arr > 0)[0]
    if neg_indices.size == 0:
        return {"scanned": 0, "hard_count": 0, "weights": None}
    if neg_indices.size > max_scan:
        rng = np.random.default_rng(42)
        neg_indices = rng.choice(neg_indices, size=max_scan, replace=False)

    was_training = model.training
    model.eval()
    codec = geom.codec
    peak_scores = np.zeros((neg_indices.size,), dtype=np.float32)

    sub_bs = 64
    for i0 in range(0, neg_indices.size, sub_bs):
        chunk = neg_indices[i0 : i0 + sub_bs]
        imgs = []
        for gi in chunk:
            it = train_ds[int(gi)]
            im = it["img_u8"] if isinstance(it, dict) else it[0]
            imgs.append(im)
        x_u8 = torch.stack(imgs, dim=0).to(device, non_blocking=True)
        if x_u8.shape[-1] != SLOT08_IMG_SIZE or x_u8.shape[-2] != SLOT08_IMG_SIZE:
            x_u8 = F.interpolate(x_u8.float(), size=(SLOT08_IMG_SIZE, SLOT08_IMG_SIZE), mode="bilinear", align_corners=False)
        x_in = to_hw_input_gpu(x_u8, is_u8=True) if stem_folded else normalize_imagenet_gpu(x_u8.float() / 255.0)
        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            out = model.forward_train(x_in)
        cls_f, _, obj_lf, _, _ = _unpack_model_train_outputs(out, codec)
        p_fg = F.softmax(cls_f.float(), dim=-1)[..., 1:].amax(dim=(-1, -2))
        p_obj = torch.sigmoid(obj_lf.float()).amax(dim=-1)
        pk = torch.maximum(p_fg, p_obj).cpu().numpy()
        peak_scores[i0 : i0 + len(chunk)] = pk

    if was_training:
        model.train()

    hard_mask = peak_scores >= 0.15
    top_thr = float(np.quantile(peak_scores, 0.80))
    hard_mask = hard_mask | (peak_scores >= max(0.08, top_thr))
    weights = np.ones((len(train_ds),), dtype=np.float64)
    for idx_l, gi in enumerate(neg_indices):
        if hard_mask[idx_l]:
            weights[int(gi)] = float(oversample_boost)
    return {
        "scanned": int(neg_indices.size),
        "hard_count": int(hard_mask.sum()),
        "p90_peak": round(float(np.quantile(peak_scores, 0.90)), 4),
        "max_peak": round(float(peak_scores.max()), 4),
        "weights": weights,
    }


# ---------------------------------------------------------------------------
# Synthetic Smoke Dataset (Tests Full Pipeline Before/Without dataset_det.py)
# ---------------------------------------------------------------------------


class SmokeDetDataset(Dataset):
    """Lightweight synthetic 320x320 RGB detector smoke dataset with partial-label & hard-twig flags."""

    def __init__(self, length: int = 32, seed: int = 123):
        self.length = length
        self.rng = np.random.default_rng(seed)
        self.is_neg = np.array([1 if (i % 5 == 0) else 0 for i in range(length)], dtype=np.int64)
        self.items: list[dict[str, Any]] = []
        for i in range(length):
            img = self.rng.integers(30, 120, size=(3, 320, 320), dtype=np.uint8)
            if self.is_neg[i] == 1:
                # Draw fake twigs (diagonal dark lines)
                for _ in range(4):
                    y0 = int(self.rng.integers(0, 320))
                    img[:, max(0, y0 - 2) : min(320, y0 + 2), :] = 45
                self.items.append(
                    {
                        "img_u8": torch.from_numpy(img),
                        "boxes": np.zeros((0, 4), dtype=np.float32),
                        "labels": np.zeros((0,), dtype=np.int64),
                        "has_body_gt": True,
                        "has_head_gt": True,
                        "is_neg": True,
                    }
                )
            else:
                mode = i % 3
                bx = float(self.rng.uniform(40, 140))
                by = float(self.rng.uniform(40, 140))
                bw = float(self.rng.uniform(80, 140))
                bh = float(self.rng.uniform(80, 140))
                is_bird = (i % 2 == 0)
                body_c = 1 if is_bird else 3
                head_c = 2 if is_bird else 4
                color = np.array([220, 80, 60] if is_bird else [60, 190, 220], dtype=np.uint8).reshape(3, 1, 1)
                img[:, int(by) : int(by + bh), int(bx) : int(bx + bw)] = color
                hx0, hy0 = bx + 0.1 * bw, by + 0.05 * bh
                hx1, hy1 = bx + 0.45 * bw, by + 0.40 * bh
                img[:, int(hy0) : int(hy1), int(hx0) : int(hx1)] = np.array([250, 230, 80], dtype=np.uint8).reshape(3, 1, 1)
                if mode == 0:
                    boxes = np.array([[bx, by, bx + bw, by + bh], [hx0, hy0, hx1, hy1]], dtype=np.float32)
                    labels = np.array([body_c, head_c], dtype=np.int64)
                    hb, hh = True, True
                elif mode == 1:  # COCO body-only
                    boxes = np.array([[bx, by, bx + bw, by + bh]], dtype=np.float32)
                    labels = np.array([body_c], dtype=np.int64)
                    hb, hh = True, False
                else:  # CAT head-only
                    boxes = np.array([[hx0, hy0, hx1, hy1]], dtype=np.float32)
                    labels = np.array([head_c], dtype=np.int64)
                    hb, hh = False, True
                self.items.append(
                    {
                        "img_u8": torch.from_numpy(img),
                        "boxes": boxes,
                        "labels": labels,
                        "has_body_gt": hb,
                        "has_head_gt": hh,
                        "is_neg": False,
                    }
                )

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


# ---------------------------------------------------------------------------
# Checkpoint, Calibration & Export Helpers
# ---------------------------------------------------------------------------


def save_ckpt(
    path: Path,
    model: nn.Module,
    *,
    stage: str,
    epoch: int,
    stem_folded: bool,
    metrics: dict[str, Any],
    cfg: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_cfg": cfg,
            "stage": stage,
            "epoch": epoch,
            "stem_folded": stem_folded,
            "metrics": metrics,
        },
        path,
    )


def _build_model_from_module(use_dino_proj: bool, use_fg_aux: bool = True) -> nn.Module:
    from wildlife_af import model_det as md

    for fn_name in ("build_det_v5", "build_smoke_det_v5", "FurNetWildDetv5"):
        if hasattr(md, fn_name):
            fn = getattr(md, fn_name)
            try:
                return fn(use_dino_proj=use_dino_proj, dino_dim=1024, use_fg_aux=use_fg_aux)
            except TypeError:
                return fn(use_dino_proj=use_dino_proj, use_fg_aux=use_fg_aux)
    raise RuntimeError("Could not find model builder in wildlife_af.model_det")


def _load_dataset_module():
    try:
        from wildlife_af import dataset_det as dd

        return dd
    except ImportError:
        return None


def _build_calib_batches(
    val_loader: DataLoader,
    val_aug: Any | None,
    device: torch.device,
    *,
    num_samples: int = 128,
    batch_size: int = 8,
) -> list[torch.Tensor]:
    """Collect balanced `320x320` x_hw calibration batches (birds + mammals + hard twigs)."""
    pos_imgs: list[torch.Tensor] = []
    neg_imgs: list[torch.Tensor] = []
    for raw_batch in val_loader:
        fb = _adapt_batch_for_gpu(raw_batch, device)
        batch = _adapt_aug_out(val_aug(fb), fb) if val_aug is not None else _adapt_aug_out({}, fb)
        hw = batch["student_hw"].detach().cpu().float()
        is_n = batch["is_neg"].detach().cpu().numpy()
        for i in range(hw.shape[0]):
            if is_n[i]:
                neg_imgs.append(hw[i])
            else:
                pos_imgs.append(hw[i])
        if len(pos_imgs) >= 96 and len(neg_imgs) >= 32:
            break
    n_neg = min(32, len(neg_imgs))
    n_pos = min(num_samples - n_neg, len(pos_imgs))
    picked = pos_imgs[:n_pos] + neg_imgs[:n_neg]
    if len(picked) < num_samples:
        rem = pos_imgs[n_pos:] + neg_imgs[n_neg:]
        picked.extend(rem[: num_samples - len(picked)])
    merged = torch.stack(picked[:num_samples], dim=0)
    g = torch.Generator().manual_seed(42)
    merged = merged[torch.randperm(merged.shape[0], generator=g)]
    return [merged[i : i + batch_size] for i in range(0, merged.shape[0], batch_size)]


def _select_det_parity_u8(
    val_loader: DataLoader,
    val_aug: Any | None,
    device: torch.device,
    count: int = 8,
) -> list[np.ndarray]:
    """Select `count` diverse real 320x320 NCHW uint8 stimuli (positives + hard-twig negatives)."""
    pos_u8: list[np.ndarray] = []
    neg_u8: list[np.ndarray] = []
    for raw_batch in val_loader:
        fb = _adapt_batch_for_gpu(raw_batch, device)
        batch = _adapt_aug_out(val_aug(fb), fb) if val_aug is not None else _adapt_aug_out({}, fb)
        u8 = torch.clamp(torch.round(batch["student_01"] * 255.0), 0.0, 255.0).to(torch.uint8).cpu().numpy()
        is_n = batch["is_neg"].cpu().numpy()
        for i in range(u8.shape[0]):
            if is_n[i] and len(neg_u8) < max(2, count // 4):
                neg_u8.append(u8[i].copy())
            elif (not is_n[i]) and len(pos_u8) < count:
                pos_u8.append(u8[i].copy())
        if len(pos_u8) >= count and len(neg_u8) >= max(2, count // 4):
            break
    n_neg = min(max(2, count // 4), len(neg_u8))
    return (pos_u8[: count - n_neg] + neg_u8[:n_neg])[:count]


def verify_and_export_det08(
    model_folded: nn.Module,
    calib_batches: list[torch.Tensor],
    parity_u8: list[np.ndarray],
    *,
    nb_path: Path,
    dag_path: Path,
    stock_nab_path: Path,
    shards: int = 4,
) -> dict[str, Any]:
    """Export folded FurNetWildDetv5 -> TVX1 -> NBG, validate contract & parity across all 21 outputs."""
    from wildlife_af import export_det08 as ed
    from wildlife_af.export_quant import QTYPE_PER_CH, simulate_tvx1_wildlife_reference

    model_cpu = copy.deepcopy(model_folded).cpu().eval()
    if hasattr(model_cpu, "strip_training_heads"):
        model_cpu.strip_training_heads()

    dag, calib_stats, compile_log = ed.export_det_to_nbg(
        model_cpu,
        nb_path,
        calib_batches,
        slot_spec=SLOT08_SPEC,
        save_dag=dag_path,
        weight_qtype="per_channel",
        deconv_weight_qtype="auto_per_channel",
        per_ch_bias_qtype=QTYPE_PER_CH,
        use_mse_calib=True,
        validate=True,
    )
    t_names = [t["name"] for t in dag.tensors]
    assert not any("dino" in nm for nm in t_names), "dino_proj leaked into TVX1!"
    assert not any("fg_aux" in nm for nm in t_names), "fg_aux leaked into TVX1!"

    nb_bytes = nb_path.read_bytes()
    stock_parsed = parse_nab(stock_nab_path.read_bytes())
    stock_by_id = {e["model_id"]: e for e in stock_parsed["entries"]}
    cand_vpmn = parse_vpmn_info(nb_bytes)
    validate_replacement_contract(8, stock_by_id[8]["vpmn"], cand_vpmn)
    assert cand_vpmn["hw_target"] == 0xD4
    assert cand_vpmn["core_count"] == 1
    assert cand_vpmn["pool_size"] == 0, f"pool_size must be 0x0, got {cand_vpmn['pool_size']:#x}"
    assert cand_vpmn["axi_sram_size"] <= 0x100000
    assert cand_vpmn["vip_sram_size"] <= 0x200000
    assert len(nb_bytes) <= SLOT08_SPEC.stock_vpmn_size, f"nb size {len(nb_bytes)} > {SLOT08_SPEC.stock_vpmn_size}"

    out_shapes = SLOT08_SPEC.output_shapes_nchw
    hw_outs = ed.run_nbg_batch_wsl(nb_path, parity_u8, out_shapes, shards=shards, tag="p5_s08_parity")
    ref_outs = [simulate_tvx1_wildlife_reference(dag, [arr]) for arr in parity_u8]
    parity: list[dict[str, Any]] = []
    min_le2 = 100.0
    for k, tc in enumerate(SLOT08_SPEC.out_tensors):
        diffs = [np.abs(h[k].astype(np.int32) - r[k].astype(np.int32)).ravel() for h, r in zip(hw_outs, ref_outs)]
        all_d = np.concatenate(diffs)
        pct_le2 = float((all_d <= 2).mean() * 100.0)
        min_le2 = min(min_le2, pct_le2)
        entry = {
            "index": k,
            "name": tc.name,
            "total_elems": int(all_d.size),
            "max_abs_diff": int(all_d.max()),
            "pct_le_2lsb": round(pct_le2, 4),
            "pct_le_1lsb": round(float((all_d <= 1).mean() * 100.0), 4),
            "pct_exact": round(float((all_d == 0).mean() * 100.0), 4),
        }
        parity.append(entry)
        print(
            f"[parity] OUT[{k:02d}] {tc.name}: max={entry['max_abs_diff']} LSB | "
            f"<=2 LSB: {entry['pct_le_2lsb']:.3f}% | exact: {entry['pct_exact']:.3f}%"
        )

    mse_imp = sum(1 for st in calib_stats.values() if st.get("best_mse", 1.0) < st.get("naive_mse", 0.0))
    return {
        "nb_path": str(nb_path),
        "dag_path": str(dag_path),
        "nb_size_bytes": len(nb_bytes),
        "nb_sha256": sha256_bytes(nb_bytes),
        "stock_nb_size_bytes": SLOT08_SPEC.stock_vpmn_size,
        "vpmn": cand_vpmn,
        "mse_layers_improved": mse_imp,
        "mse_layers_total": len(calib_stats),
        "min_pct_le_2lsb": round(min_le2, 4),
        "parity": parity,
        "compile_log_tail": compile_log.strip().splitlines()[-5:],
    }


# ---------------------------------------------------------------------------
# DataLoader Factory
# ---------------------------------------------------------------------------


def _make_det_loaders(
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[DataLoader, DataLoader, Any, Any, Dataset, dict[str, Any]]:
    if args.smoke:
        tr_ds = SmokeDetDataset(length=64, seed=args.seed)
        va_ds = SmokeDetDataset(length=16, seed=args.seed + 7)
        tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=_collate_det_padded)
        va_loader = DataLoader(va_ds, batch_size=min(16, len(va_ds)), shuffle=False, num_workers=0, collate_fn=_collate_det_padded)
        return tr_loader, va_loader, None, None, tr_ds, {"mode": "smoke", "train_len": len(tr_ds), "val_len": len(va_ds)}

    dd = _load_dataset_module()
    if dd is None:
        raise RuntimeError("wildlife_af.dataset_det not found yet; wait for @p5-det-architect or pass --smoke.")

    m_tr = Path(args.manifest_train)
    m_va = Path(args.manifest_val)
    twig_dir = Path(args.twig_dir)
    tr_ds = dd.Slot08Dataset(m_tr)
    va_ds = dd.Slot08Dataset(m_va)
    collate_fn = getattr(dd, "collate_slot08", _collate_det_padded)

    sampler = None
    shuffle = True
    if args.balance_sources and hasattr(tr_ds, "make_balanced_sampler"):
        src_fracs = {
            "nabirds": 0.25,
            "cub": 0.10,
            "ap10k": 0.21,
            "cat_dataset": 0.08,
            "coco_wild": 0.22,
            "coco_hard_neg": args.neg_fraction,
        }
        if hasattr(tr_ds, "sources"):
            avail = set(tr_ds.sources)
            src_fracs = {k: v for k, v in src_fracs.items() if k in avail}
        if src_fracs:
            s_tot = sum(src_fracs.values())
            src_fracs = {k: v / s_tot for k, v in src_fracs.items()}
            n_ep = args.epoch_samples if args.epoch_samples > 0 else len(tr_ds)
            sampler = tr_ds.make_balanced_sampler(source_fractions=src_fracs, num_samples=n_ep)
            shuffle = False
            print(f"[data] Balanced sampler n_ep={n_ep} (raw={len(tr_ds)}) fracs={ {k: round(v,3) for k,v in src_fracs.items()} }")

    num_w = args.num_workers
    tr_loader = DataLoader(
        tr_ds,
        batch_size=args.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_w,
        pin_memory=True,
        persistent_workers=(num_w > 0),
        drop_last=True,
    )
    va_loader = DataLoader(
        va_ds,
        batch_size=min(64, args.batch_size),
        shuffle=False,
        num_workers=max(1, num_w // 2) if num_w > 0 else 0,
        pin_memory=True,
        persistent_workers=(num_w > 0),
    )

    tr_aug = None
    va_aug = None
    if hasattr(dd, "Slot08GPUAugmentor"):
        try:
            tr_aug = dd.Slot08GPUAugmentor(patch_dir=twig_dir, device=device, twig_prob=args.twig_prob, training=True)
            va_aug = dd.Slot08GPUAugmentor(patch_dir=twig_dir, device=device, twig_prob=0.0, training=False)
        except TypeError:
            tr_aug = dd.Slot08GPUAugmentor(twig_dir=twig_dir, device=device, twig_prob=args.twig_prob, training=True)
            va_aug = dd.Slot08GPUAugmentor(twig_dir=twig_dir, device=device, twig_prob=0.0, training=False)

    return tr_loader, va_loader, tr_aug, va_aug, tr_ds, {"mode": "real", "train_len": len(tr_ds), "val_len": len(va_ds)}


# ---------------------------------------------------------------------------
# Standalone Unit Test (TAL + Partial-Label Mask + GIoU + DINO 280x280)
# ---------------------------------------------------------------------------


def run_unit_test(device_str: str = "cuda:0") -> int:
    """Fast unit self-test verifying TAL, partial-label masking, GIoU, neg_peak, and DINOv2 280x280."""
    dev = torch.device(device_str if torch.cuda.is_available() else "cpu")
    codec = Slot08AnchorCodec()
    geom = AnchorGeometry(codec, dev)

    bsz, g_max, m = 4, 3, SLOT08_TOTAL_ANCHORS
    cls_flat = torch.randn((bsz, m, 5), device=dev, requires_grad=True)
    box_flat = (torch.randn((bsz, m, 4), device=dev) * 0.2).requires_grad_(True)
    obj_logits = torch.randn((bsz, m), device=dev, requires_grad=True)
    fg_logits = torch.randn((bsz, 1, 40, 40), device=dev, requires_grad=True)
    dino_feat = torch.randn((bsz, 1024, 20, 20), device=dev, requires_grad=True)
    teacher_dino = torch.randn((bsz, 1024, 20, 20), device=dev)

    # b=0: full CUB (body+head), b=1: COCO body-only, b=2: CAT head-only, b=3: hard-twig empty
    gt_boxes = torch.zeros((bsz, g_max, 4), device=dev)
    gt_labels = torch.zeros((bsz, g_max), dtype=torch.long, device=dev)
    gt_valid = torch.zeros((bsz, g_max), dtype=torch.bool, device=dev)
    gt_boxes[0, 0] = torch.tensor([60.0, 50.0, 210.0, 220.0])
    gt_labels[0, 0] = 1
    gt_boxes[0, 1] = torch.tensor([90.0, 55.0, 145.0, 105.0])
    gt_labels[0, 1] = 2
    gt_valid[0, :2] = True

    gt_boxes[1, 0] = torch.tensor([80.0, 60.0, 250.0, 260.0])
    gt_labels[1, 0] = 3
    gt_valid[1, 0] = True

    gt_boxes[2, 0] = torch.tensor([110.0, 70.0, 180.0, 140.0])
    gt_labels[2, 0] = 4
    gt_valid[2, 0] = True

    has_body = torch.tensor([True, True, False, True], device=dev)
    has_head = torch.tensor([True, False, True, True], device=dev)
    is_neg = torch.tensor([False, False, False, True], device=dev)

    with torch.no_grad():
        probs = F.softmax(cls_flat, dim=-1)
        pboxes = geom.decode_deltas_safe(box_flat)
        asn = tal_assign_and_build_masks(probs, pboxes, gt_boxes, gt_labels, gt_valid, has_body, has_head, geom)
        nm = asn["neg_mode"].cpu().numpy()
        assert (nm[0] == 1).any() and (nm[0] == 0).any(), "CUB should have pos and full neg"
        assert (nm[1] == 2).any(), "COCO body-only should produce HEAD_IGNORE anchors inside body box!"
        assert (nm[2] == 3).all() or ((nm[2] == 3).any() and (nm[2] == 0).any()), "CAT head-only should mask unmatched anchors as BODY_IGNORE!"
        assert (nm[3] == 1).all(), "Empty hard-twig must have all anchors as full neg"

    keep_m = (torch.rand((bsz, 1, 20, 20), device=dev) >= 0.35).float()
    loss, met = compute_det_v5_losses(
        cls_flat,
        box_flat,
        obj_logits,
        fg_logits=fg_logits,
        dino_feat=dino_feat,
        gt_boxes=gt_boxes,
        gt_labels=gt_labels,
        gt_valid=gt_valid,
        has_body_gt=has_body,
        has_head_gt=has_head,
        is_neg=is_neg,
        geom=geom,
        teacher_dino=teacher_dino,
        mgd_keep_mask=keep_m,
        qat_fake_quant_heads=True,
    )
    loss.backward()
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    assert cls_flat.grad is not None and torch.isfinite(cls_flat.grad).all()
    assert box_flat.grad is not None and torch.isfinite(box_flat.grad).all()
    assert obj_logits.grad is not None and torch.isfinite(obj_logits.grad).all()

    # Check DINOv2-Large local weights at 280x280 -> (2, 1024, 20, 20)
    dino_p = REPO_ROOT / "work" / "phase3" / "train_run" / "dinov2_vitl14_pretrain.pth"
    dino_ok = False
    if dino_p.is_file() and torch.cuda.is_available():
        t_dev = torch.device("cuda:1" if torch.cuda.device_count() >= 2 else dev)
        teacher = FrozenDinoV2Teacher(t_dev, weights_path=str(dino_p))
        dummy = torch.randn((2, 3, 280, 280), device=t_dev)
        fmap = teacher.extract_patch_tokens_local(dummy)
        assert tuple(fmap.shape) == (2, 1024, 20, 20), f"Unexpected DINO shape: {fmap.shape}"
        assert torch.isfinite(fmap).all()
        dino_ok = True
        del teacher, fmap, dummy
        torch.cuda.empty_cache()

    # Check real FurNetWildDetv5 forward/backward initial loss magnitude & MGD hook
    real_m = _build_model_from_module(use_dino_proj=True, use_fg_aux=True).to(dev)
    mgd_ctx = _DinoMgdContext(real_m)
    mgd_ctx.active = True
    mgd_ctx.mask_ratio = 0.35
    x_dummy = torch.randn((bsz, 3, 320, 320), device=dev)
    raw_o = real_m.forward_train(x_dummy)
    cf, bf, olf, fgl, df = _unpack_model_train_outputs(raw_o, codec)
    assert tuple(cf.shape) == (bsz, 12810, 5)
    assert tuple(bf.shape) == (bsz, 12810, 4)
    assert tuple(olf.shape) == (bsz, 12810)
    assert df is not None and tuple(df.shape) == (bsz, 1024, 20, 20)
    assert fgl is not None and tuple(fgl.shape) == (bsz, 1, 40, 40)
    l_real, met_real = compute_det_v5_losses(
        cf, bf, olf,
        fg_logits=fgl, dino_feat=df,
        gt_boxes=gt_boxes, gt_labels=gt_labels, gt_valid=gt_valid,
        has_body_gt=has_body, has_head_gt=has_head, is_neg=is_neg,
        geom=geom, teacher_dino=teacher_dino, mgd_keep_mask=mgd_ctx.keep_mask,
        anchor_warmup=True,
    )
    l_real.backward()
    assert torch.isfinite(l_real), f"Real model non-finite loss: {l_real}"
    mgd_ctx.remove()
    del real_m, raw_o, cf, bf, olf, fgl, df, l_real

    print(
        f"[self-test] PASS! neg_mode counts: b0_pos={(nm[0]==0).sum()}, b1_head_ign={(nm[1]==2).sum()}, "
        f"b2_body_ign={(nm[2]==3).sum()}, b3_full_neg={(nm[3]==1).sum()} | "
        f"init_real_loss={met_real['loss']:.3f} (cls={met_real['cls']:.3f} giou={met_real['giou']:.3f} "
        f"obj={met_real['obj']:.3f} negPk={met_real['neg_peak']:.3f} dino={met_real['dino_cos']:.3f}) | "
        f"dino_280_ok={dino_ok}"
    )
    return 0


# ---------------------------------------------------------------------------
# Main Dual-2080 Ti Training Pipeline
# ---------------------------------------------------------------------------


def train_main(args: argparse.Namespace) -> int:
    if args.self_test:
        return run_unit_test(args.device)

    seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    out_dir = Path(args.run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    codec = Slot08AnchorCodec()

    dev_student = torch.device(args.device if torch.cuda.is_available() else "cpu")
    use_dino = not args.no_dino
    if use_dino and torch.cuda.device_count() >= 2:
        dev_teacher = torch.device(args.teacher_device)
    else:
        dev_teacher = dev_student
    use_amp = dev_student.type == "cuda"
    geom = AnchorGeometry(codec, dev_student)

    print(f"[init] student={dev_student} teacher={dev_teacher if use_dino else 'disabled'} amp={use_amp} bs={args.batch_size}")

    teacher: FrozenDinoV2Teacher | None = None
    if use_dino:
        t0 = time.time()
        teacher = FrozenDinoV2Teacher(dev_teacher, model_name="dinov2_vitl14", weights_path=args.dino_weights)
        print(f"[dino] Loaded frozen FP16 dinov2_vitl14 on {dev_teacher} (280x280->20x20x1024) in {time.time() - t0:.1f}s")

    tr_loader, va_loader, tr_aug, va_aug, tr_ds, data_info = _make_det_loaders(args, dev_student)
    print(f"[data] {data_info}")

    model = _build_model_from_module(use_dino_proj=use_dino, use_fg_aux=True).to(dev_student)
    model_cfg = model.config_dict() if hasattr(model, "config_dict") else {}
    ema = ModelEMA(model, decay=args.ema_decay)
    stem_folded = False

    history: list[dict[str, Any]] = []
    best_score = -1e9
    best_mb_ckpt = out_dir / "best_multibranch_ema.pt"

    start_epoch = 0
    if args.resume_mb and Path(args.resume_mb).is_file():
        ck = torch.load(args.resume_mb, map_location=dev_student, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        ema.ema.load_state_dict(ck["state_dict"])
        stem_folded = bool(ck.get("stem_folded", False))
        start_epoch = int(ck.get("epoch", 0))
        best_score = float(ck.get("metrics", {}).get("score", -1e9))
        print(f"[resume] Loaded {args.resume_mb} ep={start_epoch} stem_folded={stem_folded} score={best_score:.2f}")

    # ------------------------------------------------------------------
    # Stage 1: Multi-Branch QARepDBB Training + Cross-Occlusion DINOv2 MGD
    # ------------------------------------------------------------------
    if not args.qat_only and args.epochs > 0:
        mgd_ctx = _DinoMgdContext(model)
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        steps_per_ep = max(1, len(tr_loader))
        total_steps = args.epochs * steps_per_ep
        warmup_steps = min(total_steps // 4, max(1, int(args.warmup_epochs * steps_per_ep)))
        global_step = start_epoch * steps_per_ep

        for ep in range(start_epoch, args.epochs):
            t_ep = time.time()
            model.train()
            sums: dict[str, float] = {}
            n_it = 0
            n_imgs = 0
            use_warmup_assign = ep < 2

            for raw_batch in tr_loader:
                fb = _adapt_batch_for_gpu(raw_batch, dev_student)
                batch = _adapt_aug_out(tr_aug(fb), fb) if tr_aug is not None else _adapt_aug_out({}, fb)
                x_in = normalize_imagenet_gpu(batch["student_01"])

                lr_cur = cosine_warmup_lr(global_step, total_steps, warmup_steps, args.lr, args.min_lr)
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur

                use_dino_step = (
                    teacher is not None
                    and (args.dino_until_epoch <= 0 or (ep + 1) <= args.dino_until_epoch)
                    and (args.dino_prob >= 1.0 or random.random() < args.dino_prob)
                )

                # Async dual-GPU overlap: launch DINOv2-Large on cuda:1 BEFORE student forward on cuda:0!
                t_dino_local = None
                if use_dino_step and teacher is not None:
                    t_dino_local = teacher.extract_patch_tokens_local(batch["teacher_norm"])
                    mgd_ctx.active = True
                    mgd_ctx.mask_ratio = args.mgd_mask_ratio
                else:
                    mgd_ctx.active = False
                    mgd_ctx.mask_ratio = 0.0

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(dev_student.type, dtype=torch.float16, enabled=use_amp):
                    raw_out = model.forward_train(x_in)
                    cls_f, box_f, obj_lf, fg_l, dino_f = _unpack_model_train_outputs(raw_out, codec)
                    t_dino = t_dino_local.to(device=dev_student, non_blocking=True) if t_dino_local is not None else None
                    loss, m = compute_det_v5_losses(
                        cls_f,
                        box_f,
                        obj_lf,
                        fg_logits=fg_l,
                        dino_feat=dino_f if use_dino_step else None,
                        gt_boxes=batch["gt_boxes"],
                        gt_labels=batch["gt_labels"],
                        gt_valid=batch["gt_valid"],
                        has_body_gt=batch["has_body_gt"],
                        has_head_gt=batch["has_head_gt"],
                        is_neg=batch["is_neg"],
                        geom=geom,
                        ignore_boxes=batch.get("ignore_boxes"),
                        ignore_kinds=batch.get("ignore_kinds"),
                        teacher_dino=t_dino,
                        mgd_keep_mask=mgd_ctx.keep_mask if use_dino_step else None,
                        anchor_warmup=use_warmup_assign,
                        qat_fake_quant_heads=False,
                    )

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                scaler.step(opt)
                scaler.update()
                ema.update(model)

                for k, v in m.items():
                    sums[k] = sums.get(k, 0.0) + v
                n_it += 1
                n_imgs += int(x_in.shape[0])
                global_step += 1
                if (ep == start_epoch or args.log_every > 0) and (n_it % max(1, args.log_every if args.log_every > 0 else 64) == 0):
                    dt_s = time.time() - t_ep
                    print(
                        f"  [MB {ep+1:02d} step {n_it:03d}/{steps_per_ep:03d}] {dt_s:.1f}s ({n_imgs/max(1e-3,dt_s):.0f} img/s) "
                        f"loss={m['loss']:.3f} cls={m['cls']:.3f} giou={m['giou']:.3f} obj={m['obj']:.3f} "
                        f"negPk={m['neg_peak']:.3f} dino={m['dino_cos']:.3f} iou={m['pos_iou']:.2f} pos={m['pos_per_img']:.1f}",
                        flush=True,
                    )

            avg_tr = {k: v / max(1, n_it) for k, v in sums.items()}
            eval_mod = ema.ema if (not args.smoke and ep >= 3) else model
            do_eval = args.smoke or (ep + 1 >= 4 and ((ep + 1) % 2 == 0 or (ep + 1) == args.epochs)) or (ep == 0)
            if do_eval:
                val_m = evaluate_det_gpu(
                    eval_mod,
                    va_loader,
                    va_aug,
                    dev_student,
                    geom,
                    stem_folded=False,
                    use_amp=use_amp,
                    max_batches=args.val_max_batches,
                )
            else:
                val_m = {"mAP50": 0.0, "mRecall": 0.0, "neg_fpr": 0.0, "neg_fg_max": 0.0, "neg_obj_max": 0.0, "score": -1e8}

            dt = time.time() - t_ep
            ips = n_imgs / max(1e-3, dt)
            rec = {"stage": "multibranch", "epoch": ep + 1, "lr": lr_cur, "img_per_s": ips, "sec": dt, "train": avg_tr, "val": val_m}
            history.append(rec)
            print(
                f"[MB {ep+1:02d}/{args.epochs:02d}] {dt:.1f}s ({ips:.0f} img/s) lr={lr_cur:.2e} "
                f"loss={avg_tr['loss']:.3f} (cls={avg_tr['cls']:.3f} giou={avg_tr['giou']:.3f} "
                f"obj={avg_tr['obj']:.3f} negPk={avg_tr['neg_peak']:.3f} dino={avg_tr['dino_cos']:.3f} "
                f"iou={avg_tr['pos_iou']:.2f}) | VAL mAP50={val_m['mAP50']:.1f}% rec={val_m['mRecall']:.1f}% "
                f"negFPR={val_m['neg_fpr']:.1f}% (fg={val_m['neg_fg_max']:.3f} obj={val_m['neg_obj_max']:.3f})"
            )
            if do_eval and val_m["score"] >= best_score:
                best_score = val_m["score"]
                save_ckpt(best_mb_ckpt, eval_mod, stage="multibranch_ema", epoch=ep + 1, stem_folded=False, metrics=val_m, cfg=model_cfg)
            if (ep + 1) % 6 == 0 or (ep + 1) == args.epochs:
                save_ckpt(out_dir / "last_multibranch.pt", model, stage="multibranch", epoch=ep + 1, stem_folded=False, metrics=val_m, cfg=model_cfg)

        mgd_ctx.remove()

    # Free teacher GPU memory before Folded-Graph QAT
    if teacher is not None:
        del teacher
        if dev_teacher.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 2: Folded-Graph QAT (fold stem ONCE -> fold QARepDBB+BN -> train on x_hw)
    # ------------------------------------------------------------------
    qat_model = _build_model_from_module(use_dino_proj=False, use_fg_aux=True).to(dev_student)
    load_path = Path(args.qat_init_ckpt) if args.qat_init_ckpt else best_mb_ckpt
    ck = torch.load(load_path, map_location=dev_student, weights_only=False)
    sd_clean = {k: v for k, v in ck["state_dict"].items() if not k.startswith("dino_proj.")}
    missing, unexpected = qat_model.load_state_dict(sd_clean, strict=False)
    print(f"[qat-init] Loaded {load_path} (missing={missing}, unexpected={unexpected}, prev_stem_folded={ck.get('stem_folded', False)})")
    qat_model.eval()

    if not bool(ck.get("stem_folded", False)):
        with torch.no_grad():
            u8_probe = torch.randint(0, 256, (2, 3, 320, 320), device=dev_student, dtype=torch.float32)
            x_norm_probe = normalize_imagenet_gpu(u8_probe / 255.0)
            x_hw_probe = to_hw_input_gpu(u8_probe, is_u8=True)
            stem_mod = qat_model.stem if hasattr(qat_model, "stem") else qat_model.enc1_1
            y_before = stem_mod(x_norm_probe)
            qat_model.fold_imagenet_stem()
            y_after = stem_mod(x_hw_probe)
            stem_diff = float((y_before[:, :, 1:-1, 1:-1] - y_after[:, :, 1:-1, 1:-1]).abs().max().item())
            print(f"[stem-fold] Folded ImageNet [-1,1] norm (zp=128) ONCE (interior max_abs_diff={stem_diff:.3e})")
    stem_folded = True

    replaced = convert_model_to_folded_qat(
        qat_model,
        weight_qtype="per_channel",
        ema_decay=0.98 if args.smoke else 0.995,
        fold_conv_bn_blocks=True,
    )
    print(f"[qat] Converted {len(replaced)} blocks to FusedQATConv2d (per_channel INT8 + UINT8 asym act)")

    # Optional OHEM hard-twig negative mining before QAT tail
    qat_loader = tr_loader
    if args.qat_ohem and not args.smoke and args.qat_epochs > 0:
        ohem_info = mine_hard_twig_weights(qat_model, tr_ds, dev_student, geom, stem_folded=True)
        print(f"[ohem] { {k: v for k, v in ohem_info.items() if k != 'weights'} }")
        if ohem_info["weights"] is not None:
            w_arr = ohem_info["weights"]
            if hasattr(tr_ds, "sources"):
                # Multiply source balance weights by OHEM boost
                src_list = tr_ds.sources
                counts: dict[str, int] = {}
                for s in src_list:
                    counts[s] = counts.get(s, 0) + 1
                base_fracs = {
                    "nabirds": 0.25,
                    "cub": 0.10,
                    "ap10k": 0.21,
                    "cat_dataset": 0.08,
                    "coco_wild": 0.22,
                    "coco_hard_neg": args.neg_fraction,
                }
                base_fracs = {k: v for k, v in base_fracs.items() if k in counts}
                tot_f = sum(base_fracs.values())
                for i, s in enumerate(src_list):
                    w_arr[i] *= (base_fracs.get(s, 0.05) / tot_f) / max(1, counts.get(s, 1))
            n_ep_q = args.epoch_samples if args.epoch_samples > 0 else len(tr_ds)
            ohem_sampler = WeightedRandomSampler(torch.from_numpy(w_arr), num_samples=n_ep_q, replacement=True)
            qat_loader = DataLoader(
                tr_ds,
                batch_size=args.batch_size,
                sampler=ohem_sampler,
                num_workers=args.num_workers,
                pin_memory=True,
                persistent_workers=(args.num_workers > 0),
                drop_last=True,
            )

    # Prime QAT activation EMA ranges over initial batches
    qat_model.train()
    with torch.no_grad():
        for pi, raw_batch in enumerate(qat_loader):
            if pi >= (2 if args.smoke else 16):
                break
            fb = _adapt_batch_for_gpu(raw_batch, dev_student)
            batch = _adapt_aug_out(tr_aug(fb), fb) if tr_aug is not None else _adapt_aug_out({}, fb)
            _ = qat_model.forward_train(batch["student_hw"])

    best_qat_score = -1e9
    best_qat_ckpt = Path(args.out_pt)
    if args.qat_epochs > 0:
        opt_q = torch.optim.AdamW(
            [p for p in qat_model.parameters() if p.requires_grad],
            lr=args.qat_lr,
            weight_decay=args.weight_decay * 0.25,
        )
        scaler_q = torch.amp.GradScaler("cuda", enabled=use_amp)
        steps_per_ep = max(1, len(qat_loader))
        tot_q = args.qat_epochs * steps_per_ep
        g_q = 0
        qat_lw = {"neg_peak": args.qat_neg_peak_weight, "dino_cos": 0.0, "dino_l2": 0.0}

        for ep in range(args.qat_epochs):
            t_ep = time.time()
            qat_model.train()
            sums = {}
            n_it = 0
            n_imgs = 0
            for raw_batch in qat_loader:
                fb = _adapt_batch_for_gpu(raw_batch, dev_student)
                batch = _adapt_aug_out(tr_aug(fb), fb) if tr_aug is not None else _adapt_aug_out({}, fb)
                lr_cur = cosine_warmup_lr(g_q, tot_q, max(1, steps_per_ep // 4), args.qat_lr, args.qat_min_lr)
                for pg in opt_q.param_groups:
                    pg["lr"] = lr_cur

                opt_q.zero_grad(set_to_none=True)
                with torch.amp.autocast(dev_student.type, dtype=torch.float16, enabled=use_amp):
                    raw_out = qat_model.forward_train(batch["student_hw"])
                    cls_f, box_f, obj_lf, fg_l, _ = _unpack_model_train_outputs(raw_out, codec)
                    loss, m = compute_det_v5_losses(
                        cls_f,
                        box_f,
                        obj_lf,
                        fg_logits=fg_l,
                        dino_feat=None,
                        gt_boxes=batch["gt_boxes"],
                        gt_labels=batch["gt_labels"],
                        gt_valid=batch["gt_valid"],
                        has_body_gt=batch["has_body_gt"],
                        has_head_gt=batch["has_head_gt"],
                        is_neg=batch["is_neg"],
                        geom=geom,
                        ignore_boxes=batch.get("ignore_boxes"),
                        ignore_kinds=batch.get("ignore_kinds"),
                        anchor_warmup=False,
                        qat_fake_quant_heads=True,
                        loss_weights=qat_lw,
                    )
                scaler_q.scale(loss).backward()
                scaler_q.unscale_(opt_q)
                torch.nn.utils.clip_grad_norm_(qat_model.parameters(), 5.0)
                scaler_q.step(opt_q)
                scaler_q.update()

                for k, v in m.items():
                    sums[k] = sums.get(k, 0.0) + v
                n_it += 1
                n_imgs += int(batch["student_hw"].shape[0])
                g_q += 1

            avg_tr = {k: v / max(1, n_it) for k, v in sums.items()}
            val_m = evaluate_det_gpu(
                qat_model,
                va_loader,
                va_aug,
                dev_student,
                geom,
                stem_folded=True,
                use_amp=use_amp,
                qat_sim_u8=True,
                max_batches=args.val_max_batches,
            )
            dt = time.time() - t_ep
            ips = n_imgs / max(1e-3, dt)
            rec = {"stage": "qat", "epoch": ep + 1, "lr": lr_cur, "img_per_s": ips, "sec": dt, "train": avg_tr, "val": val_m}
            history.append(rec)
            print(
                f"[QAT {ep+1:02d}/{args.qat_epochs:02d}] {dt:.1f}s ({ips:.0f} img/s) lr={lr_cur:.2e} "
                f"loss={avg_tr['loss']:.3f} (cls={avg_tr['cls']:.3f} giou={avg_tr['giou']:.3f} "
                f"obj={avg_tr['obj']:.3f} negPk={avg_tr['neg_peak']:.3f} iou={avg_tr['pos_iou']:.2f}) | "
                f"VAL mAP50={val_m['mAP50']:.1f}% rec={val_m['mRecall']:.1f}% "
                f"negFPR={val_m['neg_fpr']:.1f}% (fg={val_m['neg_fg_max']:.3f} obj={val_m['neg_obj_max']:.3f})"
            )
            if val_m["score"] >= best_qat_score:
                best_qat_score = val_m["score"]
                save_ckpt(best_qat_ckpt, qat_model, stage="folded_qat", epoch=ep + 1, stem_folded=True, metrics=val_m, cfg=model_cfg)
    else:
        val_m = evaluate_det_gpu(
            qat_model,
            va_loader,
            va_aug,
            dev_student,
            geom,
            stem_folded=True,
            use_amp=use_amp,
            qat_sim_u8=True,
            max_batches=args.val_max_batches,
        )
        save_ckpt(best_qat_ckpt, qat_model, stage="folded_qat", epoch=0, stem_folded=True, metrics=val_m, cfg=model_cfg)

    best_ck = torch.load(best_qat_ckpt, map_location="cpu", weights_only=False)
    qat_model.cpu().load_state_dict(best_ck["state_dict"])
    qat_model.eval()
    if hasattr(qat_model, "strip_training_heads"):
        qat_model.strip_training_heads()

    (out_dir / "train_history.json").write_text(
        json.dumps({"data": data_info, "history": history, "best_qat_metrics": best_ck["metrics"]}, indent=2) + "\n",
        encoding="utf-8",
    )

    if not args.skip_export:
        calib_batches = _build_calib_batches(va_loader, va_aug, dev_student, num_samples=128 if not args.smoke else 16, batch_size=8)
        parity_u8 = _select_det_parity_u8(va_loader, va_aug, dev_student, count=8 if not args.smoke else 4)
        exp_res = verify_and_export_det08(
            qat_model,
            calib_batches,
            parity_u8,
            nb_path=Path(args.out_nb),
            dag_path=Path(args.out_dag),
            stock_nab_path=REPO_ROOT / "work" / "stock" / "default.nab",
            shards=4,
        )
        (out_dir / "export_summary.json").write_text(json.dumps(exp_res, indent=2) + "\n", encoding="utf-8")
        print(
            f"[export] DONE size={exp_res['nb_size_bytes']:,} B pool=0x{exp_res['vpmn']['pool_size']:x} "
            f"min_le2={exp_res['min_pct_le_2lsb']:.3f}% -> {exp_res['nb_path']}"
        )
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Run TAL + partial-label + GIoU + DINOv2 280x280 unit test")
    ap.add_argument("--smoke", action="store_true", help="Run quick end-to-end smoke test")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--teacher-device", default="cuda:1")
    ap.add_argument("--dino-weights", default=str(REPO_ROOT / "work" / "phase3" / "train_run" / "dinov2_vitl14_pretrain.pth"))
    ap.add_argument("--no-dino", action="store_true")
    ap.add_argument("--dino-prob", type=float, default=0.35)
    ap.add_argument("--dino-until-epoch", type=int, default=24, help="0 means all multi-branch epochs")
    ap.add_argument("--mgd-mask-ratio", type=float, default=0.35)
    ap.add_argument("--manifest-train", default=str(REPO_ROOT / "work" / "datasets" / "wildlife_s08" / "manifest_train.jsonl"))
    ap.add_argument("--manifest-val", default=str(REPO_ROOT / "work" / "datasets" / "wildlife_s08" / "manifest_val.jsonl"))
    ap.add_argument("--twig-dir", default=str(REPO_ROOT / "work" / "datasets" / "anti_twig" / "patches_rgba"))
    ap.add_argument("--neg-fraction", type=float, default=0.14)
    ap.add_argument("--epoch-samples", type=int, default=32768, help="0 uses full train_ds length")
    ap.add_argument("--balance-sources", action="store_true", default=True)
    ap.add_argument("--no-balance-sources", dest="balance_sources", action="store_false")
    ap.add_argument("--twig-prob", type=float, default=0.45)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--val-max-batches", type=int, default=0, help="0 evaluates full val loader")
    ap.add_argument("--log-every", type=int, default=0, help="Intra-epoch step log interval (0=64 in ep1 only)")
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--warmup-epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--min-lr", type=float, default=4e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--qat-epochs", type=int, default=5)
    ap.add_argument("--qat-lr", type=float, default=6e-5)
    ap.add_argument("--qat-min-lr", type=float, default=8e-6)
    ap.add_argument("--qat-neg-peak-weight", type=float, default=6.0)
    ap.add_argument("--qat-ohem", action="store_true", default=True)
    ap.add_argument("--no-qat-ohem", dest="qat_ohem", action="store_false")
    ap.add_argument("--qat-only", action="store_true")
    ap.add_argument("--qat-init-ckpt", default=None)
    ap.add_argument("--resume-mb", default=None)
    ap.add_argument("--skip-export", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--run-dir", default=str(REPO_ROOT / "work" / "phase5" / "train_run"))
    ap.add_argument("--out-pt", default=str(REPO_ROOT / "work" / "phase5" / "slot_08_v5.pt"))
    ap.add_argument("--out-dag", default=str(REPO_ROOT / "work" / "phase5" / "slot_08_v5.tvx1"))
    ap.add_argument("--out-nb", default=str(REPO_ROOT / "work" / "phase5" / "slot_08_v5.nb"))
    return ap.parse_args()


if __name__ == "__main__":
    raise SystemExit(train_main(parse_args()))
