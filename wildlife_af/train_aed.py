# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Dual-2080 Ti training pipeline for FurNet-Wild-AED v5 (Slot #07, 128x128 RGB -> 4 outputs).

Task-parallel dual-GPU design (NO nn.DataParallel):
  - cuda:1: Frozen FP16 DINOv2-Large (`dinov2_vitl14`, 1024-dim) teacher extracting 16x16 patch
            tokens from CLEAN (pre-twig!) 224x224 ImageNet-normalized head crops.
  - cuda:0: FurNetWildAEDv5 student trained with FP16 AMP, cudnn.benchmark=True, ModelEMA(0.999),
            on TWIG-OCCLUDED 128x128 crops with:
              * Cross-occlusion MGD distillation (35% spatial token masking -> dino_proj(dec4))
              * Foreground-weighted Wing-MSE + Local 5x5 DSNT subpixel centroid loss on OUT[1]
              * Cross-Entropy (label_smoothing=0.02) on OUT[0] cls_logits [bg, mammal, bird]
              * BCE-with-logits on OUT[3] vis_logits [vis_0, vis_1, vis_2]
              * High-weight Hard-Twig Top-K deadzone neg_peak penalty (margin=0.02)
              * Sigmoid Focal Loss on training-only fg_aux
              * Tail Folded-Graph QAT (stem folded ONCE before QAT, then QAT trains on x_hw!)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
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

from fursuit_pose.timvx_bridge import _win_to_wsl_path
from tools.nab_tool import parse_nab, parse_vpmn_info, sha256_bytes, validate_replacement_contract
from wildlife_af.blocks import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    convert_model_to_folded_qat,
    ste_fake_quant_asym_u8,
)
from wildlife_af.export_quant import (
    QTYPE_PER_CH,
    export_aed_to_nbg,
    simulate_tvx1_wildlife_reference,
)
from wildlife_af.model_aed import FurNetWildAEDv5, build_smoke_aed_v5
from wildlife_af.schema import SLOT07_HM_OFFSET, SLOT07_SPEC, SLOT07_STRIDE


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# EMA (tracks multi-branch FP32 shadow copy of model weights + BN buffers)
# ---------------------------------------------------------------------------


class ModelEMA:
    """Exponential moving average of student parameters and floating-point buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 2000.0))
        d = min(d, self.decay)
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if k not in msd:
                continue
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src.to(device=v.device, dtype=v.dtype), alpha=1.0 - d)
            else:
                v.copy_(src.to(device=v.device, dtype=v.dtype))


# ---------------------------------------------------------------------------
# DINOv2-Large Frozen FP16 Teacher on cuda:1 (Standalone, Zero Hub Dependency)
# ---------------------------------------------------------------------------


class _DinoLayerScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class _DinoAttention(nn.Module):
    def __init__(self, dim: int = 1024, num_heads: int = 16):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2).reshape(b, n, c)
        return self.proj(x)


class _DinoMlp(nn.Module):
    def __init__(self, dim: int = 1024, mlp_ratio: int = 4):
        super().__init__()
        hid = dim * mlp_ratio
        self.fc1 = nn.Linear(dim, hid, bias=True)
        self.fc2 = nn.Linear(hid, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _DinoBlock(nn.Module):
    def __init__(self, dim: int = 1024, num_heads: int = 16):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _DinoAttention(dim, num_heads)
        self.ls1 = _DinoLayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _DinoMlp(dim, mlp_ratio=4)
        self.ls2 = _DinoLayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class _DinoPatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 14, in_ch: int = 3, embed_dim: int = 1024):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_ch, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class DinoV2ViTL14(nn.Module):
    """Exact standalone DINOv2 ViT-L/14 architecture matching dinov2_vitl14_pretrain.pth (343 keys)."""

    def __init__(self, embed_dim: int = 1024, depth: int = 24, num_heads: int = 16, patch_size: int = 14, img_size: int = 518):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        num_patches = (img_size // patch_size) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + num_patches, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))
        self.patch_embed = _DinoPatchEmbed(patch_size=patch_size, in_ch=3, embed_dim=embed_dim)
        self.blocks = nn.ModuleList([_DinoBlock(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def interpolate_pos_encoding(self, x: torch.Tensor, w: int, h: int) -> torch.Tensor:
        prev_dtype = x.dtype
        npatch = x.shape[1] - 1
        n_pos = self.pos_embed.shape[1] - 1
        if npatch == n_pos and w == h:
            return self.pos_embed.to(dtype=prev_dtype)
        pos_f = self.pos_embed.float()
        class_pos = pos_f[:, 0:1]
        patch_pos = pos_f[:, 1:]
        dim = x.shape[-1]
        w0 = w // self.patch_size + 0.1
        h0 = h // self.patch_size + 0.1
        m = int(math.sqrt(n_pos))
        assert m * m == n_pos
        patch_pos = patch_pos.reshape(1, m, m, dim).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(
            patch_pos,
            scale_factor=(w0 / m, h0 / m),
            mode="bicubic",
            align_corners=False,
        )
        assert int(w0) == patch_pos.shape[-2] and int(h0) == patch_pos.shape[-1]
        patch_pos = patch_pos.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos, patch_pos), dim=1).to(dtype=prev_dtype)

    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        b, _, h, w = x.shape
        tok = self.patch_embed(x)
        cls = self.cls_token.expand(b, -1, -1)
        x_tok = torch.cat((cls, tok), dim=1)
        x_tok = x_tok + self.interpolate_pos_encoding(x_tok, w, h)
        for blk in self.blocks:
            x_tok = blk(x_tok)
        x_norm = self.norm(x_tok)
        return {
            "x_norm_clstoken": x_norm[:, 0],
            "x_norm_patchtokens": x_norm[:, 1:],
        }


class FrozenDinoV2Teacher:
    """Frozen FP16 DINOv2-Large (`dinov2_vitl14`, 1024-dim) patch-token extractor on secondary GPU."""

    DEFAULT_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth"

    def __init__(self, device: torch.device, model_name: str = "dinov2_vitl14", weights_path: str | None = None):
        self.device = device
        self.model_name = model_name
        self.enabled = True
        if model_name != "dinov2_vitl14":
            raise ValueError(f"Standalone loader currently supports dinov2_vitl14, got {model_name}")
        model = DinoV2ViTL14()
        wp = Path(weights_path) if weights_path else (REPO_ROOT / "work" / "phase3" / "train_run" / "dinov2_vitl14_pretrain.pth")
        if wp.is_file():
            sd = torch.load(str(wp), map_location="cpu", weights_only=True)
        else:
            sd = torch.hub.load_state_dict_from_url(self.DEFAULT_URL, map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model.to(device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32)

    @torch.inference_mode()
    def extract_patch_tokens_local(self, clean_img_norm_224: torch.Tensor) -> torch.Tensor:
        """Run DINOv2-Large asynchronously on self.device; return (B, 1024, 16, 16) still on self.device."""
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        x = clean_img_norm_224.to(device=self.device, dtype=dtype, non_blocking=True)
        feats = self.model.forward_features(x)
        tokens = feats["x_norm_patchtokens"]  # (B, 256, 1024)
        bsz, n_tok, dim = tokens.shape
        side = int(round(math.sqrt(n_tok)))
        assert side * side == n_tok, f"Expected square patch grid, got n_tok={n_tok}"
        return tokens.transpose(1, 2).reshape(bsz, dim, side, side).contiguous()

    @torch.inference_mode()
    def extract_patch_tokens(self, clean_img_norm_224: torch.Tensor, target_device: torch.device) -> torch.Tensor:
        """Input: (B, 3, 224, 224) ImageNet-normalized tensor. Output: (B, 1024, 16, 16) on target_device."""
        fmap = self.extract_patch_tokens_local(clean_img_norm_224)
        return fmap.to(device=target_device, non_blocking=True)


# ---------------------------------------------------------------------------
# GPU-Vectorized Losses (Wing-MSE + 5x5 DSNT + CE + Vis BCE + neg_peak + Focal + MGD)
# ---------------------------------------------------------------------------


def wing_loss(diff: torch.Tensor, omega: float = 0.15, eps: float = 0.05) -> torch.Tensor:
    abs_d = diff.abs()
    c = omega - omega * math.log(1.0 + omega / eps)
    return torch.where(abs_d < omega, omega * torch.log1p(abs_d / eps), abs_d - c)


def local_dsnt_loss_5x5(
    hm: torch.Tensor,
    gt_xy_128: torch.Tensor,
    vis_mask: torch.Tensor,
    *,
    temperature: float = 12.0,
    beta_px: float = 1.5,
    ch_weights: tuple[float, float, float] = (2.0, 2.0, 0.6),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized local 5x5 window DSNT Soft-Argmax Smooth-L1 loss in [0, 128) pixel coordinates.

    Weights eye channels (ch0, ch1) above nose/beak (ch2) to maximize eye AF accuracy across
    datasets with slight beak-base vs bill-tip annotation differences.
    """
    valid = vis_mask > 0.5
    n_vis = int(valid.sum().item())
    if n_vis == 0:
        z = hm.sum() * 0.0
        return z, z

    bsz, n_ch, h, w = hm.shape
    device = hm.device
    hm_f = hm.float()
    gt_f = gt_xy_128.float()

    b_idx, c_idx = torch.where(valid)
    hm_sel = hm_f[b_idx, c_idx]  # (M, 32, 32)
    gt_sel = gt_f[b_idx, c_idx]  # (M, 2)
    m = hm_sel.shape[0]

    gx0 = torch.round((gt_sel[:, 0] - SLOT07_HM_OFFSET) / SLOT07_STRIDE).long().clamp(0, w - 1)
    gy0 = torch.round((gt_sel[:, 1] - SLOT07_HM_OFFSET) / SLOT07_STRIDE).long().clamp(0, h - 1)

    offs = torch.arange(-2, 3, device=device, dtype=torch.long)
    oy, ox = torch.meshgrid(offs, offs, indexing="ij")
    gy = gy0[:, None, None] + oy[None, :, :]
    gx = gx0[:, None, None] + ox[None, :, :]

    in_bounds = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)
    gx_c = gx.clamp(0, w - 1)
    gy_c = gy.clamp(0, h - 1)
    batch_ar = torch.arange(m, device=device, dtype=torch.long)[:, None, None]
    patch = hm_sel[batch_ar, gy_c, gx_c]

    logits = (patch * float(temperature)).masked_fill(~in_bounds, -1e4)
    probs = F.softmax(logits.reshape(m, 25), dim=1).reshape(m, 5, 5)

    x_coords = gx_c.float() * SLOT07_STRIDE + SLOT07_HM_OFFSET
    y_coords = gy_c.float() * SLOT07_STRIDE + SLOT07_HM_OFFSET
    pred_x = (probs * x_coords).sum(dim=(1, 2))
    pred_y = (probs * y_coords).sum(dim=(1, 2))
    pred_xy = torch.stack([pred_x, pred_y], dim=1)

    cw_t = torch.tensor(ch_weights, device=device, dtype=torch.float32)
    sel_w = cw_t[c_idx]
    per_kpt = F.smooth_l1_loss(pred_xy, gt_sel, beta=beta_px, reduction="none").mean(dim=1) / float(SLOT07_STRIDE)
    loss_dsnt = (per_kpt * sel_w).sum() / sel_w.sum().clamp(min=1e-6)
    with torch.no_grad():
        dists = torch.linalg.norm(pred_xy - gt_sel, dim=1)
        is_eye = c_idx < 2
        px_err = dists[is_eye].mean() if is_eye.any() else dists.mean()
    return loss_dsnt, px_err


def sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    logits_f = logits.float()
    targets_f = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
    prob = torch.sigmoid(logits_f)
    pt = torch.where(targets_f > 0.5, prob, 1.0 - prob)
    at = torch.where(targets_f > 0.5, alpha, 1.0 - alpha)
    return (at * (1.0 - pt).pow(gamma) * bce).mean()


def mgd_dino_distill_loss(
    student_feat: torch.Tensor,
    teacher_feat: torch.Tensor,
    mgd_keep_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine Similarity + channel-whitened L2 MGD distillation loss against DINOv2-Large patch tokens."""
    s = student_feat.float()
    t = teacher_feat.float()
    # Cosine similarity across channel dim (B, 16, 16)
    cos_sim = F.cosine_similarity(s, t, dim=1, eps=1e-6)
    if mgd_keep_mask is not None:
        # Weight masked spatial tokens higher (1.5) to reward cross-occlusion reconstruction
        masked = (1.0 - mgd_keep_mask.float()).squeeze(1)  # (B, 16, 16)
        w = 0.5 + 1.0 * masked
        l_cos = ((1.0 - cos_sim) * w).sum() / w.sum().clamp(min=1.0)
    else:
        w = None
        l_cos = (1.0 - cos_sim).mean()

    # Channel-standardized L2 MGD loss (mean=0, std=1 per token vector across 1024-dim)
    t_mean = t.mean(dim=1, keepdim=True)
    t_std = t.std(dim=1, keepdim=True).clamp(min=1e-4)
    s_mean = s.mean(dim=1, keepdim=True)
    s_std = s.std(dim=1, keepdim=True).clamp(min=1e-4)
    t_n = (t - t_mean) / t_std
    s_n = (s - s_mean) / s_std
    l2_map = (s_n - t_n).pow(2).mean(dim=1)  # (B, 16, 16)
    if w is not None:
        l_l2 = (l2_map * w).sum() / w.sum().clamp(min=1.0)
    else:
        l_l2 = l2_map.mean()

    return l_cos, l_l2


def compute_aed_v5_losses(
    out: dict[str, torch.Tensor | None],
    *,
    target_hm: torch.Tensor,
    target_xy_128: torch.Tensor,
    target_vis: torch.Tensor,
    target_cls: torch.Tensor,
    is_neg: torch.Tensor,
    occ_mask_128: torch.Tensor | None = None,
    teacher_dino: torch.Tensor | None = None,
    mgd_keep_mask: torch.Tensor | None = None,
    qat_hm_clamp: bool = False,
    loss_weights: dict[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute all FurNet-Wild-AED v5 multi-head losses in FP32 for stability."""
    lw = {
        "hm": 10.0,
        "dsnt": 1.5,
        "cls": 1.0,
        "vis": 1.2,
        "neg_peak": 1.0,
        "fg_aux": 0.8,
        "dino_cos": 1.5,
        "dino_l2": 0.25,
    }
    if loss_weights:
        lw.update(loss_weights)

    hm = out["hm"].float()  # type: ignore[union-attr]
    cls_logits = out["cls_logits"].float()  # type: ignore[union-attr]
    cls_prob = out["cls_prob"].float()  # type: ignore[union-attr]
    vis_logits = out["vis_logits"].float()  # type: ignore[union-attr]
    fg_logits = out["fg_logits"]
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

    # 1. OUT[1]: Foreground-weighted + eye-channel-weighted Wing-MSE heatmap loss
    ch_w = torch.tensor((2.0, 2.0, 0.6), device=hm.device, dtype=torch.float32).view(1, 3, 1, 1)
    fg_w = (1.0 + 30.0 * t_hm) * ch_w
    err_wing = wing_loss(hm_q - t_hm, omega=0.15, eps=0.05)
    err_mse = (hm_q - t_hm).pow(2)
    l_hm = ((0.5 * err_wing + 0.5 * err_mse * 2.0) * fg_w).mean() * 3.0

    # Extra background + foreground-twig-pixel spike penalty on positive samples
    pos_mask = ~neg_mask
    if pos_mask.any():
        bg_px = (t_hm[pos_mask] < 0.03)
        if bg_px.any():
            bg_excess = F.relu(hm_q[pos_mask][bg_px] - 0.04)
            l_pos_bg = bg_excess.pow(2).mean() * 25.0
        else:
            l_pos_bg = hm.sum() * 0.0
        if occ_mask_128 is not None:
            occ_32 = F.avg_pool2d(occ_mask_128[pos_mask].float(), kernel_size=4, stride=4)
            twig_bg = (occ_32 > 0.25) & (t_hm[pos_mask] < 0.05)
            if twig_bg.any():
                tw_exc = F.relu(hm_q[pos_mask][twig_bg] - 0.03)
                l_pos_bg = l_pos_bg + tw_exc.pow(2).mean() * 35.0
    else:
        l_pos_bg = hm.sum() * 0.0
    l_hm_total = l_hm + l_pos_bg

    # 2. Local 5x5 DSNT subpixel centroid loss on visible keypoints
    l_dsnt, dsnt_px_err = local_dsnt_loss_5x5(hm_q, target_xy_128, t_vis, temperature=12.0, beta_px=1.5)

    # 3. OUT[0]: Species Cross-Entropy (label_smoothing=0.02, strict cls=0 on is_neg==1)
    t_cls_safe = torch.where(neg_mask, torch.zeros_like(t_cls), t_cls)
    l_cls = F.cross_entropy(cls_logits, t_cls_safe, label_smoothing=0.02)

    # 4. OUT[3]: Visibility BCE-with-logits (strict 0 on absent/100%-occluded/neg)
    t_vis_safe = torch.where(neg_mask[:, None], torch.zeros_like(t_vis), t_vis)
    l_vis = F.binary_cross_entropy_with_logits(vis_logits, t_vis_safe)

    # 5. Hard-Twig neg_peak Top-K deadzone spike penalty (margin=0.02)
    if neg_mask.any():
        margin = 0.02
        hm_neg = hm_q[neg_mask].reshape(-1, 3, 32 * 32)
        hm_exc = F.relu(hm_neg - margin)
        topk_hm = torch.topk(hm_exc, k=16, dim=-1).values
        l_neg_hm = topk_hm.mean() * 4.0 + topk_hm.pow(2).mean() * 15.0 + hm_exc.pow(2).mean() * 5.0

        non_bg = 1.0 - cls_prob[neg_mask, 0]
        cls_exc = F.relu(non_bg - margin)
        l_neg_cls = cls_exc.mean() * 2.0 + cls_exc.pow(2).mean() * 15.0

        if fg_logits is not None:
            fg_neg_p = torch.sigmoid(fg_logits[neg_mask].float()).reshape(-1, 32 * 32)
            fg_exc = F.relu(fg_neg_p - margin)
            topk_fg = torch.topk(fg_exc, k=16, dim=-1).values
            l_neg_fg = topk_fg.mean() * 2.0 + topk_fg.pow(2).mean() * 10.0
        else:
            l_neg_fg = hm.sum() * 0.0

        l_neg = l_neg_hm + l_neg_cls + l_neg_fg
    else:
        l_neg = hm.sum() * 0.0

    # 6. fg_aux: Sigmoid Focal Loss on union foreground mask (hm_tgt > 0.05)
    if fg_logits is not None:
        fg_tgt = (t_hm.amax(dim=1, keepdim=True) > 0.05).float()
        fg_tgt = torch.where(neg_mask[:, None, None, None], torch.zeros_like(fg_tgt), fg_tgt)
        l_fg = sigmoid_focal_loss(fg_logits, fg_tgt, alpha=0.25, gamma=2.0) * 10.0
    else:
        l_fg = hm.sum() * 0.0

    # 7. Cross-occlusion DINOv2-Large MGD distillation
    if dino_feat is not None and teacher_dino is not None:
        l_dcos, l_dl2 = mgd_dino_distill_loss(dino_feat, teacher_dino, mgd_keep_mask)
    else:
        l_dcos = hm.sum() * 0.0
        l_dl2 = hm.sum() * 0.0

    total = (
        lw["hm"] * l_hm_total
        + lw["dsnt"] * l_dsnt
        + lw["cls"] * l_cls
        + lw["vis"] * l_vis
        + lw["neg_peak"] * l_neg
        + lw["fg_aux"] * l_fg
        + lw["dino_cos"] * l_dcos
        + lw["dino_l2"] * l_dl2
    )
    metrics = {
        "loss": float(total.detach().item()),
        "hm": float(l_hm_total.detach().item()),
        "dsnt": float(l_dsnt.detach().item()),
        "dsnt_px": float(dsnt_px_err.detach().item()),
        "cls": float(l_cls.detach().item()),
        "vis": float(l_vis.detach().item()),
        "neg_peak": float(l_neg.detach().item()),
        "fg_aux": float(l_fg.detach().item()),
        "dino_cos": float(l_dcos.detach().item()),
        "dino_l2": float(l_dl2.detach().item()),
    }
    return total, metrics


def forward_aed_with_mgd(
    model: FurNetWildAEDv5,
    x: torch.Tensor,
    *,
    apply_dino: bool = True,
    mgd_mask_ratio: float = 0.35,
) -> tuple[dict[str, torch.Tensor | None], torch.Tensor | None]:
    """Run FurNetWildAEDv5 forward with optional 35% spatial MGD masking before dino_proj."""
    bot, d4, d3 = model._forward_trunk(x)

    gap = model.cls_pool(bot)
    cls_logits = model.cls_fc2(model.cls_fc1(gap)).flatten(1)
    cls_prob = F.softmax(cls_logits.float(), dim=1).to(cls_logits.dtype)

    hm = model.hm_head(model.hm_refine(d3))
    zero = model.zero_stub(gap).flatten(1)

    v = model.vis_conv1(model.vis_pool1(d3))
    v = model.vis_conv2(model.vis_pool2(v))
    v = model.vis_gap(v)
    vis_logits = model.vis_fc2(model.vis_fc1(v)).flatten(1)
    vis_prob = torch.sigmoid(vis_logits.float()).to(vis_logits.dtype)

    dino_feat = None
    keep_mask = None
    if apply_dino and model.dino_proj is not None:
        tap = d4 if model.dino_tap == "dec4" else d3
        if mgd_mask_ratio > 0.0 and model.training:
            keep_mask = (
                torch.rand((tap.shape[0], 1, tap.shape[2], tap.shape[3]), device=tap.device) >= mgd_mask_ratio
            ).to(dtype=tap.dtype)
            tap_in = tap * keep_mask
        else:
            tap_in = tap
        dino_feat = model.dino_proj(tap_in)

    fg_logits = model.fg_aux(d3) if model.fg_aux is not None else None

    out = {
        "cls_logits": cls_logits,
        "cls_prob": cls_prob,
        "hm": hm,
        "zero": zero,
        "vis_logits": vis_logits,
        "vis_prob": vis_prob,
        "dino_feat": dino_feat,
        "fg_logits": fg_logits,
    }
    return out, keep_mask


# ---------------------------------------------------------------------------
# Fallback Smoke Dataset & GPU Augmentor (used only for --smoke before real data)
# ---------------------------------------------------------------------------


def _render_gaussian_hm_gpu(
    kpts_xy_128: torch.Tensor,
    vis: torch.Tensor,
    sigma_px: torch.Tensor,
    *,
    hm_size: int = 32,
) -> torch.Tensor:
    """Vectorized GPU 32x32 Gaussian heatmap rendering matching Slot #07 grid_to_image_s07."""
    bsz, n_k, _ = kpts_xy_128.shape
    dev = kpts_xy_128.device
    ys = torch.arange(hm_size, device=dev, dtype=torch.float32) * SLOT07_STRIDE + SLOT07_HM_OFFSET
    xs = torch.arange(hm_size, device=dev, dtype=torch.float32) * SLOT07_STRIDE + SLOT07_HM_OFFSET
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")  # (32, 32)
    dx = gx[None, None, :, :] - kpts_xy_128[:, :, 0:1, None]
    dy = gy[None, None, :, :] - kpts_xy_128[:, :, 1:2, None]
    sig = sigma_px.view(bsz, 1, 1, 1).clamp(min=4.0, max=16.0)
    hm = torch.exp(-(dx * dx + dy * dy) / (2.0 * sig * sig))
    hm = hm * (vis[:, :, None, None] > 0.5).float()
    return hm


def _normalize_imagenet_gpu(img_01: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=img_01.device, dtype=img_01.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=img_01.device, dtype=img_01.dtype).view(1, 3, 1, 1)
    return (img_01 - mean) / std


def _to_hw_input_gpu(img_u8_or_01: torch.Tensor, *, is_u8: bool = False) -> torch.Tensor:
    x = img_u8_or_01.float() if is_u8 else (img_u8_or_01.float() * 255.0)
    return (x - float(SLOT07_SPEC.in_zp)) * float(SLOT07_SPEC.in_scale)


class SmokeStimuliDataset(Dataset):
    """Lightweight dataset wrapping Phase 1's 60 canonical stimuli at 256x256 for --smoke tests."""

    def __init__(self, stim_dir: Path, repeat: int = 8):
        manifest = json.loads((stim_dir / "manifest.json").read_text(encoding="utf-8"))
        self.items: list[dict[str, Any]] = []
        for entry in manifest["stimuli"]:
            if entry["group"] == "human":
                continue
            p = stim_dir / entry["file"]
            img = Image.open(p).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
            arr = np.transpose(np.asarray(img, dtype=np.uint8), (2, 0, 1)).copy()
            kpts = np.zeros((3, 3), dtype=np.float32)
            eyes = entry.get("eyes", {})
            # SLOT07_SPEC: ch0 = viewer_left_eye = anatomical_right, ch1 = viewer_right_eye = anatomical_left
            if "anatomical_right" in eyes and eyes["anatomical_right"] is not None:
                kpts[0] = [eyes["anatomical_right"][0] * 2.0, eyes["anatomical_right"][1] * 2.0, 1.0]
            if "anatomical_left" in eyes and eyes["anatomical_left"] is not None:
                kpts[1] = [eyes["anatomical_left"][0] * 2.0, eyes["anatomical_left"][1] * 2.0, 1.0]
            if entry.get("nose_beak") is not None:
                kpts[2] = [entry["nose_beak"][0] * 2.0, entry["nose_beak"][1] * 2.0, 1.0]
            if entry["group"] == "negative":
                cls_lbl, is_neg = 0, 1
            elif entry["cat_id"] == 16:
                cls_lbl, is_neg = 2, 0
            else:
                cls_lbl, is_neg = 1, 0
            self.items.append(
                {
                    "img": arr,
                    "kpts": kpts,
                    "cls": cls_lbl,
                    "head_scale": 100.0,
                    "is_neg": is_neg,
                }
            )
        self.repeat = int(repeat)

    def __len__(self) -> int:
        return len(self.items) * self.repeat

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        it = self.items[idx % len(self.items)]
        return (
            torch.from_numpy(it["img"]),
            torch.from_numpy(it["kpts"]),
            torch.tensor(it["cls"], dtype=torch.long),
            torch.tensor(it["head_scale"], dtype=torch.float32),
            torch.tensor(it["is_neg"], dtype=torch.long),
        )


def _smoke_gpu_augment(
    img_u8: torch.Tensor,
    kpts_256: torch.Tensor,
    is_neg: torch.Tensor,
    *,
    training: bool,
    twig_prob: float = 0.45,
) -> dict[str, torch.Tensor]:
    """Simple GPU-vectorized augmentor for --smoke testing when dataset_aed.py is unavailable."""
    dev = img_u8.device
    bsz = img_u8.shape[0]
    img_01 = img_u8.float() / 255.0
    kpts = kpts_256.clone()

    if training:
        flip = torch.rand(bsz, device=dev) < 0.5
        if flip.any():
            img_01[flip] = torch.flip(img_01[flip], dims=[3])
            kf = kpts[flip].clone()
            kf[:, :, 0] = 255.0 - kf[:, :, 0]
            # Swap ch0 <-> ch1
            tmp = kf[:, 0].clone()
            kf[:, 0] = kf[:, 1]
            kf[:, 1] = tmp
            kpts[flip] = kf

    clean_224 = F.interpolate(img_01, size=(224, 224), mode="bilinear", align_corners=False)
    stud_128 = F.interpolate(img_01, size=(128, 128), mode="bilinear", align_corners=False)
    kpts_128 = kpts.clone()
    kpts_128[:, :, 0:2] = kpts[:, :, 0:2] * (128.0 / 256.0)
    kpts_128[:, :, 2] = torch.where(is_neg[:, None] > 0, torch.zeros_like(kpts_128[:, :, 2]), kpts_128[:, :, 2])

    # Synthetic diagonal twig overlay on student only (keeps teacher clean!)
    if training and twig_prob > 0:
        occ = (torch.rand(bsz, device=dev) < twig_prob) & (is_neg == 0)
        if occ.any():
            yy, xx = torch.meshgrid(
                torch.linspace(-1.0, 1.0, 128, device=dev),
                torch.linspace(-1.0, 1.0, 128, device=dev),
                indexing="ij",
            )
            ang = torch.rand(bsz, 1, 1, device=dev) * math.pi
            off = (torch.rand(bsz, 1, 1, device=dev) - 0.5) * 0.7
            dist = (xx[None] * torch.cos(ang) + yy[None] * torch.sin(ang) - off).abs()
            mask = (dist < 0.025).float() * occ.float()[:, None, None]
            twig_col = torch.tensor([0.24, 0.19, 0.14], device=dev).view(1, 3, 1, 1)
            stud_128 = stud_128 * (1.0 - mask[:, None]) + twig_col * mask[:, None]

    sigma = torch.full((bsz,), 6.5, device=dev, dtype=torch.float32)
    hm_tgt = _render_gaussian_hm_gpu(kpts_128[:, :, 0:2], kpts_128[:, :, 2], sigma)
    return {
        "student_01": stud_128.clamp(0.0, 1.0),
        "teacher_norm": _normalize_imagenet_gpu(clean_224.clamp(0.0, 1.0)),
        "target_hm": hm_tgt,
        "target_xy_128": kpts_128[:, :, 0:2],
        "target_vis": kpts_128[:, :, 2],
    }


def _load_real_data_module():
    """Import @p3-data-builder's wildlife_af.dataset_aed lazily if present."""
    try:
        from wildlife_af import dataset_aed  # type: ignore[import-not-found]
        return dataset_aed
    except ImportError:
        return None


def _adapt_aug_batch(aug_out: Any, is_neg: torch.Tensor, head_scale: torch.Tensor) -> dict[str, torch.Tensor]:
    """Normalize outputs from Slot07GPUAugmentor (dict matching dataset_aed.py) into canonical dict."""
    if isinstance(aug_out, dict):
        stud_01 = None
        if "student_u8" in aug_out:
            stud_01 = aug_out["student_u8"].float() * (1.0 / 255.0)
        for k in ("student_01", "student_img", "img_student", "student_128", "x_student"):
            if stud_01 is None and k in aug_out:
                t = aug_out[k]
                stud_01 = t.float() * (1.0 / 255.0) if t.dtype == torch.uint8 else t.float()
                break
        stud_hw = aug_out.get("student_x")
        if stud_hw is None:
            stud_hw = aug_out.get("student_hw")
        if stud_01 is None and stud_hw is not None:
            stud_01 = (stud_hw.float() / float(SLOT07_SPEC.in_scale) + float(SLOT07_SPEC.in_zp)) / 255.0

        t_norm = aug_out.get("teacher_x")
        if t_norm is None:
            t_norm = aug_out.get("teacher_norm")
        if t_norm is None and "teacher_01" in aug_out:
            t_norm = _normalize_imagenet_gpu(aug_out["teacher_01"].float().clamp(0.0, 1.0))

        k128 = aug_out.get("kpts_128")
        if "target_xy_128" in aug_out:
            xy = aug_out["target_xy_128"]
            vis = aug_out["target_vis"]
        elif k128 is not None:
            xy = k128[:, :, 0:2]
            vis = aug_out["vis"] if "vis" in aug_out else k128[:, :, 2]
        else:
            raise KeyError(f"Missing keypoints in augmentor output keys: {list(aug_out.keys())}")

        if "target_hm" in aug_out:
            hm = aug_out["target_hm"]
        else:
            sig = (head_scale.float() * 0.055).clamp(4.2, 8.4)
            hm = _render_gaussian_hm_gpu(xy, vis, sig)

        out: dict[str, torch.Tensor] = {
            "target_hm": hm,
            "target_xy_128": xy,
            "target_vis": vis,
            "cls_label": aug_out.get("cls_label"),
        }
        if stud_01 is not None:
            out["student_01"] = stud_01.clamp(0.0, 1.0)
        if stud_hw is not None:
            out["student_hw"] = stud_hw
        if t_norm is not None:
            out["teacher_norm"] = t_norm
        if "occ_mask" in aug_out:
            out["occ_mask"] = aug_out["occ_mask"]
        return out
    raise TypeError(f"Unsupported augmentor return type: {type(aug_out)}")


# ---------------------------------------------------------------------------
# WSL2 Batched NBG Runner (for parity check inside train_aed.py --export-only / end)
# ---------------------------------------------------------------------------


def run_nbg_batch_wsl(
    nb_path: Path,
    stimuli_u8: list[np.ndarray],
    output_shapes: list[tuple[int, ...]],
    shards: int = 4,
    tag: str = "p3_train",
) -> list[list[np.ndarray]]:
    """Run NCHW uint8 stimuli through WSL2 nbg_runner --batch staged in /tmp ext4."""
    n_items = len(stimuli_u8)
    n_shards = max(1, min(shards, n_items))

    def _run_one(sid: int, idxs: list[int]) -> tuple[list[int], list[list[np.ndarray]]]:
        tmp_base = REPO_ROOT / "work" / ".tmp_timvx"
        tmp_base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(tmp_base)) as td:
            td_path = Path(td)
            in_names: list[str] = []
            out_paths: list[list[Path]] = []
            for local_i, global_i in enumerate(idxs):
                ip = td_path / f"in_{local_i:04d}.bin"
                np.ascontiguousarray(stimuli_u8[global_i], dtype=np.uint8).tofile(ip)
                in_names.append(ip.name)
                out_paths.append([td_path / f"out_{local_i:04d}_{k}.bin" for k in range(len(output_shapes))])
            wsl_stage = f"/tmp/{tag}_{os.getpid()}_{int(time.time() * 1000)}_{sid}"
            wsl_td = _win_to_wsl_path(td_path)
            wsl_nb = _win_to_wsl_path(nb_path)
            sdk = "/home/cmtfly/a7cr-fursuit-af/third_party/TIM-VX/prebuilt-sdk/x86_64_linux"
            ld_lib = f"/home/cmtfly/a7cr-fursuit-af/third_party/TIM-VX/build/install/lib:{sdk}/lib"
            bin_path = "/home/cmtfly/a7cr-fursuit-af/bin/nbg_runner"
            tsv_lines = [
                "\t".join([f"{wsl_stage}/{in_names[li]}"] + [f"{wsl_stage}/{p.name}" for p in ops])
                for li, ops in enumerate(out_paths)
            ]
            (td_path / "batch.tsv").write_bytes(("\n".join(tsv_lines) + "\n").encode("ascii"))
            cmd = (
                f"set -e; mkdir -p {wsl_stage}; "
                f"cp {wsl_nb} {wsl_stage}/model.nb; "
                f"cp {wsl_td}/in_*.bin {wsl_td}/batch.tsv {wsl_stage}/; "
                f"VIVANTE_SDK_DIR={sdk} VSIMULATOR_CONFIG=VIP9000NANODI_PID0XD4 "
                f"LD_LIBRARY_PATH={ld_lib} {bin_path} --nb {wsl_stage}/model.nb --batch {wsl_stage}/batch.tsv; "
                f"cp {wsl_stage}/out_*.bin {wsl_td}/; rm -rf {wsl_stage}"
            )
            proc = subprocess.run(["wsl", "-e", "bash", "-lc", cmd], capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"WSL2 nbg_runner failed (shard {sid}):\n{proc.stdout}\n{proc.stderr}")
            rows = [
                [np.fromfile(p, dtype=np.uint8).reshape(sh) for p, sh in zip(ops, output_shapes)]
                for ops in out_paths
            ]
            return idxs, rows

    buckets: list[list[int]] = [[] for _ in range(n_shards)]
    for i in range(n_items):
        buckets[i % n_shards].append(i)
    out_all: list[list[np.ndarray] | None] = [None] * n_items
    if n_shards == 1:
        _, rows = _run_one(0, buckets[0])
        return rows
    with ThreadPoolExecutor(max_workers=n_shards) as ex:
        futs = [ex.submit(_run_one, sid, idxs) for sid, idxs in enumerate(buckets) if idxs]
        for fut in futs:
            idxs, rows = fut.result()
            for gi, r in zip(idxs, rows):
                out_all[gi] = r
    return [r for r in out_all if r is not None]


# ---------------------------------------------------------------------------
# Validation Loop (FP32/FP16 PyTorch fast validation every epoch)
# ---------------------------------------------------------------------------


def _decode_hm_subpixel_torch(hm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode (B, 3, 32, 32) heatmap peak -> (pred_xy_128 [B,3,2], peak_val [B,3]) via local 5x5 soft-argmax."""
    bsz, n_ch, h, w = hm.shape
    dev = hm.device
    flat = hm.float().reshape(bsz * n_ch, h * w)
    peak_val, peak_idx = flat.max(dim=1)
    gy0 = (peak_idx // w).clamp(0, h - 1)
    gx0 = (peak_idx % w).clamp(0, w - 1)

    offs = torch.arange(-2, 3, device=dev, dtype=torch.long)
    oy, ox = torch.meshgrid(offs, offs, indexing="ij")
    gy = gy0[:, None, None] + oy[None]
    gx = gx0[:, None, None] + ox[None]
    in_b = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)
    gx_c = gx.clamp(0, w - 1)
    gy_c = gy.clamp(0, h - 1)

    hm_bc = hm.float().reshape(bsz * n_ch, h, w)
    ar = torch.arange(bsz * n_ch, device=dev, dtype=torch.long)[:, None, None]
    patch = hm_bc[ar, gy_c, gx_c].clamp(min=0.0) * in_b.float()
    w_sum = patch.sum(dim=(1, 2), keepdim=True)
    use_avg = (w_sum > 1e-6).squeeze(2).squeeze(1)
    probs = patch / w_sum.clamp(min=1e-6)
    x_c = gx_c.float() * SLOT07_STRIDE + SLOT07_HM_OFFSET
    y_c = gy_c.float() * SLOT07_STRIDE + SLOT07_HM_OFFSET
    px = (probs * x_c).sum(dim=(1, 2))
    py = (probs * y_c).sum(dim=(1, 2))
    px = torch.where(use_avg, px, gx0.float() * SLOT07_STRIDE + SLOT07_HM_OFFSET)
    py = torch.where(use_avg, py, gy0.float() * SLOT07_STRIDE + SLOT07_HM_OFFSET)
    return torch.stack([px, py], dim=1).reshape(bsz, n_ch, 2), peak_val.reshape(bsz, n_ch)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    val_loader: DataLoader,
    augmentor: Any,
    device: torch.device,
    *,
    stem_folded: bool,
    use_amp: bool = True,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.eval()
    eye_errs: list[torch.Tensor] = []
    kpt_errs: list[torch.Tensor] = []
    cls_correct = 0
    cls_total = 0
    vis_correct = 0
    vis_total = 0
    neg_hm_max = 0.0
    neg_fp = 0
    neg_total = 0
    loss_acc = 0.0
    n_batches = 0

    for bi, batch in enumerate(val_loader):
        if max_batches is not None and bi >= max_batches:
            break
        img_u8, kpts_256, cls_lbl, head_scale, is_neg = batch
        img_u8 = img_u8.to(device, non_blocking=True)
        kpts_256 = kpts_256.to(device, non_blocking=True)
        cls_lbl = cls_lbl.to(device, non_blocking=True)
        head_scale = head_scale.to(device, non_blocking=True)
        is_neg = is_neg.to(device, non_blocking=True)

        if augmentor is None:
            aug = _smoke_gpu_augment(img_u8, kpts_256, is_neg, training=False, twig_prob=0.0)
        else:
            raw_aug = augmentor(img_u8, kpts_256, cls_lbl, head_scale, is_neg)
            aug = _adapt_aug_batch(raw_aug, is_neg, head_scale)

        if stem_folded:
            x_in = aug["student_hw"] if "student_hw" in aug else _to_hw_input_gpu(aug["student_01"])
        else:
            x_in = aug["student_norm"] if "student_norm" in aug else _normalize_imagenet_gpu(aug["student_01"])

        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            out, _ = forward_aed_with_mgd(model, x_in, apply_dino=False, mgd_mask_ratio=0.0)
            loss, _ = compute_aed_v5_losses(
                out,
                target_hm=aug["target_hm"],
                target_xy_128=aug["target_xy_128"],
                target_vis=aug["target_vis"],
                target_cls=cls_lbl,
                is_neg=is_neg,
                qat_hm_clamp=stem_folded,
            )
        loss_acc += float(loss.item())
        n_batches += 1

        hm = out["hm"].float()  # type: ignore[union-attr]
        cls_p = out["cls_prob"].float()  # type: ignore[union-attr]
        vis_p = out["vis_prob"].float()  # type: ignore[union-attr]

        pred_xy, peak_val = _decode_hm_subpixel_torch(hm)
        dist = torch.linalg.norm(pred_xy - aug["target_xy_128"].float(), dim=-1)  # (B, 3)
        vis_t = (aug["target_vis"] > 0.5) & (is_neg[:, None] == 0)
        if vis_t.any():
            kpt_errs.append(dist[vis_t].cpu())
        eye_vis = vis_t[:, :2]
        if eye_vis.any():
            eye_errs.append(dist[:, :2][eye_vis].cpu())

        t_cls_safe = torch.where(is_neg > 0, torch.zeros_like(cls_lbl), cls_lbl)
        cls_correct += int((cls_p.argmax(dim=1) == t_cls_safe).sum().item())
        cls_total += int(cls_lbl.numel())

        t_vis_safe = torch.where(is_neg[:, None] > 0, torch.zeros_like(aug["target_vis"]), aug["target_vis"]) > 0.5
        vis_correct += int(((vis_p > 0.5) == t_vis_safe).sum().item())
        vis_total += int(t_vis_safe.numel())

        neg_m = is_neg > 0
        if neg_m.any():
            p_max = peak_val[neg_m].amax(dim=1)  # (N_neg,)
            neg_hm_max = max(neg_hm_max, float(p_max.max().item()))
            fp_here = (p_max > 0.15) | (cls_p[neg_m].argmax(dim=1) != 0) | (vis_p[neg_m].amax(dim=1) > 0.5)
            neg_fp += int(fp_here.sum().item())
            neg_total += int(neg_m.sum().item())

    all_eye = torch.cat(eye_errs) if eye_errs else torch.zeros(1)
    all_kpt = torch.cat(kpt_errs) if kpt_errs else torch.zeros(1)
    eye_pck4 = float((all_eye <= 4.0).float().mean().item() * 100.0) if eye_errs else 0.0
    eye_pck8 = float((all_eye <= 8.0).float().mean().item() * 100.0) if eye_errs else 0.0
    eye_med = float(all_eye.median().item()) if eye_errs else 999.0
    eye_mean = float(all_eye.mean().item()) if eye_errs else 999.0
    cls_acc = float(cls_correct / max(1, cls_total) * 100.0)
    vis_acc = float(vis_correct / max(1, vis_total) * 100.0)
    neg_fpr = float(neg_fp / max(1, neg_total) * 100.0)
    # Selection score combining eye accuracy, cls/vis, and hard-twig suppression
    score = eye_pck4 * 0.5 + eye_pck8 * 0.25 + cls_acc * 0.15 + vis_acc * 0.10 - neg_fpr * 0.5
    return {
        "val_loss": loss_acc / max(1, n_batches),
        "eye_pck4": eye_pck4,
        "eye_pck8": eye_pck8,
        "eye_med_px": eye_med,
        "eye_mean_px": eye_mean,
        "kpt_pck4": float((all_kpt <= 4.0).float().mean().item() * 100.0) if kpt_errs else 0.0,
        "cls_acc": cls_acc,
        "vis_acc": vis_acc,
        "neg_fpr": neg_fpr,
        "neg_hm_max": neg_hm_max,
        "neg_total": float(neg_total),
        "score": score,
    }


# ---------------------------------------------------------------------------
# Calibration Batch Builder (128 diverse real wildlife + hard-twig crops)
# ---------------------------------------------------------------------------


def build_calibration_batches(
    val_loader: DataLoader,
    augmentor: Any,
    *,
    num_samples: int = 128,
    batch_size: int = 8,
) -> list[torch.Tensor]:
    """Collect diverse x_hw (u8 - 127) * in_scale tensors covering birds, mammals, twigs, and negatives."""
    collected: list[torch.Tensor] = []
    n_got = 0
    for batch in val_loader:
        img_u8, kpts_256, cls_lbl, head_scale, is_neg = batch
        if augmentor is None:
            aug = _smoke_gpu_augment(img_u8, kpts_256, is_neg, training=False, twig_prob=0.25)
        else:
            raw_aug = augmentor(img_u8, kpts_256, cls_lbl, head_scale, is_neg)
            aug = _adapt_aug_batch(raw_aug, is_neg, head_scale)
        x_hw = aug["student_hw"] if "student_hw" in aug else _to_hw_input_gpu(aug["student_01"])
        collected.append(x_hw.detach().cpu().float())
        n_got += int(x_hw.shape[0])
        if n_got >= num_samples:
            break
    merged = torch.cat(collected, dim=0)[:num_samples]
    # Include a balanced sample ordering across dataset order (shuffle deterministically)
    g = torch.Generator().manual_seed(42)
    perm = torch.randperm(merged.shape[0], generator=g)
    merged = merged[perm]
    return [merged[i : i + batch_size] for i in range(0, merged.shape[0], batch_size)]


def build_calibration_batches_from_manifest(
    manifest_path: Path,
    crops_root: Path | None = None,
    *,
    num_samples: int = 128,
    batch_size: int = 8,
    seed: int = 42,
) -> list[torch.Tensor]:
    """Build balanced calibration crops directly from manifest_val.jsonl (birds + mammals + hard twigs)."""
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(seed)
    by_cls: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
    for r in rows:
        c = 0 if int(r.get("is_neg", 0)) == 1 else int(r.get("cls_label", r.get("cls", 0)))
        by_cls.setdefault(c, []).append(r)
    for lst in by_cls.values():
        rng.shuffle(lst)
    quotas = {0: 32, 1: 48, 2: 48}
    picked: list[dict[str, Any]] = []
    for c, q in quotas.items():
        picked.extend(by_cls.get(c, [])[:q])
    if len(picked) < num_samples:
        pool = [r for r in rows if r not in picked]
        rng.shuffle(pool)
        picked.extend(pool[: num_samples - len(picked)])
    picked = picked[:num_samples]
    tensors: list[torch.Tensor] = []
    for r in picked:
        rel = r.get("path") or r.get("file") or r.get("crop_path")
        p = Path(rel)
        if not p.is_absolute():
            p = (crops_root / p) if crops_root is not None else (manifest_path.parent / p)
        im = Image.open(p).convert("RGB")
        if im.size != (128, 128):
            w, h = im.size
            if w == 256 and h == 256:
                # Match Slot07GPUAugmentor eval FOV (s=0.62 -> central 159x159 -> 128x128)
                half = 0.62 * 128.0
                c0 = int(round(128.0 - half))
                c1 = int(round(128.0 + half))
                im = im.crop((c0, c0, c1, c1)).resize((128, 128), Image.Resampling.BILINEAR)
            else:
                im = im.resize((128, 128), Image.Resampling.BILINEAR)
        arr = np.transpose(np.asarray(im, dtype=np.float32), (2, 0, 1))
        hw = (arr - float(SLOT07_SPEC.in_zp)) * float(SLOT07_SPEC.in_scale)
        tensors.append(torch.from_numpy(hw))
    merged = torch.stack(tensors, dim=0)
    return [merged[i : i + batch_size] for i in range(0, merged.shape[0], batch_size)]


# ---------------------------------------------------------------------------
# Training Utilities (LR schedule, balanced sampler, export & contract check)
# ---------------------------------------------------------------------------


def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(max(prog, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def verify_and_export_nb(
    model_folded: FurNetWildAEDv5,
    calib_batches: list[torch.Tensor],
    out_dir: Path,
    *,
    nb_path: Path,
    dag_path: Path,
    parity_stim_u8: list[np.ndarray],
    stock_nab_path: Path,
    out_nab_path: Path | None = None,
    shards: int = 4,
) -> dict[str, Any]:
    """Export folded QAT model -> TVX1 -> NBG, run strict VPMN contract + parity check + optional NAB replace."""
    model_cpu = copy.deepcopy(model_folded).cpu().eval()
    dag, calib_stats, compile_log = export_aed_to_nbg(
        model_cpu,
        nb_path,
        calib_batches,
        slot_spec=SLOT07_SPEC,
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
    stock_bytes = stock_nab_path.read_bytes()
    stock_parsed = parse_nab(stock_bytes)
    stock_by_id = {e["model_id"]: e for e in stock_parsed["entries"]}
    cand_vpmn = parse_vpmn_info(nb_bytes)
    validate_replacement_contract(7, stock_by_id[7]["vpmn"], cand_vpmn)
    assert cand_vpmn["hw_target"] == 0xD4
    assert cand_vpmn["core_count"] == 1
    assert cand_vpmn["pool_size"] == 0, f"pool_size must be 0x0, got {cand_vpmn['pool_size']:#x}"
    assert cand_vpmn["axi_sram_size"] <= 0x100000
    assert cand_vpmn["vip_sram_size"] <= 0x200000
    assert len(nb_bytes) <= SLOT07_SPEC.stock_vpmn_size, f"nb size {len(nb_bytes)} > {SLOT07_SPEC.stock_vpmn_size}"

    # Parity check against simulate_tvx1_wildlife_reference on real stimuli
    out_shapes = SLOT07_SPEC.output_shapes_nchw
    hw_outs = run_nbg_batch_wsl(nb_path, parity_stim_u8, out_shapes, shards=shards, tag="p3_parity")
    ref_outs = [simulate_tvx1_wildlife_reference(dag, [arr]) for arr in parity_stim_u8]
    parity: list[dict[str, Any]] = []
    for k, tc in enumerate(SLOT07_SPEC.out_tensors):
        diffs = [np.abs(h[k].astype(np.int32) - r[k].astype(np.int32)).ravel() for h, r in zip(hw_outs, ref_outs)]
        all_d = np.concatenate(diffs)
        entry = {
            "index": k,
            "name": tc.name,
            "total_elems": int(all_d.size),
            "max_abs_diff": int(all_d.max()),
            "pct_le_2lsb": float((all_d <= 2).mean() * 100.0),
            "pct_le_1lsb": float((all_d <= 1).mean() * 100.0),
            "pct_exact": float((all_d == 0).mean() * 100.0),
        }
        parity.append(entry)
        print(
            f"[parity] OUT[{k}] {tc.name}: max={entry['max_abs_diff']} LSB | "
            f"<=2 LSB: {entry['pct_le_2lsb']:.3f}% | exact: {entry['pct_exact']:.3f}%"
        )

    nab_info = None
    if out_nab_path is not None:
        out_nab_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "tools" / "nab_tool.py"),
                "replace",
                "--nab",
                str(stock_nab_path),
                "--slot",
                f"7={nb_path}",
                "--out",
                str(out_nab_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        new_parsed = parse_nab(out_nab_path.read_bytes())
        new_by_id = {e["model_id"]: e for e in new_parsed["entries"]}
        changed = [mid for mid in sorted(stock_by_id) if new_by_id[mid]["sha256"] != stock_by_id[mid]["sha256"]]
        assert changed == [7], f"Expected changed_slots == [7], got {changed}"
        nab_info = {
            "path": str(out_nab_path),
            "size_bytes": out_nab_path.stat().st_size,
            "sha256": sha256_bytes(out_nab_path.read_bytes()),
            "changed_slots": changed,
        }
        print(f"[nab] Built {out_nab_path} ({nab_info['size_bytes']:,} B, changed_slots={changed})")

    mse_improved = sum(1 for st in calib_stats.values() if st["best_mse"] < st["naive_mse"])
    return {
        "nb_path": str(nb_path),
        "dag_path": str(dag_path),
        "nb_size_bytes": len(nb_bytes),
        "nb_sha256": sha256_bytes(nb_bytes),
        "stock_nb_size_bytes": SLOT07_SPEC.stock_vpmn_size,
        "vpmn": cand_vpmn,
        "mse_layers_improved": mse_improved,
        "mse_layers_total": len(calib_stats),
        "parity": parity,
        "nab": nab_info,
        "compile_log_tail": compile_log.strip().splitlines()[-5:],
    }


def _select_parity_stimuli(stim_dir: Path, count: int = 16) -> list[np.ndarray]:
    manifest = json.loads((stim_dir / "manifest.json").read_text(encoding="utf-8"))
    by_name = {it["name"]: it for it in manifest["stimuli"]}
    preferred = [
        "bird_01_toucan_left",
        "bird_03_macaw_blueyellow_left",
        "bird_04_cardinal_red_front",
        "bird_11_sparrow_front",
        "mam_01_cat_ginger_front",
        "mam_05_dog_brown_front",
        "mam_07_dog_terrier_right",
        "mam_18_giraffe_front",
        "neg_01_bark_knot",
        "neg_02_apple_twigs",
        "neg_03_citrus_foliage",
        "neg_08_birch_bark_twigs",
        "neg_09_uniform_gray_127",
        "occ_bluebeak_twig_partial",
        "occ_cat_mask_right_only",
        "occ_eagle_eye_masked",
    ]
    out: list[np.ndarray] = []
    for nm in preferred:
        if nm in by_name:
            im = np.asarray(Image.open(stim_dir / by_name[nm]["file"]).convert("RGB"), dtype=np.uint8)
            out.append(np.transpose(im, (2, 0, 1)).copy())
    if len(out) < count:
        for it in manifest["stimuli"]:
            if len(out) >= count:
                break
            im = np.asarray(Image.open(stim_dir / it["file"]).convert("RGB"), dtype=np.uint8)
            out.append(np.transpose(im, (2, 0, 1)).copy())
    return out[:count]


def _make_loader_and_aug(
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[DataLoader, DataLoader, Any, Any, dict[str, Any]]:
    if args.smoke:
        stim_dir = REPO_ROOT / "work" / "phase1" / "stimuli"
        train_ds = SmokeStimuliDataset(stim_dir, repeat=8)
        val_ds = SmokeStimuliDataset(stim_dir, repeat=1)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=min(32, len(val_ds)), shuffle=False, num_workers=0)
        return train_loader, val_loader, None, None, {"mode": "smoke", "train_len": len(train_ds), "val_len": len(val_ds)}

    ds_mod = _load_real_data_module()
    if ds_mod is None:
        raise RuntimeError("wildlife_af.dataset_aed not found yet; wait for @p3-data-builder or pass --smoke.")

    manifest_train = Path(args.manifest_train)
    manifest_val = Path(args.manifest_val)
    twig_dir = Path(args.twig_dir)

    train_ds = ds_mod.Slot07Dataset(manifest_train)
    val_ds = ds_mod.Slot07Dataset(manifest_val)

    # Balanced source-level sampling (preserves wild mammal AP-10K diversity & hard-twig negatives)
    sampler = None
    shuffle = True
    if args.balance_neg:
        src_fracs = {
            "nabirds": 0.33,
            "cub": 0.13,
            "ap10k": 0.28,
            "cat_dataset": 0.12,
            "coco_hard_neg": args.neg_fraction,
        }
        # Normalize non-neg fractions to sum to (1 - neg_fraction)
        pos_sum = sum(v for k, v in src_fracs.items() if k != "coco_hard_neg")
        pos_tgt = max(0.05, 1.0 - args.neg_fraction)
        for k in list(src_fracs.keys()):
            if k != "coco_hard_neg":
                src_fracs[k] = src_fracs[k] * (pos_tgt / pos_sum)
        n_ep = args.epoch_samples if args.epoch_samples > 0 else len(train_ds)
        sampler = train_ds.make_balanced_sampler(source_fractions=src_fracs, num_samples=n_ep)
        shuffle = False
        print(f"[data] Balanced source sampler: n_ep={n_ep} (raw_train={len(train_ds)}) fracs={ {k: round(v,3) for k,v in src_fracs.items()} }")

    num_w = args.num_workers
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_w,
        pin_memory=True,
        persistent_workers=(num_w > 0),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(1, num_w // 2) if num_w > 0 else 0,
        pin_memory=True,
        persistent_workers=(num_w > 0),
    )
    aug = ds_mod.Slot07GPUAugmentor(patch_dir=twig_dir, device=device, twig_prob=args.twig_prob, training=True)
    val_aug = ds_mod.Slot07GPUAugmentor(patch_dir=twig_dir, device=device, twig_prob=0.0, training=False)
    return (
        train_loader,
        val_loader,
        aug,
        val_aug,
        {"mode": "real", "train_len": len(train_ds), "val_len": len(val_ds)},
    )


def save_ckpt(path: Path, model: nn.Module, *, stage: str, epoch: int, stem_folded: bool, metrics: dict[str, Any], cfg: dict[str, Any]) -> None:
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


def train_main(args: argparse.Namespace) -> int:
    seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    out_dir = Path(args.run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_student = torch.device(args.device if torch.cuda.is_available() else "cpu")
    use_dino = not args.no_dino
    if use_dino and torch.cuda.device_count() >= 2:
        dev_teacher = torch.device(args.teacher_device)
    else:
        dev_teacher = dev_student
    use_amp = dev_student.type == "cuda"

    print(f"[init] student={dev_student} teacher={dev_teacher if use_dino else 'disabled'} amp={use_amp} bs={args.batch_size}")

    # Load frozen FP16 DINOv2-Large teacher on cuda:1
    teacher: FrozenDinoV2Teacher | None = None
    if use_dino:
        t0 = time.time()
        teacher = FrozenDinoV2Teacher(dev_teacher, model_name="dinov2_vitl14", weights_path=args.dino_weights)
        print(f"[dino] Loaded frozen FP16 dinov2_vitl14 on {dev_teacher} in {time.time() - t0:.1f}s")

    # DataLoaders & GPU Augmentor
    train_loader, val_loader, train_aug, val_aug, data_info = _make_loader_and_aug(args, dev_student)
    print(f"[data] {data_info}")

    # Build FurNetWildAEDv5
    model = build_smoke_aed_v5(
        use_dino_proj=use_dino,
        dino_dim=1024,
        dino_tap="dec4",
        use_fg_aux=True,
    ).to(dev_student)
    model_cfg = model.config_dict()
    ema = ModelEMA(model, decay=args.ema_decay)
    stem_folded = False  # Multi-branch training uses clean x_norm = (u8/255 - mean)/std; fold ONCE right before QAT!

    history: list[dict[str, Any]] = []
    best_score = -1e9
    best_mb_ckpt = out_dir / "best_multibranch_ema.pt"

    # Resume support for multi-branch stage if requested
    start_epoch = 0
    if args.resume_mb and Path(args.resume_mb).is_file():
        ck = torch.load(args.resume_mb, map_location=dev_student, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        ema.ema.load_state_dict(ck["state_dict"])
        stem_folded = bool(ck.get("stem_folded", False))
        start_epoch = int(ck.get("epoch", 0))
        best_score = float(ck.get("metrics", {}).get("score", -1e9))
        print(f"[resume] Loaded {args.resume_mb} at epoch={start_epoch} stem_folded={stem_folded} score={best_score:.2f}")

    # ------------------------------------------------------------------
    # Stage 1: Multi-Branch Training (QARepDBB + DINOv2 MGD + Anti-Twig)
    # ------------------------------------------------------------------
    if not args.qat_only and args.epochs > 0:
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        steps_per_epoch = max(1, len(train_loader))
        total_steps = args.epochs * steps_per_epoch
        warmup_steps = min(total_steps // 4, args.warmup_epochs * steps_per_epoch)
        global_step = start_epoch * steps_per_epoch

        for ep in range(start_epoch, args.epochs):
            t_ep = time.time()
            model.train()
            sums: dict[str, float] = {}
            n_it = 0
            n_imgs = 0

            for batch in train_loader:
                img_u8, kpts_256, cls_lbl, head_scale, is_neg = batch
                img_u8 = img_u8.to(dev_student, non_blocking=True)
                kpts_256 = kpts_256.to(dev_student, non_blocking=True)
                cls_lbl = cls_lbl.to(dev_student, non_blocking=True)
                head_scale = head_scale.to(dev_student, non_blocking=True)
                is_neg = is_neg.to(dev_student, non_blocking=True)

                lr_cur = cosine_warmup_lr(global_step, total_steps, warmup_steps, args.lr, args.min_lr)
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur

                if train_aug is None:
                    aug = _smoke_gpu_augment(img_u8, kpts_256, is_neg, training=True, twig_prob=args.twig_prob)
                else:
                    raw_aug = train_aug(img_u8, kpts_256, cls_lbl, head_scale, is_neg)
                    aug = _adapt_aug_batch(raw_aug, is_neg, head_scale)

                x_in = _normalize_imagenet_gpu(aug["student_01"])
                use_dino_step = (
                    teacher is not None
                    and (args.dino_until_epoch <= 0 or (ep + 1) <= args.dino_until_epoch)
                    and (args.dino_prob >= 1.0 or random.random() < args.dino_prob)
                )

                # Async Dual-GPU Overlap: launch DINOv2-Large on cuda:1 BEFORE student forward on cuda:0!
                t_dino_local = None
                if use_dino_step and teacher is not None:
                    t_dino_local = teacher.extract_patch_tokens_local(aug["teacher_norm"])

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(dev_student.type, dtype=torch.float16, enabled=use_amp):
                    out, keep_mask = forward_aed_with_mgd(
                        model, x_in, apply_dino=use_dino_step, mgd_mask_ratio=args.mgd_mask_ratio
                    )
                    t_dino = t_dino_local.to(device=dev_student, non_blocking=True) if t_dino_local is not None else None
                    loss, m = compute_aed_v5_losses(
                        out,
                        target_hm=aug["target_hm"],
                        target_xy_128=aug["target_xy_128"],
                        target_vis=aug["target_vis"],
                        target_cls=cls_lbl,
                        is_neg=is_neg,
                        occ_mask_128=aug.get("occ_mask"),
                        teacher_dino=t_dino,
                        mgd_keep_mask=keep_mask,
                        qat_hm_clamp=False,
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
                n_imgs += int(img_u8.shape[0])
                global_step += 1

            avg_tr = {k: v / max(1, n_it) for k, v in sums.items()}
            # Evaluate EMA model (or raw model on very early epochs)
            eval_mod = ema.ema if (not args.smoke and ep >= 2) else model
            val_m = evaluate_model(eval_mod, val_loader, val_aug, dev_student, stem_folded=False, use_amp=use_amp)
            dt = time.time() - t_ep
            ips = n_imgs / max(1e-3, dt)
            rec = {"stage": "multibranch", "epoch": ep + 1, "lr": lr_cur, "img_per_s": ips, "sec": dt, "train": avg_tr, "val": val_m}
            history.append(rec)
            print(
                f"[MB {ep+1:02d}/{args.epochs:02d}] {dt:.1f}s ({ips:.0f} img/s) lr={lr_cur:.2e} "
                f"loss={avg_tr['loss']:.3f} (hm={avg_tr['hm']:.3f} dsnt={avg_tr['dsnt_px']:.2f}px "
                f"cls={avg_tr['cls']:.3f} vis={avg_tr['vis']:.3f} neg={avg_tr['neg_peak']:.3f} "
                f"dino={avg_tr['dino_cos']:.3f}) | VAL pck4={val_m['eye_pck4']:.1f}% pck8={val_m['eye_pck8']:.1f}% "
                f"med={val_m['eye_med_px']:.2f}px cls={val_m['cls_acc']:.1f}% vis={val_m['vis_acc']:.1f}% "
                f"negFPR={val_m['neg_fpr']:.1f}% (max={val_m['neg_hm_max']:.3f})"
            )
            if val_m["score"] >= best_score:
                best_score = val_m["score"]
                save_ckpt(best_mb_ckpt, eval_mod, stage="multibranch_ema", epoch=ep + 1, stem_folded=False, metrics=val_m, cfg=model_cfg)
            if (ep + 1) % 8 == 0 or (ep + 1) == args.epochs:
                save_ckpt(out_dir / "last_multibranch.pt", model, stage="multibranch", epoch=ep + 1, stem_folded=False, metrics=val_m, cfg=model_cfg)

    # Free teacher GPU memory before QAT
    if teacher is not None:
        del teacher
        if dev_teacher.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 2: Folded-Graph QAT (fold stem ONCE -> fold QARepDBB+BN -> train on x_hw)
    # ------------------------------------------------------------------
    qat_model = build_smoke_aed_v5(
        use_dino_proj=False,
        dino_dim=1024,
        dino_tap="dec4",
        use_fg_aux=True,
    ).to(dev_student)

    load_path = Path(args.qat_init_ckpt) if args.qat_init_ckpt else best_mb_ckpt
    ck = torch.load(load_path, map_location=dev_student, weights_only=False)
    # Drop dino_proj weights cleanly (QAT disables dino_proj to sharpen exact OUT[0..3] heads!)
    sd_clean = {k: v for k, v in ck["state_dict"].items() if not k.startswith("dino_proj.")}
    missing, unexpected = qat_model.load_state_dict(sd_clean, strict=False)
    print(f"[qat-init] Loaded {load_path} (missing={missing}, unexpected={unexpected}, prev_stem_folded={ck.get('stem_folded', False)})")
    qat_model.eval()

    # Fold ImageNet [-1, 1] stem norm EXACTLY ONCE before converting to Folded-Graph QAT
    if not bool(ck.get("stem_folded", False)):
        with torch.no_grad():
            # Verify mathematical stem fold equivalence on interior pixels
            u8_probe = torch.randint(0, 256, (2, 3, 128, 128), device=dev_student, dtype=torch.float32)
            x_norm_probe = _normalize_imagenet_gpu(u8_probe / 255.0)
            x_hw_probe = _to_hw_input_gpu(u8_probe, is_u8=True)
            y_before = qat_model.enc1_1(x_norm_probe)
            qat_model.fold_imagenet_stem()
            y_after = qat_model.enc1_1(x_hw_probe)
            stem_diff = float((y_before[:, :, 1:-1, 1:-1] - y_after[:, :, 1:-1, 1:-1]).abs().max().item())
            print(f"[stem-fold] Folded ImageNet [-1,1] norm into enc1_1 ONCE (interior max_abs_diff={stem_diff:.3e})")
    stem_folded = True

    # Convert all QARepDBBBlock + ConvBNReLU(bn=True) in-place to FusedQATConv2d
    replaced = convert_model_to_folded_qat(
        qat_model,
        weight_qtype="per_channel",
        ema_decay=0.98 if args.smoke else 0.995,
        fold_conv_bn_blocks=True,
    )
    print(f"[qat] Converted {len(replaced)} blocks to FusedQATConv2d (per_channel INT8 + UINT8 asym act)")

    # Prime QAT activation EMA ranges over a few eval->train batches before taking optimizer steps
    qat_model.train()
    with torch.no_grad():
        for pi, batch in enumerate(train_loader):
            if pi >= (2 if args.smoke else 16):
                break
            img_u8, kpts_256, _cls_lbl, head_scale, is_neg = batch
            img_u8 = img_u8.to(dev_student, non_blocking=True)
            kpts_256 = kpts_256.to(dev_student, non_blocking=True)
            head_scale = head_scale.to(dev_student, non_blocking=True)
            is_neg = is_neg.to(dev_student, non_blocking=True)
            if train_aug is None:
                aug = _smoke_gpu_augment(img_u8, kpts_256, is_neg, training=False, twig_prob=0.35)
            else:
                raw_aug = train_aug(img_u8, kpts_256, _cls_lbl, head_scale, is_neg)
                aug = _adapt_aug_batch(raw_aug, is_neg, head_scale)
            x_hw = aug["student_hw"] if "student_hw" in aug else _to_hw_input_gpu(aug["student_01"])
            _ = qat_model.forward_train(x_hw)

    best_qat_score = -1e9
    best_qat_ckpt = Path(args.out_pt)
    if args.qat_epochs > 0:
        opt_q = torch.optim.AdamW(
            [p for p in qat_model.parameters() if p.requires_grad],
            lr=args.qat_lr,
            weight_decay=args.weight_decay * 0.25,
        )
        scaler_q = torch.amp.GradScaler("cuda", enabled=use_amp)
        steps_per_ep = max(1, len(train_loader))
        tot_q = args.qat_epochs * steps_per_ep
        g_q = 0
        # Stronger neg_peak during QAT to suppress quantized bark-knot spikes
        qat_lw = {"neg_peak": args.qat_neg_peak_weight, "dino_cos": 0.0, "dino_l2": 0.0}

        for ep in range(args.qat_epochs):
            t_ep = time.time()
            qat_model.train()
            sums = {}
            n_it = 0
            n_imgs = 0
            for batch in train_loader:
                img_u8, kpts_256, cls_lbl, head_scale, is_neg = batch
                img_u8 = img_u8.to(dev_student, non_blocking=True)
                kpts_256 = kpts_256.to(dev_student, non_blocking=True)
                cls_lbl = cls_lbl.to(dev_student, non_blocking=True)
                head_scale = head_scale.to(dev_student, non_blocking=True)
                is_neg = is_neg.to(dev_student, non_blocking=True)

                lr_cur = cosine_warmup_lr(g_q, tot_q, max(1, steps_per_ep // 4), args.qat_lr, args.qat_min_lr)
                for pg in opt_q.param_groups:
                    pg["lr"] = lr_cur

                if train_aug is None:
                    aug = _smoke_gpu_augment(img_u8, kpts_256, is_neg, training=True, twig_prob=args.twig_prob)
                else:
                    raw_aug = train_aug(img_u8, kpts_256, cls_lbl, head_scale, is_neg)
                    aug = _adapt_aug_batch(raw_aug, is_neg, head_scale)
                x_hw = aug["student_hw"] if "student_hw" in aug else _to_hw_input_gpu(aug["student_01"])

                opt_q.zero_grad(set_to_none=True)
                with torch.amp.autocast(dev_student.type, dtype=torch.float16, enabled=use_amp):
                    out, _ = forward_aed_with_mgd(qat_model, x_hw, apply_dino=False, mgd_mask_ratio=0.0)
                    loss, m = compute_aed_v5_losses(
                        out,
                        target_hm=aug["target_hm"],
                        target_xy_128=aug["target_xy_128"],
                        target_vis=aug["target_vis"],
                        target_cls=cls_lbl,
                        is_neg=is_neg,
                        occ_mask_128=aug.get("occ_mask"),
                        qat_hm_clamp=True,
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
                n_imgs += int(img_u8.shape[0])
                g_q += 1

            avg_tr = {k: v / max(1, n_it) for k, v in sums.items()}
            val_m = evaluate_model(qat_model, val_loader, val_aug, dev_student, stem_folded=True, use_amp=use_amp)
            dt = time.time() - t_ep
            ips = n_imgs / max(1e-3, dt)
            rec = {"stage": "qat", "epoch": ep + 1, "lr": lr_cur, "img_per_s": ips, "sec": dt, "train": avg_tr, "val": val_m}
            history.append(rec)
            print(
                f"[QAT {ep+1:02d}/{args.qat_epochs:02d}] {dt:.1f}s ({ips:.0f} img/s) lr={lr_cur:.2e} "
                f"loss={avg_tr['loss']:.3f} (hm={avg_tr['hm']:.3f} dsnt={avg_tr['dsnt_px']:.2f}px "
                f"cls={avg_tr['cls']:.3f} vis={avg_tr['vis']:.3f} neg={avg_tr['neg_peak']:.3f}) | "
                f"VAL pck4={val_m['eye_pck4']:.1f}% pck8={val_m['eye_pck8']:.1f}% med={val_m['eye_med_px']:.2f}px "
                f"cls={val_m['cls_acc']:.1f}% vis={val_m['vis_acc']:.1f}% negFPR={val_m['neg_fpr']:.1f}% (max={val_m['neg_hm_max']:.3f})"
            )
            if val_m["score"] >= best_qat_score:
                best_qat_score = val_m["score"]
                save_ckpt(best_qat_ckpt, qat_model, stage="folded_qat", epoch=ep + 1, stem_folded=True, metrics=val_m, cfg=qat_model.config_dict())
    else:
        val_m = evaluate_model(qat_model, val_loader, val_aug, dev_student, stem_folded=True, use_amp=use_amp)
        save_ckpt(best_qat_ckpt, qat_model, stage="folded_qat", epoch=0, stem_folded=True, metrics=val_m, cfg=qat_model.config_dict())

    # Reload best QAT checkpoint for export
    best_ck = torch.load(best_qat_ckpt, map_location="cpu", weights_only=False)
    qat_model.cpu().load_state_dict(best_ck["state_dict"])
    qat_model.eval()
    qat_model.strip_training_heads()

    # Save training history
    hist_path = out_dir / "train_history.json"
    hist_path.write_text(json.dumps({"data": data_info, "history": history, "best_qat_metrics": best_ck["metrics"]}, indent=2) + "\n", encoding="utf-8")

    # Export TVX1 -> NBG -> contract + parity + optional NAB replace
    if not args.skip_export:
        if not args.smoke and args.manifest_val and Path(args.manifest_val).is_file():
            calib_batches = build_calibration_batches_from_manifest(
                Path(args.manifest_val),
                crops_root=Path(args.crops_root) if args.crops_root else None,
                num_samples=128,
                batch_size=8,
            )
        else:
            calib_batches = build_calibration_batches(val_loader, val_aug, num_samples=min(128, data_info["val_len"]), batch_size=8)
        parity_u8 = _select_parity_stimuli(REPO_ROOT / "work" / "phase1" / "stimuli", count=16)
        exp_res = verify_and_export_nb(
            qat_model,
            calib_batches,
            out_dir,
            nb_path=Path(args.out_nb),
            dag_path=Path(args.out_dag),
            parity_stim_u8=parity_u8,
            stock_nab_path=REPO_ROOT / "work" / "stock" / "default.nab",
            out_nab_path=Path(args.out_nab) if args.out_nab else None,
            shards=4,
        )
        (out_dir / "export_summary.json").write_text(json.dumps(exp_res, indent=2) + "\n", encoding="utf-8")
        print(f"[export] DONE size={exp_res['nb_size_bytes']:,} B pool=0x{exp_res['vpmn']['pool_size']:x} -> {exp_res['nb_path']}")
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="Run fast smoke test on Phase 1 stimuli")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--teacher-device", default="cuda:1")
    ap.add_argument("--dino-weights", default=str(REPO_ROOT / "work" / "phase3" / "train_run" / "dinov2_vitl14_pretrain.pth"))
    ap.add_argument("--no-dino", action="store_true")
    ap.add_argument("--dino-prob", type=float, default=1.0)
    ap.add_argument("--dino-until-epoch", type=int, default=0, help="0 means all epochs")
    ap.add_argument("--neg-fraction", type=float, default=0.14)
    ap.add_argument("--bird-fraction", type=float, default=0.425)
    ap.add_argument("--epoch-samples", type=int, default=49152, help="0 uses full train_ds length")
    ap.add_argument("--manifest-train", default=str(REPO_ROOT / "work" / "datasets" / "wildlife_s07" / "manifest_train.jsonl"))
    ap.add_argument("--manifest-val", default=str(REPO_ROOT / "work" / "datasets" / "wildlife_s07" / "manifest_val.jsonl"))
    ap.add_argument("--crops-root", default=None)
    ap.add_argument("--twig-dir", default=str(REPO_ROOT / "work" / "datasets" / "anti_twig" / "patches_rgba"))
    ap.add_argument("--balance-neg", action="store_true", default=True)
    ap.add_argument("--no-balance-neg", dest="balance_neg", action="store_false")
    ap.add_argument("--twig-prob", type=float, default=0.45)
    ap.add_argument("--mgd-mask-ratio", type=float, default=0.35)
    ap.add_argument("--batch-size", type=int, default=192)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--min-lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--qat-epochs", type=int, default=6)
    ap.add_argument("--qat-lr", type=float, default=8e-5)
    ap.add_argument("--qat-min-lr", type=float, default=1e-5)
    ap.add_argument("--qat-neg-peak-weight", type=float, default=1.5)
    ap.add_argument("--qat-only", action="store_true")
    ap.add_argument("--qat-init-ckpt", default=None)
    ap.add_argument("--resume-mb", default=None)
    ap.add_argument("--skip-export", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--run-dir", default=str(REPO_ROOT / "work" / "phase3" / "train_run"))
    ap.add_argument("--out-pt", default=str(REPO_ROOT / "work" / "phase3" / "slot_07_v5.pt"))
    ap.add_argument("--out-dag", default=str(REPO_ROOT / "work" / "phase3" / "slot_07_v5.tvx1"))
    ap.add_argument("--out-nb", default=str(REPO_ROOT / "work" / "phase3" / "slot_07_v5.nb"))
    ap.add_argument("--out-nab", default=str(REPO_ROOT / "work" / "phase3" / "custom_default_wild_p1.nab"))
    return ap.parse_args()


if __name__ == "__main__":
    raise SystemExit(train_main(parse_args()))
