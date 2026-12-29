# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Unified multi-scale Slot #08 detection dataset builder, loader & GPU-vectorized augmentor.

Sources combined (all reused locally from `work/datasets/_raw/` and `work/coco/`):
  - `cub`          (CUB-200-2011, 200 bird species):      `1=bird_body` + tight `2=bird_head` (`has_head_gt=True`)
  - `nabirds`      (NABirds, 555 NA bird species):        `1=bird_body` + tight `2=bird_head` (`has_head_gt=True`)
  - `ap10k`        (AP-10K, 54 mammal species, multi):    `3=animal_body` + tight `4=animal_head` (per-instance; unlabeled head -> ignore)
  - `cat_dataset`  (CAT_DATASET, ~9.9k cats, 9 pts):      `4=animal_head` (`has_body_gt=False`, `has_head_gt=True`)
  - `coco_wild`    (COCO train/val2017 wildlife/birds):   `1=bird_body` / `3=animal_body` (`has_head_gt=False`, body boxes added to `ignore_head`)
  - `coco_hard_neg`(COCO animal/person-free forest/twig): `is_neg=1`, `boxes=[]`, `>= 6,000` frames

Class IDs matching `wildlife_af.anchor_codec08.CLASS_NAMES_S08`:
  `0 = bg`, `1 = bird_body`, `2 = bird_head`, `3 = animal_body`, `4 = animal_head`.

CLI build & QA:
  `python -m wildlife_af.dataset_det --build`
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, WeightedRandomSampler

from wildlife_af.dataset_aed import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    _make_gaussian_kernel_2d,
    load_rgba_patch_bank,
)
from wildlife_af.schema import SLOT08_SPEC

REPO_ROOT = Path(__file__).resolve().parent.parent

MAX_BOXES: int = 40
MAX_IGNORE: int = 32
DEFAULT_CANVAS_SIZE: int = 640

IGNORE_NONE: int = 0
IGNORE_BIRD_HEAD: int = 1   # unannotated bird head inside bird_body box
IGNORE_ANIMAL_HEAD: int = 2 # unannotated animal head inside animal_body box
IGNORE_CROWD: int = 3       # COCO iscrowd region (suppress any negative penalty inside)

COCO_WILDLIFE_CLASS_MAP: dict[str, int] = {
    "bird": 1,
    "cat": 3,
    "dog": 3,
    "horse": 3,
    "sheep": 3,
    "cow": 3,
    "elephant": 3,
    "bear": 3,
    "zebra": 3,
    "giraffe": 3,
}

FORBIDDEN_NEG_CAT_NAMES: set[str] = {
    "person",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "teddy bear",
}

PREFERRED_NEG_WORDS: tuple[str, ...] = (
    "tree", "branch", "twig", "bark", "forest", "woods", "bush", "leaf", "leaves",
    "foliage", "grass", "reed", "weed", "fence", "wire", "plant", "garden", "park",
    "trunk", "log", "stick", "hedge", "vine", "fern", "pine", "bamboo", "nest",
    "flower", "rock", "moss", "jungle", "field", "meadow", "swamp", "brush", "mesh",
    "chain link", "railing", "palm", "shrub", "ivy", "stump",
)

BAD_NEG_WORDS: tuple[str, ...] = (
    "man", "woman", "boy", "girl", "child", "people", "person", "kid", "guy", "lady",
    "dog", "cat", "bird", "duck", "owl", "eagle", "hawk", "bear", "deer", "horse",
    "cow", "sheep", "goat", "elephant", "giraffe", "zebra", "monkey", "fox", "wolf",
    "rabbit", "squirrel", "animal", "pet", "teddy", "stuffed", "statue", "doll", "face",
)

# ---------------------------------------------------------------------------
# Fast Dataset & GPU-Vectorized Augmentor
# ---------------------------------------------------------------------------


def _load_manifest_det(manifest_path: str | Path) -> list[dict[str, Any]]:
    mp = Path(manifest_path)
    base = mp.parent
    records: list[dict[str, Any]] = []
    with mp.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            p = Path(rec["path"])
            if not p.is_absolute():
                p = (base / p).resolve()
            rec["abs_path"] = str(p)
            records.append(rec)
    return records


def _read_padded_rgb_u8(path: Path, canvas_size: int = DEFAULT_CANVAS_SIZE) -> tuple[torch.Tensor, int, int]:
    """Decode JPEG/PNG to top-left aligned `(3, canvas, canvas)` uint8 RGB padded with 128."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    h, w = bgr.shape[:2]
    if max(h, w) > canvas_size:
        s = float(canvas_size) / float(max(h, w))
        nw = max(1, int(round(w * s)))
        nh = max(1, int(round(h * s)))
        bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        h, w = nh, nw
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    canvas = np.full((canvas_size, canvas_size, 3), 128, dtype=np.uint8)
    canvas[:h, :w, :] = rgb
    return torch.from_numpy(np.ascontiguousarray(canvas.transpose(2, 0, 1))), w, h


class Slot08Dataset(Dataset):
    """Lightweight pre-scaled max-640px wildlife detection + hard-negative dataset.

    Returns dict of fixed-shape tensors (stacks natively with default DataLoader collate):
      - `img_u8`:       `uint8`   `[3, 640, 640]` RGB top-left padded with 128
      - `boxes`:        `float32` `[MAX_BOXES, 4]` xyxy in unpadded `[0..w, 0..h]` px
      - `labels`:       `long`    `[MAX_BOXES]` (`0=pad, 1..4=CLASS_NAMES_S08`)
      - `ignore_boxes`: `float32` `[MAX_IGNORE, 4]` xyxy in unpadded `[0..w, 0..h]` px
      - `ignore_kinds`: `long`    `[MAX_IGNORE]` (`0=pad, 1=ign_bird_head, 2=ign_animal_head, 3=ign_crowd`)
      - `orig_wh`:      `float32` `[2]` actual `(w, h)` inside the `640x640` canvas
      - `has_head_gt`:  `bool`    scalar
      - `has_body_gt`:  `bool`    scalar
      - `is_neg`:       `long`    scalar (`0` or `1`)
    """

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        canvas_size: int = DEFAULT_CANVAS_SIZE,
        max_boxes: int = MAX_BOXES,
        max_ignore: int = MAX_IGNORE,
        sources: set[str] | None = None,
        only_neg: bool | None = None,
    ):
        self.manifest_path = Path(manifest_path)
        self.canvas_size = int(canvas_size)
        self.max_boxes = int(max_boxes)
        self.max_ignore = int(max_ignore)
        raw = _load_manifest_det(self.manifest_path)
        if sources is not None:
            raw = [r for r in raw if r.get("source") in sources]
        if only_neg is not None:
            flag = 1 if only_neg else 0
            raw = [r for r in raw if int(r.get("is_neg", 0)) == flag]
        self.records = raw
        self.paths: list[str] = [r["abs_path"] for r in raw]
        self.sources: list[str] = [str(r.get("source", "")) for r in raw]
        self.is_neg = np.array([int(r.get("is_neg", 0)) for r in raw], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx]
        img_u8, w_actual, h_actual = _read_padded_rgb_u8(Path(self.paths[idx]), self.canvas_size)
        w_rec = float(rec.get("w", w_actual))
        h_rec = float(rec.get("h", h_actual))
        sx = float(w_actual) / max(1.0, w_rec)
        sy = float(h_actual) / max(1.0, h_rec)

        boxes_t = torch.zeros((self.max_boxes, 4), dtype=torch.float32)
        labels_t = torch.zeros((self.max_boxes,), dtype=torch.long)
        raw_boxes = rec.get("boxes", [])
        raw_labels = rec.get("labels", [])
        n_b = min(len(raw_boxes), self.max_boxes)
        for i in range(n_b):
            x0, y0, x1, y1 = raw_boxes[i]
            boxes_t[i, 0] = x0 * sx
            boxes_t[i, 1] = y0 * sy
            boxes_t[i, 2] = x1 * sx
            boxes_t[i, 3] = y1 * sy
            labels_t[i] = int(raw_labels[i])

        ign_b_t = torch.zeros((self.max_ignore, 4), dtype=torch.float32)
        ign_k_t = torch.zeros((self.max_ignore,), dtype=torch.long)
        raw_ign_b = rec.get("ignore_boxes", [])
        raw_ign_k = rec.get("ignore_kinds", [])
        n_i = min(len(raw_ign_b), self.max_ignore)
        for i in range(n_i):
            x0, y0, x1, y1 = raw_ign_b[i]
            ign_b_t[i, 0] = x0 * sx
            ign_b_t[i, 1] = y0 * sy
            ign_b_t[i, 2] = x1 * sx
            ign_b_t[i, 3] = y1 * sy
            ign_k_t[i] = int(raw_ign_k[i])

        return {
            "img_u8": img_u8,
            "boxes": boxes_t,
            "labels": labels_t,
            "ignore_boxes": ign_b_t,
            "ignore_kinds": ign_k_t,
            "orig_wh": torch.tensor([float(w_actual), float(h_actual)], dtype=torch.float32),
            "has_head_gt": torch.tensor(bool(rec.get("has_head_gt", True)), dtype=torch.bool),
            "has_body_gt": torch.tensor(bool(rec.get("has_body_gt", True)), dtype=torch.bool),
            "is_neg": torch.tensor(int(rec.get("is_neg", 0)), dtype=torch.long),
        }

    def make_balanced_sampler(
        self,
        *,
        source_fractions: dict[str, float] | None = None,
        num_samples: int | None = None,
    ) -> WeightedRandomSampler:
        fracs = source_fractions or {
            "nabirds": 0.26,
            "cub": 0.10,
            "ap10k": 0.22,
            "cat_dataset": 0.08,
            "coco_wild": 0.22,
            "coco_hard_neg": 0.12,
        }
        src_arr = np.asarray(self.sources, dtype=object)
        w = np.zeros(len(self.sources), dtype=np.float64)
        for src_name, frac in fracs.items():
            if frac <= 0.0:
                continue
            mask = src_arr == src_name
            cnt = int(mask.sum())
            if cnt > 0:
                w[mask] = float(frac) / cnt
        if w.sum() <= 0:
            w[:] = 1.0
        return WeightedRandomSampler(
            weights=torch.from_numpy(w),
            num_samples=int(num_samples or len(self.sources)),
            replacement=True,
        )


class Slot08GPUAugmentor(nn.Module):
    """100% GPU-vectorized augmentor for Slot #08 (`320x320` student + clean `280x280` DINOv2-Large teacher).

    Applies:
      1. 50% horizontal flip inside true unpadded `[0..w, 0..h]` bounds.
      2. Random multi-scale letterbox / zoom-out (`0.35..1.0`), slight zoom (`0.85..1.25`), or crop
         (`0.55..0.90`) mapping identically into `320x320` student AND `280x280` teacher (`20x20` patch grid).
      3. 45% Full-Frame RGBA Anti-Twig occlusion (branches/reeds/wires/bokeh leaves) on student ONLY.
      4. Photometric jitter + low-light sensor noise on student ONLY.
      5. Exact Slot #08 UINT8 rounding + `(u8 - 128) * in_scale` scaling.
    """

    def __init__(
        self,
        patch_dir: str | Path | None = None,
        *,
        canvas_size: int = DEFAULT_CANVAS_SIZE,
        student_size: int = 320,
        teacher_size: int = 280,
        twig_prob: float = 0.45,
        twig_prob_neg: float = 0.20,
        twig_max_count: int = 4,
        flip_prob: float = 0.50,
        min_box_px: float = 5.0,
        min_keep_area: float = 0.25,
        photometric_prob: float = 0.85,
        noise_prob: float = 0.30,
        device: str | torch.device = "cuda",
        patch_bank_u8: torch.Tensor | None = None,
        training: bool = True,
    ):
        super().__init__()
        self.canvas_size = int(canvas_size)
        self.student_size = int(student_size)
        self.teacher_size = int(teacher_size)
        self.twig_prob = float(twig_prob)
        self.twig_prob_neg = float(twig_prob_neg)
        self.twig_max_count = int(twig_max_count)
        self.flip_prob = float(flip_prob)
        self.min_box_px = float(min_box_px)
        self.min_keep_area = float(min_keep_area)
        self.photometric_prob = float(photometric_prob)
        self.noise_prob = float(noise_prob)
        self.training_aug = bool(training)

        self.register_buffer("imnet_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("imnet_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

        k_small = _make_gaussian_kernel_2d(5, 1.2, torch.device("cpu"), torch.float32)
        k_med = _make_gaussian_kernel_2d(9, 2.4, torch.device("cpu"), torch.float32)
        self.register_buffer("blur_k_small", k_small.view(1, 1, 5, 5).repeat(4, 1, 1, 1))
        self.register_buffer("blur_k_med", k_med.view(1, 1, 9, 9).repeat(4, 1, 1, 1))

        if patch_bank_u8 is not None:
            self.register_buffer("patch_bank", patch_bank_u8.to(dtype=torch.uint8).contiguous())
        elif patch_dir is not None:
            self.register_buffer("patch_bank", load_rgba_patch_bank(patch_dir, patch_size=256))
        else:
            self.patch_bank = None  # type: ignore[assignment]

        self.to(torch.device(device))

    def _transform_boxes(
        self,
        boxes: torch.Tensor,
        valid_mask: torch.Tensor,
        scale_xy: torch.Tensor,
        offset_xy: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map `[B, N, 4]` xyxy from unpadded src px -> `[0, student_size]` & filter clipped tiny boxes."""
        s = float(self.student_size)
        orig_w = (boxes[..., 2] - boxes[..., 0]).clamp(min=0.0)
        orig_h = (boxes[..., 3] - boxes[..., 1]).clamp(min=0.0)
        orig_area = (orig_w * orig_h) * (scale_xy[:, 0:1] * scale_xy[:, 1:2])

        x0 = (boxes[..., 0] * scale_xy[:, 0:1] + offset_xy[:, 0:1]).clamp(0.0, s)
        y0 = (boxes[..., 1] * scale_xy[:, 1:2] + offset_xy[:, 1:2]).clamp(0.0, s)
        x1 = (boxes[..., 2] * scale_xy[:, 0:1] + offset_xy[:, 0:1]).clamp(0.0, s)
        y1 = (boxes[..., 3] * scale_xy[:, 1:2] + offset_xy[:, 1:2]).clamp(0.0, s)
        bw = (x1 - x0).clamp(min=0.0)
        bh = (y1 - y0).clamp(min=0.0)
        new_area = bw * bh
        keep = (
            valid_mask
            & (bw >= self.min_box_px)
            & (bh >= self.min_box_px)
            & (new_area >= self.min_keep_area * orig_area.clamp(min=1e-4))
        )
        out = torch.stack([x0, y0, x1, y1], dim=-1) * keep.unsqueeze(-1).to(boxes.dtype)
        return out, keep

    def _sample_geom(
        self, orig_wh: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(theta [B,2,3], scale_xy [B,2], offset_xy [B,2])` for `src_px -> 320px`."""
        bsz = orig_wh.shape[0]
        dev = orig_wh.device
        s_dst = float(self.student_size)
        c_src = float(self.canvas_size)
        w = orig_wh[:, 0].clamp(min=16.0)
        h = orig_wh[:, 1].clamp(min=16.0)
        fit_s = s_dst / torch.maximum(w, h)

        if not self.training_aug:
            sc = fit_s
            tx = 0.5 * (s_dst - w * sc)
            ty = 0.5 * (s_dst - h * sc)
        else:
            mode = torch.rand((bsz,), device=dev)
            # Mode 0 (45%): Zoom-out / letterbox (teaches tiny/distant wildlife at S=40/20!)
            s0 = fit_s * torch.empty((bsz,), device=dev).uniform_(0.35, 1.00)
            max_tx0 = (s_dst - w * s0).clamp(min=0.0)
            max_ty0 = (s_dst - h * s0).clamp(min=0.0)
            tx0 = torch.rand((bsz,), device=dev) * max_tx0
            ty0 = torch.rand((bsz,), device=dev) * max_ty0

            # Mode 1 (40%): Standard letterbox / mild zoom (0.85..1.25)
            s1 = fit_s * torch.empty((bsz,), device=dev).uniform_(0.85, 1.25)
            tx1 = 0.5 * (s_dst - w * s1) + torch.empty((bsz,), device=dev).uniform_(-0.08, 0.08) * s_dst
            ty1 = 0.5 * (s_dst - h * s1) + torch.empty((bsz,), device=dev).uniform_(-0.08, 0.08) * s_dst

            # Mode 2 (15%): Closer crop (1.15..1.80)
            s2 = fit_s * torch.empty((bsz,), device=dev).uniform_(1.15, 1.80)
            lo_x = (s_dst - w * s2).clamp(max=0.0)
            lo_y = (s_dst - h * s2).clamp(max=0.0)
            tx2 = lo_x * torch.rand((bsz,), device=dev)
            ty2 = lo_y * torch.rand((bsz,), device=dev)

            use0 = mode < 0.45
            use1 = (mode >= 0.45) & (mode < 0.85)
            sc = torch.where(use0, s0, torch.where(use1, s1, s2))
            tx = torch.where(use0, tx0, torch.where(use1, tx1, tx2))
            ty = torch.where(use0, ty0, torch.where(use1, ty1, ty2))

        scale_xy = torch.stack([sc, sc], dim=-1)
        offset_xy = torch.stack([tx, ty], dim=-1)

        # Convert src_px = (dst_px - offset) / sc into normalized [-1, 1] affine_grid theta (dst -> src)
        inv_sc = 1.0 / sc
        a = inv_sc * (s_dst / c_src)
        bx = (2.0 * inv_sc * (0.5 * s_dst - tx)) / c_src - 1.0
        by = (2.0 * inv_sc * (0.5 * s_dst - ty)) / c_src - 1.0

        theta = torch.zeros((bsz, 2, 3), device=dev, dtype=torch.float32)
        theta[:, 0, 0] = a
        theta[:, 1, 1] = a
        theta[:, 0, 2] = bx
        theta[:, 1, 2] = by
        return theta, scale_xy, offset_xy

    def _apply_twig_occlusion(
        self, student_01: torch.Tensor, is_neg: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, _, h, w = student_01.shape
        dev = student_01.device
        occ_alpha = torch.zeros((bsz, 1, h, w), device=dev, dtype=torch.float32)
        if self.patch_bank is None or self.patch_bank.shape[0] == 0 or not self.training_aug:
            return student_01, occ_alpha

        probs = torch.where(is_neg > 0, self.twig_prob_neg, self.twig_prob)
        do_twig = torch.rand((bsz,), device=dev) < probs
        if not do_twig.any():
            return student_01, occ_alpha

        active_idx = torch.nonzero(do_twig, as_tuple=False).squeeze(1)
        m = int(active_idx.numel())
        n_patches = int(self.patch_bank.shape[0])
        out = student_01.clone()
        sub_img = out[active_idx]
        sub_occ = torch.zeros((m, 1, h, w), device=dev, dtype=torch.float32)
        num_twigs = torch.randint(1, self.twig_max_count + 1, (m,), device=dev)

        for layer_i in range(self.twig_max_count):
            layer_on = num_twigs > layer_i
            if not layer_on.any():
                break
            p_ids = torch.randint(0, n_patches, (m,), device=dev)
            patches = self.patch_bank[p_ids].to(dtype=torch.float32) * (1.0 / 255.0)
            angle = torch.empty((m,), device=dev).uniform_(-math.pi, math.pi)
            sc = torch.empty((m,), device=dev).uniform_(0.35, 1.15)
            inv_sc = 1.0 / sc
            flip_p = torch.where(torch.rand((m,), device=dev) < 0.5, -1.0, 1.0)
            ca = torch.cos(angle)
            sa = torch.sin(angle)
            cx = torch.empty((m,), device=dev).uniform_(-0.85, 0.85)
            cy = torch.empty((m,), device=dev).uniform_(-0.85, 0.85)

            theta = torch.zeros((m, 2, 3), device=dev, dtype=torch.float32)
            theta[:, 0, 0] = flip_p * inv_sc * ca
            theta[:, 0, 1] = -inv_sc * sa
            theta[:, 1, 0] = flip_p * inv_sc * sa
            theta[:, 1, 1] = inv_sc * ca
            theta[:, 0, 2] = -(theta[:, 0, 0] * cx + theta[:, 0, 1] * cy)
            theta[:, 1, 2] = -(theta[:, 1, 0] * cx + theta[:, 1, 1] * cy)

            grid = F.affine_grid(theta, (m, 4, h, w), align_corners=False)
            warped = F.grid_sample(patches, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

            blur_r = torch.rand((m,), device=dev)
            use_small = blur_r < 0.30
            use_med = (blur_r >= 0.30) & (blur_r < 0.45)
            if use_small.any():
                idx_s = torch.nonzero(use_small, as_tuple=False).squeeze(1)
                ps = warped[idx_s]
                rgba_p = torch.cat([ps[:, :3] * ps[:, 3:4], ps[:, 3:4]], dim=1)
                blurred = F.conv2d(rgba_p, self.blur_k_small, padding=2, groups=4)
                a_b = blurred[:, 3:4].clamp(min=1e-4)
                warped[idx_s] = torch.cat([(blurred[:, :3] / a_b).clamp(0.0, 1.0), blurred[:, 3:4].clamp(0.0, 1.0)], dim=1)
            if use_med.any():
                idx_m = torch.nonzero(use_med, as_tuple=False).squeeze(1)
                pm = warped[idx_m]
                rgba_p = torch.cat([pm[:, :3] * pm[:, 3:4], pm[:, 3:4]], dim=1)
                blurred = F.conv2d(rgba_p, self.blur_k_med, padding=4, groups=4)
                a_b = blurred[:, 3:4].clamp(min=1e-4)
                warped[idx_m] = torch.cat([(blurred[:, :3] / a_b).clamp(0.0, 1.0), blurred[:, 3:4].clamp(0.0, 1.0)], dim=1)

            gain = torch.empty((m, 3, 1, 1), device=dev).uniform_(0.45, 1.35)
            tint = torch.empty((m, 3, 1, 1), device=dev).uniform_(-0.08, 0.08)
            opacity_scale = torch.empty((m, 1, 1, 1), device=dev).uniform_(0.65, 1.0)
            rgb_t = (warped[:, :3] * gain + tint).clamp(0.0, 1.0)
            a_t = (warped[:, 3:4] * opacity_scale * layer_on.to(torch.float32).view(m, 1, 1, 1)).clamp(0.0, 1.0)
            sub_img = sub_img * (1.0 - a_t) + rgb_t * a_t
            sub_occ = 1.0 - (1.0 - sub_occ) * (1.0 - a_t)

        out[active_idx] = sub_img
        occ_alpha[active_idx] = sub_occ
        return out, occ_alpha

    def _apply_photometric_and_noise(self, img_01: torch.Tensor) -> torch.Tensor:
        if not self.training_aug:
            return img_01
        bsz = img_01.shape[0]
        dev = img_01.device
        out = img_01
        do_photo = (torch.rand((bsz,), device=dev) < self.photometric_prob).view(bsz, 1, 1, 1)
        contrast = torch.where(do_photo, torch.empty((bsz, 1, 1, 1), device=dev).uniform_(0.72, 1.32), torch.ones((bsz, 1, 1, 1), device=dev))
        brightness = torch.where(do_photo, torch.empty((bsz, 1, 1, 1), device=dev).uniform_(-0.14, 0.14), torch.zeros((bsz, 1, 1, 1), device=dev))
        mean_l = out.mean(dim=(2, 3), keepdim=True)
        out = ((out - mean_l) * contrast + mean_l + brightness).clamp(0.0, 1.0)
        sat = torch.where(do_photo, torch.empty((bsz, 1, 1, 1), device=dev).uniform_(0.60, 1.40), torch.ones((bsz, 1, 1, 1), device=dev))
        gray = 0.299 * out[:, 0:1] + 0.587 * out[:, 1:2] + 0.114 * out[:, 2:3]
        out = (gray + (out - gray) * sat).clamp(0.0, 1.0)
        wb = torch.where(do_photo, torch.empty((bsz, 3, 1, 1), device=dev).uniform_(0.88, 1.12), torch.ones((bsz, 3, 1, 1), device=dev))
        out = (out * wb).clamp(0.0, 1.0)
        gamma = torch.where(do_photo, torch.empty((bsz, 1, 1, 1), device=dev).uniform_(0.78, 1.32), torch.ones((bsz, 1, 1, 1), device=dev))
        out = out.clamp(min=1e-5).pow(gamma)
        do_noise = (torch.rand((bsz,), device=dev) < self.noise_prob).to(torch.float32).view(bsz, 1, 1, 1)
        sigma = torch.empty((bsz, 1, 1, 1), device=dev).uniform_(0.010, 0.048) * do_noise
        dark_gain = torch.where(do_noise > 0.5, torch.empty((bsz, 1, 1, 1), device=dev).uniform_(0.65, 1.0), torch.ones((bsz, 1, 1, 1), device=dev))
        out = out * dark_gain
        shot_std = sigma * (0.4 + 0.6 * torch.sqrt(out.clamp(min=0.0)))
        return (out + torch.randn_like(out) * shot_std).clamp(0.0, 1.0)

    @torch.no_grad()
    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        dev = self.imnet_mean.device
        x_src = batch["img_u8"].to(device=dev, non_blocking=True, dtype=torch.float32) * (1.0 / 255.0)
        boxes = batch["boxes"].to(device=dev, non_blocking=True, dtype=torch.float32).clone()
        labels = batch["labels"].to(device=dev, non_blocking=True, dtype=torch.long).clone()
        ign_b = batch["ignore_boxes"].to(device=dev, non_blocking=True, dtype=torch.float32).clone()
        ign_k = batch["ignore_kinds"].to(device=dev, non_blocking=True, dtype=torch.long).clone()
        orig_wh = batch["orig_wh"].to(device=dev, non_blocking=True, dtype=torch.float32)
        has_head_gt = batch["has_head_gt"].to(device=dev, non_blocking=True, dtype=torch.bool)
        has_body_gt = batch["has_body_gt"].to(device=dev, non_blocking=True, dtype=torch.bool)
        is_neg = batch["is_neg"].to(device=dev, non_blocking=True, dtype=torch.long)

        bsz = x_src.shape[0]
        # 1. Horizontal flip inside real unpadded [0..w, 0..h] region
        if self.training_aug and self.flip_prob > 0.0:
            do_flip = torch.rand((bsz,), device=dev) < self.flip_prob
            if do_flip.any():
                # Flip valid image stripe per sample using grid_sample to handle variable widths cleanly
                f_idx = torch.nonzero(do_flip, as_tuple=False).squeeze(1)
                c_src = float(self.canvas_size)
                wf = orig_wh[f_idx, 0]
                th_f = torch.zeros((f_idx.numel(), 2, 3), device=dev, dtype=torch.float32)
                th_f[:, 0, 0] = -1.0
                th_f[:, 0, 2] = 2.0 * wf / c_src - 2.0
                th_f[:, 1, 1] = 1.0
                g_f = F.affine_grid(th_f, (f_idx.numel(), 3, self.canvas_size, self.canvas_size), align_corners=False)
                # Fill OOB with 0.5 gray
                flipped = F.grid_sample(x_src[f_idx] - 0.5, g_f, mode="nearest", padding_mode="zeros", align_corners=False) + 0.5
                x_src[f_idx] = flipped.clamp(0.0, 1.0)

                b_m = labels[f_idx] > 0
                w_col = wf.unsqueeze(1)
                x0_new = w_col - boxes[f_idx, :, 2]
                x1_new = w_col - boxes[f_idx, :, 0]
                boxes[f_idx, :, 0] = torch.where(b_m, x0_new, boxes[f_idx, :, 0])
                boxes[f_idx, :, 2] = torch.where(b_m, x1_new, boxes[f_idx, :, 2])

                i_m = ign_k[f_idx] > 0
                ix0_new = w_col - ign_b[f_idx, :, 2]
                ix1_new = w_col - ign_b[f_idx, :, 0]
                ign_b[f_idx, :, 0] = torch.where(i_m, ix0_new, ign_b[f_idx, :, 0])
                ign_b[f_idx, :, 2] = torch.where(i_m, ix1_new, ign_b[f_idx, :, 2])

        # 2. Shared random scale / letterbox / crop -> 320x320 student & 280x280 teacher
        theta, scale_xy, offset_xy = self._sample_geom(orig_wh)
        grid_stu = F.affine_grid(theta, (bsz, 3, self.student_size, self.student_size), align_corners=False)
        grid_tea = F.affine_grid(theta, (bsz, 3, self.teacher_size, self.teacher_size), align_corners=False)
        # Shift by -0.5 so out-of-canvas padding resolves cleanly to neutral 128/255 gray
        stu_01 = (F.grid_sample(x_src - 0.5, grid_stu, mode="bilinear", padding_mode="zeros", align_corners=False) + 0.5).clamp(0.0, 1.0)
        tea_01 = (F.grid_sample(x_src - 0.5, grid_tea, mode="bilinear", padding_mode="zeros", align_corners=False) + 0.5).clamp(0.0, 1.0)

        # Mask exact valid [0..w, 0..h] region so right/bottom canvas pad stays clean gray (even under zoom-out)
        valid_b_mask = labels > 0
        boxes_320, keep_b = self._transform_boxes(boxes, valid_b_mask, scale_xy, offset_xy)
        labels_320 = labels * keep_b.to(torch.long)

        valid_i_mask = ign_k > 0
        ign_320, keep_i = self._transform_boxes(ign_b, valid_i_mask, scale_xy, offset_xy)
        ign_k_320 = ign_k * keep_i.to(torch.long)

        # 3. 45% Full-Frame RGBA Anti-Twig occlusion on STUDENT only
        stu_01, occ_alpha = self._apply_twig_occlusion(stu_01, is_neg)

        # 4. Photometric + low-light noise on STUDENT only
        stu_01 = self._apply_photometric_and_noise(stu_01)

        # 5. Exact Slot #08 input contract (u8 - 128) * in_scale
        student_u8 = torch.round(stu_01 * 255.0).clamp(0.0, 255.0)
        student_x = (student_u8 - float(SLOT08_SPEC.in_zp)) * float(SLOT08_SPEC.in_scale)
        teacher_x = (tea_01 - self.imnet_mean) / self.imnet_std

        return {
            "student_u8": student_u8,
            "student_x": student_x,
            "teacher_x": teacher_x,
            "boxes_320": boxes_320,
            "labels": labels_320,
            "ignore_boxes_320": ign_320,
            "ignore_kinds": ign_k_320,
            "has_head_gt": has_head_gt,
            "has_body_gt": has_body_gt,
            "is_neg": is_neg,
            "occ_mask": occ_alpha,
        }


# ---------------------------------------------------------------------------
# Offline Multi-Scale Dataset Builder (max side 640px JPEG q=95)
# ---------------------------------------------------------------------------


def _clip_box(x0: float, y0: float, x1: float, y1: float, w: float, h: float) -> list[float] | None:
    x0c = max(0.0, min(w, float(x0)))
    y0c = max(0.0, min(h, float(y0)))
    x1c = max(0.0, min(w, float(x1)))
    y1c = max(0.0, min(h, float(y1)))
    if x1c - x0c < 4.0 or y1c - y0c < 4.0:
        return None
    return [round(x0c, 2), round(y0c, 2), round(x1c, 2), round(y1c, 2)]


def _derive_bird_head_box(
    skull_pts: list[tuple[float, float]],
    eye_pts: list[tuple[float, float]],
    beak_pt: tuple[float, float] | None,
    body_box: tuple[float, float, float, float],
    w: float,
    h: float,
) -> list[float] | None:
    bx0, by0, bx1, by1 = body_box
    bw, bh = bx1 - bx0, by1 - by0
    bmax = max(bw, bh, 12.0)
    if not skull_pts and beak_pt is None:
        return None
    ref_pts = list(skull_pts) if skull_pts else [beak_pt]  # type: ignore[list-item]
    ex = float(np.mean([p[0] for p in (eye_pts if eye_pts else ref_pts)]))
    ey = float(np.mean([p[1] for p in (eye_pts if eye_pts else ref_pts)]))

    xs = [p[0] for p in ref_pts]
    ys = [p[1] for p in ref_pts]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 0.14 * bmax)
    if beak_pt is not None:
        # Cap ultra-long bills (toucans/herons) at 1.35 * span from eyes to match stock #08 head wrap
        dx, dy = beak_pt[0] - ex, beak_pt[1] - ey
        dist = math.hypot(dx, dy)
        # Pull partially toward bill tip (bill base lies ~0.55..0.65 along eye->tip)
        cap = min(dist * 0.72, 1.15 * span)
        if dist > 1e-3:
            bpx = ex + dx * (cap / dist)
            bpy = ey + dy * (cap / dist)
            xs.append(bpx)
            ys.append(bpy)

    pad = 0.28 * span
    pad_b = 0.06 * bmax
    hx0 = max(bx0 - pad_b, min(xs) - pad)
    hy0 = max(by0 - pad_b, min(ys) - pad)
    hx1 = min(bx1 + pad_b, max(xs) + pad)
    hy1 = min(by1 + pad_b, max(ys) + pad)
    # Prevent absurdly tiny/huge head boxes
    if (hx1 - hx0) < 0.08 * bmax:
        cx = 0.5 * (hx0 + hx1)
        hx0, hx1 = cx - 0.06 * bmax, cx + 0.06 * bmax
    if (hy1 - hy0) < 0.08 * bmax:
        cy = 0.5 * (hy0 + hy1)
        hy0, hy1 = cy - 0.06 * bmax, cy + 0.06 * bmax
    return _clip_box(hx0, hy0, hx1, hy1, w, h)


def _derive_mammal_head_box(
    l_eye: tuple[float, float] | None,
    r_eye: tuple[float, float] | None,
    nose: tuple[float, float] | None,
    neck: tuple[float, float] | None,
    body_box: tuple[float, float, float, float],
    w: float,
    h: float,
) -> list[float] | None:
    eye_pts = [p for p in (l_eye, r_eye) if p is not None]
    face_pts = list(eye_pts) + ([nose] if nose is not None else [])
    if not face_pts:
        return None
    bx0, by0, bx1, by1 = body_box
    bmax = max(bx1 - bx0, by1 - by0, 12.0)

    ex = float(np.mean([p[0] for p in (eye_pts if eye_pts else face_pts)]))
    ey = float(np.mean([p[1] for p in (eye_pts if eye_pts else face_pts)]))
    if l_eye is not None and r_eye is not None:
        eye_dist = math.hypot(l_eye[0] - r_eye[0], l_eye[1] - r_eye[1])
        head_r = 1.15 * eye_dist
    else:
        head_r = 0.16 * bmax
    if nose is not None:
        head_r = max(head_r, 0.92 * math.hypot(nose[0] - ex, nose[1] - ey))
    if neck is not None:
        head_r = max(head_r, 0.52 * math.hypot(neck[0] - ex, neck[1] - ey))
    head_r = min(max(head_r, 0.10 * bmax), 0.45 * bmax)

    xs = [p[0] for p in face_pts]
    ys = [p[1] for p in face_pts]
    if neck is not None:
        xs.append(0.65 * ex + 0.35 * neck[0])
        ys.append(0.65 * ey + 0.35 * neck[1])

    pad_b = 0.06 * bmax
    hx0 = max(bx0 - pad_b, min(xs) - 0.65 * head_r)
    hy0 = max(by0 - pad_b, min(ys) - 0.78 * head_r)  # extra top headroom for ears/forehead
    hx1 = min(bx1 + pad_b, max(xs) + 0.65 * head_r)
    hy1 = min(by1 + pad_b, max(ys) + 0.56 * head_r)
    return _clip_box(hx0, hy0, hx1, hy1, w, h)


def _process_save_job(job: dict[str, Any]) -> dict[str, Any] | None:
    """Read raw image, optionally scale offline to max side 640px JPEG q=95, and scale all boxes."""
    src_path = Path(job["src_path"])
    if not src_path.is_file():
        return None
    bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    oh, ow = bgr.shape[:2]
    if oh < 24 or ow < 24:
        return None

    # Allow lazy bbox derivation using true (ow, oh) for normalized YOLO/AP-10K labels
    if job.get("builder") == "ap10k":
        boxes: list[list[float]] = []
        labels: list[int] = []
        ign_boxes: list[list[float]] = []
        ign_kinds: list[int] = []
        for inst in job["ap10k_insts"]:
            vals = inst["vals"]
            cx, cy, bw, bh = vals[1] * ow, vals[2] * oh, vals[3] * ow, vals[4] * oh
            bb = _clip_box(cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh, ow, oh)
            if bb is None:
                continue
            boxes.append(bb)
            labels.append(3)  # animal_body
            # k0=left_eye, k1=right_eye, k2=nose, k3=neck
            def _pt(k: int, vmin: float) -> tuple[float, float] | None:
                x, y, v = vals[5 + 3 * k] * ow, vals[6 + 3 * k] * oh, vals[7 + 3 * k]
                return (x, y) if (v >= vmin and -0.1 * ow <= x <= 1.1 * ow and -0.1 * oh <= y <= 1.1 * oh) else None
            le, re, no, nk = _pt(0, 1.5), _pt(1, 1.5), _pt(2, 1.5), _pt(3, 1.5)
            if le is None and re is None and no is None:
                le, re, no, nk = _pt(0, 0.5), _pt(1, 0.5), _pt(2, 0.5), _pt(3, 0.5)
            hb = _derive_mammal_head_box(le, re, no, nk, tuple(bb), ow, oh)  # type: ignore[arg-type]
            if hb is not None:
                boxes.append(hb)
                labels.append(4)  # animal_head
            else:
                ign_boxes.append(bb)
                ign_kinds.append(IGNORE_ANIMAL_HEAD)
        if not boxes:
            return None
        has_head_gt = len(ign_boxes) == 0
    else:
        boxes = job["boxes"]
        labels = job["labels"]
        ign_boxes = job["ignore_boxes"]
        ign_kinds = job["ignore_kinds"]
        has_head_gt = bool(job["has_head_gt"])

    max_side = int(job.get("max_side", DEFAULT_CANVAS_SIZE))
    if max(ow, oh) > max_side:
        sc = float(max_side) / float(max(ow, oh))
        nw = max(1, int(round(ow * sc)))
        nh = max(1, int(round(oh * sc)))
        bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        sc = 1.0
        nw, nh = ow, oh

    sx = float(nw) / float(ow)
    sy = float(nh) / float(oh)

    # Save JPEG q=95 for non-COCO sources; for COCO (already <= 640px) optionally link/reference directly
    if job.get("direct_ref", False):
        rel_or_abs = str(src_path.resolve())
    else:
        out_path = Path(job["out_path"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out_path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            return None
        rel_or_abs = job["rel_path"]

    scaled_boxes: list[list[float]] = []
    scaled_labels: list[int] = []
    for bb, lb in zip(boxes, labels):
        sb = _clip_box(bb[0] * sx, bb[1] * sy, bb[2] * sx, bb[3] * sy, nw, nh)
        if sb is not None:
            scaled_boxes.append(sb)
            scaled_labels.append(int(lb))

    scaled_ign_b: list[list[float]] = []
    scaled_ign_k: list[int] = []
    for bb, ik in zip(ign_boxes, ign_kinds):
        sb = _clip_box(bb[0] * sx, bb[1] * sy, bb[2] * sx, bb[3] * sy, nw, nh)
        if sb is not None:
            scaled_ign_b.append(sb)
            scaled_ign_k.append(int(ik))

    if not job.get("is_neg", 0) and not scaled_boxes:
        return None

    return {
        "path": rel_or_abs,
        "source": job["source"],
        "source_img_id": job["source_img_id"],
        "w": nw,
        "h": nh,
        "boxes": scaled_boxes,
        "labels": scaled_labels,
        "ignore_boxes": scaled_ign_b,
        "ignore_kinds": scaled_ign_k,
        "has_head_gt": has_head_gt,
        "has_body_gt": bool(job.get("has_body_gt", True)),
        "is_neg": int(job.get("is_neg", 0)),
        "orig_split": job.get("orig_split", "train"),
    }


def _collect_cub_det(raw_dir: Path, out_root: Path) -> list[dict[str, Any]]:
    cands = list((raw_dir / "cub").rglob("parts.txt"))
    if not cands:
        return []
    cub = cands[0].parent.parent
    imgs = dict(ln.split() for ln in (cub / "images.txt").read_text().splitlines() if ln.strip())
    splits = dict(ln.split() for ln in (cub / "train_test_split.txt").read_text().splitlines() if ln.strip())
    bboxes: dict[str, tuple[float, float, float, float]] = {}
    for ln in (cub / "bounding_boxes.txt").read_text().splitlines():
        ps = ln.split()
        if len(ps) == 5:
            bboxes[ps[0]] = (float(ps[1]), float(ps[2]), float(ps[3]), float(ps[4]))
    parts: dict[str, dict[int, tuple[float, float]]] = {}
    for ln in (cub / "parts" / "part_locs.txt").read_text().splitlines():
        ps = ln.split()
        if len(ps) == 5 and int(ps[4]) == 1:
            parts.setdefault(ps[0], {})[int(ps[1])] = (float(ps[2]), float(ps[3]))

    jobs: list[dict[str, Any]] = []
    for iid, rel in imgs.items():
        bx, by, bw, bh = bboxes[iid]
        bb = [bx, by, bx + bw, by + bh]
        d = parts.get(iid, {})
        skull = [d[k] for k in (5, 6, 7, 10, 11, 15) if k in d]
        eyes = [d[k] for k in (7, 11) if k in d]
        beak = d.get(2)
        boxes = [bb]
        labels = [1]  # bird_body
        ign_b: list[list[float]] = []
        ign_k: list[int] = []
        hb = _derive_bird_head_box(skull, eyes, beak, tuple(bb), 1e9, 1e9) if (eyes or len(skull) >= 2) else None  # type: ignore[arg-type]
        has_head = hb is not None
        if hb is not None:
            boxes.append(hb)
            labels.append(2)  # bird_head
        else:
            ign_b.append(bb)
            ign_k.append(IGNORE_BIRD_HEAD)
        fname = f"cub_{int(iid):06d}.jpg"
        jobs.append({
            "src_path": cub / "images" / rel,
            "out_path": out_root / "images_640" / "cub" / fname,
            "rel_path": f"images_640/cub/{fname}",
            "source": "cub",
            "source_img_id": f"cub:{iid}",
            "boxes": boxes,
            "labels": labels,
            "ignore_boxes": ign_b,
            "ignore_kinds": ign_k,
            "has_head_gt": has_head,
            "has_body_gt": True,
            "is_neg": 0,
            "orig_split": "train" if splits.get(iid, "1") == "1" else "val",
        })
    return jobs


def _collect_nabirds_det(raw_dir: Path, out_root: Path) -> list[dict[str, Any]]:
    cands = list((raw_dir / "nabirds").rglob("parts.txt"))
    if not cands:
        return []
    nab = cands[0].parent.parent
    imgs = dict(ln.split() for ln in (nab / "images.txt").read_text().splitlines() if ln.strip())
    splits = dict(ln.split() for ln in (nab / "train_test_split.txt").read_text().splitlines() if ln.strip())
    bboxes: dict[str, tuple[float, float, float, float]] = {}
    for ln in (nab / "bounding_boxes.txt").read_text().splitlines():
        ps = ln.split()
        if len(ps) == 5:
            bboxes[ps[0]] = (float(ps[1]), float(ps[2]), float(ps[3]), float(ps[4]))
    # NABirds: 0=bill(tip!), 1=crown, 2=nape, 3=left eye, 4=right eye
    parts: dict[str, dict[int, tuple[float, float]]] = {}
    for ln in (nab / "parts" / "part_locs.txt").read_text().splitlines():
        ps = ln.split()
        if len(ps) == 5 and int(ps[4]) == 1 and int(ps[1]) <= 4:
            parts.setdefault(ps[0], {})[int(ps[1])] = (float(ps[2]), float(ps[3]))

    jobs: list[dict[str, Any]] = []
    for idx, (iid, rel) in enumerate(imgs.items()):
        if iid not in bboxes:
            continue
        bx, by, bw, bh = bboxes[iid]
        bb = [bx, by, bx + bw, by + bh]
        d = parts.get(iid, {})
        skull = [d[k] for k in (1, 2, 3, 4) if k in d]
        eyes = [d[k] for k in (3, 4) if k in d]
        bill = d.get(0)
        boxes = [bb]
        labels = [1]
        ign_b: list[list[float]] = []
        ign_k: list[int] = []
        hb = _derive_bird_head_box(skull, eyes, bill, tuple(bb), 1e9, 1e9) if (eyes or len(skull) >= 2) else None  # type: ignore[arg-type]
        has_head = hb is not None
        if hb is not None:
            boxes.append(hb)
            labels.append(2)
        else:
            ign_b.append(bb)
            ign_k.append(IGNORE_BIRD_HEAD)
        fname = f"nab_{idx:06d}.jpg"
        jobs.append({
            "src_path": nab / "images" / rel,
            "out_path": out_root / "images_640" / "nabirds" / fname,
            "rel_path": f"images_640/nabirds/{fname}",
            "source": "nabirds",
            "source_img_id": f"nabirds:{iid}",
            "boxes": boxes,
            "labels": labels,
            "ignore_boxes": ign_b,
            "ignore_kinds": ign_k,
            "has_head_gt": has_head,
            "has_body_gt": True,
            "is_neg": 0,
            "orig_split": "train" if splits.get(iid, "1") == "1" else "val",
        })
    return jobs


def _collect_ap10k_det(raw_dir: Path, out_root: Path) -> list[dict[str, Any]]:
    ap_root = raw_dir / "ap10k" / "ap10k-pose"
    if not ap_root.exists():
        return []
    jobs: list[dict[str, Any]] = []
    idx = 0
    for split in ("train", "val"):
        lbl_dir = ap_root / "labels" / split
        img_dir = ap_root / "images" / split
        if not lbl_dir.exists():
            continue
        for lp in sorted(lbl_dir.glob("*.txt")):
            ip = img_dir / (lp.stem + ".jpg")
            if not ip.is_file():
                cands = list(img_dir.glob(lp.stem + ".*"))
                if not cands:
                    continue
                ip = cands[0]
            insts: list[dict[str, Any]] = []
            for ln in lp.read_text(encoding="utf-8").splitlines():
                ps = ln.split()
                if len(ps) < 56:
                    continue
                insts.append({"vals": list(map(float, ps))})
            if not insts:
                continue
            fname = f"ap10k_{idx:06d}.jpg"
            idx += 1
            jobs.append({
                "builder": "ap10k",
                "ap10k_insts": insts,
                "src_path": ip,
                "out_path": out_root / "images_640" / "ap10k" / fname,
                "rel_path": f"images_640/ap10k/{fname}",
                "source": "ap10k",
                "source_img_id": f"ap10k:{lp.stem}",
                "has_body_gt": True,
                "is_neg": 0,
                "orig_split": split,
            })
    return jobs


def _collect_cat_det(raw_dir: Path, out_root: Path) -> list[dict[str, Any]]:
    cat_root = raw_dir / "cat_dataset"
    if not cat_root.exists():
        return []
    cat_files = sorted(cat_root.rglob("*.cat"))
    jobs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, cf in enumerate(cat_files):
        img_p = cf.with_suffix("")
        if not img_p.is_file() or img_p.name in seen:
            continue
        seen.add(img_p.name)
        try:
            nums = list(map(float, cf.read_text(encoding="utf-8", errors="ignore").strip().split()))
        except Exception:
            continue
        if len(nums) < 19 or int(nums[0]) != 9:
            continue
        pts = [(nums[1 + 2 * i], nums[2 + 2 * i]) for i in range(9)]
        if pts[0][0] >= pts[1][0]:
            continue
        d_eye = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
        if d_eye < 8.0:
            continue
        # CAT_DATASET has 9 exact facial+ear landmarks (p0,p1=eyes, p2=mouth/nose, p3..p8=ear tips/bases)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        eye_mid_y = 0.5 * (pts[0][1] + pts[1][1])
        chin_y = pts[2][1] + 0.65 * max(d_eye * 0.5, abs(pts[2][1] - eye_mid_y))
        ys.append(chin_y)
        pad_x = 0.14 * max(max(xs) - min(xs), d_eye * 2.0)
        pad_y = 0.10 * max(max(ys) - min(ys), d_eye * 2.0)
        hb = [min(xs) - pad_x, min(ys) - pad_y, max(xs) + pad_x, max(ys) + pad_y]
        fname = f"cat_{idx:06d}.jpg"
        jobs.append({
            "src_path": img_p,
            "out_path": out_root / "images_640" / "cat_dataset" / fname,
            "rel_path": f"images_640/cat_dataset/{fname}",
            "source": "cat_dataset",
            "source_img_id": f"cat:{img_p.name}",
            "boxes": [hb],
            "labels": [4],  # animal_head
            "ignore_boxes": [],
            "ignore_kinds": [],
            "has_head_gt": True,
            "has_body_gt": False,  # Cat bodies are unlabeled -> mask body neg loss!
            "is_neg": 0,
            "orig_split": "train",
        })
    return jobs


def _collect_coco_wild_and_negs(
    coco_root: Path,
    neg_train_target: int = 6000,
    neg_val_target: int = 600,
    seed: int = 2026,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect COCO multi-scale wildlife/birds AND >= 6,000 strictly clean forest/twig/bark hard-neg frames."""
    ann_dir = coco_root / "annotations"
    wild_records: list[dict[str, Any]] = []
    clean_train_candidates: list[dict[str, Any]] = []
    clean_val_candidates: list[dict[str, Any]] = []

    # Load caption safety metadata for train2017 to prefer outdoor/forest/twig/bark negatives
    cap_words: dict[int, tuple[bool, bool]] = {}  # img_id -> (is_pref, is_bad)
    cap_p = ann_dir / "captions_train2017.json"
    if cap_p.is_file():
        cd = json.loads(cap_p.read_text(encoding="utf-8"))
        for ann in cd["annotations"]:
            iid = int(ann["image_id"])
            txt = " " + ann["caption"].lower().replace(".", " ").replace(",", " ") + " "
            prev_p, prev_b = cap_words.get(iid, (False, False))
            if any(w in txt for w in PREFERRED_NEG_WORDS):
                prev_p = True
            if any(f" {w} " in txt for w in BAD_NEG_WORDS):
                prev_b = True
            cap_words[iid] = (prev_p, prev_b)

    for split in ("train2017", "val2017"):
        inst_p = ann_dir / f"instances_{split}.json"
        img_dir = coco_root / split
        if not inst_p.is_file():
            continue
        data = json.loads(inst_p.read_text(encoding="utf-8"))
        cats = {int(c["id"]): c["name"] for c in data["categories"]}
        imgs = {int(im["id"]): im for im in data["images"]}
        anns_by_img: dict[int, list[dict[str, Any]]] = {}
        for ann in data["annotations"]:
            anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

        orig_split = "train" if split == "train2017" else "val"
        for iid, im in imgs.items():
            anns = anns_by_img.get(iid, [])
            w, h = float(im["width"]), float(im["height"])
            img_path = img_dir / im["file_name"]
            if not img_path.is_file():
                continue

            cat_names = {cats.get(int(a["category_id"]), "") for a in anns}
            # Wildlife positives (skip teddy bear images to avoid plush ambiguity)
            boxes: list[list[float]] = []
            labels: list[int] = []
            ign_b: list[list[float]] = []
            ign_k: list[int] = []
            has_wild = False
            for a in anns:
                cname = cats.get(int(a["category_id"]), "")
                if cname not in COCO_WILDLIFE_CLASS_MAP:
                    continue
                x, y, bw, bh = map(float, a["bbox"])
                bb = _clip_box(x, y, x + bw, y + bh, w, h)
                if bb is None:
                    continue
                if a.get("iscrowd", 0):
                    ign_b.append(bb)
                    ign_k.append(IGNORE_CROWD)
                    continue
                cls_id = COCO_WILDLIFE_CLASS_MAP[cname]
                boxes.append(bb)
                labels.append(cls_id)
                ign_b.append(bb)
                ign_k.append(IGNORE_BIRD_HEAD if cls_id == 1 else IGNORE_ANIMAL_HEAD)
                has_wild = True

            if has_wild:
                wild_records.append({
                    "path": str(img_path.resolve()),
                    "source": "coco_wild",
                    "source_img_id": f"coco:{iid}",
                    "w": int(im["width"]),
                    "h": int(im["height"]),
                    "boxes": boxes,
                    "labels": labels,
                    "ignore_boxes": ign_b,
                    "ignore_kinds": ign_k,
                    "has_head_gt": False,  # COCO lacks head bboxes -> mask head neg loss inside body boxes!
                    "has_body_gt": True,
                    "is_neg": 0,
                    "orig_split": orig_split,
                })
            elif not (cat_names & FORBIDDEN_NEG_CAT_NAMES):
                pref, bad = cap_words.get(iid, (False, False)) if split == "train2017" else (False, False)
                if split == "train2017" and bad:
                    continue
                rec = {
                    "path": str(img_path.resolve()),
                    "source": "coco_hard_neg",
                    "source_img_id": f"coco:{iid}",
                    "w": int(im["width"]),
                    "h": int(im["height"]),
                    "boxes": [],
                    "labels": [],
                    "ignore_boxes": [],
                    "ignore_kinds": [],
                    "has_head_gt": True,
                    "has_body_gt": True,
                    "is_neg": 1,
                    "orig_split": orig_split,
                    "_pref": pref,
                }
                if split == "train2017":
                    clean_train_candidates.append(rec)
                else:
                    clean_val_candidates.append(rec)

    rng = random.Random(seed)
    pref_tr: list[dict[str, Any]] = []
    other_clean: list[dict[str, Any]] = []
    for r in clean_train_candidates:
        if r.pop("_pref", False):
            pref_tr.append(r)
        else:
            other_clean.append(r)
    rng.shuffle(pref_tr)
    rng.shuffle(other_clean)
    chosen_neg_tr = (pref_tr + other_clean)[:neg_train_target]

    for r in clean_val_candidates:
        r.pop("_pref", None)
    rng.shuffle(clean_val_candidates)
    chosen_neg_val = clean_val_candidates[:neg_val_target]

    return wild_records, chosen_neg_tr + chosen_neg_val


def _render_s08_qa(records: list[dict[str, Any]], out_root: Path, qa_path: Path) -> None:
    """Render 4x4 visual QA contact sheet across all 6 sources (`B`, `Bh`, `M`, `Mh`, `Ign`, `Neg`)."""
    rng = random.Random(2026)
    by_src: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_src.setdefault(r["source"], []).append(r)

    picked: list[dict[str, Any]] = []
    quotas = [("cub", 3), ("nabirds", 3), ("ap10k", 3), ("cat_dataset", 2), ("coco_wild", 3), ("coco_hard_neg", 2)]
    for src, k in quotas:
        pool = by_src.get(src, [])
        if pool:
            picked.extend(rng.sample(pool, min(k, len(pool))))

    cell = 320
    cols, rows = 4, 4
    canvas = np.full((rows * cell + 38, cols * cell, 3), 18, dtype=np.uint8)
    cv2.putText(
        canvas,
        "Slot #08 Dataset QA: 1=bird_body(RED)  2=bird_head(YEL)  3=animal_body(CYAN)  4=animal_head(MAG)  ign_head(DASH)",
        (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 240, 240), 1, cv2.LINE_AA,
    )
    cls_col = {1: (0, 0, 255), 2: (0, 255, 255), 3: (255, 255, 0), 4: (255, 0, 255)}
    cls_tag = {1: "B", 2: "Bh", 3: "M", 4: "Mh"}

    for idx, r in enumerate(picked[:16]):
        p = Path(r["path"])
        if not p.is_absolute():
            p = out_root / p
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            continue
        oh, ow = im.shape[:2]
        sc = float(cell) / float(max(oh, ow))
        nw, nh = max(1, int(round(ow * sc))), max(1, int(round(oh * sc)))
        resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        tile = np.full((cell, cell, 3), 36, dtype=np.uint8)
        ox, oy = (cell - nw) // 2, (cell - nh) // 2
        tile[oy : oy + nh, ox : ox + nw] = resized

        sx, sy = float(nw) / max(1.0, float(r["w"])), float(nh) / max(1.0, float(r["h"]))
        # Draw ignore_boxes subtly
        for ib, ik in zip(r.get("ignore_boxes", []), r.get("ignore_kinds", [])):
            if ik in (IGNORE_BIRD_HEAD, IGNORE_ANIMAL_HEAD):
                x0, y0 = int(round(ox + ib[0] * sx)), int(round(oy + ib[1] * sy))
                x1, y1 = int(round(ox + ib[2] * sx)), int(round(oy + ib[3] * sy))
                cv2.rectangle(tile, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), (140, 140, 140), 1, cv2.LINE_AA)
        # Draw GT boxes
        for bb, lb in zip(r.get("boxes", []), r.get("labels", [])):
            x0, y0 = int(round(ox + bb[0] * sx)), int(round(oy + bb[1] * sy))
            x1, y1 = int(round(ox + bb[2] * sx)), int(round(oy + bb[3] * sy))
            col = cls_col.get(int(lb), (255, 255, 255))
            cv2.rectangle(tile, (x0, y0), (x1, y1), col, 2, cv2.LINE_AA)
            cv2.putText(tile, cls_tag.get(int(lb), str(lb)), (x0 + 2, max(14, y0 + 13)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

        hdr = f"{r['source']}|H={int(r.get('has_head_gt',1))}|B={int(r.get('has_body_gt',1))}|n={len(r['boxes'])}"
        cv2.rectangle(tile, (0, 0), (cell, 20), (0, 0, 0), -1)
        cv2.putText(tile, hdr, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 255, 190), 1, cv2.LINE_AA)

        rr, cc = divmod(idx, cols)
        y_off = 38 + rr * cell
        x_off = cc * cell
        canvas[y_off : y_off + cell, x_off : x_off + cell] = tile

    qa_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(qa_path), canvas)
    print(f"[QA] Saved {qa_path} ({canvas.shape[1]}x{canvas.shape[0]})", flush=True)


def build_s08_dataset(
    *,
    raw_dir: Path = REPO_ROOT / "work" / "datasets" / "_raw",
    coco_root: Path = REPO_ROOT / "work" / "coco",
    out_root: Path = REPO_ROOT / "work" / "datasets" / "wildlife_s08",
    qa_out: Path = REPO_ROOT / "work" / "phase5" / "s08_dataset_qa.png",
    workers: int = 5,
    neg_train_target: int = 6000,
    neg_val_target: int = 640,
    seed: int = 2026,
) -> dict[str, Any]:
    out_root.mkdir(parents=True, exist_ok=True)
    print("[1/4] Collecting CUB, NABirds, AP-10K, CAT_DATASET jobs ...", flush=True)
    cub_jobs = _collect_cub_det(raw_dir, out_root)
    nab_jobs = _collect_nabirds_det(raw_dir, out_root)
    ap_jobs = _collect_ap10k_det(raw_dir, out_root)
    cat_jobs = _collect_cat_det(raw_dir, out_root)
    all_jobs = cub_jobs + nab_jobs + ap_jobs + cat_jobs
    print(
        f"  queued: cub={len(cub_jobs)} nabirds={len(nab_jobs)} ap10k={len(ap_jobs)} cat={len(cat_jobs)} (total={len(all_jobs)})",
        flush=True,
    )

    print(f"[2/4] Pre-scaling & saving {len(all_jobs)} images (max 640px JPEG q=95, {workers} threads) ...", flush=True)
    saved_raw: list[dict[str, Any]] = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_process_save_job, all_jobs, chunksize=64):
            done += 1
            if res is not None:
                saved_raw.append(res)
            if done % 10000 == 0 or done == len(all_jobs):
                print(f"  progress: {done}/{len(all_jobs)} (saved={len(saved_raw)})", flush=True)

    print("[3/4] Collecting COCO wildlife/birds + >= 6,000 hard-negative forest/twig frames ...", flush=True)
    coco_wild, coco_neg = _collect_coco_wild_and_negs(
        coco_root,
        neg_train_target=neg_train_target,
        neg_val_target=neg_val_target,
        seed=seed,
    )
    print(f"  coco_wild={len(coco_wild)} coco_hard_neg={len(coco_neg)}", flush=True)

    # Split source-image-disjointly (respecting official val splits where present)
    rng = random.Random(seed)
    val_targets = {"cub": 750, "nabirds": 900, "ap10k": 750, "cat_dataset": 500}
    train_all: list[dict[str, Any]] = []
    val_all: list[dict[str, Any]] = []

    by_src: dict[str, list[dict[str, Any]]] = {}
    for r in saved_raw:
        by_src.setdefault(r["source"], []).append(r)

    for src, recs in by_src.items():
        orig_val = [r for r in recs if r["orig_split"] == "val"]
        orig_trn = [r for r in recs if r["orig_split"] != "val"]
        rng.shuffle(orig_val)
        rng.shuffle(orig_trn)
        tgt = val_targets.get(src, 500)
        ordered = orig_val + orig_trn
        for i, r in enumerate(ordered):
            r.pop("orig_split", None)
            if i < tgt:
                val_all.append(r)
            else:
                train_all.append(r)

    for r in coco_wild + coco_neg:
        sp = r.pop("orig_split", "train")
        if sp == "val":
            val_all.append(r)
        else:
            train_all.append(r)

    rng.shuffle(train_all)
    rng.shuffle(val_all)

    trn_ids = {r["source_img_id"] for r in train_all}
    val_ids = {r["source_img_id"] for r in val_all}
    overlap = trn_ids & val_ids
    assert len(overlap) == 0, f"TRAIN/VAL LEAKAGE: {len(overlap)} shared source_img_ids!"

    mp_train = out_root / "manifest_train.jsonl"
    mp_val = out_root / "manifest_val.jsonl"
    mp_val_neg = out_root / "manifest_val_hard_neg.jsonl"
    with mp_train.open("w", encoding="utf-8") as f:
        for r in train_all:
            f.write(json.dumps(r) + "\n")
    with mp_val.open("w", encoding="utf-8") as f:
        for r in val_all:
            f.write(json.dumps(r) + "\n")
    neg_val = [r for r in val_all if r["is_neg"] == 1]
    with mp_val_neg.open("w", encoding="utf-8") as f:
        for r in neg_val:
            f.write(json.dumps(r) + "\n")

    print("[4/4] Rendering s08_dataset_qa.png ...", flush=True)
    _render_s08_qa(train_all + val_all, out_root, qa_out)

    trn_src = Counter(r["source"] for r in train_all)
    val_src = Counter(r["source"] for r in val_all)
    trn_cls = Counter(lb for r in train_all for lb in r["labels"])
    val_cls = Counter(lb for r in val_all for lb in r["labels"])
    summary = {
        "manifests": {
            "train": str(mp_train),
            "val": str(mp_val),
            "val_hard_neg": str(mp_val_neg),
        },
        "total_train": len(train_all),
        "total_val": len(val_all),
        "disjoint_overlap": len(overlap),
        "train_by_source": dict(sorted(trn_src.items())),
        "val_by_source": dict(sorted(val_src.items())),
        "train_boxes_by_class": {str(k): int(v) for k, v in sorted(trn_cls.items())},
        "val_boxes_by_class": {str(k): int(v) for k, v in sorted(val_cls.items())},
        "qa_sheet": str(qa_out),
    }
    (out_root / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--raw-dir", default=str(REPO_ROOT / "work" / "datasets" / "_raw"))
    ap.add_argument("--coco-root", default=str(REPO_ROOT / "work" / "coco"))
    ap.add_argument("--out-root", default=str(REPO_ROOT / "work" / "datasets" / "wildlife_s08"))
    ap.add_argument("--qa-out", default=str(REPO_ROOT / "work" / "phase5" / "s08_dataset_qa.png"))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--neg-train", type=int, default=6000)
    ap.add_argument("--neg-val", type=int, default=640)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    if args.build:
        build_s08_dataset(
            raw_dir=Path(args.raw_dir),
            coco_root=Path(args.coco_root),
            out_root=Path(args.out_root),
            qa_out=Path(args.qa_out),
            workers=args.workers,
            neg_train_target=args.neg_train,
            neg_val_target=args.neg_val,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
