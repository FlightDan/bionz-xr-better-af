# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Lightweight dataset and 100% GPU-vectorized augmentor for Sony α7CR Slot #07 (FurNet-Wild-AED v5).

Design goals (`HANDOFF_WILDLIFE_V5.md` §2.2 & §4.5):
  - `Slot07Dataset` performs zero CPU float normalization, zero affine warps, and zero CPU heatmap rendering.
    It returns `(img_u8 [3,256,256], kpts_256 [3,3], cls_label, head_scale, is_neg)` directly from
    pre-scaled `256x256` JPEGs.
  - `Slot07GPUAugmentor` executes ALL transforms vectorized on `cuda` tensor batches:
    * Shared random affine warp producing both student `128x128` and clean teacher `224x224` crops.
    * 50% horizontal flip (`x' = W - x` in pixel-edge coordinates, swapping `ch0 <-> ch1`).
    * 45% See-Through Anti-Twig occlusion from a GPU-resident RGBA patch bank applied ONLY to student
      `128x128` (keeping `DINOv2-Large` `224x224` teacher clean!). Eyes stay `vis=1` whenever `< 85%`
      of the `7x7` pupil disk is occluded; `vis=0` only when `>= 85%` completely blocked.
    * Photometric jitter + low-light sensor noise on student only.
    * GPU-vectorized scale-adaptive `32x32` Gaussian heatmap rendering aligned to `image_to_grid_s07`.

Unified Slot #07 Keypoint Semantics (verified Phase 1):
  - `ch0` (`viewer_left_eye`)  == subject's `anatomical_right_eye` (left side of frontal face; visible eye on right-facing profile)
  - `ch1` (`viewer_right_eye`) == subject's `anatomical_left_eye`  (right side of frontal face; visible eye on left-facing profile)
  - `ch2` (`nose_beak`)        == mammal `nose` or bird `beak/bill base`
  - `cls_label`: `0 = bg/hard_neg`, `1 = mammal`, `2 = bird`
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, WeightedRandomSampler

from wildlife_af.schema import (
    SLOT07_FLIP_PAIRS,
    SLOT07_HM_OFFSET,
    SLOT07_HM_SIZE,
    SLOT07_SPEC,
    SLOT07_STRIDE,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _read_rgb_u8_chw(path: Path, expected_size: int = 256) -> torch.Tensor:
    """Fast JPEG/PNG decode to contiguous `[3, H, W]` `uint8` RGB tensor."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    if img.shape[0] != expected_size or img.shape[1] != expected_size:
        img = cv2.resize(img, (expected_size, expected_size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    arr = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    return torch.from_numpy(arr)


def load_manifest_records(manifest_path: str | Path) -> list[dict[str, Any]]:
    """Load JSONL manifest resolving relative paths against `manifest_path.parent`."""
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


class Slot07Dataset(Dataset):
    """Lightweight pre-scaled `256x256` wildlife head + hard-twig dataset.

    Returns tuple:
        `(img_u8, kpts_256, cls_label, head_scale, is_neg)`
        - `img_u8`:     `torch.uint8`   `[3, 256, 256]` RGB (0..255)
        - `kpts_256`:   `torch.float32` `[3, 3]` `(x_edge, y_edge, vis)` in `[0, 256]`
        - `cls_label`:  `torch.long`    scalar (`0=bg`, `1=mammal`, `2=bird`)
        - `head_scale`: `torch.float32` scalar (head size in `256x256` px)
        - `is_neg`:     `torch.long`    scalar (`0` or `1`)
    """

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        img_size: int = 256,
        sources: set[str] | None = None,
        only_neg: bool | None = None,
    ):
        self.manifest_path = Path(manifest_path)
        self.img_size = int(img_size)
        raw = load_manifest_records(self.manifest_path)
        if sources is not None:
            raw = [r for r in raw if r.get("source") in sources]
        if only_neg is not None:
            flag = 1 if only_neg else 0
            raw = [r for r in raw if int(r.get("is_neg", 0)) == flag]
        self.records = raw

        # Compact arrays keep worker memory tiny under fork/spawn
        self.paths: list[str] = [r["abs_path"] for r in raw]
        self.cls_labels = np.array([int(r["cls"]) for r in raw], dtype=np.int64)
        self.is_neg = np.array([int(r.get("is_neg", 0)) for r in raw], dtype=np.int64)
        self.head_scales = np.array([float(r.get("head_scale", 80.0)) for r in raw], dtype=np.float32)
        self.kpts_256 = np.array([r.get("kpts_256", [[0.0, 0.0, 0.0]] * 3) for r in raw], dtype=np.float32)
        self.sources: list[str] = [str(r.get("source", "")) for r in raw]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        img_u8 = _read_rgb_u8_chw(Path(self.paths[idx]), self.img_size)
        kpts = torch.from_numpy(self.kpts_256[idx].copy())
        cls_label = torch.tensor(self.cls_labels[idx], dtype=torch.long)
        head_scale = torch.tensor(self.head_scales[idx], dtype=torch.float32)
        is_neg = torch.tensor(self.is_neg[idx], dtype=torch.long)
        return img_u8, kpts, cls_label, head_scale, is_neg

    def make_balanced_sampler(
        self,
        *,
        neg_fraction: float = 0.12,
        bird_fraction: float = 0.48,
        source_fractions: dict[str, float] | None = None,
        num_samples: int | None = None,
    ) -> WeightedRandomSampler:
        """Create a balanced sampler by class `(neg, mammal, bird)` or explicit `source_fractions`."""
        n_total = len(self.cls_labels)
        w = np.zeros(n_total, dtype=np.float64)
        if source_fractions is not None:
            src_arr = np.asarray(self.sources, dtype=object)
            for src_name, frac in source_fractions.items():
                if frac <= 0.0:
                    continue
                mask = src_arr == src_name
                cnt = int(mask.sum())
                if cnt > 0:
                    w[mask] = float(frac) / cnt
        else:
            n_neg = int((self.cls_labels == 0).sum())
            n_mam = int((self.cls_labels == 1).sum())
            n_bird = int((self.cls_labels == 2).sum())

            mam_fraction = max(1e-4, 1.0 - neg_fraction - bird_fraction)
            if n_neg > 0:
                w[self.cls_labels == 0] = neg_fraction / n_neg
            if n_mam > 0:
                w[self.cls_labels == 1] = mam_fraction / n_mam
            if n_bird > 0:
                w[self.cls_labels == 2] = bird_fraction / n_bird
        if w.sum() <= 0:
            w[:] = 1.0
        return WeightedRandomSampler(
            weights=torch.from_numpy(w),
            num_samples=int(num_samples or n_total),
            replacement=True,
        )


def load_rgba_patch_bank(
    patch_dir: str | Path,
    patch_size: int = 256,
    min_alpha_frac: float = 0.005,
) -> torch.Tensor:
    """Load non-empty RGBA PNG foreground interference patches into `[N, 4, P, P]` `uint8` tensor."""
    pdir = Path(patch_dir)
    paths = sorted(pdir.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No RGBA patch PNGs found in {pdir}")
    patches: list[np.ndarray] = []
    for p in paths:
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim != 3 or im.shape[2] != 4:
            continue
        if float((im[:, :, 3] > 10).mean()) < min_alpha_frac:
            continue
        if im.shape[0] != patch_size or im.shape[1] != patch_size:
            im = cv2.resize(im, (patch_size, patch_size), interpolation=cv2.INTER_AREA)
        rgba = np.empty_like(im)
        rgba[:, :, 0] = im[:, :, 2]  # R
        rgba[:, :, 1] = im[:, :, 1]  # G
        rgba[:, :, 2] = im[:, :, 0]  # B
        rgba[:, :, 3] = im[:, :, 3]  # A
        patches.append(np.ascontiguousarray(rgba.transpose(2, 0, 1)))
    if not patches:
        raise ValueError(f"No valid 4-channel RGBA patches loaded from {pdir}")
    return torch.from_numpy(np.stack(patches, axis=0))


def _make_gaussian_kernel_2d(ksize: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(ksize, device=device, dtype=dtype) - (ksize - 1) * 0.5
    g1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    g1d = g1d / g1d.sum()
    return g1d[:, None] * g1d[None, :]


def _make_pupil_disk_offsets(radius: float = 3.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Return integer `(dx, dy)` offsets inside a `7x7` circular pupil disk (`r <= 3.0`)."""
    r = int(math.ceil(radius))
    ys, xs = torch.meshgrid(
        torch.arange(-r, r + 1, dtype=torch.float32),
        torch.arange(-r, r + 1, dtype=torch.float32),
        indexing="ij",
    )
    mask = (xs * xs + ys * ys) <= (radius * radius + 1e-6)
    return xs[mask], ys[mask]


class Slot07GPUAugmentor(nn.Module):
    """100% GPU-vectorized augmentor + See-Through Anti-Twig compositor + heatmap renderer.

    Coordinate convention (zero half-pixel drift across resolutions):
      - Pixel `(c, r)` spans `[c, c+1) x [r, r+1)` with center `(c + 0.5, r + 0.5)`.
      - `F.grid_sample(..., align_corners=False)` maps normalized `u in [-1, 1]` to `x in [0, W]`.
      - Horizontal flip maps `x' = W - x` exactly and swaps `ch0 <-> ch1`.
      - `32x32` heatmap grid pixel `(gx, gy)` maps to `128x128` coordinate `(gx * 4 + 2.5, gy * 4 + 2.5)`
        matching `wildlife_af.schema.grid_to_image_s07` / `image_to_grid_s07`.
    """

    def __init__(
        self,
        patch_dir: str | Path | None = None,
        *,
        src_size: int = 256,
        student_size: int = 128,
        teacher_size: int = 224,
        hm_size: int = SLOT07_HM_SIZE,
        twig_prob: float = 0.45,
        twig_prob_neg: float = 0.20,
        twig_max_count: int = 3,
        twig_eye_bias_prob: float = 0.65,
        twig_occ_hide_thresh: float = 0.85,
        pupil_radius_px: float = 3.0,
        flip_prob: float = 0.50,
        rot_deg: float = 28.0,
        scale_range: tuple[float, float] = (0.72, 1.38),
        shift_frac: float = 0.16,
        sigma_ratio: float = 0.09,
        sigma_min_px: float = 4.2,
        sigma_max_px: float = 8.4,
        photometric_prob: float = 0.85,
        noise_prob: float = 0.30,
        device: str | torch.device = "cuda",
        patch_bank_u8: torch.Tensor | None = None,
        training: bool = True,
    ):
        super().__init__()
        self.src_size = int(src_size)
        self.student_size = int(student_size)
        self.teacher_size = int(teacher_size)
        self.hm_size = int(hm_size)
        self.twig_prob = float(twig_prob)
        self.twig_prob_neg = float(twig_prob_neg)
        self.twig_max_count = int(twig_max_count)
        self.twig_eye_bias_prob = float(twig_eye_bias_prob)
        self.twig_occ_hide_thresh = float(twig_occ_hide_thresh)
        self.flip_prob = float(flip_prob)
        self.rot_deg = float(rot_deg)
        self.scale_range = (float(scale_range[0]), float(scale_range[1]))
        self.shift_frac = float(shift_frac)
        self.sigma_ratio = float(sigma_ratio)
        self.sigma_min_px = float(sigma_min_px)
        self.sigma_max_px = float(sigma_max_px)
        self.photometric_prob = float(photometric_prob)
        self.noise_prob = float(noise_prob)
        self.training_aug = bool(training)

        dev = torch.device(device)

        # Register small static grids on device
        gy = torch.arange(self.hm_size, dtype=torch.float32) * SLOT07_STRIDE + SLOT07_HM_OFFSET
        gx = torch.arange(self.hm_size, dtype=torch.float32) * SLOT07_STRIDE + SLOT07_HM_OFFSET
        self.register_buffer("hm_grid_x", gx.view(1, 1, 1, self.hm_size))
        self.register_buffer("hm_grid_y", gy.view(1, 1, self.hm_size, 1))

        dx, dy = _make_pupil_disk_offsets(pupil_radius_px)
        self.register_buffer("pupil_dx", dx)
        self.register_buffer("pupil_dy", dy)

        self.register_buffer("imnet_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("imnet_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

        # Blur kernels for foreground out-of-focus bokeh twig variants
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

        self.to(dev)

    def _sample_affine_params(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(theta [B,2,3], dst_to_src_inv [B,2,3] as src_to_dst, scale [B])`.

        `theta` is used by `F.affine_grid(theta, ..., align_corners=False)`, which maps
        output normalized coords `(u_d, v_d) in [-1, 1]` to source `(u_s, v_s) in [-1, 1]`.
        Wait: the default crop ratio is `0.50` of the `256x256` canvas (`128/256`), matching
        the offline head crop padding (`~2.2x-2.8x` head size on `256x256`).
        """
        if not self.training_aug:
            # Deterministic center crop matching student/src FOV (~0.56 of 256px canvas)
            s = torch.full((batch_size,), 0.62, device=device, dtype=torch.float32)
            angle = torch.zeros((batch_size,), device=device, dtype=torch.float32)
            tx = torch.zeros((batch_size,), device=device, dtype=torch.float32)
            ty = torch.zeros((batch_size,), device=device, dtype=torch.float32)
        else:
            # Base FOV factor around 0.62 of the 256px pre-scaled crop (i.e. ~160px window -> 128px)
            # random zoom in [scale_min, scale_max] adjusts window size smoothly while staying inside [0, 256]
            zoom = torch.empty((batch_size,), device=device).uniform_(self.scale_range[0], self.scale_range[1])
            s = (0.62 / zoom).clamp(0.36, 0.92)
            angle = torch.empty((batch_size,), device=device).uniform_(-self.rot_deg, self.rot_deg) * (math.pi / 180.0)
            max_shift = (1.0 - s).clamp(min=0.04) * 0.70
            tx = torch.empty((batch_size,), device=device).uniform_(-self.shift_frac * 2.0, self.shift_frac * 2.0)
            ty = torch.empty((batch_size,), device=device).uniform_(-self.shift_frac * 2.0, self.shift_frac * 2.0)
            tx = torch.maximum(-max_shift, torch.minimum(max_shift, tx))
            ty = torch.maximum(-max_shift, torch.minimum(max_shift, ty))

        ca = torch.cos(angle)
        sa = torch.sin(angle)

        # dst -> src affine in normalized [-1, 1] space
        theta = torch.zeros((batch_size, 2, 3), device=device, dtype=torch.float32)
        theta[:, 0, 0] = s * ca
        theta[:, 0, 1] = -s * sa
        theta[:, 0, 2] = tx
        theta[:, 1, 0] = s * sa
        theta[:, 1, 1] = s * ca
        theta[:, 1, 2] = ty

        # Exact inverse: src -> dst (since R is orthogonal and scale is uniform s)
        inv_s = 1.0 / s
        m_inv = torch.zeros((batch_size, 2, 3), device=device, dtype=torch.float32)
        m_inv[:, 0, 0] = inv_s * ca
        m_inv[:, 0, 1] = inv_s * sa
        m_inv[:, 1, 0] = -inv_s * sa
        m_inv[:, 1, 1] = inv_s * ca
        m_inv[:, 0, 2] = -(m_inv[:, 0, 0] * tx + m_inv[:, 0, 1] * ty)
        m_inv[:, 1, 2] = -(m_inv[:, 1, 0] * tx + m_inv[:, 1, 1] * ty)

        # Effective pixel scale factor from 256px canvas to 128px student canvas
        eff_scale_128 = (self.student_size / float(self.src_size)) * inv_s
        return theta, m_inv, eff_scale_128

    def _apply_twig_occlusion(
        self,
        student_01: torch.Tensor,
        kpts_128: torch.Tensor,
        is_neg: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Composite 1-3 random RGBA twigs onto student `[0,1]` images on GPU."""
        bsz, _, h, w = student_01.shape
        device = student_01.device
        occ_alpha = torch.zeros((bsz, 1, h, w), device=device, dtype=torch.float32)

        if self.patch_bank is None or self.patch_bank.shape[0] == 0 or not self.training_aug:
            return student_01, kpts_128, occ_alpha, torch.zeros((bsz, 3), device=device, dtype=torch.float32)

        probs = torch.where(is_neg > 0, self.twig_prob_neg, self.twig_prob)
        do_twig = torch.rand((bsz,), device=device) < probs
        if not do_twig.any():
            return student_01, kpts_128, occ_alpha, torch.zeros((bsz, 3), device=device, dtype=torch.float32)

        active_idx = torch.nonzero(do_twig, as_tuple=False).squeeze(1)
        m = int(active_idx.numel())
        n_patches = int(self.patch_bank.shape[0])

        out = student_01.clone()
        sub_img = out[active_idx]
        sub_occ = torch.zeros((m, 1, h, w), device=device, dtype=torch.float32)
        sub_kpts = kpts_128[active_idx]  # [M, 3, 3]

        # Decide number of twigs (1..twig_max_count) per active image
        num_twigs = torch.randint(1, self.twig_max_count + 1, (m,), device=device)

        # Pick eye-centered anchor for layer 0 with probability twig_eye_bias_prob
        eye_vis = (sub_kpts[:, :2, 2] > 0.5)  # [M, 2]
        has_eye = eye_vis.any(dim=1)
        use_eye_bias = (torch.rand((m,), device=device) < self.twig_eye_bias_prob) & has_eye
        # Choose ch0 if visible & (ch1 not visible or rand < 0.5), else ch1
        pick_ch0 = eye_vis[:, 0] & (~eye_vis[:, 1] | (torch.rand((m,), device=device) < 0.5))
        anchor_x = torch.where(pick_ch0, sub_kpts[:, 0, 0], sub_kpts[:, 1, 0])
        anchor_y = torch.where(pick_ch0, sub_kpts[:, 0, 1], sub_kpts[:, 1, 1])
        # Convert anchor to normalized [-1, 1] coords
        au = 2.0 * anchor_x / w - 1.0
        av = 2.0 * anchor_y / h - 1.0

        for layer_i in range(self.twig_max_count):
            layer_on = num_twigs > layer_i
            if not layer_on.any():
                break

            p_ids = torch.randint(0, n_patches, (m,), device=device)
            patches = self.patch_bank[p_ids].to(dtype=torch.float32) * (1.0 / 255.0)  # [M,4,256,256]

            # Random affine warp of each twig patch (dst -> src)
            angle = torch.empty((m,), device=device).uniform_(-math.pi, math.pi)
            sc = torch.empty((m,), device=device).uniform_(0.60, 1.45)  # patch covers ~70%-165% of 128 crop
            inv_sc = 1.0 / sc
            flip_p = torch.where(torch.rand((m,), device=device) < 0.5, -1.0, 1.0)
            ca = torch.cos(angle)
            sa = torch.sin(angle)

            # Translation of patch center in output normalized coords
            cx = torch.empty((m,), device=device).uniform_(-0.75, 0.75)
            cy = torch.empty((m,), device=device).uniform_(-0.75, 0.75)
            if layer_i == 0:
                jitter_x = torch.empty((m,), device=device).uniform_(-0.24, 0.24)
                jitter_y = torch.empty((m,), device=device).uniform_(-0.24, 0.24)
                cx = torch.where(use_eye_bias, (au + jitter_x).clamp(-0.9, 0.9), cx)
                cy = torch.where(use_eye_bias, (av + jitter_y).clamp(-0.9, 0.9), cy)

            theta = torch.zeros((m, 2, 3), device=device, dtype=torch.float32)
            theta[:, 0, 0] = flip_p * inv_sc * ca
            theta[:, 0, 1] = -inv_sc * sa
            theta[:, 1, 0] = flip_p * inv_sc * sa
            theta[:, 1, 1] = inv_sc * ca
            # Since dst_to_src maps dst point `c` -> src `0`, offset = -R_inv * c
            theta[:, 0, 2] = -(theta[:, 0, 0] * cx + theta[:, 0, 1] * cy)
            theta[:, 1, 2] = -(theta[:, 1, 0] * cx + theta[:, 1, 1] * cy)

            grid = F.affine_grid(theta, (m, 4, h, w), align_corners=False)
            warped = F.grid_sample(patches, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

            # Random foreground bokeh blur (30% mild, 15% strong) on RGBA premultiplied space
            blur_r = torch.rand((m,), device=device)
            use_small = blur_r < 0.30
            use_med = (blur_r >= 0.30) & (blur_r < 0.45)
            if use_small.any():
                idx_s = torch.nonzero(use_small, as_tuple=False).squeeze(1)
                ps = warped[idx_s]
                # Premultiply RGB by A before blurring to avoid dark halos
                rgb_p = ps[:, :3] * ps[:, 3:4]
                rgba_p = torch.cat([rgb_p, ps[:, 3:4]], dim=1)
                blurred = F.conv2d(rgba_p, self.blur_k_small, padding=2, groups=4)
                a_b = blurred[:, 3:4].clamp(min=1e-4)
                rgb_u = (blurred[:, :3] / a_b).clamp(0.0, 1.0)
                warped[idx_s] = torch.cat([rgb_u, blurred[:, 3:4].clamp(0.0, 1.0)], dim=1)
            if use_med.any():
                idx_m = torch.nonzero(use_med, as_tuple=False).squeeze(1)
                pm = warped[idx_m]
                rgb_p = pm[:, :3] * pm[:, 3:4]
                rgba_p = torch.cat([rgb_p, pm[:, 3:4]], dim=1)
                blurred = F.conv2d(rgba_p, self.blur_k_med, padding=4, groups=4)
                a_b = blurred[:, 3:4].clamp(min=1e-4)
                rgb_u = (blurred[:, :3] / a_b).clamp(0.0, 1.0)
                warped[idx_m] = torch.cat([rgb_u, blurred[:, 3:4].clamp(0.0, 1.0)], dim=1)

            # Random color/exposure tint (wet dark bark, backlit pale twig, foliage shift)
            gain = torch.empty((m, 3, 1, 1), device=device).uniform_(0.45, 1.35)
            tint = torch.empty((m, 3, 1, 1), device=device).uniform_(-0.08, 0.08)
            opacity_scale = torch.empty((m, 1, 1, 1), device=device).uniform_(0.65, 1.0)
            rgb_t = (warped[:, :3] * gain + tint).clamp(0.0, 1.0)
            a_t = (warped[:, 3:4] * opacity_scale * layer_on.to(torch.float32).view(m, 1, 1, 1)).clamp(0.0, 1.0)

            sub_img = sub_img * (1.0 - a_t) + rgb_t * a_t
            sub_occ = 1.0 - (1.0 - sub_occ) * (1.0 - a_t)

        out[active_idx] = sub_img
        occ_alpha[active_idx] = sub_occ

        # Compute occluded fraction across 7x7 circular pupil disk (`r <= 3px`) for all [B, 3] keypoints
        d_n = int(self.pupil_dx.numel())
        kx = kpts_128[:, :, 0:1] + self.pupil_dx.view(1, 1, d_n)  # [B, 3, D]
        ky = kpts_128[:, :, 1:2] + self.pupil_dy.view(1, 1, d_n)
        kx_idx = kx.floor().clamp(0, w - 1).to(torch.long)
        ky_idx = ky.floor().clamp(0, h - 1).to(torch.long)
        b_idx = torch.arange(bsz, device=device).view(bsz, 1, 1).expand(bsz, 3, d_n)
        disk_occ = occ_alpha[:, 0][b_idx, ky_idx, kx_idx]  # [B, 3, D]
        occ_frac = disk_occ.mean(dim=2)  # [B, 3]

        # Hide ONLY when >= 85% completely blocked; keep vis=1 for see-through twigs!
        new_kpts = kpts_128.clone()
        blocked = occ_frac >= self.twig_occ_hide_thresh
        new_kpts[:, :, 2] = torch.where(blocked, torch.zeros_like(new_kpts[:, :, 2]), new_kpts[:, :, 2])
        return out, new_kpts, occ_alpha, occ_frac

    def _apply_photometric_and_noise(self, img_01: torch.Tensor) -> torch.Tensor:
        if not self.training_aug:
            return img_01
        bsz = img_01.shape[0]
        device = img_01.device
        out = img_01

        do_photo = (torch.rand((bsz,), device=device) < self.photometric_prob).view(bsz, 1, 1, 1)
        # Brightness / contrast
        contrast = torch.where(do_photo, torch.empty((bsz, 1, 1, 1), device=device).uniform_(0.72, 1.32), torch.ones((bsz, 1, 1, 1), device=device))
        brightness = torch.where(do_photo, torch.empty((bsz, 1, 1, 1), device=device).uniform_(-0.14, 0.14), torch.zeros((bsz, 1, 1, 1), device=device))
        mean_l = out.mean(dim=(2, 3), keepdim=True)
        out = ((out - mean_l) * contrast + mean_l + brightness).clamp(0.0, 1.0)

        # Saturation
        sat = torch.where(do_photo, torch.empty((bsz, 1, 1, 1), device=device).uniform_(0.60, 1.40), torch.ones((bsz, 1, 1, 1), device=device))
        gray = (0.299 * out[:, 0:1] + 0.587 * out[:, 1:2] + 0.114 * out[:, 2:3])
        out = (gray + (out - gray) * sat).clamp(0.0, 1.0)

        # Mild per-channel white-balance / color-temp shift
        wb = torch.where(do_photo, torch.empty((bsz, 3, 1, 1), device=device).uniform_(0.88, 1.12), torch.ones((bsz, 3, 1, 1), device=device))
        out = (out * wb).clamp(0.0, 1.0)

        # Gamma (high-contrast backlit vs dim forest shade)
        gamma = torch.where(do_photo, torch.empty((bsz, 1, 1, 1), device=device).uniform_(0.78, 1.32), torch.ones((bsz, 1, 1, 1), device=device))
        out = out.clamp(min=1e-5).pow(gamma)

        # Low-light high-ISO sensor noise (Gaussian + subtle Poisson-like shot scaling)
        do_noise = (torch.rand((bsz,), device=device) < self.noise_prob).to(torch.float32).view(bsz, 1, 1, 1)
        sigma = torch.empty((bsz, 1, 1, 1), device=device).uniform_(0.012, 0.055) * do_noise
        # Occasional dim exposure shift on noisy samples
        dark_gain = torch.where(do_noise > 0.5, torch.empty((bsz, 1, 1, 1), device=device).uniform_(0.62, 1.0), torch.ones((bsz, 1, 1, 1), device=device))
        out = out * dark_gain
        shot_std = sigma * (0.4 + 0.6 * torch.sqrt(out.clamp(min=0.0)))
        out = (out + torch.randn_like(out) * shot_std).clamp(0.0, 1.0)
        return out

    @torch.no_grad()
    def forward(
        self,
        img_u8: torch.Tensor,
        kpts_256: torch.Tensor,
        cls_label: torch.Tensor,
        head_scale: torch.Tensor,
        is_neg: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Augment a batch on GPU and render `32x32` Gaussian heatmaps + clean `224x224` teacher crop."""
        device = self.hm_grid_x.device
        x_src = img_u8.to(device=device, non_blocking=True, dtype=torch.float32) * (1.0 / 255.0)
        kpts = kpts_256.to(device=device, non_blocking=True, dtype=torch.float32).clone()
        cls_t = cls_label.to(device=device, non_blocking=True, dtype=torch.long)
        hscale = head_scale.to(device=device, non_blocking=True, dtype=torch.float32)
        neg_t = is_neg.to(device=device, non_blocking=True, dtype=torch.long)

        bsz = x_src.shape[0]
        src_w = float(self.src_size)
        stu_w = float(self.student_size)

        # 1. Shared 50% horizontal flip (exact edge coords x' = W - x, swapping ch0 <-> ch1)
        if self.training_aug and self.flip_prob > 0.0:
            do_flip = torch.rand((bsz,), device=device) < self.flip_prob
            if do_flip.any():
                x_src[do_flip] = torch.flip(x_src[do_flip], dims=[-1])
                kf = kpts[do_flip].clone()
                kf[:, :, 0] = src_w - kf[:, :, 0]
                for a, b in SLOT07_FLIP_PAIRS:
                    tmp = kf[:, a, :].clone()
                    kf[:, a, :] = kf[:, b, :]
                    kf[:, b, :] = tmp
                kpts[do_flip] = kf

        # 2. Shared random affine crop: 256x256 -> student 128x128 AND clean teacher 224x224
        theta, m_inv, eff_scale_128 = self._sample_affine_params(bsz, device)
        grid_stu = F.affine_grid(theta, (bsz, 3, self.student_size, self.student_size), align_corners=False)
        grid_tea = F.affine_grid(theta, (bsz, 3, self.teacher_size, self.teacher_size), align_corners=False)

        stu_01 = F.grid_sample(x_src, grid_stu, mode="bilinear", padding_mode="border", align_corners=False).clamp(0.0, 1.0)
        tea_01 = F.grid_sample(x_src, grid_tea, mode="bilinear", padding_mode="border", align_corners=False).clamp(0.0, 1.0)

        # Map keypoints from 256x256 edge coords -> normalized [-1, 1] -> dst normalized -> 128x128 edge coords
        u_src = 2.0 * kpts[:, :, 0] / src_w - 1.0
        v_src = 2.0 * kpts[:, :, 1] / src_w - 1.0
        ones = torch.ones_like(u_src)
        p_src = torch.stack([u_src, v_src, ones], dim=-1)  # [B, 3, 3]
        p_dst = torch.bmm(p_src, m_inv.transpose(1, 2))   # [B, 3, 2]
        x_128 = (p_dst[:, :, 0] + 1.0) * 0.5 * stu_w
        y_128 = (p_dst[:, :, 1] + 1.0) * 0.5 * stu_w

        # Zero visibility for out-of-frame or negative keypoints
        margin = 1.5
        in_bounds = (x_128 >= margin) & (x_128 <= stu_w - margin) & (y_128 >= margin) & (y_128 <= stu_w - margin)
        vis = torch.where((kpts[:, :, 2] > 0.5) & in_bounds & (neg_t[:, None] == 0), torch.ones_like(x_128), torch.zeros_like(x_128))
        kpts_128 = torch.stack([x_128, y_128, vis], dim=-1)

        # 3. See-Through Anti-Twig Occlusion on STUDENT only (teacher_x stays CLEAN!)
        stu_01, kpts_128, occ_alpha, occ_frac = self._apply_twig_occlusion(stu_01, kpts_128, neg_t)
        vis_final = kpts_128[:, :, 2]

        # 4. Photometric jitter + low-light sensor noise on STUDENT only
        stu_01 = self._apply_photometric_and_noise(stu_01)

        # 5. Simulate exact Slot #07 UINT8 quantization input rounding + hardware scale/zp
        student_u8 = torch.round(stu_01 * 255.0).clamp(0.0, 255.0)
        student_x = (student_u8 - float(SLOT07_SPEC.in_zp)) * float(SLOT07_SPEC.in_scale)

        # Clean ImageNet-normalized teacher input (`224x224` for DINOv2-Large on cuda:1)
        teacher_x = (tea_01 - self.imnet_mean) / self.imnet_std

        # 6. GPU-vectorized scale-adaptive `32x32` Gaussian heatmaps
        head_scale_128 = (hscale * eff_scale_128).clamp(min=24.0, max=128.0)
        sigma_px = (head_scale_128 * self.sigma_ratio).clamp(min=self.sigma_min_px, max=self.sigma_max_px)
        inv_2sig2 = (0.5 / (sigma_px * sigma_px)).view(bsz, 1, 1, 1)

        dx2 = (self.hm_grid_x - kpts_128[:, :, 0].view(bsz, 3, 1, 1)) ** 2
        dy2 = (self.hm_grid_y - kpts_128[:, :, 1].view(bsz, 3, 1, 1)) ** 2
        hm = torch.exp(-(dx2 + dy2) * inv_2sig2)
        hm = hm * vis_final.view(bsz, 3, 1, 1)

        # Clamp cls strictly to 0 on negative samples
        cls_out = torch.where(neg_t > 0, torch.zeros_like(cls_t), cls_t)

        return {
            "student_u8": student_u8,
            "student_x": student_x,
            "teacher_x": teacher_x,
            "target_hm": hm,
            "kpts_128": kpts_128,
            "vis": vis_final,
            "cls_label": cls_out,
            "is_neg": neg_t,
            "occ_mask": occ_alpha,
            "occ_frac": occ_frac,
            "head_scale_128": head_scale_128,
        }
