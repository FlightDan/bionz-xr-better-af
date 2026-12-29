# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Dataset & 100% GPU-vectorized augmentor for Sony α7CR Slot #07 (FurNet-Wild-AED v5.1).

Upgrades over `wildlife_af/dataset_aed.py` (untouched v5.0 baseline):
  - Reads `manifest_train_v51.jsonl` (with optional 4-pt `geom_256` head-triangle landmarks
    `[crown/ear_L, forehead/ear_R, nape/neck, throat/chin]`; deterministic flip-equivariant
    geometric fallback if `geom_256` is absent) as well as existing `manifest_val.jsonl`
    and `manifest_val_exotic_macro.jsonl`.
  - Produces paired views sharing the EXACT same flip + affine crop:
      * `clean_student_128`:   unoccluded clean 128x128 view for Self-EMA clean teacher
      * `clean_teacher_224`:   unoccluded 224x224 ImageNet-normalized view for DINOv2-Large
      * `occluded_student_128`: heavy-twig occluded 128x128 view (`twig_prob=0.52`,
                                `eye_bias=0.78`, `hide_thresh=0.88`, `18%` gray,
                                `10%` flat neg, `14%` local-color eye-erase, zoom `0.62..1.58`)
      * `target_geom_hm`:      `[B, 4, 32, 32]` stride-4 Gaussian heatmaps aligned to
                               `x = 4 * ix + 2.5`
  - Default balanced class sampling: `bird=0.44, mammal=0.42, neg=0.14`.

Verified Horizontal Flip Convention (matching `wildlife_af/dataset_aed.py`):
  - Edge coordinates: `x' = W - x` (`align_corners=False`, pixel center `(c+0.5, r+0.5)`).
  - `kpts_256` (`SLOT07_FLIP_PAIRS = ((0, 1),)`):
      `ch0 (viewer_left_eye / anat_right)` <-> `ch1 (viewer_right_eye / anat_left)`; `ch2 (nose/beak)` unchanged.
  - `geom_256` (class-conditional flip matching `@v51-data-curator` #4):
      * `cls=1` (mammals): `[viewerL_ear (anatR), viewerR_ear (anatL), nape/neck, throat/chin]`
        -> **SWAP `g0 <-> g1`** on horizontal flip (`x' = W - x`).
      * `cls=2` (birds): `[crown, forehead, nape, throat]` (all midline sagittal landmarks)
        -> **NO channel swap** on horizontal flip (`x' = W - x` only).
      * `cls=0` (`is_neg=1`): all zeros `[[0, 0, 0]] * 4`.
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, WeightedRandomSampler

from wildlife_af.dataset_aed import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    _make_gaussian_kernel_2d,
    _make_pupil_disk_offsets,
    _read_rgb_u8_chw,
    load_manifest_records,
    load_rgba_patch_bank,
)
from wildlife_af.schema import (
    SLOT07_FLIP_PAIRS,
    SLOT07_HM_OFFSET,
    SLOT07_HM_SIZE,
    SLOT07_SPEC,
    SLOT07_STRIDE,
)

SLOT07_GEOM_FLIP_PAIRS: tuple[tuple[int, int], ...] = ((0, 1),)
SLOT07_GEOM_NAMES_MAMMAL: tuple[str, ...] = ("viewer_l_ear", "viewer_r_ear", "nape_neck", "throat_chin")
SLOT07_GEOM_NAMES_BIRD: tuple[str, ...] = ("crown", "forehead", "nape", "throat")


def derive_geom_256_fallback(
    kpts_256: np.ndarray,
    head_scale: float,
    is_neg: int = 0,
    canvas_size: float = 256.0,
    cls_label: int = 1,
) -> np.ndarray:
    """Deterministic, flip-equivariant 4-pt head-geometry fallback from `kpts_256` + `head_scale`.

    Output shape: `(4, 3)` float32 `[x, y, vis]` in 256x256 edge coordinates:
      - `cls_label=1` (mammal): `[viewerL_ear, viewerR_ear, nape/neck, throat/chin]` (swap 0<->1 on flip)
      - `cls_label=2` (bird):   `[crown, forehead, nape, throat]` (midline sagittal; NO swap on flip)
      - `is_neg=1` / `cls=0`:   all zeros
    """
    out = np.zeros((4, 3), dtype=np.float32)
    if is_neg or cls_label == 0:
        return out
    k = np.asarray(kpts_256, dtype=np.float32).reshape(3, 3)
    v0, v1, v2 = k[0, 2] > 0.5, k[1, 2] > 0.5, k[2, 2] > 0.5
    hs = float(max(24.0, min(220.0, head_scale)))
    is_bird = int(cls_label) == 2

    if v0 and v1:
        e0 = k[0, :2]
        e1 = k[1, :2]
        mid = 0.5 * (e0 + e1)
        vec = e1 - e0
        d = float(np.linalg.norm(vec))
        if d < 6.0:
            u = np.array([1.0, 0.0], dtype=np.float32)
            d = 0.36 * hs
        else:
            u = vec / d
        # Downward perpendicular in image coords (orient toward nose if visible, else y > 0)
        down = np.array([-u[1], u[0]], dtype=np.float32)
        if v2:
            if float(np.dot(down, k[2, :2] - mid)) < 0.0:
                down = -down
        elif down[1] < 0.0:
            down = -down
        if is_bird:
            # All midline sagittal landmarks (invariant to g0<->g1 ordering under horizontal flip)
            pts = np.stack(
                [
                    mid - 0.95 * d * down,  # g0: crown
                    mid - 0.45 * d * down,  # g1: forehead
                    mid - 1.25 * d * down,  # g2: nape
                    (k[2, :2] + 0.50 * d * down) if v2 else (mid + 0.95 * d * down),  # g3: throat
                ],
                axis=0,
            )
        else:
            pts = np.stack(
                [
                    e0 - 0.35 * d * u - 0.72 * d * down,  # g0: viewerL_ear (paired with e0)
                    e1 + 0.35 * d * u - 0.72 * d * down,  # g1: viewerR_ear (paired with e1)
                    mid - 1.15 * d * down,                # g2: nape/neck
                    (k[2, :2] + 0.55 * d * down) if v2 else (mid + 1.05 * d * down),  # g3: throat/chin
                ],
                axis=0,
            )
    elif v0 or v1:
        is_ch0 = bool(v0)
        ev = k[0, :2] if is_ch0 else k[1, :2]
        if v2:
            fv = k[2, :2] - ev
            fn = float(np.linalg.norm(fv))
            f = (fv / fn) if fn >= 6.0 else np.array([1.0 if is_ch0 else -1.0, 0.2], dtype=np.float32)
        else:
            f = np.array([1.0 if is_ch0 else -1.0, 0.2], dtype=np.float32)
            f = f / float(np.linalg.norm(f))
        up = np.array([-f[1], f[0]], dtype=np.float32)
        if up[1] > 0.0:
            up = -up
        if is_bird:
            pts = np.stack(
                [
                    ev + 0.44 * hs * up - 0.08 * hs * f,  # g0: crown
                    ev + 0.28 * hs * up + 0.22 * hs * f,  # g1: forehead
                    ev + 0.24 * hs * up - 0.42 * hs * f,  # g2: nape
                    (k[2, :2] - 0.22 * hs * up - 0.08 * hs * f) if v2 else (ev - 0.32 * hs * up + 0.20 * hs * f),  # g3: throat
                ],
                axis=0,
            )
        else:
            # Mirror-symmetric assignment so flipping swaps g0 <-> g1 identically to e0 <-> e1
            back_ear = ev + 0.52 * hs * up - 0.14 * hs * f
            fore_ear = ev + 0.42 * hs * up + 0.24 * hs * f
            nape = ev + 0.34 * hs * up - 0.46 * hs * f
            chin = (k[2, :2] - 0.26 * hs * up - 0.08 * hs * f) if v2 else (ev - 0.34 * hs * up + 0.22 * hs * f)
            g0, g1 = (back_ear, fore_ear) if is_ch0 else (fore_ear, back_ear)
            pts = np.stack([g0, g1, nape, chin], axis=0)
    elif v2:
        n = k[2, :2]
        if is_bird:
            pts = np.stack(
                [
                    n + np.array([0.0, -0.62 * hs], dtype=np.float32),
                    n + np.array([0.0, -0.32 * hs], dtype=np.float32),
                    n + np.array([0.0, -0.82 * hs], dtype=np.float32),
                    n + np.array([0.0, 0.28 * hs], dtype=np.float32),
                ],
                axis=0,
            )
        else:
            pts = np.stack(
                [
                    n + np.array([-0.32 * hs, -0.58 * hs], dtype=np.float32),
                    n + np.array([0.32 * hs, -0.58 * hs], dtype=np.float32),
                    n + np.array([0.0, -0.78 * hs], dtype=np.float32),
                    n + np.array([0.0, 0.28 * hs], dtype=np.float32),
                ],
                axis=0,
            )
    else:
        return out

    for i in range(4):
        x, y = float(pts[i, 0]), float(pts[i, 1])
        if 0.0 <= x <= canvas_size and 0.0 <= y <= canvas_size:
            out[i] = (x, y, 1.0)
        else:
            xc = max(2.0, min(canvas_size - 2.0, x))
            yc = max(2.0, min(canvas_size - 2.0, y))
            vis = 1.0 if (abs(xc - x) <= 24.0 and abs(yc - y) <= 24.0) else 0.0
            out[i] = (xc, yc, vis)
    return out


def _parse_geom_record(rec: dict[str, Any], kpts_256: np.ndarray, head_scale: float, is_neg: int, cls_label: int) -> np.ndarray:
    if is_neg or cls_label == 0:
        return np.zeros((4, 3), dtype=np.float32)
    raw = rec.get("geom_256")
    if raw is None:
        return derive_geom_256_fallback(kpts_256, head_scale, is_neg=is_neg, cls_label=cls_label)
    if isinstance(raw, dict):
        keys = ("crown_ear_l", "forehead_ear_r", "nape_neck", "throat_chin")
        alt = ("crown", "forehead", "nape", "throat")
        rows = []
        for k1, k2 in zip(keys, alt):
            val = raw.get(k1, raw.get(k2))
            if val is None:
                rows.append([0.0, 0.0, 0.0])
            elif len(val) == 2:
                rows.append([float(val[0]), float(val[1]), 1.0])
            else:
                rows.append([float(val[0]), float(val[1]), float(val[2])])
        arr = np.asarray(rows, dtype=np.float32)
    else:
        arr_raw = np.asarray(raw, dtype=np.float32)
        if arr_raw.shape == (4, 2):
            arr = np.concatenate([arr_raw, np.ones((4, 1), dtype=np.float32)], axis=1)
        elif arr_raw.shape == (4, 3):
            arr = arr_raw.copy()
        else:
            return derive_geom_256_fallback(kpts_256, head_scale, is_neg=is_neg, cls_label=cls_label)
    if float(arr[:, 2].sum()) < 0.5:
        return derive_geom_256_fallback(kpts_256, head_scale, is_neg=is_neg, cls_label=cls_label)
    return arr


class Slot07DatasetV51(Dataset):
    """Lightweight pre-scaled `256x256` wildlife dataset with 4-pt `geom_256` head-triangle support.

    Returns tuple:
        `(img_u8, kpts_256, geom_256, cls_label, head_scale, is_neg)`
    """

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        img_size: int = 256,
        sources: set[str] | None = None,
        only_neg: bool | None = None,
        require_geom: bool = False,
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

        self.paths: list[str] = [r["abs_path"] for r in raw]
        self.cls_labels = np.array([int(r.get("cls_label", r.get("cls", 0))) for r in raw], dtype=np.int64)
        self.is_neg = np.array([int(r.get("is_neg", 0)) for r in raw], dtype=np.int64)
        self.head_scales = np.array([float(r.get("head_scale", 80.0)) for r in raw], dtype=np.float32)
        self.kpts_256 = np.array(
            [r.get("kpts_256", r.get("kpts", [[0.0, 0.0, 0.0]] * 3)) for r in raw],
            dtype=np.float32,
        )
        self.sources: list[str] = [str(r.get("source", "")) for r in raw]
        self.has_native_geom = np.array([r.get("geom_256") is not None for r in raw], dtype=np.bool_)
        if require_geom and len(raw) > 0 and not bool(self.has_native_geom[self.is_neg == 0].all()):
            missing = int((~self.has_native_geom[self.is_neg == 0]).sum())
            raise ValueError(f"{missing} positive records in {self.manifest_path} lack native geom_256")
        self.geom_256 = np.stack(
            [
                _parse_geom_record(r, self.kpts_256[i], float(self.head_scales[i]), int(self.is_neg[i]), int(self.cls_labels[i]))
                for i, r in enumerate(raw)
            ],
            axis=0,
        ) if raw else np.zeros((0, 4, 3), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        img_u8 = _read_rgb_u8_chw(Path(self.paths[idx]), self.img_size)
        kpts = torch.from_numpy(self.kpts_256[idx].copy())
        geom = torch.from_numpy(self.geom_256[idx].copy())
        cls_label = torch.tensor(self.cls_labels[idx], dtype=torch.long)
        head_scale = torch.tensor(self.head_scales[idx], dtype=torch.float32)
        is_neg = torch.tensor(self.is_neg[idx], dtype=torch.long)
        return img_u8, kpts, geom, cls_label, head_scale, is_neg

    def make_balanced_sampler(
        self,
        *,
        bird_fraction: float = 0.44,
        mammal_fraction: float = 0.42,
        neg_fraction: float = 0.14,
        neg_ohem_scores: np.ndarray | None = None,
        pos_ohem_scores: np.ndarray | None = None,
        num_samples: int | None = None,
    ) -> WeightedRandomSampler:
        """Create class-balanced sampler (`bird=0.44, mammal=0.42, neg=0.14`) with optional OHEM weighting."""
        total_f = float(bird_fraction + mammal_fraction + neg_fraction)
        bf = float(bird_fraction) / total_f
        mf = float(mammal_fraction) / total_f
        nf = float(neg_fraction) / total_f

        n_total = len(self.cls_labels)
        w = np.zeros(n_total, dtype=np.float64)

        neg_mask = (self.cls_labels == 0) | (self.is_neg == 1)
        mam_mask = (self.cls_labels == 1) & (self.is_neg == 0)
        bird_mask = (self.cls_labels == 2) & (self.is_neg == 0)

        for mask, frac, ohem in (
            (neg_mask, nf, neg_ohem_scores),
            (mam_mask, mf, pos_ohem_scores),
            (bird_mask, bf, pos_ohem_scores),
        ):
            cnt = int(mask.sum())
            if cnt == 0 or frac <= 0.0:
                continue
            if ohem is not None:
                mult = np.maximum(0.25, np.asarray(ohem[mask], dtype=np.float64))
                w[mask] = frac * (mult / mult.sum())
            else:
                w[mask] = frac / cnt

        if w.sum() <= 0.0:
            w[:] = 1.0
        return WeightedRandomSampler(
            weights=torch.from_numpy(w),
            num_samples=int(num_samples or n_total),
            replacement=True,
        )


class Slot07GPUAugmentorV51(nn.Module):
    """GPU-vectorized v5.1 augmentor producing clean + heavy-twig paired views & `target_geom_hm`."""

    def __init__(
        self,
        patch_dir: str | Path | None = None,
        *,
        src_size: int = 256,
        student_size: int = 128,
        teacher_size: int = 224,
        hm_size: int = SLOT07_HM_SIZE,
        twig_prob: float = 0.52,
        twig_prob_neg: float = 0.25,
        twig_max_count: int = 3,
        twig_eye_bias_prob: float = 0.78,
        twig_occ_hide_thresh: float = 0.88,
        pupil_radius_px: float = 3.0,
        gray_prob: float = 0.18,
        flat_neg_frac: float = 0.10,
        eye_erase_prob: float = 0.14,
        flip_prob: float = 0.50,
        rot_deg: float = 30.0,
        scale_range: tuple[float, float] = (0.62, 1.58),
        shift_frac: float = 0.18,
        sigma_ratio: float = 0.09,
        sigma_min_px: float = 4.2,
        sigma_max_px: float = 8.4,
        photometric_prob: float = 0.88,
        noise_prob: float = 0.32,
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
        self.gray_prob = float(gray_prob)
        self.flat_neg_frac = float(flat_neg_frac)
        self.eye_erase_prob = float(eye_erase_prob)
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
        gy = torch.arange(self.hm_size, dtype=torch.float32) * SLOT07_STRIDE + SLOT07_HM_OFFSET
        gx = torch.arange(self.hm_size, dtype=torch.float32) * SLOT07_STRIDE + SLOT07_HM_OFFSET
        self.register_buffer("hm_grid_x", gx.view(1, 1, 1, self.hm_size))
        self.register_buffer("hm_grid_y", gy.view(1, 1, self.hm_size, 1))

        dx, dy = _make_pupil_disk_offsets(pupil_radius_px)
        self.register_buffer("pupil_dx", dx)
        self.register_buffer("pupil_dy", dy)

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

        self.to(dev)

    def _sample_affine_params(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.training_aug:
            # Deterministic center crop matching v5.0 eval FOV (s=0.62 -> central ~159x159 -> 128x128)
            s = torch.full((batch_size,), 0.62, device=device, dtype=torch.float32)
            angle = torch.zeros((batch_size,), device=device, dtype=torch.float32)
            tx = torch.zeros((batch_size,), device=device, dtype=torch.float32)
            ty = torch.zeros((batch_size,), device=device, dtype=torch.float32)
        else:
            zoom = torch.empty((batch_size,), device=device).uniform_(self.scale_range[0], self.scale_range[1])
            s = (0.62 / zoom).clamp(0.35, 0.98)
            angle = torch.empty((batch_size,), device=device).uniform_(-self.rot_deg, self.rot_deg) * (math.pi / 180.0)
            max_shift = (1.0 - s).clamp(min=0.02) * 0.72
            tx = torch.empty((batch_size,), device=device).uniform_(-self.shift_frac * 2.0, self.shift_frac * 2.0)
            ty = torch.empty((batch_size,), device=device).uniform_(-self.shift_frac * 2.0, self.shift_frac * 2.0)
            tx = torch.maximum(-max_shift, torch.minimum(max_shift, tx))
            ty = torch.maximum(-max_shift, torch.minimum(max_shift, ty))

        ca = torch.cos(angle)
        sa = torch.sin(angle)
        theta = torch.zeros((batch_size, 2, 3), device=device, dtype=torch.float32)
        theta[:, 0, 0] = s * ca
        theta[:, 0, 1] = -s * sa
        theta[:, 0, 2] = tx
        theta[:, 1, 0] = s * sa
        theta[:, 1, 1] = s * ca
        theta[:, 1, 2] = ty

        inv_s = 1.0 / s
        m_inv = torch.zeros((batch_size, 2, 3), device=device, dtype=torch.float32)
        m_inv[:, 0, 0] = inv_s * ca
        m_inv[:, 0, 1] = inv_s * sa
        m_inv[:, 1, 0] = -inv_s * sa
        m_inv[:, 1, 1] = inv_s * ca
        m_inv[:, 0, 2] = -(m_inv[:, 0, 0] * tx + m_inv[:, 0, 1] * ty)
        m_inv[:, 1, 2] = -(m_inv[:, 1, 0] * tx + m_inv[:, 1, 1] * ty)
        eff_scale_128 = (self.student_size / float(self.src_size)) * inv_s
        return theta, m_inv, eff_scale_128

    def _transform_points(
        self, pts_256: torch.Tensor, m_inv: torch.Tensor, is_neg: torch.Tensor, margin: float = 1.5
    ) -> torch.Tensor:
        src_w = float(self.src_size)
        stu_w = float(self.student_size)
        u_src = 2.0 * pts_256[:, :, 0] / src_w - 1.0
        v_src = 2.0 * pts_256[:, :, 1] / src_w - 1.0
        p_src = torch.stack([u_src, v_src, torch.ones_like(u_src)], dim=-1)
        p_dst = torch.bmm(p_src, m_inv.transpose(1, 2))
        x_128 = (p_dst[:, :, 0] + 1.0) * 0.5 * stu_w
        y_128 = (p_dst[:, :, 1] + 1.0) * 0.5 * stu_w
        in_b = (x_128 >= margin) & (x_128 <= stu_w - margin) & (y_128 >= margin) & (y_128 <= stu_w - margin)
        vis = torch.where(
            (pts_256[:, :, 2] > 0.5) & in_b & (is_neg[:, None] == 0),
            torch.ones_like(x_128),
            torch.zeros_like(x_128),
        )
        return torch.stack([x_128, y_128, vis], dim=-1)

    def _render_hm(self, pts_128: torch.Tensor, sigma_px: torch.Tensor) -> torch.Tensor:
        bsz = pts_128.shape[0]
        inv_2s2 = (0.5 / (sigma_px * sigma_px)).view(bsz, 1, 1, 1)
        dx2 = (self.hm_grid_x - pts_128[:, :, 0].view(bsz, -1, 1, 1)) ** 2
        dy2 = (self.hm_grid_y - pts_128[:, :, 1].view(bsz, -1, 1, 1)) ** 2
        return torch.exp(-(dx2 + dy2) * inv_2s2) * pts_128[:, :, 2].view(bsz, -1, 1, 1)

    def _apply_twig_occlusion(
        self,
        student_01: torch.Tensor,
        kpts_128: torch.Tensor,
        is_neg: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Composite 1-3 heavy RGBA twigs onto student `[0,1]`, computing `pupil_occ_frac`."""
        bsz, _, h, w = student_01.shape
        device = student_01.device
        occ_alpha = torch.zeros((bsz, 1, h, w), device=device, dtype=torch.float32)
        zero_occ = torch.zeros((bsz, 3), device=device, dtype=torch.float32)
        if self.patch_bank is None or self.patch_bank.shape[0] == 0 or not self.training_aug:
            return student_01, kpts_128, occ_alpha, zero_occ

        probs = torch.where(is_neg > 0, self.twig_prob_neg, self.twig_prob)
        do_twig = torch.rand((bsz,), device=device) < probs
        if not do_twig.any():
            return student_01, kpts_128, occ_alpha, zero_occ

        active_idx = torch.nonzero(do_twig, as_tuple=False).squeeze(1)
        m = int(active_idx.numel())
        n_patches = int(self.patch_bank.shape[0])

        out = student_01.clone()
        sub_img = out[active_idx]
        sub_occ = torch.zeros((m, 1, h, w), device=device, dtype=torch.float32)
        sub_kpts = kpts_128[active_idx]

        # Heavy-twig bias: 1..3 layers with stronger chance of 2-3 layers than v5.0
        num_twigs = torch.randint(1, self.twig_max_count + 1, (m,), device=device)
        eye_vis = sub_kpts[:, :2, 2] > 0.5
        has_eye = eye_vis.any(dim=1)
        use_eye_bias = (torch.rand((m,), device=device) < self.twig_eye_bias_prob) & has_eye
        pick_ch0 = eye_vis[:, 0] & (~eye_vis[:, 1] | (torch.rand((m,), device=device) < 0.5))
        anchor_x = torch.where(pick_ch0, sub_kpts[:, 0, 0], sub_kpts[:, 1, 0])
        anchor_y = torch.where(pick_ch0, sub_kpts[:, 0, 1], sub_kpts[:, 1, 1])
        au = 2.0 * anchor_x / w - 1.0
        av = 2.0 * anchor_y / h - 1.0

        for layer_i in range(self.twig_max_count):
            layer_on = num_twigs > layer_i
            if not layer_on.any():
                break
            p_ids = torch.randint(0, n_patches, (m,), device=device)
            patches = self.patch_bank[p_ids].to(dtype=torch.float32) * (1.0 / 255.0)
            angle = torch.empty((m,), device=device).uniform_(-math.pi, math.pi)
            sc = torch.empty((m,), device=device).uniform_(0.60, 1.50)
            inv_sc = 1.0 / sc
            flip_p = torch.where(torch.rand((m,), device=device) < 0.5, -1.0, 1.0)
            ca = torch.cos(angle)
            sa = torch.sin(angle)
            cx = torch.empty((m,), device=device).uniform_(-0.75, 0.75)
            cy = torch.empty((m,), device=device).uniform_(-0.75, 0.75)
            if layer_i == 0:
                jx = torch.empty((m,), device=device).uniform_(-0.22, 0.22)
                jy = torch.empty((m,), device=device).uniform_(-0.22, 0.22)
                cx = torch.where(use_eye_bias, (au + jx).clamp(-0.9, 0.9), cx)
                cy = torch.where(use_eye_bias, (av + jy).clamp(-0.9, 0.9), cy)

            theta = torch.zeros((m, 2, 3), device=device, dtype=torch.float32)
            theta[:, 0, 0] = flip_p * inv_sc * ca
            theta[:, 0, 1] = -inv_sc * sa
            theta[:, 1, 0] = flip_p * inv_sc * sa
            theta[:, 1, 1] = inv_sc * ca
            theta[:, 0, 2] = -(theta[:, 0, 0] * cx + theta[:, 0, 1] * cy)
            theta[:, 1, 2] = -(theta[:, 1, 0] * cx + theta[:, 1, 1] * cy)

            grid = F.affine_grid(theta, (m, 4, h, w), align_corners=False)
            warped = F.grid_sample(patches, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

            blur_r = torch.rand((m,), device=device)
            use_small = blur_r < 0.30
            use_med = (blur_r >= 0.30) & (blur_r < 0.48)
            if use_small.any():
                idx_s = torch.nonzero(use_small, as_tuple=False).squeeze(1)
                ps = warped[idx_s]
                rgba_p = torch.cat([ps[:, :3] * ps[:, 3:4], ps[:, 3:4]], dim=1)
                bl = F.conv2d(rgba_p, self.blur_k_small, padding=2, groups=4)
                ab = bl[:, 3:4].clamp(min=1e-4)
                warped[idx_s] = torch.cat([(bl[:, :3] / ab).clamp(0.0, 1.0), bl[:, 3:4].clamp(0.0, 1.0)], dim=1)
            if use_med.any():
                idx_m = torch.nonzero(use_med, as_tuple=False).squeeze(1)
                pm = warped[idx_m]
                rgba_p = torch.cat([pm[:, :3] * pm[:, 3:4], pm[:, 3:4]], dim=1)
                bl = F.conv2d(rgba_p, self.blur_k_med, padding=4, groups=4)
                ab = bl[:, 3:4].clamp(min=1e-4)
                warped[idx_m] = torch.cat([(bl[:, :3] / ab).clamp(0.0, 1.0), bl[:, 3:4].clamp(0.0, 1.0)], dim=1)

            gain = torch.empty((m, 3, 1, 1), device=device).uniform_(0.42, 1.38)
            tint = torch.empty((m, 3, 1, 1), device=device).uniform_(-0.08, 0.08)
            opacity_scale = torch.empty((m, 1, 1, 1), device=device).uniform_(0.68, 1.0)
            rgb_t = (warped[:, :3] * gain + tint).clamp(0.0, 1.0)
            a_t = (warped[:, 3:4] * opacity_scale * layer_on.to(torch.float32).view(m, 1, 1, 1)).clamp(0.0, 1.0)

            sub_img = sub_img * (1.0 - a_t) + rgb_t * a_t
            sub_occ = 1.0 - (1.0 - sub_occ) * (1.0 - a_t)

        out[active_idx] = sub_img
        occ_alpha[active_idx] = sub_occ

        # 7x7 circular pupil disk occlusion fraction
        d_n = int(self.pupil_dx.numel())
        kx_idx = (kpts_128[:, :, 0:1] + self.pupil_dx.view(1, 1, d_n)).floor().clamp(0, w - 1).to(torch.long)
        ky_idx = (kpts_128[:, :, 1:2] + self.pupil_dy.view(1, 1, d_n)).floor().clamp(0, h - 1).to(torch.long)
        b_idx = torch.arange(bsz, device=device).view(bsz, 1, 1).expand(bsz, 3, d_n)
        pupil_occ_frac = occ_alpha[:, 0][b_idx, ky_idx, kx_idx].mean(dim=2)  # [B, 3]

        new_kpts = kpts_128.clone()
        blocked = pupil_occ_frac >= self.twig_occ_hide_thresh
        new_kpts[:, :, 2] = torch.where(blocked, torch.zeros_like(new_kpts[:, :, 2]), new_kpts[:, :, 2])
        return out, new_kpts, occ_alpha, pupil_occ_frac

    def _apply_flat_neg_and_eye_erase(
        self,
        stu_01: torch.Tensor,
        kpts_128: torch.Tensor,
        head_scale_128: torch.Tensor,
        is_neg: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply 10% synthetic flat/gradient negatives and 14% local-color feathered eye erasure."""
        bsz, _, h, w = stu_01.shape
        dev = stu_01.device
        out = stu_01.clone()
        k_out = kpts_128.clone()
        is_flat_neg = torch.zeros((bsz,), device=dev, dtype=torch.bool)
        erased_mask = torch.zeros((bsz, 3), device=dev, dtype=torch.bool)
        if not self.training_aug:
            return out, k_out, is_flat_neg, erased_mask

        # 1. Synthetic flat / tinted / soft-gradient negatives (~10% of neg slots)
        neg_idx = torch.nonzero(is_neg > 0, as_tuple=False).squeeze(1)
        if neg_idx.numel() > 0 and self.flat_neg_frac > 0.0:
            pick = torch.rand((neg_idx.numel(),), device=dev) < self.flat_neg_frac
            if pick.any():
                fi = neg_idx[pick]
                m = int(fi.numel())
                is_flat_neg[fi] = True
                is_gray = torch.rand((m, 1, 1, 1), device=dev) < 0.5
                col = torch.empty((m, 3, 1, 1), device=dev).uniform_(0.0, 1.0)
                base = torch.where(is_gray, col[:, 0:1].expand(-1, 3, -1, -1), col).expand(-1, -1, h, w).clone()
                gx = torch.linspace(-1.0, 1.0, w, device=dev).view(1, 1, 1, w)
                gy = torch.linspace(-1.0, 1.0, h, device=dev).view(1, 1, h, 1)
                use_g = (torch.rand((m, 1, 1, 1), device=dev) < 0.4).float()
                grad = (
                    gx * torch.empty((m, 1, 1, 1), device=dev).uniform_(-0.12, 0.12)
                    + gy * torch.empty((m, 1, 1, 1), device=dev).uniform_(-0.12, 0.12)
                )
                noise = torch.randn((m, 3, h, w), device=dev) * torch.empty((m, 1, 1, 1), device=dev).uniform_(0.0, 0.024)
                out[fi] = (base + use_g * grad + noise).clamp(0.0, 1.0)
                k_out[fi, :, 2] = 0.0

        # 2. Local fur/plumage-color feathered eye erasure (~14% of positive samples)
        pos_idx = torch.nonzero(is_neg == 0, as_tuple=False).squeeze(1)
        if pos_idx.numel() > 0 and self.eye_erase_prob > 0.0:
            do_er = torch.rand((pos_idx.numel(),), device=dev) < self.eye_erase_prob
            if do_er.any():
                ei = pos_idx[do_er]
                yy = torch.arange(h, device=dev, dtype=torch.float32).view(h, 1)
                xx = torch.arange(w, device=dev, dtype=torch.float32).view(1, w)
                for idx_t in ei:
                    bi = int(idx_t.item())
                    ev = [c for c in (0, 1) if float(k_out[bi, c, 2].item()) > 0.5]
                    if not ev:
                        continue
                    if len(ev) == 2:
                        r = random.random()
                        to_erase = [0] if r < 0.35 else ([1] if r < 0.70 else [0, 1])
                    else:
                        to_erase = ev if random.random() < 0.75 else []
                    for ec in to_erase:
                        cx = float(k_out[bi, ec, 0].item())
                        cy = float(k_out[bi, ec, 1].item())
                        rad = float(max(5.5, min(11.0, float(head_scale_128[bi].item()) * 0.11)))
                        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
                        ring = (d2 >= (rad * 1.15) ** 2) & (d2 <= (rad * 1.9) ** 2)
                        if ring.any():
                            fill_col = out[bi][:, ring].median(dim=1).values.view(3, 1, 1)
                        else:
                            fill_col = out[bi].mean(dim=(1, 2)).view(3, 1, 1)
                        alpha = ((rad * 1.15 - torch.sqrt(d2)) / (rad * 0.45)).clamp(0.0, 1.0).unsqueeze(0)
                        p_noise = torch.randn((3, h, w), device=dev) * (4.0 / 255.0)
                        out[bi] = (out[bi] * (1.0 - alpha) + (fill_col + p_noise) * alpha).clamp(0.0, 1.0)
                        k_out[bi, ec, 2] = 0.0
                        erased_mask[bi, ec] = True
        return out, k_out, is_flat_neg, erased_mask

    def _apply_photometric_gray_noise(self, img_01: torch.Tensor) -> torch.Tensor:
        if not self.training_aug:
            return img_01
        bsz = img_01.shape[0]
        dev = img_01.device
        out = img_01

        do_photo = (torch.rand((bsz,), device=dev) < self.photometric_prob).view(bsz, 1, 1, 1)
        contrast = torch.where(
            do_photo, torch.empty((bsz, 1, 1, 1), device=dev).uniform_(0.70, 1.35), torch.ones((bsz, 1, 1, 1), device=dev)
        )
        brightness = torch.where(
            do_photo, torch.empty((bsz, 1, 1, 1), device=dev).uniform_(-0.15, 0.15), torch.zeros((bsz, 1, 1, 1), device=dev)
        )
        ml = out.mean(dim=(2, 3), keepdim=True)
        out = ((out - ml) * contrast + ml + brightness).clamp(0.0, 1.0)

        sat = torch.where(
            do_photo, torch.empty((bsz, 1, 1, 1), device=dev).uniform_(0.55, 1.45), torch.ones((bsz, 1, 1, 1), device=dev)
        )
        gray = 0.299 * out[:, 0:1] + 0.587 * out[:, 1:2] + 0.114 * out[:, 2:3]
        out = (gray + (out - gray) * sat).clamp(0.0, 1.0)

        wb = torch.where(
            do_photo, torch.empty((bsz, 3, 1, 1), device=dev).uniform_(0.86, 1.14), torch.ones((bsz, 3, 1, 1), device=dev)
        )
        out = (out * wb).clamp(0.0, 1.0)

        gamma = torch.where(
            do_photo, torch.empty((bsz, 1, 1, 1), device=dev).uniform_(0.76, 1.34), torch.ones((bsz, 1, 1, 1), device=dev)
        )
        out = out.clamp(min=1e-5).pow(gamma)

        # High-ISO low-light shot noise
        do_noise = (torch.rand((bsz,), device=dev) < self.noise_prob).to(torch.float32).view(bsz, 1, 1, 1)
        sigma = torch.empty((bsz, 1, 1, 1), device=dev).uniform_(0.012, 0.055) * do_noise
        dark_gain = torch.where(
            do_noise > 0.5, torch.empty((bsz, 1, 1, 1), device=dev).uniform_(0.60, 1.0), torch.ones((bsz, 1, 1, 1), device=dev)
        )
        out = out * dark_gain
        shot_std = sigma * (0.4 + 0.6 * torch.sqrt(out.clamp(min=0.0)))
        out = (out + torch.randn_like(out) * shot_std).clamp(0.0, 1.0)

        # 18% random grayscale (robust B&W twigs / monochrome animals)
        if self.gray_prob > 0.0:
            do_gray = torch.rand((bsz,), device=dev) < self.gray_prob
            if do_gray.any():
                luma = 0.299 * out[do_gray, 0:1] + 0.587 * out[do_gray, 1:2] + 0.114 * out[do_gray, 2:3]
                out[do_gray] = luma.expand(-1, 3, -1, -1)
        return out

    @torch.no_grad()
    def forward(
        self,
        img_u8: torch.Tensor,
        kpts_256: torch.Tensor,
        geom_256: torch.Tensor,
        cls_label: torch.Tensor,
        head_scale: torch.Tensor,
        is_neg: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Generate paired clean student `128`, clean teacher `224`, occluded student `128`, and heatmaps."""
        dev = self.hm_grid_x.device
        x_src = img_u8.to(device=dev, non_blocking=True, dtype=torch.float32) * (1.0 / 255.0)
        kpts = kpts_256.to(device=dev, non_blocking=True, dtype=torch.float32).clone()
        geom = geom_256.to(device=dev, non_blocking=True, dtype=torch.float32).clone()
        cls_t = cls_label.to(device=dev, non_blocking=True, dtype=torch.long)
        hscale = head_scale.to(device=dev, non_blocking=True, dtype=torch.float32)
        neg_t = is_neg.to(device=dev, non_blocking=True, dtype=torch.long)

        bsz = x_src.shape[0]
        src_w = float(self.src_size)

        # 1. Shared horizontal flip (`x' = W - x`, swap ch0<->ch1 on BOTH kpts_256 and geom_256!)
        if self.training_aug and self.flip_prob > 0.0:
            do_flip = torch.rand((bsz,), device=dev) < self.flip_prob
            if do_flip.any():
                x_src[do_flip] = torch.flip(x_src[do_flip], dims=[-1])
                kf = kpts[do_flip].clone()
                kf[:, :, 0] = src_w - kf[:, :, 0]
                for a, b in SLOT07_FLIP_PAIRS:
                    tmp = kf[:, a, :].clone()
                    kf[:, a, :] = kf[:, b, :]
                    kf[:, b, :] = tmp
                kpts[do_flip] = kf

                gf = geom[do_flip].clone()
                gf[:, :, 0] = src_w - gf[:, :, 0]
                # Class-conditional geom flip (board #4):
                #   cls==1 (mammal): swap g0<->g1 (viewerL_ear <-> viewerR_ear)
                #   cls==2 (bird):   NO swap ([crown, forehead, nape, throat] are all midline!)
                swap_m = cls_t[do_flip] == 1
                if swap_m.any():
                    for a, b in SLOT07_GEOM_FLIP_PAIRS:
                        tmp_g = gf[swap_m, a, :].clone()
                        gf[swap_m, a, :] = gf[swap_m, b, :]
                        gf[swap_m, b, :] = tmp_g
                geom[do_flip] = gf

        # 2. Shared random affine crop -> clean_student_128 & clean_teacher_224
        theta, m_inv, eff_scale_128 = self._sample_affine_params(bsz, dev)
        grid_stu = F.affine_grid(theta, (bsz, 3, self.student_size, self.student_size), align_corners=False)
        grid_tea = F.affine_grid(theta, (bsz, 3, self.teacher_size, self.teacher_size), align_corners=False)

        clean_stu_01 = F.grid_sample(x_src, grid_stu, mode="bilinear", padding_mode="border", align_corners=False).clamp(0.0, 1.0)
        clean_tea_01 = F.grid_sample(x_src, grid_tea, mode="bilinear", padding_mode="border", align_corners=False).clamp(0.0, 1.0)

        kpts_clean_128 = self._transform_points(kpts, m_inv, neg_t, margin=1.5)
        geom_128 = self._transform_points(geom, m_inv, neg_t, margin=1.5)

        # 3. Heavy-twig occlusion on student ONLY (clean_student_128 & clean_teacher_224 stay clean!)
        occ_stu_01, kpts_occ_128, occ_alpha, pupil_occ_frac = self._apply_twig_occlusion(
            clean_stu_01, kpts_clean_128, neg_t
        )

        # 4. Synthetic flat negatives (10% of neg slots) + local-color eye erasure (14% of positives)
        head_scale_128 = (hscale * eff_scale_128).clamp(min=24.0, max=128.0)
        occ_stu_01, kpts_final_128, is_flat_neg, erased_mask = self._apply_flat_neg_and_eye_erase(
            occ_stu_01, kpts_occ_128, head_scale_128, neg_t
        )

        # 5. Photometric jitter + shot noise + 18% grayscale on student ONLY
        occ_stu_01 = self._apply_photometric_gray_noise(occ_stu_01)

        # 6. Hardware UINT8 rounding & input representations
        clean_stu_u8 = torch.round(clean_stu_01 * 255.0).clamp(0.0, 255.0)
        occ_stu_u8 = torch.round(occ_stu_01 * 255.0).clamp(0.0, 255.0)
        clean_stu_hw = (clean_stu_u8 - float(SLOT07_SPEC.in_zp)) * float(SLOT07_SPEC.in_scale)
        occ_stu_hw = (occ_stu_u8 - float(SLOT07_SPEC.in_zp)) * float(SLOT07_SPEC.in_scale)
        clean_stu_norm = (clean_stu_u8 * (1.0 / 255.0) - self.imnet_mean) / self.imnet_std
        occ_stu_norm = (occ_stu_u8 * (1.0 / 255.0) - self.imnet_mean) / self.imnet_std
        clean_teacher_224 = (clean_tea_01 - self.imnet_mean) / self.imnet_std

        # 7. Scale-adaptive 32x32 Gaussian heatmaps (OUT[1] 3ch + geom_aux 4ch)
        sigma_px = (head_scale_128 * self.sigma_ratio).clamp(min=self.sigma_min_px, max=self.sigma_max_px)
        target_hm = self._render_hm(kpts_final_128, sigma_px)
        target_geom_hm = self._render_hm(geom_128, sigma_px)

        cls_out = torch.where(neg_t > 0, torch.zeros_like(cls_t), cls_t)
        vis_final = kpts_final_128[:, :, 2]

        return {
            # Requested canonical view names
            "clean_student_128": clean_stu_u8,
            "clean_teacher_224": clean_teacher_224,
            "occluded_student_128": occ_stu_u8,
            "target_geom_hm": target_geom_hm,
            # Normalized / hardware-scaled tensors for Stage 1 (pre-fold) and Stage 2/3 (folded QAT)
            "clean_student_norm": clean_stu_norm,
            "clean_student_hw": clean_stu_hw,
            "student_norm": occ_stu_norm,
            "student_hw": occ_stu_hw,
            "student_x": occ_stu_hw,
            "teacher_x": clean_teacher_224,
            # Targets & occlusion telemetry
            "target_hm": target_hm,
            "kpts_128": kpts_final_128,
            "kpts_clean_128": kpts_clean_128,
            "geom_128": geom_128,
            "vis": vis_final,
            "vis_clean": kpts_clean_128[:, :, 2],
            "cls_label": cls_out,
            "is_neg": neg_t,
            "is_flat_neg": is_flat_neg,
            "erased_mask": erased_mask,
            "occ_mask": occ_alpha,
            "pupil_occ_frac": pupil_occ_frac,
            "head_scale_128": head_scale_128,
        }
