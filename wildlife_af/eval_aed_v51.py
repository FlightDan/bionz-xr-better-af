# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Dual-decoder VIP9000NANODI_PID0XD4 NPU evaluator & IEEE/CVPR figure renderer for Slot #07 v5.1.

Features:
  1. Decoders:
       - `decode_argmax_4px`:                exact 4px quantized grid peak `(4*ix+2.5, 4*iy+2.5)`
       - `decode_soft5x5`:                   5x5 local soft centroid around argmax peak
       - `decode_subpixel_taylor_soft5x5`:   `0.5 * taylor3x3 + 0.5 * soft5x5` (log-space DARK/Taylor)
  2. Cache Reuse & Safe Coexistence:
       - Reuses `work/phase3/train_run/eval_cache_{stock,v5}_660.npz` (zero re-run on 660 items).
       - Runs WSL2 `nbg_runner --batch` with `shards <= 3` and unique `/tmp/v51_eval_*` staging
         (NEVER touches `/tmp/btw_stk08*` or any parent-swarm directory).
       - Runs all 3 models (stock, v5.0, v5.1) on `manifest_val_exotic_macro.jsonl` (120 items).
  3. Renders 3 supersampled IEEE/CVPR-style PNG figures into
     `work/release_FurNet_Wild_v5_1/figures/` using Pillow + OpenCV (no matplotlib required).
"""
from __future__ import annotations

import argparse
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
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fursuit_pose.timvx_bridge import run_nbg_batch
from wildlife_af.schema import SLOT07_HM_OFFSET, SLOT07_SPEC, SLOT07_STRIDE

CLS_NAMES = ("bg", "mam", "brd")


# ---------------------------------------------------------------------------
# Font & Supersampled Drawing Helpers (IEEE / CVPR Light Theme)
# ---------------------------------------------------------------------------


def _load_font(size: int, *, bold: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    cands = (
        (
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\consolab.ttf",
        )
        if bold
        else (
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\consola.ttf",
        )
    )
    for c in cands:
        if Path(c).is_file():
            try:
                return ImageFont.truetype(c, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Safe WSL2 nbg_runner (shards <= 3, unique /tmp/v51_eval_* prefix)
# ---------------------------------------------------------------------------


def run_nbg_batch_v51(
    nb_path: Path,
    stimuli_u8: list[np.ndarray],
    output_shapes: list[tuple[int, ...]],
    shards: int = 3,
    tag: str = "v51_eval",
) -> list[list[np.ndarray]]:
    """Run NCHW uint8 stimuli through nbg_runner --batch with shards <= 3 via shared timvx_bridge."""
    if not tag.startswith("v51_"):
        tag = f"v51_{tag}"
    if "btw_stk08" in tag:
        raise ValueError("Refusing unsafe /tmp prefix")
    return run_nbg_batch(
        nb_path,
        stimuli_u8,
        output_shapes,
        shards=shards,
        max_shards=3,
        tag=tag,
    )


# ---------------------------------------------------------------------------
# Decoders: argmax_4px, soft5x5, and taylor_soft5x5
# ---------------------------------------------------------------------------


def decode_argmax_4px(hm_u8_2d: np.ndarray) -> tuple[float, float, float, int]:
    """Decode 32x32 uint8 heatmap -> `(x_px, y_px, peak_f, peak_u8)` at exact 4px grid center."""
    hm = np.asarray(hm_u8_2d).reshape(32, 32)
    hm_scale = float(SLOT07_SPEC.out_tensors[1].scale)
    peak_idx = int(np.argmax(hm))
    gy0, gx0 = divmod(peak_idx, 32)
    peak_u8 = int(hm[gy0, gx0])
    px = gx0 * SLOT07_STRIDE + SLOT07_HM_OFFSET
    py = gy0 * SLOT07_STRIDE + SLOT07_HM_OFFSET
    return px, py, peak_u8 * hm_scale, peak_u8


def decode_soft5x5(hm_u8_2d: np.ndarray) -> tuple[float, float, float, int]:
    """Decode 32x32 uint8 heatmap via local 5x5 soft centroid around argmax peak."""
    hm = np.asarray(hm_u8_2d).reshape(32, 32)
    hm_scale = float(SLOT07_SPEC.out_tensors[1].scale)
    peak_idx = int(np.argmax(hm))
    gy0, gx0 = divmod(peak_idx, 32)
    peak_u8 = int(hm[gy0, gx0])
    y0, y1 = max(0, gy0 - 2), min(32, gy0 + 3)
    x0, x1 = max(0, gx0 - 2), min(32, gx0 + 3)
    patch = hm[y0:y1, x0:x1].astype(np.float64)
    w_sum = float(patch.sum())
    if w_sum > 1e-6:
        ys = np.arange(y0, y1, dtype=np.float64) * SLOT07_STRIDE + SLOT07_HM_OFFSET
        xs = np.arange(x0, x1, dtype=np.float64) * SLOT07_STRIDE + SLOT07_HM_OFFSET
        gy, gx = np.meshgrid(ys, xs, indexing="ij")
        px = float((patch * gx).sum() / w_sum)
        py = float((patch * gy).sum() / w_sum)
    else:
        px = gx0 * SLOT07_STRIDE + SLOT07_HM_OFFSET
        py = gy0 * SLOT07_STRIDE + SLOT07_HM_OFFSET
    return px, py, peak_u8 * hm_scale, peak_u8


def decode_taylor_3x3(hm_u8_2d: np.ndarray) -> tuple[float, float, float, int]:
    """2nd-order DARK/Taylor subpixel peak refinement on 3x3 log-heatmap neighborhood."""
    hm = np.asarray(hm_u8_2d).reshape(32, 32)
    hm_scale = float(SLOT07_SPEC.out_tensors[1].scale)
    peak_idx = int(np.argmax(hm))
    gy0, gx0 = divmod(peak_idx, 32)
    peak_u8 = int(hm[gy0, gx0])
    bx = gx0 * SLOT07_STRIDE + SLOT07_HM_OFFSET
    by = gy0 * SLOT07_STRIDE + SLOT07_HM_OFFSET
    if peak_u8 < 3 or gx0 <= 0 or gx0 >= 31 or gy0 <= 0 or gy0 >= 31:
        return bx, by, peak_u8 * hm_scale, peak_u8

    p = hm[gy0 - 1 : gy0 + 2, gx0 - 1 : gx0 + 2].astype(np.float64)
    floor_v = max(0.5, 0.05 * float(peak_u8))
    L = np.log(np.maximum(p, floor_v))
    dx = 0.5 * (L[1, 2] - L[1, 0])
    dy = 0.5 * (L[2, 1] - L[0, 1])
    dxx = L[1, 2] - 2.0 * L[1, 1] + L[1, 0]
    dyy = L[2, 1] - 2.0 * L[1, 1] + L[0, 1]
    dxy = 0.25 * (L[2, 2] - L[2, 0] - L[0, 2] + L[0, 0])
    det = dxx * dyy - dxy * dxy
    if dxx < -1e-6 and dyy < -1e-6 and det > 1e-6:
        ox = -(dyy * dx - dxy * dy) / det
        oy = -(-dxy * dx + dxx * dy) / det
    else:
        # Independent 1D quadratic fallback
        ox = -dx / dxx if dxx < -1e-6 else float(np.clip(np.sign(dx) * 0.25, -0.5, 0.5))
        oy = -dy / dyy if dyy < -1e-6 else float(np.clip(np.sign(dy) * 0.25, -0.5, 0.5))
    ox = float(np.clip(ox, -0.65, 0.65))
    oy = float(np.clip(oy, -0.65, 0.65))
    return (gx0 + ox) * SLOT07_STRIDE + SLOT07_HM_OFFSET, (gy0 + oy) * SLOT07_STRIDE + SLOT07_HM_OFFSET, peak_u8 * hm_scale, peak_u8


def decode_subpixel_taylor_soft5x5(hm_u8_2d: np.ndarray) -> tuple[float, float, float, int]:
    """Hybrid subpixel decoder: `0.5 * taylor3x3 + 0.5 * soft5x5`."""
    tx, ty, pk_f, pk_u8 = decode_taylor_3x3(hm_u8_2d)
    sx, sy, _, _ = decode_soft5x5(hm_u8_2d)
    return 0.5 * tx + 0.5 * sx, 0.5 * ty + 0.5 * sy, pk_f, pk_u8


DECODERS: dict[str, Callable[[np.ndarray], tuple[float, float, float, int]]] = {
    "argmax_4px": decode_argmax_4px,
    "soft5x5": decode_soft5x5,
    "taylor_soft5x5": decode_subpixel_taylor_soft5x5,
}


# ---------------------------------------------------------------------------
# Self-Contained Dataset Loaders (canonical 660-item & exotic-macro ordering)
# ---------------------------------------------------------------------------


def load_exotic_macro_items(manifest_path: Path) -> list[dict[str, Any]]:
    if not manifest_path.is_file():
        return []
    rows = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    items: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        p = Path(r.get("path") or r.get("file") or r.get("crop_path"))
        if not p.is_absolute():
            p = manifest_path.parent / p
        im = Image.open(p).convert("RGB")
        w, h = im.size
        k_raw = r.get("kpts_256") or r.get("kpts") or [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        k_arr = np.asarray(k_raw, dtype=np.float32).reshape(3, 3).copy()
        if w == 256 and h == 256:
            half = 0.62 * 128.0
            c0 = int(round(128.0 - half))
            c1 = int(round(128.0 + half))
            span = float(c1 - c0)
            im = im.crop((c0, c0, c1, c1)).resize((128, 128), Image.Resampling.BILINEAR)
            k_arr[:, 0] = (k_arr[:, 0] - float(c0)) * (128.0 / span)
            k_arr[:, 1] = (k_arr[:, 1] - float(c0)) * (128.0 / span)
        else:
            sx, sy = 128.0 / float(w), 128.0 / float(h)
            im = im.resize((128, 128), Image.Resampling.BILINEAR)
            k_arr[:, 0] *= sx
            k_arr[:, 1] *= sy
        oob = (k_arr[:, 0] < 0) | (k_arr[:, 0] >= 128) | (k_arr[:, 1] < 0) | (k_arr[:, 1] >= 128)
        k_arr[oob, 2] = 0.0
        cls_lbl = int(r.get("cls_label", r.get("cls", 0)))
        is_neg = int(r.get("is_neg", 0))
        subset = "exo_bird" if cls_lbl == 2 else ("exo_mammal" if cls_lbl == 1 else "exo_neg")
        items.append(
            {
                "name": str(r.get("id") or r.get("name") or f"exo_{idx:03d}"),
                "subset": subset,
                "source": str(r.get("source", "exotic_macro")),
                "species": str(r.get("species", "")),
                "occlusion": "exotic_macro",
                "img_hwc": np.asarray(im, dtype=np.uint8),
                "kpts_128": k_arr,
                "cls_label": cls_lbl,
                "is_neg": is_neg,
            }
        )
    return items


def _composite_twig_crossing_eye(
    img_rgb_128: np.ndarray,
    kpts_128: np.ndarray,
    twig_paths: list[Path],
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite 1-2 realistic RGBA foreground twigs grazing near/across visible eye(s)."""
    canvas = img_rgb_128.astype(np.float32).copy()
    k_out = kpts_128.copy()
    vis_idxs = [c for c in (0, 1) if kpts_128[c, 2] > 0.5]
    if not vis_idxs:
        vis_idxs = [c for c in (0, 1, 2) if kpts_128[c, 2] > 0.5]
    if not vis_idxs or not twig_paths:
        return img_rgb_128.copy(), k_out

    target_c = rng.choice(vis_idxs)
    tx, ty = float(kpts_128[target_c, 0]), float(kpts_128[target_c, 1])

    best_img = None
    for _ in range(8):
        tp = rng.choice(twig_paths)
        patch = Image.open(tp).convert("RGBA").resize((128, 128), Image.Resampling.BILINEAR)
        ang = rng.uniform(0.0, 360.0)
        sc = rng.uniform(0.85, 1.35)
        patch_np = np.asarray(patch, dtype=np.float32)
        m_rot = cv2.getRotationMatrix2D((64.0, 64.0), ang, sc)
        ox = tx - 64.0 + rng.uniform(-6.0, 6.0)
        oy = ty - 64.0 + rng.uniform(-6.0, 6.0)
        m_rot[0, 2] += ox
        m_rot[1, 2] += oy
        warped = cv2.warpAffine(
            patch_np, m_rot, (128, 128),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
        )
        alpha = warped[:, :, 3] / 255.0
        yy, xx = np.ogrid[:128, :128]
        disk = (xx - tx) ** 2 + (yy - ty) ** 2 <= 4.0 ** 2
        occ_frac = float(alpha[disk].mean()) if disk.any() else 0.0
        if 0.08 <= occ_frac <= 0.72:
            rgb = np.clip(warped[:, :, :3] * rng.uniform(0.75, 1.15), 0.0, 255.0)
            a3 = alpha[:, :, None]
            best_img = np.clip(canvas * (1.0 - a3) + rgb * a3, 0.0, 255.0).astype(np.uint8)
            break

    if best_img is None:
        yy, xx = np.meshgrid(np.arange(128, dtype=np.float32), np.arange(128, dtype=np.float32), indexing="ij")
        ang = rng.uniform(0.3, 2.8)
        dist = np.abs((xx - tx) * np.cos(ang) + (yy - ty) * np.sin(ang) - rng.uniform(-2.5, 2.5))
        a = np.clip(1.0 - (dist - 1.2) / 0.8, 0.0, 1.0)[:, :, None]
        col = np.array([58.0, 44.0, 32.0], dtype=np.float32).reshape(1, 1, 3)
        best_img = np.clip(canvas * (1.0 - a) + col * a, 0.0, 255.0).astype(np.uint8)

    return best_img, k_out


def load_phase1_items(stim_dir: Path) -> list[dict[str, Any]]:
    manifest = json.loads((stim_dir / "manifest.json").read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []
    for entry in manifest["stimuli"]:
        im = np.asarray(Image.open(stim_dir / entry["file"]).convert("RGB"), dtype=np.uint8)
        kpts = np.zeros((3, 3), dtype=np.float32)
        eyes = entry.get("eyes", {})
        if "anatomical_right" in eyes and eyes["anatomical_right"] is not None:
            kpts[0] = [eyes["anatomical_right"][0], eyes["anatomical_right"][1], 1.0]
        if "anatomical_left" in eyes and eyes["anatomical_left"] is not None:
            kpts[1] = [eyes["anatomical_left"][0], eyes["anatomical_left"][1], 1.0]
        if entry.get("nose_beak") is not None:
            kpts[2] = [entry["nose_beak"][0], entry["nose_beak"][1], 1.0]
        grp = entry["group"]
        if grp == "negative":
            cls_lbl, is_neg = 0, 1
        elif grp == "human":
            cls_lbl, is_neg = -1, 0
        elif entry["cat_id"] == 16:
            cls_lbl, is_neg = 2, 0
        else:
            cls_lbl, is_neg = 1, 0
        items.append(
            {
                "name": entry["name"],
                "subset": f"p1_{grp}",
                "occlusion": entry.get("occlusion", "clean"),
                "img_hwc": im,
                "kpts_128": kpts,
                "cls_label": cls_lbl,
                "is_neg": is_neg,
            }
        )
    return items


def load_val_items(
    manifest_val: Path,
    twig_dir: Path,
    *,
    n_bird: int = 160,
    n_mammal: int = 160,
    n_neg: int = 160,
    seed: int = 2026,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rows = [json.loads(ln) for ln in manifest_val.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(seed)
    birds, mammals, negs = [], [], []
    for r in rows:
        is_neg = int(r.get("is_neg", 0)) == 1
        cls_lbl = int(r.get("cls_label", r.get("cls", 0)))
        if is_neg or cls_lbl == 0:
            negs.append(r)
        elif cls_lbl == 2:
            birds.append(r)
        elif cls_lbl == 1:
            mammals.append(r)
    rng.shuffle(birds)
    rng.shuffle(mammals)
    rng.shuffle(negs)

    sel_pos = birds[:n_bird] + mammals[:n_mammal]
    sel_neg = negs[:n_neg]
    twig_paths = sorted(twig_dir.glob("*.png")) if twig_dir.is_dir() else []

    def _load_crop_128(r: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        p = Path(r.get("path") or r.get("file") or r.get("crop_path"))
        if not p.is_absolute():
            p = manifest_val.parent / p
        im = Image.open(p).convert("RGB")
        w, h = im.size
        k_raw = r.get("kpts_256") or r.get("kpts") or r.get("keypoints") or [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        k_arr = np.asarray(k_raw, dtype=np.float32).reshape(3, 3).copy()
        if w == 256 and h == 256:
            half = 0.62 * 128.0
            c0 = int(round(128.0 - half))
            c1 = int(round(128.0 + half))
            span = float(c1 - c0)
            im = im.crop((c0, c0, c1, c1)).resize((128, 128), Image.Resampling.BILINEAR)
            k_arr[:, 0] = (k_arr[:, 0] - float(c0)) * (128.0 / span)
            k_arr[:, 1] = (k_arr[:, 1] - float(c0)) * (128.0 / span)
        else:
            sx, sy = 128.0 / float(w), 128.0 / float(h)
            im = im.resize((128, 128), Image.Resampling.BILINEAR)
            k_arr[:, 0] *= sx
            k_arr[:, 1] *= sy
        oob = (k_arr[:, 0] < 0) | (k_arr[:, 0] >= 128) | (k_arr[:, 1] < 0) | (k_arr[:, 1] >= 128)
        k_arr[oob, 2] = 0.0
        return np.asarray(im, dtype=np.uint8), k_arr

    clean_items: list[dict[str, Any]] = []
    twig_items: list[dict[str, Any]] = []
    for idx, r in enumerate(sel_pos):
        im128, k128 = _load_crop_128(r)
        cls_lbl = int(r.get("cls_label", r.get("cls", 0)))
        nm = r.get("id") or r.get("name") or f"val_{idx:04d}"
        clean_items.append(
            {
                "name": f"{nm}",
                "subset": "val_bird_clean" if cls_lbl == 2 else "val_mam_clean",
                "occlusion": "clean",
                "img_hwc": im128,
                "kpts_128": k128,
                "cls_label": cls_lbl,
                "is_neg": 0,
            }
        )
        im_occ, k_occ = _composite_twig_crossing_eye(im128, k128, twig_paths, rng)
        twig_items.append(
            {
                "name": f"{nm}_twig",
                "subset": "val_bird_twig" if cls_lbl == 2 else "val_mam_twig",
                "occlusion": "twig_rgba",
                "img_hwc": im_occ,
                "kpts_128": k_occ,
                "cls_label": cls_lbl,
                "is_neg": 0,
            }
        )

    neg_items: list[dict[str, Any]] = []
    for idx, r in enumerate(sel_neg):
        im128, _ = _load_crop_128(r)
        nm = r.get("id") or r.get("name") or f"val_neg_{idx:04d}"
        neg_items.append(
            {
                "name": f"{nm}",
                "subset": "val_hard_neg",
                "occlusion": "clean",
                "img_hwc": im128,
                "kpts_128": np.zeros((3, 3), dtype=np.float32),
                "cls_label": 0,
                "is_neg": 1,
            }
        )
    return clean_items, twig_items, neg_items


def load_660_items(stim_dir: Path, manifest_val: Path, twig_dir: Path) -> list[dict[str, Any]]:
    """Self-contained 660-item evaluation loader (Phase 1 stimuli + clean/twig/neg val splits)."""
    p1_items = load_phase1_items(stim_dir)
    val_clean, val_twig, val_neg = load_val_items(
        manifest_val, twig_dir, n_bird=150, n_mammal=150, n_neg=150, seed=2026
    )
    vt_birds = [it for it in val_twig if it["subset"] == "val_bird_twig"][:75]
    vt_mams = [it for it in val_twig if it["subset"] == "val_mam_twig"][:75]
    val_twig_150 = vt_birds + vt_mams
    all_items = p1_items + val_clean + val_twig_150 + val_neg
    assert len(all_items) == 660, f"Expected 660 items to match eval caches, got {len(all_items)}"
    return all_items


def compute_metrics_with_decoder(
    items: list[dict[str, Any]],
    outputs: list[list[np.ndarray]],
    decoder_fn: Callable[[np.ndarray], tuple[float, float, float, int]],
) -> dict[str, Any]:
    eye_errs: list[float] = []
    kpt_errs: list[float] = []
    cls_ok = 0
    cls_tot = 0
    vis_ok_55 = 0
    vis_tot = 0
    neg_hm_pks: list[float] = []
    neg_vis_maxs: list[float] = []
    neg_fp_cls = 0
    neg_fp_hm15 = 0
    neg_fp_vis55 = 0
    neg_tot = 0

    for it, out in zip(items, outputs):
        o0, o1, _o2, o3 = out
        cls_p = o0.reshape(3).astype(np.float32) * float(SLOT07_SPEC.out_tensors[0].scale)
        vis_p = o3.reshape(3).astype(np.float32) * float(SLOT07_SPEC.out_tensors[3].scale)
        cls_pred = int(np.argmax(cls_p))
        is_neg = int(it["is_neg"]) == 1
        cls_lbl = int(it["cls_label"])
        kpts = it["kpts_128"]
        o1_3 = o1.reshape(3, 32, 32)
        dec = [decoder_fn(o1_3[c]) for c in range(3)]
        max_pk_f = max(d[2] for d in dec)

        if cls_lbl >= 0:
            cls_ok += int(cls_pred == (0 if is_neg else cls_lbl))
            cls_tot += 1

        if is_neg:
            neg_tot += 1
            neg_hm_pks.append(max_pk_f)
            vm = float(vis_p.max())
            neg_vis_maxs.append(vm)
            neg_fp_cls += int(cls_pred != 0)
            neg_fp_hm15 += int(max_pk_f > 0.15)
            neg_fp_vis55 += int(vm > 0.55)
            for c in range(3):
                vis_ok_55 += int(float(vis_p[c]) <= 0.55)
                vis_tot += 1
        elif cls_lbl >= 0:
            for c in range(3):
                gt_v = kpts[c, 2] > 0.5
                vp = float(vis_p[c])
                if gt_v:
                    vis_ok_55 += int(vp > 0.55)
                    dx = dec[c][0] - float(kpts[c, 0])
                    dy = dec[c][1] - float(kpts[c, 1])
                    err = float(math.hypot(dx, dy))
                    kpt_errs.append(err)
                    if c < 2:
                        eye_errs.append(err)
                else:
                    vis_ok_55 += int(vp <= 0.55)
                vis_tot += 1

    res: dict[str, Any] = {"n_items": len(items)}
    if eye_errs:
        ea = np.asarray(eye_errs, dtype=np.float32)
        res.update(
            {
                "n_vis_eyes": int(ea.size),
                "eye_pck2": float((ea <= 2.0).mean() * 100.0),
                "eye_pck4": float((ea <= 4.0).mean() * 100.0),
                "eye_pck8": float((ea <= 8.0).mean() * 100.0),
                "eye_med_px": float(np.median(ea)),
                "eye_mean_px": float(ea.mean()),
                "eye_pck_curve": [float((ea <= thr).mean() * 100.0) for thr in np.linspace(0.5, 10.0, 20)],
            }
        )
    if kpt_errs:
        ka = np.asarray(kpt_errs, dtype=np.float32)
        res.update(
            {
                "kpt_pck4": float((ka <= 4.0).mean() * 100.0),
                "kpt_med_px": float(np.median(ka)),
            }
        )
    if cls_tot > 0:
        res["cls_acc"] = float(cls_ok / cls_tot * 100.0)
    if vis_tot > 0:
        res["vis_acc_055"] = float(vis_ok_55 / vis_tot * 100.0)
    if neg_tot > 0:
        res.update(
            {
                "n_neg": neg_tot,
                "neg_fpr_cls": float(neg_fp_cls / neg_tot * 100.0),
                "neg_fpr_hm15": float(neg_fp_hm15 / neg_tot * 100.0),
                "neg_fpr_vis55": float(neg_fp_vis55 / neg_tot * 100.0),
                "neg_max_hm_peak_f": float(max(neg_hm_pks)),
                "neg_mean_hm_peak_f": float(np.mean(neg_hm_pks)),
                "neg_mean_vis_max": float(np.mean(neg_vis_maxs)),
                "neg_max_vis_max": float(max(neg_vis_maxs)),
            }
        )
    return res


def _save_npz(path: Path, outs: list[list[np.ndarray]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"o{k}": np.stack([r[k] for r in outs], axis=0) for k in range(4)}
    np.savez_compressed(path, **arrays)


def _load_npz(path: Path) -> list[list[np.ndarray]]:
    z = np.load(path)
    n = z["o0"].shape[0]
    return [[z[f"o{k}"][i] for k in range(4)] for i in range(n)]


# ---------------------------------------------------------------------------
# Publication-Grade IEEE/CVPR Figure Renderers (2x supersampled PIL + OpenCV)
# ---------------------------------------------------------------------------

MODEL_COLORS = {
    "stock": (107, 114, 128),   # Slate gray
    "v5.0": (37, 99, 235),      # Royal/steel blue
    "v5.1": (5, 150, 105),      # Deep emerald
}
MODEL_LABELS = {
    "stock": "Stock Slot #07",
    "v5.0": "FurNet-Wild v5.0",
    "v5.1": "FurNet-Wild v5.1",
}


def _draw_grouped_bars(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    categories: list[str],
    series: dict[str, list[float]],
    *,
    y_max: float = 105.0,
    y_ticks: list[float] | None = None,
    unit: str = "%",
    fmt: str = "{:.1f}",
) -> None:
    x0, y0, x1, y1 = box
    pad_l, pad_r, pad_t, pad_b = 76, 26, 62, 68
    px0, py0, px1, py1 = x0 + pad_l, y0 + pad_t, x1 - pad_r, y1 - pad_b
    pw, ph = px1 - px0, py1 - py0

    f_title = _load_font(24, bold=True)
    f_axis = _load_font(17)
    f_cat = _load_font(16, bold=True)
    f_val = _load_font(13, bold=True)

    draw.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=(255, 255, 255), outline=(214, 219, 226), width=2)
    draw.text((x0 + 24, y0 + 16), title, fill=(17, 24, 39), font=f_title)

    # Clean round grid ticks
    ticks = y_ticks if y_ticks is not None else [y_max * i / 5.0 for i in range(6)]
    for val in ticks:
        if val > y_max + 1e-6:
            continue
        gy = int(round(py1 - (val / y_max) * ph))
        draw.line([(px0, gy), (px1, gy)], fill=(229, 231, 235), width=2)
        lbl = f"{val:.0f}{unit}" if y_max >= 5 else f"{val:.1f}{unit}"
        draw.text((x0 + 10, gy - 10), lbl, fill=(75, 85, 99), font=f_axis)

    draw.line([(px0, py1), (px1, py1)], fill=(55, 65, 81), width=3)
    draw.line([(px0, py0), (px0, py1)], fill=(55, 65, 81), width=3)

    names = list(series.keys())
    n_cat = max(1, len(categories))
    n_ser = max(1, len(names))
    grp_w = pw / n_cat
    bar_w = min(56, (grp_w * 0.74) / n_ser)
    tot_bw = bar_w * n_ser

    for ci, cat in enumerate(categories):
        cx = px0 + (ci + 0.5) * grp_w
        bx_start = cx - tot_bw * 0.5
        for si, mname in enumerate(names):
            v = float(series[mname][ci])
            bh = max(0.0, min(1.0, v / y_max)) * ph
            bx0 = int(round(bx_start + si * bar_w + 2))
            bx1 = int(round(bx_start + (si + 1) * bar_w - 2))
            by0 = int(round(py1 - bh))
            col = MODEL_COLORS.get(mname, (99, 102, 241))
            if py1 - 1 >= by0 and bh >= 1.0:
                draw.rectangle([bx0, by0, bx1, py1 - 1], fill=col)
            txt = fmt.format(v)
            tw = draw.textlength(txt, font=f_val)
            draw.text((0.5 * (bx0 + bx1) - tw * 0.5, max(py0 - 18, by0 - 20)), txt, fill=(17, 24, 39), font=f_val)
        lines = cat.split("\n")
        for li, ln in enumerate(lines):
            lw = draw.textlength(ln, font=f_cat)
            draw.text((cx - lw * 0.5, py1 + 10 + li * 20), ln, fill=(31, 41, 55), font=f_cat)


def render_fig1_summary(
    report: dict[str, Any],
    models: list[str],
    out_path: Path,
    decoder_key: str = "taylor_soft5x5",
) -> None:
    W, H = 2600, 1520
    img = Image.new("RGB", (W, H), (246, 248, 251))
    draw = ImageDraw.Draw(img)
    f_h1 = _load_font(36, bold=True)
    f_sub = _load_font(20)
    f_leg = _load_font(20, bold=True)

    draw.text((52, 28), f"FurNet-Wild-AED v5.1 (Slot #07, VIP9000NANODI_PID0XD4) — Summary Metrics ({decoder_key})", fill=(17, 24, 39), font=f_h1)
    draw.text((52, 76), "Head-to-head NPU benchmark comparing Stock, v5.0, and widened v5.1 with Self-EMA + geom_aux + decoupled neg_peak", fill=(75, 85, 99), font=f_sub)

    # Legend strip
    lx = W - 760
    for m in models:
        draw.rectangle([lx, 44, lx + 28, 66], fill=MODEL_COLORS[m])
        draw.text((lx + 36, 42), MODEL_LABELS[m], fill=(17, 24, 39), font=f_leg)
        lx += 245

    mdata = report["decoders"][decoder_key]
    splits = [s for s in ("val_clean_all", "val_twig_all", "val_exotic_macro") if s in mdata]
    lbl_map = {"val_clean_all": "Val Clean\n(n=300)", "val_twig_all": "Val Twig\n(n=150)", "val_exotic_macro": "Exotic Macro\n(n=120)"}
    cats = [lbl_map[s] for s in splits]

    _draw_grouped_bars(draw, (44, 126, 1280, 796), "Eye PCK@4px (Higher is Better)", cats, {m: [mdata[s][m].get("eye_pck4", 0.0) for s in splits] for m in models}, y_max=108.0, y_ticks=[0, 20, 40, 60, 80, 100], unit="%")
    _draw_grouped_bars(draw, (1316, 126, 2556, 796), "Eye Median Error (Lower is Better)", cats, {m: [mdata[s][m].get("eye_med_px", 0.0) for s in splits] for m in models}, y_max=6.0, y_ticks=[0, 1, 2, 3, 4, 5, 6], unit="px", fmt="{:.2f}")

    cls_splits = [s for s in ("val_clean_all", "val_twig_all", "val_exotic_macro", "p1_negative", "val_hard_neg") if s in mdata]
    cl_map = {"val_clean_all": "Clean\n(300)", "val_twig_all": "Twig\n(150)", "val_exotic_macro": "Exotic\n(120)", "p1_negative": "P1 Neg\n(9)", "val_hard_neg": "HardNeg\n(150)"}
    _draw_grouped_bars(draw, (44, 828, 1280, 1480), "OUT[0] Class Accuracy (Higher is Better)", [cl_map[s] for s in cls_splits], {m: [mdata[s][m].get("cls_acc", 0.0) for s in cls_splits] for m in models}, y_max=110.0, y_ticks=[0, 20, 40, 60, 80, 100], unit="%")

    neg_splits = [s for s in ("p1_negative", "val_hard_neg") if s in mdata]
    nl_map = {"p1_negative": "P1 HardNeg\nMax Hm Pk", "val_hard_neg": "Val HardNeg\nMax Hm Pk"}
    neg_cats = [nl_map[s] for s in neg_splits] + ["P1 Neg\nMean Vis3", "Val Neg\nMean Vis3"]
    neg_ser = {
        m: (
            [mdata[s][m].get("neg_max_hm_peak_f", 0.0) for s in neg_splits]
            + [mdata["p1_negative"][m].get("neg_mean_vis_max", 0.0), mdata["val_hard_neg"][m].get("neg_mean_vis_max", 0.0)]
        )
        for m in models
    }
    _draw_grouped_bars(draw, (1316, 828, 2556, 1480), "Hard-Negative Suppression: Peak & OUT[3] (Lower is Better)", neg_cats, neg_ser, y_max=1.10, y_ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], unit="", fmt="{:.3f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.resize((W // 2, H // 2), Image.Resampling.LANCZOS).save(out_path)
    print(f"[fig] Saved {out_path}")


def render_fig2_dual_decoder_species(
    report: dict[str, Any],
    models: list[str],
    out_path: Path,
) -> None:
    W, H = 2600, 1520
    img = Image.new("RGB", (W, H), (246, 248, 251))
    draw = ImageDraw.Draw(img)
    f_h1 = _load_font(36, bold=True)
    f_sub = _load_font(20)
    f_leg = _load_font(20, bold=True)

    draw.text((52, 28), "Dual-Decoder Localization Gains & Species / Exotic Macro Breakdown", fill=(17, 24, 39), font=f_h1)
    draw.text((52, 76), "Comparing argmax_4px vs soft5x5 vs hybrid taylor_soft5x5 (0.5*taylor3x3 + 0.5*soft5x5) and per-species slices", fill=(75, 85, 99), font=f_sub)

    lx = W - 760
    for m in models:
        draw.rectangle([lx, 44, lx + 28, 66], fill=MODEL_COLORS[m])
        draw.text((lx + 36, 42), MODEL_LABELS[m], fill=(17, 24, 39), font=f_leg)
        lx += 245

    # Panel A: Dual-decoder gain on latest model (or v5.0 if single)
    top_m = models[-1]
    dec_splits = [s for s in ("val_clean_all", "val_twig_all", "val_exotic_macro") if s in report["decoders"]["argmax_4px"]]
    dmap = {"val_clean_all": "Val Clean", "val_twig_all": "Val Twig", "val_exotic_macro": "Exotic Macro"}
    dec_cats = [f"{dmap[s]}\nPCK@4" for s in dec_splits]
    dec_ser = {
        "stock": [report["decoders"]["argmax_4px"][s][top_m].get("eye_pck4", 0.0) for s in dec_splits],
        "v5.0": [report["decoders"]["soft5x5"][s][top_m].get("eye_pck4", 0.0) for s in dec_splits],
        "v5.1": [report["decoders"]["taylor_soft5x5"][s][top_m].get("eye_pck4", 0.0) for s in dec_splits],
    }
    _draw_grouped_bars(draw, (44, 126, 1280, 796), f"Decoder Gain on {MODEL_LABELS[top_m]} (Gray=argmax4, Blue=soft5x5, Green=taylor+soft)", dec_cats, dec_ser, y_max=108.0, y_ticks=[0, 20, 40, 60, 80, 100], unit="%")

    # Panel B: PCK Curve (0.5..10px) on val_twig_all
    x0, y0, x1, y1 = (1316, 126, 2556, 796)
    draw.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=(255, 255, 255), outline=(214, 219, 226), width=2)
    draw.text((x0 + 24, y0 + 16), "PCK Curve on Twig-Occluded Val (val_twig_all, taylor_soft5x5)", fill=(17, 24, 39), font=_load_font(24, bold=True))
    px0, py0, px1, py1 = x0 + 76, y0 + 68, x1 - 36, y1 - 64
    f_ax = _load_font(17)
    for t in range(0, 101, 20):
        gy = int(round(py1 - (t / 100.0) * (py1 - py0)))
        draw.line([(px0, gy), (px1, gy)], fill=(229, 231, 235), width=2)
        draw.text((x0 + 14, gy - 10), f"{t}%", fill=(75, 85, 99), font=f_ax)
    thrs = np.linspace(0.5, 10.0, 20)
    for xt in (0, 2, 4, 6, 8, 10):
        gx = int(round(px0 + (xt / 10.0) * (px1 - px0)))
        draw.line([(gx, py0), (gx, py1)], fill=(229, 231, 235), width=2)
        draw.text((gx - 12, py1 + 10), f"{xt}px", fill=(75, 85, 99), font=f_ax)
    draw.line([(px0, py1), (px1, py1)], fill=(55, 65, 81), width=3)
    draw.line([(px0, py0), (px0, py1)], fill=(55, 65, 81), width=3)
    for m in models:
        curve = report["decoders"]["taylor_soft5x5"]["val_twig_all"][m].get("eye_pck_curve")
        if not curve:
            continue
        pts = [(px0 + (float(tx) / 10.0) * (px1 - px0), py1 - (float(v) / 100.0) * (py1 - py0)) for tx, v in zip(thrs, curve)]
        draw.line(pts, fill=MODEL_COLORS[m], width=5)

    # Bottom Panels: Species PCK@4 and Species Cls Acc
    md = report["decoders"]["taylor_soft5x5"]
    sp_splits = [s for s in ("val_bird_clean", "val_mam_clean", "val_bird_twig", "val_mam_twig", "exo_bird", "exo_mammal") if s in md]
    sp_map = {
        "val_bird_clean": "Bird\nClean", "val_mam_clean": "Mam\nClean",
        "val_bird_twig": "Bird\nTwig", "val_mam_twig": "Mam\nTwig",
        "exo_bird": "Exo\nBird", "exo_mammal": "Exo\nMam",
    }
    _draw_grouped_bars(draw, (44, 828, 1280, 1480), "Species & Exotic Eye PCK@4px (taylor_soft5x5)", [sp_map[s] for s in sp_splits], {m: [md[s][m].get("eye_pck4", 0.0) for s in sp_splits] for m in models}, y_max=108.0, y_ticks=[0, 20, 40, 60, 80, 100], unit="%")
    _draw_grouped_bars(draw, (1316, 828, 2556, 1480), "Species & Exotic OUT[0] Cls Accuracy", [sp_map[s] for s in sp_splits], {m: [md[s][m].get("cls_acc", 0.0) for s in sp_splits] for m in models}, y_max=110.0, y_ticks=[0, 20, 40, 60, 80, 100], unit="%")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.resize((W // 2, H // 2), Image.Resampling.LANCZOS).save(out_path)
    print(f"[fig] Saved {out_path}")


def _overlay_hm(img_rgb: np.ndarray, hm_u8_3chw: np.ndarray, tile: int, dec_fn) -> np.ndarray:
    hm_3 = np.asarray(hm_u8_3chw).reshape(3, 32, 32)
    base = cv2.resize(img_rgb, (tile, tile), interpolation=cv2.INTER_NEAREST)
    hm_up = cv2.resize(hm_3.max(axis=0), (tile, tile), interpolation=cv2.INTER_LINEAR)
    cmap = cv2.applyColorMap(hm_up, cv2.COLORMAP_JET)[:, :, ::-1]
    alpha = np.clip((hm_up.astype(np.float32) - 12.0) / 180.0, 0.0, 0.62)[:, :, None]
    blend = np.clip(base.astype(np.float32) * (1.0 - alpha) + cmap.astype(np.float32) * alpha, 0.0, 255.0).astype(np.uint8)
    sc = tile / 128.0
    cols = [(255, 70, 70), (0, 245, 255), (255, 230, 0)]
    for c in range(3):
        px, py, pk_f, _ = dec_fn(hm_3[c])
        if pk_f >= 0.12:
            cv2.drawMarker(blend, (int(round(px * sc)), int(round(py * sc))), cols[c], markerType=cv2.MARKER_CROSS, markerSize=14, thickness=2)
    return blend


def render_fig3_qualitative(
    rows: list[tuple[dict[str, Any], dict[str, list[np.ndarray]]]],
    models: list[str],
    out_path: Path,
) -> None:
    tile = 220
    pad = 16
    cols_per_row = 2
    n_panels = 1 + len(models)
    card_w = tile * n_panels + (n_panels - 1) * 4
    card_h = tile + 96
    n_rows = max(1, (len(rows) + cols_per_row - 1) // cols_per_row)
    hdr_h = 84
    W = pad + cols_per_row * (card_w + pad)
    H = hdr_h + pad + n_rows * (card_h + pad)

    canvas = Image.new("RGB", (W, H), (246, 248, 251))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 18), "Qualitative Slot #07 Overlays — GT vs Stock vs v5.0 vs v5.1 (taylor_soft5x5)", fill=(17, 24, 39), font=_load_font(30, bold=True))
    draw.text((pad, 54), "Crosshairs: RED=ch0 (viewerL/anatR), CYAN=ch1 (viewerR/anatL), YELLOW=ch2 (nose/beak). Hard negatives check OUT[0]+OUT[1]+OUT[3] suppression.", fill=(75, 85, 99), font=_load_font(16))

    f_lbl = _load_font(14, bold=True)
    f_tel = _load_font(13)

    for idx, (it, outs_by_m) in enumerate(rows):
        r, c = divmod(idx, cols_per_row)
        x0 = pad + c * (card_w + pad)
        y0 = hdr_h + pad + r * (card_h + pad)
        draw.rounded_rectangle([x0 - 3, y0 - 3, x0 + card_w + 3, y0 + card_h + 3], radius=8, fill=(255, 255, 255), outline=(203, 213, 225), width=2)

        gt = cv2.resize(it["img_hwc"], (tile, tile), interpolation=cv2.INTER_NEAREST)
        kcols = [(255, 70, 70), (0, 245, 255), (255, 230, 0)]
        sc = tile / 128.0
        for kc in range(3):
            if it["kpts_128"][kc, 2] > 0.5:
                cv2.circle(gt, (int(round(it["kpts_128"][kc, 0] * sc)), int(round(it["kpts_128"][kc, 1] * sc))), 7, kcols[kc], 2)
        canvas.paste(Image.fromarray(gt), (x0, y0))
        draw.rectangle([x0, y0, x0 + 68, y0 + 22], fill=(17, 24, 39))
        draw.text((x0 + 6, y0 + 3), "IN+GT", fill=(255, 255, 255), font=f_lbl)

        for mi, m in enumerate(models):
            px = x0 + (mi + 1) * (tile + 4)
            ov = _overlay_hm(it["img_hwc"], outs_by_m[m][1], tile, decode_subpixel_taylor_soft5x5)
            canvas.paste(Image.fromarray(ov), (px, y0))
            draw.rectangle([px, y0, px + 88, y0 + 22], fill=MODEL_COLORS[m])
            draw.text((px + 6, y0 + 3), m.upper(), fill=(255, 255, 255), font=f_lbl)

        draw.text((x0 + 6, y0 + tile + 6), f"{it['name'][:46]} [{it['occlusion']}]", fill=(17, 24, 39), font=f_lbl)
        for mi, m in enumerate(models):
            o = outs_by_m[m]
            c0 = o[0].reshape(3)
            ci = int(np.argmax(c0))
            pks = [int(o[1].reshape(3, 32, 32)[k].max()) for k in range(3)]
            v3 = [int(round(int(v) / 2.56)) for v in o[3].reshape(3)]
            txt = f"{m:5s}: {CLS_NAMES[ci]}={float(c0[ci])/256.0:.2f} | pk={pks} | v3%={v3}"
            draw.text((x0 + 6, y0 + tile + 27 + mi * 20), txt, fill=MODEL_COLORS[m], font=f_tel)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"[fig] Saved {out_path} ({canvas.size[0]}x{canvas.size[1]})")


# ---------------------------------------------------------------------------
# CLI Main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stock-nb", default=str(REPO_ROOT / "work" / "slots" / "slot_07.nb"))
    ap.add_argument("--v50-nb", default=str(REPO_ROOT / "work" / "phase3" / "slot_07_v5.nb"))
    ap.add_argument("--v51-nb", default=None, help="Compiled v5.1 .nb path (omit for cache-only stock vs v5.0 dry-run)")
    ap.add_argument("--stim-dir", default=str(REPO_ROOT / "work" / "phase1" / "stimuli"))
    ap.add_argument("--manifest-val", default=str(REPO_ROOT / "work" / "datasets" / "wildlife_s07" / "manifest_val.jsonl"))
    ap.add_argument("--manifest-exotic", default=str(REPO_ROOT / "work" / "datasets" / "wildlife_s07_v51" / "manifest_val_exotic_macro.jsonl"))
    ap.add_argument("--twig-dir", default=str(REPO_ROOT / "work" / "datasets" / "anti_twig" / "patches_rgba"))
    ap.add_argument("--cache-dir-v50", default=str(REPO_ROOT / "work" / "phase3" / "train_run"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "work" / "release_FurNet_Wild_v5_1"))
    ap.add_argument("--shards", type=int, default=3, help="Max 3 shards to coexist safely")
    ap.add_argument("--reuse-v51-cache", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    cache_dir = out_dir / "eval_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    shards = max(1, min(3, int(args.shards)))

    all_660 = load_660_items(Path(args.stim_dir), Path(args.manifest_val), Path(args.twig_dir))
    inputs_660 = [np.transpose(it["img_hwc"], (2, 0, 1)).copy() for it in all_660]
    out_shapes = SLOT07_SPEC.output_shapes_nchw

    # Reuse existing caches when present, otherwise execute available .nb models cleanly
    outs_660: dict[str, list[list[np.ndarray]]] = {}
    models: list[str] = []
    for m_name, cache_path, nb_arg in (
        ("stock", Path(args.cache_dir_v50) / "eval_cache_stock_660.npz", args.stock_nb),
        ("v5.0", Path(args.cache_dir_v50) / "eval_cache_v5_660.npz", args.v50_nb),
    ):
        if cache_path.is_file():
            outs_660[m_name] = _load_npz(cache_path)
            models.append(m_name)
            print(f"[eval] Reused {m_name} 660-item cache from {cache_path}")
        elif nb_arg and Path(nb_arg).is_file():
            print(f"[eval] Running {m_name} on 660 items ({shards} shards)...")
            outs_660[m_name] = run_nbg_batch_v51(Path(nb_arg), inputs_660, out_shapes, shards=shards, tag=f"v51_{m_name.replace('.', '')}660")
            _save_npz(cache_dir / f"eval_cache_{m_name.replace('.', '')}_660.npz", outs_660[m_name])
            models.append(m_name)

    if args.v51_nb and Path(args.v51_nb).is_file():
        v51_nb = Path(args.v51_nb)
        v51_c = cache_dir / "eval_cache_v51_660.npz"
        if args.reuse_v51_cache and v51_c.is_file():
            outs_660["v5.1"] = _load_npz(v51_c)
            print(f"[eval] Reused {v51_c}")
        else:
            print(f"[eval] Running v5.1 on 660 items ({shards} shards)...")
            outs_660["v5.1"] = run_nbg_batch_v51(v51_nb, inputs_660, out_shapes, shards=shards, tag="v51_eval660")
            _save_npz(v51_c, outs_660["v5.1"])
        models.append("v5.1")
    if not models:
        raise SystemExit("No model caches or .nb binaries found to evaluate (provide --v51-nb / --stock-nb / --v50-nb).")

    # Optional exotic macro set (120 items) -> ALL available models
    exo_items = load_exotic_macro_items(Path(args.manifest_exotic))
    outs_exo: dict[str, list[list[np.ndarray]]] = {}
    if exo_items:
        exo_inputs = [np.transpose(it["img_hwc"], (2, 0, 1)).copy() for it in exo_items]
        nb_map = {"stock": Path(args.stock_nb), "v5.0": Path(args.v50_nb)}
        if "v5.1" in models:
            nb_map["v5.1"] = Path(args.v51_nb)
        for m in models:
            ec = cache_dir / f"eval_cache_{m.replace('.', '')}_exo_{len(exo_items)}.npz"
            if args.reuse_v51_cache and ec.is_file():
                outs_exo[m] = _load_npz(ec)
            else:
                print(f"[eval] Running {m} on val_exotic_macro ({len(exo_items)} items, {shards} shards)...")
                outs_exo[m] = run_nbg_batch_v51(nb_map[m], exo_inputs, out_shapes, shards=shards, tag=f"v51_exo_{m.replace('.', '')}")
                _save_npz(ec, outs_exo[m])

    # Evaluate across all subsets and all 3 decoders
    subsets_660 = {
        "p1_all_wildlife": lambda it: it["subset"] in ("p1_bird", "p1_mammal"),
        "p1_bird": lambda it: it["subset"] == "p1_bird",
        "p1_mammal": lambda it: it["subset"] == "p1_mammal",
        "p1_negative": lambda it: it["subset"] == "p1_negative",
        "p1_occ_twig_partial": lambda it: it["subset"] == "p1_occlusion" and it["occlusion"] == "twig_partial",
        "p1_occ_single_masked": lambda it: it["subset"] == "p1_occlusion" and "single_eye" in it["occlusion"],
        "p1_occ_all_masked": lambda it: it["subset"] == "p1_occlusion" and it["occlusion"] == "all_eyes_masked",
        "val_clean_all": lambda it: it["subset"] in ("val_bird_clean", "val_mam_clean"),
        "val_bird_clean": lambda it: it["subset"] == "val_bird_clean",
        "val_mam_clean": lambda it: it["subset"] == "val_mam_clean",
        "val_twig_all": lambda it: it["subset"] in ("val_bird_twig", "val_mam_twig"),
        "val_bird_twig": lambda it: it["subset"] == "val_bird_twig",
        "val_mam_twig": lambda it: it["subset"] == "val_mam_twig",
        "val_hard_neg": lambda it: it["subset"] == "val_hard_neg",
    }
    subsets_exo = {
        "val_exotic_macro": lambda it: it["subset"] in ("exo_bird", "exo_mammal"),
        "exo_bird": lambda it: it["subset"] == "exo_bird",
        "exo_mammal": lambda it: it["subset"] == "exo_mammal",
    }

    report: dict[str, Any] = {"models": models, "n_660": len(all_660), "n_exotic": len(exo_items), "decoders": {}}
    for dname, dfn in DECODERS.items():
        dres: dict[str, Any] = {}
        for sname, sfn in subsets_660.items():
            idxs = [i for i, it in enumerate(all_660) if sfn(it)]
            if not idxs:
                continue
            dres[sname] = {
                m: compute_metrics_with_decoder([all_660[i] for i in idxs], [outs_660[m][i] for i in idxs], dfn)
                for m in models
            }
        if exo_items:
            for sname, sfn in subsets_exo.items():
                idxs = [i for i, it in enumerate(exo_items) if sfn(it)]
                if not idxs:
                    continue
                dres[sname] = {
                    m: compute_metrics_with_decoder([exo_items[i] for i in idxs], [outs_exo[m][i] for i in idxs], dfn)
                    for m in models
                }
        report["decoders"][dname] = dres

    if "v5.1" in models:
        o2_max = max(int(np.max(np.abs(o[2]))) for o in outs_660["v5.1"])
        report["v51_out2_max_abs"] = o2_max

    res_json = out_dir / "eval_v51_results.json"
    res_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[eval] Saved {res_json}")

    # Render 3 IEEE/CVPR figures
    render_fig1_summary(report, models, fig_dir / "fig1_summary_metrics.png")
    render_fig2_dual_decoder_species(report, models, fig_dir / "fig2_dual_decoder_species.png")

    p1_by_name = {it["name"]: i for i, it in enumerate(all_660) if it["subset"].startswith("p1_")}
    pick_q = [
        "bird_01_toucan_left", "bird_03_macaw_blueyellow_left",
        "occ_eagle_twig_partial", "occ_cat_twig_partial",
        "neg_01_bark_knot", "neg_02_apple_twigs",
        "neg_03_citrus_foliage", "neg_08_birch_bark_twigs",
    ]
    q_rows = [(all_660[p1_by_name[n]], {m: outs_660[m][p1_by_name[n]] for m in models}) for n in pick_q if n in p1_by_name]
    if exo_items:
        for ei in (0, 1, len(exo_items) // 2, len(exo_items) // 2 + 1):
            if ei < len(exo_items):
                q_rows.append((exo_items[ei], {m: outs_exo[m][ei] for m in models}))
    render_fig3_qualitative(q_rows, models, fig_dir / "fig3_qualitative_overlays.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
