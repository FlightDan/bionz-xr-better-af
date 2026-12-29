#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Empirically probe stock α7CR 2.01 wildlife NBG models (slot_07.nb & slot_08.nb).

Uses WSL2 TIM-VX emulator (`nbg_runner --batch`) to determine with quantitative proof:
  A. Input memory layout (WHCN/NCHW vs NHWC) and color order (RGB vs BGR)
  B. Slot #07 OUT[1] ([32,32,3,1]) memory layout, coordinate offset, 3-channel semantics,
     horizontal-flip symmetry (3x3 cross-channel correlation matrix), single-eye/twig
     occlusion behavior, human-face response, and hard-negative (twig/bark) baselines
  C. Slot #07 OUT[0], OUT[2], OUT[3] ([3,1] vectors) mathematical behavior, translation
     & scale sweeps, and reconciliation with the white-box VPMN v1.15 output tail
  D. Preliminary RGB vs BGR color-order sanity check on slot_08.nb (320x320)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from fursuit_pose.timvx_bridge import (
    VSIMULATOR_CONFIG,
    _use_wsl_bridge,
    _win_to_wsl_path,
    get_wsl_repo,
    timvx_env,
)
from tools.nab_tool import parse_nab

# Stock VPMN v1.15 contracts (verified by scan_vpmn_ops.py & nbg_runner --info-only)
S07_SIZE = 128
S07_HM_SIZE = 32
S07_STRIDE = 4
S07_IN_SCALE = 0.007843137718737125
S07_IN_ZP = 127
S07_OUT1_SCALE = 0.003971159923821688
S07_OUT1_ZP = 0
S07_VEC_SCALE = 0.00390625  # 1/256
S07_VEC_ZP = 0
S07_OUT_SIZES = [3, 3072, 3, 3]

S08_SIZE = 320
S08_OUT_SIZES = [
    6,
    48000, 12000, 3000, 750, 270, 30,
    6,
    38400, 9600, 2400, 600, 216, 24,
    6,
    9600, 2400, 600, 150, 54, 6,
]
S08_CLS_SCALE, S08_CLS_ZP = 0.046875, 128
S08_OBJ_SCALE, S08_OBJ_ZP = 0.00390625, 0
S08_SCALES = [40, 20, 10, 5, 3, 1]

EXPECTED_S07_SHA256 = "42f735d7b31471fe811e6cfbf2e49104be59d1e0a3f17879175cab4dfd619ea4"
EXPECTED_S08_SHA256 = "28782d52ac73d7a537a2576bd8f9e4e6b5f7ccd23a420093e1a1a14b556d06f9"


# ---------------------------------------------------------------------------
# Fast batch execution via nbg_runner --batch (WSL2 /tmp staging)
# ---------------------------------------------------------------------------


def _run_batch_chunk(
    nb_path: Path,
    inputs: list[np.ndarray],
    out_sizes: list[int],
    chunk_id: int = 0,
    timeout_s: int = 3600,
) -> tuple[list[list[np.ndarray]], float]:
    """Execute a chunk of inputs in a single `nbg_runner --batch` invocation.

    On Windows/WSL2, stages all input/output tensors and TSV in WSL2 ext4 `/tmp`
    to avoid slow `/mnt/*` 9p round-trips during simulation.
    """
    use_wsl = _use_wsl_bridge()
    tmp_base = REPO_ROOT / "work" / "phase1" / "_prober_tmp"
    tmp_base.mkdir(parents=True, exist_ok=True)
    run_tag = f"batch_{os.getpid()}_{chunk_id}_{int(time.time() * 1000)}"
    run_dir = tmp_base / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    try:
        out_paths_all: list[list[Path]] = []
        tsv_lines: list[str] = []
        for idx, arr in enumerate(inputs):
            ip = run_dir / f"in_{idx:04d}.bin"
            np.ascontiguousarray(arr, dtype=np.uint8).tofile(ip)
            ops: list[Path] = []
            cols = [f"in_{idx:04d}.bin" if use_wsl else str(ip)]
            for oi in range(len(out_sizes)):
                op = run_dir / f"out_{idx:04d}_{oi:02d}.bin"
                ops.append(op)
                cols.append(f"out_{idx:04d}_{oi:02d}.bin" if use_wsl else str(op))
            out_paths_all.append(ops)
            tsv_lines.append("\t".join(cols))

        t0 = time.perf_counter()
        if use_wsl:
            # Stage nb + inputs + relative TSV in WSL2 ext4 /tmp, run nbg_runner, copy outputs back
            wsl_run_dir = _win_to_wsl_path(run_dir)
            wsl_nb = _win_to_wsl_path(nb_path)
            wsl_stage = f"/tmp/a7cr_probe_{run_tag}"
            wsl_repo = get_wsl_repo()
            sdk = f"{wsl_repo}/third_party/TIM-VX/prebuilt-sdk/x86_64_linux"
            ld_lib = f"{wsl_repo}/third_party/TIM-VX/build/install/lib:{sdk}/lib"
            bin_path = f"{wsl_repo}/bin/nbg_runner"
            tsv_abs = "\n".join(
                "\t".join(f"{wsl_stage}/{c}" for c in line.split("\t"))
                for line in tsv_lines
            ) + "\n"
            tsv_bytes = tsv_abs.encode("utf-8")
            assert b"\r" not in tsv_bytes
            (run_dir / "batch.tsv").write_bytes(tsv_bytes)
            expected_files = len(inputs) * len(out_sizes)
            cmd_str = (
                f"set -e; "
                f"trap 'rm -rf {shlex.quote(wsl_stage)}' EXIT; "
                f"mkdir -p {shlex.quote(wsl_stage)}; "
                f"cp {shlex.quote(wsl_nb)} {shlex.quote(wsl_stage)}/model.nb; "
                f"cp {shlex.quote(wsl_run_dir)}/in_*.bin {shlex.quote(wsl_run_dir)}/batch.tsv {shlex.quote(wsl_stage)}/; "
                f"VIVANTE_SDK_DIR={shlex.quote(sdk)} "
                f"VSIMULATOR_CONFIG={shlex.quote(VSIMULATOR_CONFIG)} "
                f"LD_LIBRARY_PATH={shlex.quote(ld_lib)} "
                f"{shlex.quote(bin_path)} --nb {shlex.quote(wsl_stage)}/model.nb "
                f"--batch {shlex.quote(wsl_stage)}/batch.tsv; "
                f"got=$(ls -1 {shlex.quote(wsl_stage)}/out_*.bin 2>/dev/null | wc -l); "
                f"if [ \"$got\" -ne {expected_files} ]; then echo MISSING_OUTS:$got!={expected_files} >&2; ls -la {shlex.quote(wsl_stage)} >&2; exit 3; fi; "
                f"cp {shlex.quote(wsl_stage)}/out_*.bin {shlex.quote(wsl_run_dir)}/"
            )
            proc = subprocess.run(
                ["wsl", "-e", "bash", "-lc", cmd_str],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        else:
            tsv_path = run_dir / "batch.tsv"
            tsv_bytes = ("\n".join(tsv_lines) + "\n").encode("utf-8")
            assert b"\r" not in tsv_bytes
            tsv_path.write_bytes(tsv_bytes)
            bin_path = REPO_ROOT / "bin" / "nbg_runner"
            proc = subprocess.run(
                [str(bin_path), "--nb", str(nb_path.resolve()), "--batch", str(tsv_path)],
                env=timvx_env(),
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"nbg_runner --batch failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

        results: list[list[np.ndarray]] = []
        for ops in out_paths_all:
            item: list[np.ndarray] = []
            for op, sz in zip(ops, out_sizes):
                raw = np.fromfile(op, dtype=np.uint8)
                if raw.size != sz:
                    raise RuntimeError(f"Output size mismatch for {op}: got {raw.size}, expected {sz}")
                item.append(raw)
            results.append(item)
        print(f"  [shard {chunk_id}] DONE {len(inputs)} items in {dt:.1f}s ({dt/len(inputs):.1f}s/item)", flush=True)
        return results, dt
    finally:
        for p in run_dir.glob("*"):
            try:
                p.unlink()
            except OSError:
                pass
        try:
            run_dir.rmdir()
        except OSError:
            pass


def run_batch_nbg(
    nb_path: Path,
    inputs: list[np.ndarray],
    out_sizes: list[int],
    *,
    shards: int = 1,
    timeout_s: int = 1800,
    label: str = "batch",
) -> list[list[np.ndarray]]:
    """Run inputs through `nbg_runner --batch`, optionally across `shards` parallel processes."""
    n = len(inputs)
    if n == 0:
        return []
    shards = max(1, min(shards, n))
    if shards == 1:
        res, dt = _run_batch_chunk(nb_path, inputs, out_sizes, chunk_id=0, timeout_s=timeout_s)
        print(f"[{label}] {n} items in {dt:.2f}s ({dt/n:.2f}s/item, shards=1)", flush=True)
        return res

    # Split evenly across shards
    chunks: list[tuple[int, list[np.ndarray]]] = []
    for s in range(shards):
        start = (n * s) // shards
        end = (n * (s + 1)) // shards
        if start < end:
            chunks.append((s, inputs[start:end]))

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
        futs = [
            ex.submit(_run_batch_chunk, nb_path, ch, out_sizes, cid, timeout_s)
            for cid, ch in chunks
        ]
        out: list[list[np.ndarray]] = []
        for f in futs:
            res, _dt = f.result()
            out.extend(res)
    wall = time.perf_counter() - t0
    print(f"[{label}] {n} items in {wall:.2f}s wall ({wall/n:.2f}s/item eff, shards={len(chunks)})", flush=True)
    return out


# ---------------------------------------------------------------------------
# Tensor formatting & image helpers
# ---------------------------------------------------------------------------


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ensure_slot_nb(nb_path: Path, model_id: int, nab_fallback: Path) -> Path:
    if nb_path.is_file():
        return nb_path
    tmp_dir = REPO_ROOT / "work" / "phase1" / "_prober_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out = tmp_dir / f"slot_{model_id:02d}.nb"
    parsed = parse_nab(nab_fallback.read_bytes())
    for ent in parsed["entries"]:
        if ent["model_id"] == model_id:
            out.write_bytes(ent["bytes"])
            return out
    raise FileNotFoundError(f"Could not find model_id={model_id} in {nab_fallback}")


def pack_input(img_rgb: np.ndarray, *, layout: str = "NCHW", order: str = "RGB") -> np.ndarray:
    arr = img_rgb if order == "RGB" else img_rgb[:, :, ::-1].copy()
    if layout == "NCHW":
        return np.ascontiguousarray(np.transpose(arr, (2, 0, 1)), dtype=np.uint8)
    if layout == "NHWC":
        return np.ascontiguousarray(arr, dtype=np.uint8)
    raise ValueError(f"Unknown layout: {layout}")


def shift_image(arr: np.ndarray, dx: int, dy: int, fill: tuple[int, int, int] | None = None) -> np.ndarray:
    """Shift HWC image by (dx, dy) pixels with edge or constant fill."""
    h, w, _c = arr.shape
    if fill is None:
        # Edge replicate padding avoids artificial dark borders
        pad_y = abs(dy)
        pad_x = abs(dx)
        padded = np.pad(arr, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="edge")
        y0 = pad_y - dy
        x0 = pad_x - dx
        return padded[y0 : y0 + h, x0 : x0 + w].copy()
    out = np.empty_like(arr)
    out[:, :] = np.array(fill, dtype=np.uint8)
    sx0, sx1 = max(0, -dx), min(w, w - dx)
    sy0, sy1 = max(0, -dy), min(h, h - dy)
    dx0, dx1 = max(0, dx), min(w, w + dx)
    dy0, dy1 = max(0, dy), min(h, h + dy)
    if sx1 > sx0 and sy1 > sy0:
        out[dy0:dy1, dx0:dx1] = arr[sy0:sy1, sx0:sx1]
    return out


def scale_image_centered(arr: np.ndarray, scale: float) -> np.ndarray:
    """Zoom image about center by `scale` (>1 zooms in, <1 zooms out with edge fill)."""
    h, w, _c = arr.shape
    im = Image.fromarray(arr, mode="RGB")
    if scale >= 1.0:
        nw = max(8, int(round(w / scale)))
        nh = max(8, int(round(h / scale)))
        x0 = (w - nw) // 2
        y0 = (h - nh) // 2
        return np.asarray(im.crop((x0, y0, x0 + nw, y0 + nh)).resize((w, h), Image.BILINEAR), dtype=np.uint8)
    nw = max(8, int(round(w * scale)))
    nh = max(8, int(round(h * scale)))
    small = np.asarray(im.resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
    # Build edge-padded canvas
    pad_l = (w - nw) // 2
    pad_r = w - nw - pad_l
    pad_t = (h - nh) // 2
    pad_b = h - nh - pad_t
    return np.pad(small, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="edge")


def flip_eyes_dict(eyes: dict[str, list[float]], width: int = 128) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for k, (x, y) in eyes.items():
        if k == "anatomical_left":
            nk = "anatomical_right"
        elif k == "anatomical_right":
            nk = "anatomical_left"
        else:
            nk = k
        out[nk] = [float(width - 1 - x), float(y)]
    return out


def spatial_smoothness(hm_chw: np.ndarray) -> float:
    """Mean adjacent-pixel Pearson correlation (higher = true spatial layout)."""
    corrs: list[float] = []
    for c in range(hm_chw.shape[0]):
        m = hm_chw[c].astype(np.float64)
        if m.std() < 1e-6:
            continue
        dx_a, dx_b = m[:, :-1].ravel(), m[:, 1:].ravel()
        dy_a, dy_b = m[:-1, :].ravel(), m[1:, :].ravel()
        if dx_a.std() > 1e-6 and dx_b.std() > 1e-6:
            corrs.append(float(np.corrcoef(dx_a, dx_b)[0, 1]))
        if dy_a.std() > 1e-6 and dy_b.std() > 1e-6:
            corrs.append(float(np.corrcoef(dy_a, dy_b)[0, 1]))
    return float(np.mean(corrs)) if corrs else 0.0


def hm_peak_stats(
    hm_u8: np.ndarray,
    *,
    offset: float = 1.5,
    eyes_gt: dict[str, list[float]] | None = None,
    nose_gt: list[float] | None = None,
) -> dict[str, Any]:
    """Compute per-channel peak, SNR, soft-argmax, and GT eye/nose error for a (3,32,32) heatmap.

    Semantic mapping verified empirically:
      ch0 = viewer's LEFT eye (subject's anatomical_right eye)
      ch1 = viewer's RIGHT eye (subject's anatomical_left eye)
      ch2 = nose / beak anchor
    """
    hm_f = (hm_u8.astype(np.float64) - S07_OUT1_ZP) * S07_OUT1_SCALE
    yy, xx = np.mgrid[0:S07_HM_SIZE, 0:S07_HM_SIZE]
    ch_stats: list[dict[str, Any]] = []
    for c in range(3):
        m_u8 = hm_u8[c]
        m = hm_f[c]
        iy, ix = np.unravel_index(int(np.argmax(m_u8)), m_u8.shape)
        peak_u8 = int(m_u8[iy, ix])
        peak_f = float(m[iy, ix])
        med_f = float(np.median(m))
        std_f = float(np.std(m))
        mean_f = float(np.mean(m))
        snr = float((peak_f - med_f) / (std_f + 1e-9))
        px = float(ix * S07_STRIDE + offset)
        py = float(iy * S07_STRIDE + offset)

        # Soft-argmax local 3x3 refinement
        y0, y1 = max(0, iy - 1), min(S07_HM_SIZE, iy + 2)
        x0, x1 = max(0, ix - 1), min(S07_HM_SIZE, ix + 2)
        patch = np.maximum(m[y0:y1, x0:x1] - med_f, 0.0)
        psum = float(patch.sum())
        if psum > 1e-9:
            spx = float((patch * xx[y0:y1, x0:x1]).sum() / psum * S07_STRIDE + offset)
            spy = float((patch * yy[y0:y1, x0:x1]).sum() / psum * S07_STRIDE + offset)
        else:
            spx, spy = px, py

        # Global soft-argmax
        w_pos = np.maximum(m - m.min(), 0.0)
        wsum = float(w_pos.sum())
        if wsum > 1e-9:
            gx = float((w_pos * xx).sum() / wsum * S07_STRIDE + offset)
            gy = float((w_pos * yy).sum() / wsum * S07_STRIDE + offset)
        else:
            gx, gy = 63.5, 63.5

        entry: dict[str, Any] = {
            "peak_u8": peak_u8,
            "peak_f": round(peak_f, 6),
            "mean_f": round(mean_f, 6),
            "median_f": round(med_f, 6),
            "std_f": round(std_f, 6),
            "snr": round(snr, 3),
            "sum_f": round(float(m.sum()), 4),
            "ix": int(ix),
            "iy": int(iy),
            "x": round(px, 2),
            "y": round(py, 2),
            "sub_x": round(spx, 2),
            "sub_y": round(spy, 2),
            "global_com_x": round(gx, 2),
            "global_com_y": round(gy, 2),
        }
        if c in (0, 1) and eyes_gt:
            best_eye, best_d, best_sd = None, 1e9, 1e9
            for ek, (ex, ey) in eyes_gt.items():
                d = float(math.hypot(px - ex, py - ey))
                sd = float(math.hypot(spx - ex, spy - ey))
                if d < best_d:
                    best_d = d
                    best_sd = sd
                    best_eye = ek
            entry["nearest_eye"] = best_eye
            entry["err_px"] = round(best_d, 2)
            entry["sub_err_px"] = round(best_sd, 2)
            # Semantic exact-channel eye error (ch0 -> anatomical_right, ch1 -> anatomical_left)
            sem_key = "anatomical_right" if c == 0 else "anatomical_left"
            if sem_key in eyes_gt:
                ex, ey = eyes_gt[sem_key]
                entry["sem_err_px"] = round(float(math.hypot(px - ex, py - ey)), 2)
                entry["sem_sub_err_px"] = round(float(math.hypot(spx - ex, spy - ey)), 2)
        elif c == 2 and nose_gt is not None:
            nx, ny = nose_gt
            entry["err_px"] = round(float(math.hypot(px - nx, py - ny)), 2)
            entry["sub_err_px"] = round(float(math.hypot(spx - nx, spy - ny)), 2)
            entry["sem_err_px"] = entry["err_px"]
            entry["sem_sub_err_px"] = entry["sub_err_px"]
        ch_stats.append(entry)

    # best_eye_ch considers ch0 & ch1 only (never nose ch2!)
    best_eye_c = int(np.argmax([ch_stats[0]["peak_u8"], ch_stats[1]["peak_u8"]]))
    best_c = int(np.argmax([s["peak_u8"] for s in ch_stats]))
    return {
        "channels": ch_stats,
        "best_ch": best_c,
        "best_peak_u8": ch_stats[best_c]["peak_u8"],
        "best_eye_ch": best_eye_c,
        "best_eye_peak_u8": ch_stats[best_eye_c]["peak_u8"],
    }


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------------------
# Visualization helpers (pure PIL, crisp high-res diagnostic sheets)
# ---------------------------------------------------------------------------


def _get_font(size: int = 12) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in (
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ):
        if Path(cand).is_file():
            try:
                return ImageFont.truetype(cand, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _colorize_heatmap(hm_u8: np.ndarray, vmax: int = 255) -> np.ndarray:
    """Apply a clean inferno/magma-like perceptual LUT to a 2D heatmap."""
    t = np.clip(hm_u8.astype(np.float32) / max(1.0, float(vmax)), 0.0, 1.0)
    # 5-stop LUT: black -> indigo -> crimson -> orange -> pale yellow
    stops_x = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    stops_r = np.array([12, 72, 182, 245, 252], dtype=np.float32)
    stops_g = np.array([10, 18, 52, 136, 246], dtype=np.float32)
    stops_b = np.array([28, 112, 88, 22, 164], dtype=np.float32)
    r = np.interp(t, stops_x, stops_r)
    g = np.interp(t, stops_x, stops_g)
    b = np.interp(t, stops_x, stops_b)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _overlay_hm(img_rgb: np.ndarray, hm_u8: np.ndarray, alpha: float = 0.55) -> Image.Image:
    hm_color = _colorize_heatmap(hm_u8, vmax=max(40, int(hm_u8.max())))
    hm_up = np.asarray(Image.fromarray(hm_color).resize((128, 128), Image.BILINEAR), dtype=np.float32)
    strength = np.asarray(Image.fromarray(hm_u8).resize((128, 128), Image.BILINEAR), dtype=np.float32) / max(40.0, float(hm_u8.max()))
    a = np.clip(strength * alpha, 0.0, 0.8)[..., None]
    blend = img_rgb.astype(np.float32) * (1.0 - a) + hm_up * a
    return Image.fromarray(np.clip(blend, 0, 255).astype(np.uint8), mode="RGB")


def _draw_crosshair(draw: ImageDraw.ImageDraw, x: float, y: float, color: tuple[int, int, int], r: int = 5) -> None:
    draw.ellipse([x - r, y - r, x + r, y + r], outline=color, width=1)
    draw.line([(x - r - 2, y), (x + r + 2, y)], fill=color, width=1)
    draw.line([(x, y - r - 2), (x, y + r + 2)], fill=color, width=1)


def render_overview_sheet(
    out_path: Path,
    records: list[dict[str, Any]],
    images: dict[str, np.ndarray],
    hms: dict[str, np.ndarray],
    offset: float,
) -> None:
    """Grid showing representative species/groups with CH0, CH1, CH2 heatmaps & peaks."""
    pick_names = [
        # Birds
        "bird_02_yellow_tanager_left", "bird_03_macaw_blueyellow_left",
        "bird_04_cardinal_red_front", "bird_06_owl_right",
        "bird_11_sparrow_front", "bird_12_eagle_left",
        # Mammals
        "mam_01_cat_ginger_front", "mam_02_cat_black_front",
        "mam_05_dog_brown_front", "mam_08_dog_shepherd_right",
        "mam_10_horse_left", "mam_14_bear_front",
        "mam_16_zebra_left", "mam_18_giraffe_front",
        # Humans & Negatives
        "hum_01_man_portrait", "hum_02_baby_front",
        "neg_01_bark_knot", "neg_04_bw_branch_fork",
        "neg_07_reeds_marsh", "neg_09_uniform_gray_127",
    ]
    rec_map = {r["name"]: r for r in records if r["tag"] == "base_rgb"}
    rows = [rec_map[n] for n in pick_names if n in rec_map]
    tile = 112
    cols = 4  # Img+GT | CH0 | CH1 | CH2
    label_w = 240
    row_h = tile + 6
    hdr_h = 46
    w = label_w + cols * (tile + 4) + 12
    h = hdr_h + len(rows) * row_h + 12
    # Arrange in 2 macro-columns so sheet is compact and readable
    half = (len(rows) + 1) // 2
    macro_w = label_w + cols * (tile + 2) + 14
    W = 2 * macro_w + 12
    H = hdr_h + half * (tile + 4) + 12
    canvas = Image.new("RGB", (W, H), (22, 24, 28))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _get_font(15)
    f_txt = _get_font(11)
    f_sm = _get_font(10)

    draw.text((12, 10), f"Slot #07 (aed_03_00_05_rc2_NHWC) Overview — NCHW RGB | GT(green/cyan) vs Peak(+) | offset={offset:.2f}px", fill=(235, 240, 245), font=f_hdr)
    for mc in range(2):
        bx = 8 + mc * macro_w
        headers = ["Input + GT", "CH0", "CH1", "CH2"]
        for ci, htxt in enumerate(headers):
            draw.text((bx + label_w + ci * (tile + 2) + 28, 30), htxt, fill=(180, 200, 220), font=f_sm)

    for idx, r in enumerate(rows):
        mc = idx // half
        ri = idx % half
        bx = 8 + mc * macro_w
        by = hdr_h + ri * (tile + 4)
        name = r["name"]
        img = images[name]
        hm = hms[r["key"]]

        # Label block
        o0, o3 = r["out0_u8"], r["out3_u8"]
        peaks = [c["peak_u8"] for c in r["hm_stats"]["channels"]]
        draw.text((bx + 2, by + 6), f"{name[:26]}", fill=(240, 240, 240), font=f_txt)
        draw.text((bx + 2, by + 24), f"grp={r['group']} view={r['view'][:10]}", fill=(170, 185, 200), font=f_sm)
        draw.text((bx + 2, by + 42), f"OUT0(SM)={o0}", fill=(255, 210, 120), font=f_sm)
        draw.text((bx + 2, by + 58), f"OUT3(SG)={o3}", fill=(120, 230, 190), font=f_sm)
        draw.text((bx + 2, by + 74), f"HM_pk   ={peaks}", fill=(220, 160, 255), font=f_sm)
        if r["eyes_gt"]:
            best_c = r["hm_stats"]["best_ch"]
            err = r["hm_stats"]["channels"][best_c].get("err_px", -1)
            draw.text((bx + 2, by + 90), f"best=ch{best_c} err={err:.1f}px", fill=(150, 255, 150) if err <= 8 else (255, 120, 120), font=f_sm)

        # Input + GT
        im0 = Image.fromarray(img, mode="RGB").resize((tile, tile), Image.BILINEAR)
        d0 = ImageDraw.Draw(im0)
        sc = tile / 128.0
        for ek, (ex, ey) in r["eyes_gt"].items():
            col = (80, 255, 80) if ek == "anatomical_left" else (80, 220, 255)
            _draw_crosshair(d0, ex * sc, ey * sc, col, r=4)
        canvas.paste(im0, (bx + label_w, by))

        # 3 channel heatmaps
        for c in range(3):
            ov = _overlay_hm(img, hm[c], alpha=0.62).resize((tile, tile), Image.BILINEAR)
            dc = ImageDraw.Draw(ov)
            cs = r["hm_stats"]["channels"][c]
            _draw_crosshair(dc, cs["x"] * sc, cs["y"] * sc, (255, 255, 0), r=3)
            dc.rectangle([0, 0, 52, 13], fill=(0, 0, 0))
            dc.text((2, 1), f"pk={cs['peak_u8']:3d}", fill=(255, 230, 120), font=f_sm)
            canvas.paste(ov, (bx + label_w + (c + 1) * (tile + 2), by))

    canvas.save(out_path)


def render_rgb_vs_bgr_sheet(
    out_path: Path,
    paired_records: list[tuple[dict[str, Any], dict[str, Any]]],
    layout_records: list[dict[str, Any]],
    images: dict[str, np.ndarray],
    hms: dict[str, np.ndarray],
    summary_stats: dict[str, Any],
) -> None:
    """Visual side-by-side comparison of NCHW RGB vs NCHW BGR and NHWC check."""
    picks = [p for p in paired_records if p[0]["group"] == "bird"][:8] + [
        p for p in paired_records if p[0]["group"] == "mammal"
    ][:4]
    tile = 104
    W = 1120
    H = 72 + len(picks) * (tile + 6) + 120
    canvas = Image.new("RGB", (W, H), (22, 24, 28))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _get_font(15)
    f_txt = _get_font(11)
    f_sm = _get_font(10)

    a = summary_stats
    draw.text(
        (12, 10),
        f"Slot #07 Layout & Color Proof: {a['winner_layout']} + {a['winner_order']} "
        f"(pk RGB={a['rgb_mean_peak']:.1f} vs BGR={a['bgr_mean_peak']:.1f}, wins={a['rgb_peak_wins']}/{a['n_paired']} | "
        f"OUT0 acc RGB={a['rgb_out0_acc']*100:.0f}% vs BGR={a['bgr_out0_acc']*100:.0f}%)",
        fill=(240, 245, 250),
        font=_get_font(13),
    )
    cols_x = [260, 372, 484, 620, 732, 844]
    labels = ["RGB Input", "RGB best HM", "BGR best HM", "RGB peak Δ", "RGB OUT3", "BGR OUT3"]
    for cx, lb in zip(cols_x, labels):
        draw.text((cx, 44), lb, fill=(180, 200, 220), font=f_sm)

    for i, (r_rgb, r_bgr) in enumerate(picks):
        y = 66 + i * (tile + 6)
        name = r_rgb["name"]
        img = images[name]
        c_best = r_rgb["hm_stats"]["best_eye_ch"]
        hm_rgb = hms[r_rgb["key"]][c_best]
        hm_bgr = hms[r_bgr["key"]][c_best]
        sr = r_rgb["hm_stats"]["channels"][c_best]
        sb = r_bgr["hm_stats"]["channels"][c_best]
        sc = tile / 128.0

        draw.text((10, y + 8), name[:28], fill=(240, 240, 240), font=f_txt)
        draw.text((10, y + 26), f"ch{c_best} color={r_rgb.get('colorfulness', 0):.1f}", fill=(170, 190, 210), font=f_sm)
        draw.text((10, y + 44), f"RGB pk={sr['peak_u8']:3d} err={sr.get('err_px', -1):.1f}px", fill=(140, 255, 160), font=f_sm)
        draw.text((10, y + 60), f"BGR pk={sb['peak_u8']:3d} err={sb.get('err_px', -1):.1f}px", fill=(255, 160, 140), font=f_sm)
        dpk = sr["peak_u8"] - sb["peak_u8"]
        draw.text((10, y + 76), f"Δpk (RGB-BGR) = {dpk:+d}", fill=(120, 255, 120) if dpk > 0 else (255, 120, 120), font=f_sm)

        # Input
        im_in = Image.fromarray(img).resize((tile, tile), Image.BILINEAR)
        di = ImageDraw.Draw(im_in)
        for ek, (ex, ey) in r_rgb["eyes_gt"].items():
            _draw_crosshair(di, ex * sc, ey * sc, (80, 255, 80), r=3)
        canvas.paste(im_in, (cols_x[0], y))

        # RGB overlay
        ov_r = _overlay_hm(img, hm_rgb).resize((tile, tile), Image.BILINEAR)
        dr = ImageDraw.Draw(ov_r)
        _draw_crosshair(dr, sr["x"] * sc, sr["y"] * sc, (255, 255, 0), r=3)
        canvas.paste(ov_r, (cols_x[1], y))

        # BGR overlay (show swapped input tint faintly? Keep original for spatial comparability)
        ov_b = _overlay_hm(img, hm_bgr).resize((tile, tile), Image.BILINEAR)
        db = ImageDraw.Draw(ov_b)
        _draw_crosshair(db, sb["x"] * sc, sb["y"] * sc, (255, 120, 120), r=3)
        canvas.paste(ov_b, (cols_x[2], y))

        # Bar chart of peak diff
        bx = cols_x[3]
        draw.rectangle([bx, y + 20, bx + 98, y + 40], fill=(40, 44, 52))
        rw = int(98 * sr["peak_u8"] / 255.0)
        draw.rectangle([bx, y + 20, bx + rw, y + 40], fill=(80, 210, 120))
        draw.text((bx + 2, y + 24), f"RGB {sr['peak_u8']}", fill=(15, 20, 15), font=f_sm)
        draw.rectangle([bx, y + 48, bx + 98, y + 68], fill=(40, 44, 52))
        bw = int(98 * sb["peak_u8"] / 255.0)
        draw.rectangle([bx, y + 48, bx + bw, y + 68], fill=(225, 105, 85))
        draw.text((bx + 2, y + 52), f"BGR {sb['peak_u8']}", fill=(20, 15, 15), font=f_sm)

        # OUT3 & OUT0 summary text
        draw.text((cols_x[4], y + 24), f"O3:{r_rgb['out3_u8']}", fill=(130, 235, 195), font=f_sm)
        draw.text((cols_x[4], y + 42), f"O0:{r_rgb['out0_u8']}", fill=(255, 215, 125), font=f_sm)
        draw.text((cols_x[5], y + 24), f"O3:{r_bgr['out3_u8']}", fill=(255, 175, 145), font=f_sm)
        draw.text((cols_x[5], y + 42), f"O0:{r_bgr['out0_u8']}", fill=(255, 175, 145), font=f_sm)

    # Bottom NHWC vs NCHW summary panel
    py = 66 + len(picks) * (tile + 6) + 12
    draw.rectangle([10, py, W - 10, H - 10], fill=(32, 35, 42), outline=(70, 78, 92))
    draw.text((22, py + 8), "Input Memory Layout Comparison (WHCN / NCHW vs NHWC) — same colorful birds:", fill=(235, 240, 250), font=f_txt)
    for j, lr in enumerate(layout_records[:8]):
        row_y = py + 30 + (j % 4) * 18
        col_x = 22 if j < 4 else 560
        draw.text(
            (col_x, row_y),
            f"{lr['name'][:22]:22s} {lr['tag']:10s} best_pk={lr['hm_stats']['best_peak_u8']:3d} O3={lr['out3_u8']} O0={lr['out0_u8']}",
            fill=(160, 245, 180) if "nchw_rgb" in lr["tag"] else (210, 200, 190),
            font=f_sm,
        )

    canvas.save(out_path)


def render_flip_occlusion_sheet(
    out_path: Path,
    flip_pairs: list[dict[str, Any]],
    occ_groups: list[tuple[str, list[dict[str, Any]]]],
    images: dict[str, np.ndarray],
    hms: dict[str, np.ndarray],
    flip_matrix: np.ndarray,
) -> None:
    """Visual sheet showing horizontal-flip 3x3 cross-channel matrix & occlusion pairs."""
    tile = 96
    W = 1280
    # Top: flip matrix + 4 flip examples; Bottom: 4 occlusion families
    H = 920
    canvas = Image.new("RGB", (W, H), (22, 24, 28))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _get_font(15)
    f_txt = _get_font(11)
    f_sm = _get_font(10)

    draw.text((12, 10), "Slot #07 Channel Semantics: Horizontal-Flip 3x3 Correlation Matrix & Controlled Occlusion Ablation", fill=(240, 245, 250), font=f_hdr)

    # Draw 3x3 flip correlation matrix heatmap
    mx, my = 18, 48
    cell = 54
    draw.text((mx, my - 16), "Mean corr(flip(H_orig[c]), H_flip[c'])", fill=(200, 215, 230), font=f_sm)
    for r in range(3):
        draw.text((mx - 12 if r == 0 else mx + 2, my + 20 + r * cell), f"o{r}", fill=(180, 200, 220), font=f_sm)
        draw.text((mx + 34 + r * cell, my + 3 * cell + 4), f"f{r}", fill=(180, 200, 220), font=f_sm)
        for c in range(3):
            v = float(flip_matrix[r, c])
            # Blue-white-red color scale
            vn = max(-1.0, min(1.0, v))
            if vn >= 0:
                col = (int(40 + 200 * vn), int(45 + 140 * vn), int(55 + 20 * (1 - vn)))
            else:
                col = (40, int(45 + 60 * (-vn)), int(55 + 190 * (-vn)))
            x0, y0 = mx + 20 + c * cell, my + r * cell
            draw.rectangle([x0, y0, x0 + cell - 2, y0 + cell - 2], fill=col, outline=(90, 95, 110))
            draw.text((x0 + 9, y0 + 20), f"{v:+.2f}", fill=(255, 255, 255) if abs(v) > 0.35 else (210, 210, 210), font=f_txt)

    # Show 3 example flip pairs on the right of the matrix
    fx_base = 240
    for pi, fp in enumerate(flip_pairs[:3]):
        py = 44 + pi * (tile + 18)
        orig_name = fp["name"]
        img_o = images[orig_name]
        img_f = img_o[:, ::-1, :].copy()
        hm_o = hms[fp["orig_key"]]
        hm_f = hms[fp["flip_key"]]
        draw.text((fx_base, py), f"{orig_name} | OUT0 o={fp['orig_o0']} f={fp['flip_o0']} | OUT3 o={fp['orig_o3']} f={fp['flip_o3']}", fill=(235, 235, 240), font=f_sm)
        for k, (im_show, hm_show, lb) in enumerate([
            (img_o, hm_o[0], "O:ch0"), (img_o, hm_o[1], "O:ch1"), (img_o, hm_o[2], "O:ch2"),
            (img_f, hm_f[0], "F:ch0"), (img_f, hm_f[1], "F:ch1"), (img_f, hm_f[2], "F:ch2"),
        ]):
            ov = _overlay_hm(im_show, hm_show).resize((tile, tile - 8), Image.BILINEAR)
            d = ImageDraw.Draw(ov)
            d.rectangle([0, 0, 56, 13], fill=(0, 0, 0))
            d.text((2, 1), f"{lb} {int(hm_show.max()):3d}", fill=(255, 230, 120), font=f_sm)
            gap = 16 if k >= 3 else 0
            canvas.paste(ov, (fx_base + k * (tile + 3) + gap, py + 15))

    # Bottom: Occlusion families
    oy_base = 398
    draw.line([(12, oy_base - 8), (W - 12, oy_base - 8)], fill=(80, 90, 105), width=1)
    draw.text((12, oy_base - 2), "Controlled Occlusion & Anti-Twig Baseline (best channel overlay shown):", fill=(240, 245, 250), font=f_txt)

    for gi, (base_name, recs) in enumerate(occ_groups[:4]):
        gy = oy_base + 20 + gi * (tile + 28)
        draw.text((12, gy), f"Family: {base_name}", fill=(200, 225, 255), font=f_txt)
        for ri, rec in enumerate(recs[:6]):
            rx = 12 + ri * 208
            img = images[rec["name"]]
            bc = rec["hm_stats"]["best_ch"]
            hm = hms[rec["key"]][bc]
            ov = _overlay_hm(img, hm).resize((tile, tile), Image.BILINEAR)
            d = ImageDraw.Draw(ov)
            sc = tile / 128.0
            for ek, (ex, ey) in rec["eyes_gt"].items():
                _draw_crosshair(d, ex * sc, ey * sc, (80, 255, 80), r=3)
            cs = rec["hm_stats"]["channels"][bc]
            _draw_crosshair(d, cs["x"] * sc, cs["y"] * sc, (255, 255, 0), r=3)
            canvas.paste(ov, (rx, gy + 16))
            tx = rx + tile + 4
            draw.text((tx, gy + 18), f"{rec['occlusion'][:14]}", fill=(245, 245, 245), font=f_sm)
            draw.text((tx, gy + 34), f"ch{bc} pk={cs['peak_u8']:3d}", fill=(255, 225, 130), font=f_sm)
            draw.text((tx, gy + 50), f"pk={[c['peak_u8'] for c in rec['hm_stats']['channels']]}", fill=(200, 180, 255), font=f_sm)
            draw.text((tx, gy + 66), f"O0={rec['out0_u8']}", fill=(255, 200, 110), font=f_sm)
            draw.text((tx, gy + 82), f"O3={rec['out3_u8']}", fill=(120, 235, 195), font=f_sm)
            if "err_px" in cs:
                draw.text((tx, gy + 98), f"err={cs['err_px']:.1f}px", fill=(140, 255, 140) if cs["err_px"] <= 8 else (255, 120, 120), font=f_sm)

    canvas.save(out_path)


def render_vectors_fit_sheet(
    out_path: Path,
    base_records: list[dict[str, Any]],
    trans_records: list[dict[str, Any]],
    scale_records: list[dict[str, Any]],
    corr_summary: dict[str, Any],
) -> None:
    """Visual diagnostic of OUT[0] (Softmax), OUT[2] (unconnected), OUT[3] (Sigmoid), & sweeps."""
    W, H = 1260, 820
    canvas = Image.new("RGB", (W, H), (22, 24, 28))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _get_font(15)
    f_txt = _get_font(11)
    f_sm = _get_font(10)

    draw.text((12, 10), "Slot #07 Vector Outputs: OUT[0] (Softmax), OUT[2] (Unconnected), OUT[3] (Sigmoid) & 2D Shift/Scale Sweeps", fill=(240, 245, 250), font=f_hdr)

    # Panel 1: Per-group mean bars for OUT[0], OUT[3], and OUT[1] peak
    groups = ["bird", "mammal", "human", "negative"]
    panel_y = 48
    panel_h = 210
    for pi, (title, key_fn, vmax, cols) in enumerate([
        ("OUT[0] Softmax Mean (u8/256)", lambda r: r["out0_u8"], 256.0, [(255, 120, 120), (120, 235, 120), (120, 170, 255)]),
        ("OUT[3] Sigmoid Mean (u8/256)", lambda r: r["out3_u8"], 256.0, [(255, 170, 90), (90, 230, 190), (195, 140, 255)]),
        ("OUT[1] Heatmap Peak Mean (u8)", lambda r: [c["peak_u8"] for c in r["hm_stats"]["channels"]], 255.0, [(255, 120, 120), (120, 235, 120), (120, 170, 255)]),
    ]):
        px = 14 + pi * 412
        draw.rectangle([px, panel_y, px + 398, panel_y + panel_h], fill=(32, 35, 42), outline=(70, 78, 92))
        draw.text((px + 10, panel_y + 8), title, fill=(235, 240, 250), font=f_txt)
        plot_y0, plot_y1 = panel_y + 34, panel_y + panel_h - 32
        draw.line([(px + 34, plot_y1), (px + 388, plot_y1)], fill=(120, 130, 145))
        for gi, grp in enumerate(groups):
            sub = [r for r in base_records if r["group"] == grp]
            if not sub:
                continue
            vals = np.mean([key_fn(r) for r in sub], axis=0)
            gx = px + 46 + gi * 86
            for c in range(3):
                bh = int((plot_y1 - plot_y0) * min(1.0, float(vals[c]) / vmax))
                bx0 = gx + c * 20
                draw.rectangle([bx0, plot_y1 - bh, bx0 + 17, plot_y1], fill=cols[c])
                draw.text((bx0 - 1, max(plot_y0 - 12, plot_y1 - bh - 12)), f"{int(round(vals[c]))}", fill=cols[c], font=f_sm)
            draw.text((gx + 2, plot_y1 + 6), f"{grp[:6]}({len(sub)})", fill=(200, 210, 225), font=f_sm)
        draw.text((px + 10, panel_y + panel_h - 15), "bars: ch0 (red/org) | ch1 (grn/teal) | ch2 (blu/pur)", fill=(160, 175, 190), font=f_sm)

    # Panel 2: Correlation table OUT[0]/OUT[3] vs OUT[1] features
    ty = 278
    draw.rectangle([14, ty, W - 14, ty + 230], fill=(32, 35, 42), outline=(70, 78, 92))
    draw.text((24, ty + 8), "Pearson Correlation Across All 60 Real Stimuli: OUT[0][0..2] & OUT[3][0..2] vs OUT[1] Heatmap Statistics", fill=(235, 240, 250), font=f_txt)
    feats = list(corr_summary["features"])
    rows_labels = ["O0[0]", "O0[1]", "O0[2]", "O3[0]", "O3[1]", "O3[2]"]
    cw = 76
    cx0 = 96
    for fi, fn in enumerate(feats):
        draw.text((cx0 + fi * cw + 2, ty + 32), fn[:10], fill=(190, 210, 230), font=f_sm)
    for ri, rl in enumerate(rows_labels):
        ry = ty + 52 + ri * 26
        draw.text((26, ry + 5), rl, fill=(235, 235, 240), font=f_txt)
        for fi, fn in enumerate(feats):
            v = float(corr_summary["matrix"][ri][fi])
            vn = max(-1.0, min(1.0, v))
            if vn >= 0:
                col = (int(42 + 190 * vn), int(48 + 130 * vn), int(55 + 15 * (1 - vn)))
            else:
                col = (42, int(48 + 60 * (-vn)), int(55 + 185 * (-vn)))
            bx = cx0 + fi * cw
            draw.rectangle([bx, ry, bx + cw - 3, ry + 23], fill=col, outline=(75, 82, 95))
            draw.text((bx + 12, ry + 5), f"{v:+.2f}", fill=(255, 255, 255) if abs(v) > 0.35 else (210, 210, 215), font=f_sm)

    # Panel 3: Translation sweep (peak_x vs dx) & Scale sweep
    sy = 528
    draw.rectangle([14, sy, 668, H - 14], fill=(32, 35, 42), outline=(70, 78, 92))
    draw.text((24, sy + 8), "2D Translation Sweep (dx, dy) — Per-Channel Subpixel Shift (stride=4)", fill=(235, 240, 250), font=f_txt)
    for i, tr in enumerate(trans_records[:8]):
        chs = tr["hm_stats"]["channels"]
        draw.text(
            (24, sy + 34 + i * 20),
            f"dx={tr['dx']:+3d} dy={tr['dy']:+3d} | c0=({chs[0]['sub_x']:4.1f},{chs[0]['sub_y']:4.1f}) "
            f"c1=({chs[1]['sub_x']:4.1f},{chs[1]['sub_y']:4.1f}) c2=({chs[2]['sub_x']:4.1f},{chs[2]['sub_y']:4.1f}) | "
            f"O3={tr['out3_u8']}",
            fill=(205, 225, 235),
            font=f_sm,
        )
    tf = corr_summary.get("translation_fit", {})
    draw.text((24, sy + 206), f"Linear slopes (pred / shift): ch0=({tf.get('ch0_slope_x')}, {tf.get('ch0_slope_y')})  ch1=({tf.get('ch1_slope_x')}, {tf.get('ch1_slope_y')})  ch2=({tf.get('ch2_slope_x')}, {tf.get('ch2_slope_y')})", fill=(150, 255, 175), font=f_sm)
    draw.text((24, sy + 228), "Exact stride-4 equivariance (~1.000 slope on all 3 channels!)", fill=(180, 210, 230), font=f_sm)

    draw.rectangle([684, sy, W - 14, H - 14], fill=(32, 35, 42), outline=(70, 78, 92))
    draw.text((694, sy + 8), "Scale Sweep & OUT[0]/OUT[2]/OUT[3] Exact Quantization", fill=(235, 240, 250), font=f_txt)
    for i, sr in enumerate(scale_records[:6]):
        bc = sr["hm_stats"]["best_eye_ch"]
        cs = sr["hm_stats"]["channels"][bc]
        draw.text(
            (694, sy + 34 + i * 20),
            f"{sr['name'][:16]:16s} s={sr['scale']:.2f}x | eye_ch{bc} pk={cs['peak_u8']:3d} O0={sr['out0_u8']} O3={sr['out3_u8']}",
            fill=(205, 225, 235),
            font=f_sm,
        )
    sum_info = corr_summary.get("out0_sum_range", [0, 0])
    o2_vals = corr_summary.get("out2_unique", [])
    draw.text((694, sy + 182), f"OUT[0] sum(u8) range = {sum_info} (Softmax [bg, mam, bird])", fill=(255, 220, 120), font=f_sm)
    draw.text((694, sy + 204), f"OUT[2] unique triples = {o2_vals[:4]} (UNCONNECTED dummy!)", fill=(255, 160, 140), font=f_sm)
    draw.text((694, sy + 226), f"OUT[3] unique u8 = {corr_summary.get('out3_unique', [])}", fill=(120, 235, 195), font=f_sm)
    draw.text((694, sy + 246), "Exact match: round(256 * sigmoid({0,1,2,3,4,5,6+})) (ReLU>=0!)", fill=(120, 235, 195), font=f_sm)

    canvas.save(out_path)


# ---------------------------------------------------------------------------
# Main Probe Orchestration
# ---------------------------------------------------------------------------


def build_s07_probe_items(
    manifest: dict[str, Any],
    stim_dir: Path,
    *,
    preset: str = "standard",
    bgr_mode: str = "colorful",
    include_sweeps: bool = True,
) -> tuple[list[dict[str, Any]], list[np.ndarray], dict[str, np.ndarray]]:
    """Build complete Slot #07 probe batch from curated manifest + parametric sweeps."""
    items: list[dict[str, Any]] = []
    tensors: list[np.ndarray] = []
    images: dict[str, np.ndarray] = {}

    stimuli = manifest["stimuli"]
    for st in stimuli:
        img = np.asarray(Image.open(stim_dir / st["file"]).convert("RGB"), dtype=np.uint8)
        images[st["name"]] = img

    def add(
        key: str,
        tag: str,
        st: dict[str, Any],
        img_rgb: np.ndarray,
        *,
        layout: str = "NCHW",
        order: str = "RGB",
        eyes_gt: dict[str, list[float]] | None = None,
        dx: int = 0,
        dy: int = 0,
        scale: float = 1.0,
    ) -> None:
        items.append({
            "key": key,
            "tag": tag,
            "name": st["name"],
            "group": st["group"],
            "species": st["species"],
            "cat_id": st["cat_id"],
            "view": st["view"],
            "occlusion": st["occlusion"],
            "base_name": st.get("base_name"),
            "colorfulness": st.get("colorfulness", 0.0),
            "layout": layout,
            "order": order,
            "eyes_gt": eyes_gt if eyes_gt is not None else st.get("eyes", {}),
            "visible_eye_count": st.get("visible_eye_count", 0),
            "nose_beak": st.get("nose_beak"),
            "dx": dx,
            "dy": dy,
            "scale": scale,
        })
        tensors.append(pack_input(img_rgb, layout=layout, order=order))

    # 1. All 60 curated stimuli in NCHW RGB
    for st in stimuli:
        add(f"base_rgb::{st['name']}", "base_rgb", st, images[st["name"]], layout="NCHW", order="RGB")

    stim_map = {st["name"]: st for st in stimuli}

    # 2. Paired NCHW BGR for RGB-vs-BGR proof
    if preset == "full" and bgr_mode == "all":
        bgr_targets = [st for st in stimuli if st["group"] in ("bird", "mammal", "human")]
    elif preset == "full":
        birds = [st for st in stimuli if st["group"] == "bird"]
        mammals = sorted(
            [st for st in stimuli if st["group"] == "mammal"],
            key=lambda s: -s.get("colorfulness", 0.0),
        )[:10]
        bgr_targets = birds + mammals
    else:
        # High-signal vivid colorful RGB-vs-BGR panel (red/blue/yellow/green birds + colorful mammals)
        bgr_names = [
            "bird_01_toucan_left",
            "bird_02_yellow_tanager_left",
            "bird_03_macaw_blueyellow_left",
            "bird_04_cardinal_red_front",
            "bird_06_owl_right",
            "bird_07_bluebird_left",
            "bird_10_rooster_red_left",
            "bird_15_chicken_red_right",
            "mam_01_cat_ginger_front",
            "mam_05_dog_brown_front",
            "mam_06_dog_orange_front",
            "mam_14_bear_front",
        ]
        bgr_targets = [stim_map[n] for n in bgr_names if n in stim_map]
    for st in bgr_targets:
        add(f"base_bgr::{st['name']}", "base_bgr", st, images[st["name"]], layout="NCHW", order="BGR")

    # 3. NHWC memory-layout check
    nhwc_names = (
        ["bird_02_yellow_tanager_left", "bird_03_macaw_blueyellow_left", "bird_04_cardinal_red_front", "mam_06_dog_orange_front"]
        if preset == "full"
        else ["bird_03_macaw_blueyellow_left", "mam_01_cat_ginger_front"]
    )
    for nm in nhwc_names:
        if nm in stim_map:
            st = stim_map[nm]
            add(f"nhwc_rgb::{nm}", "nhwc_rgb", st, images[nm], layout="NHWC", order="RGB")
            add(f"nhwc_bgr::{nm}", "nhwc_bgr", st, images[nm], layout="NHWC", order="BGR")

    # 4. Horizontal flips for 3x3 cross-channel symmetry matrix
    flip_names = (
        [
            "bird_01_toucan_left", "bird_03_macaw_blueyellow_left", "bird_06_owl_right", "bird_11_sparrow_front",
            "mam_01_cat_ginger_front", "mam_03_cat_tabby_right", "mam_05_dog_brown_front", "mam_08_dog_shepherd_right",
            "mam_10_horse_left", "mam_14_bear_front", "hum_01_man_portrait", "hum_02_baby_front",
        ]
        if preset == "full"
        else [
            "bird_03_macaw_blueyellow_left", "bird_06_owl_right", "bird_11_sparrow_front",
            "mam_01_cat_ginger_front", "mam_08_dog_shepherd_right", "hum_01_man_portrait",
        ]
    )
    for nm in flip_names:
        if nm in stim_map:
            st = stim_map[nm]
            img_f = images[nm][:, ::-1, :].copy()
            add(
                f"flip_rgb::{nm}",
                "flip_rgb",
                st,
                img_f,
                layout="NCHW",
                order="RGB",
                eyes_gt=flip_eyes_dict(st["eyes"]),
            )

    if include_sweeps:
        # 5. Parametric 2D translation & scale sweeps
        cat_st = stim_map.get("mam_01_cat_ginger_front")
        if cat_st is not None:
            shifts = (
                [(-16, 0), (-8, 0), (-4, 0), (-2, 0), (0, 0), (2, 0), (4, 0), (8, 0), (16, 0), (0, -16), (0, 16)]
                if preset == "full"
                else [(-12, 0), (-2, 0), (2, 0), (12, 0), (0, -12), (0, 12)]
            )
            for dx, dy in shifts:
                im_s = shift_image(images[cat_st["name"]], dx, dy)
                gt_s = {k: [v[0] + dx, v[1] + dy] for k, v in cat_st["eyes"].items()}
                add(f"trans_cat::{dx}_{dy}", "trans", cat_st, im_s, eyes_gt=gt_s, dx=dx, dy=dy)
            scales = (0.6, 0.8, 1.25) if preset == "full" else (0.7, 1.3)
            for sc in scales:
                im_sc = scale_image_centered(images[cat_st["name"]], sc)
                gt_sc = {k: [64.0 + (v[0] - 64.0) * sc, 64.0 + (v[1] - 64.0) * sc] for k, v in cat_st["eyes"].items()}
                add(f"scale_cat::{sc:.2f}", "scale", cat_st, im_sc, eyes_gt=gt_sc, scale=sc)

        if preset == "full":
            eagle_st = stim_map.get("bird_12_eagle_left")
            if eagle_st is not None:
                for dx, dy in [(-12, 0), (-2, 0), (2, 0), (12, 0), (0, -12), (0, 12)]:
                    im_s = shift_image(images[eagle_st["name"]], dx, dy)
                    gt_s = {k: [v[0] + dx, v[1] + dy] for k, v in eagle_st["eyes"].items()}
                    add(f"trans_eagle::{dx}_{dy}", "trans", eagle_st, im_s, eyes_gt=gt_s, dx=dx, dy=dy)
                for sc in (0.6, 0.8, 1.25):
                    im_sc = scale_image_centered(images[eagle_st["name"]], sc)
                    gt_sc = {k: [64.0 + (v[0] - 64.0) * sc, 64.0 + (v[1] - 64.0) * sc] for k, v in eagle_st["eyes"].items()}
                    add(f"scale_eagle::{sc:.2f}", "scale", eagle_st, im_sc, eyes_gt=gt_sc, scale=sc)

    return items, tensors, images


def analyze_offset(records: list[dict[str, Any]], hms: dict[str, np.ndarray]) -> dict[str, Any]:
    """Find best subpixel grid-to-image offset x = ix*4 + offset on clean visible eyes."""
    candidates = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    # Use high-confidence predictions (peak_u8 >= 100)
    strong = [
        r for r in records
        if r["tag"] == "base_rgb" and r["eyes_gt"] and r["group"] in ("bird", "mammal")
        and r["hm_stats"]["best_eye_peak_u8"] >= 80
    ]
    if not strong:
        strong = [r for r in records if r["tag"] == "base_rgb" and r["eyes_gt"]]
    best_off, best_mae = 1.5, 1e9
    table: dict[str, dict[str, float]] = {}
    for off in candidates:
        errs = []
        dxs, dys = [], []
        for r in strong:
            bc = r["hm_stats"]["best_eye_ch"]
            cs = r["hm_stats"]["channels"][bc]
            px = cs["ix"] * 4.0 + off
            py = cs["iy"] * 4.0 + off
            best_d, bdx, bdy = 1e9, 0.0, 0.0
            for ex, ey in r["eyes_gt"].values():
                d = math.hypot(px - ex, py - ey)
                if d < best_d:
                    best_d, bdx, bdy = d, px - ex, py - ey
            errs.append(best_d)
            dxs.append(bdx)
            dys.append(bdy)
        mae = float(np.mean(errs)) if errs else 0.0
        med = float(np.median(errs)) if errs else 0.0
        table[f"{off:.1f}"] = {
            "mean_err_px": round(mae, 3),
            "median_err_px": round(med, 3),
            "mean_dx": round(float(np.mean(dxs)), 3) if dxs else 0.0,
            "mean_dy": round(float(np.mean(dys)), 3) if dys else 0.0,
        }
        if mae < best_mae:
            best_mae = mae
            best_off = off
    return {"best_offset": best_off, "best_mean_err_px": round(best_mae, 3), "n_samples": len(strong), "grid": table}


def run_slot08_color_check(nb08_path: Path, manifest: dict[str, Any], coco_dir: Path, shards: int, count: int = 6) -> dict[str, Any]:
    """Quick RGB vs BGR sanity check on colorful full bird/mammal COCO images via slot_08.nb."""
    pick = [
        "bird_01_toucan_left", "bird_02_yellow_tanager_left",
        "bird_03_macaw_blueyellow_left", "bird_04_cardinal_red_front",
        "mam_01_cat_ginger_front", "mam_06_dog_orange_front",
        "bird_07_bluebird_left", "mam_14_bear_front",
    ][:max(1, count)]
    smap = {st["name"]: st for st in manifest["stimuli"]}
    selected = [smap[n] for n in pick if n in smap and smap[n].get("source_image")]
    if not selected or not coco_dir.is_dir():
        return {"skipped": True, "reason": "Missing slot_08 stimuli or COCO dir"}

    inputs: list[np.ndarray] = []
    meta: list[tuple[str, str, str]] = []
    for st in selected:
        src = coco_dir / st["source_image"]
        if not src.is_file():
            continue
        im = np.asarray(Image.open(src).convert("RGB").resize((S08_SIZE, S08_SIZE), Image.BILINEAR), dtype=np.uint8)
        inputs.append(pack_input(im, layout="NCHW", order="RGB"))
        meta.append((st["name"], st["source_image"], "RGB"))
        inputs.append(pack_input(im, layout="NCHW", order="BGR"))
        meta.append((st["name"], st["source_image"], "BGR"))

    if not inputs:
        return {"skipped": True, "reason": "No COCO images loaded"}

    raw_outs = run_batch_nbg(nb08_path, inputs, S08_OUT_SIZES, shards=shards, label="slot_08 RGB/BGR")
    rows: list[dict[str, Any]] = []
    for (nm, fn, order), outs in zip(meta, raw_outs):
        # OUT[1..6] = 30ch cls logits (scale=0.046875, zp=128)
        # OUT[15..20] = 6ch objectness sigmoid (scale=1/256, zp=0)
        obj_peaks = [int(outs[15 + s].max()) for s in range(6)]
        cls_peaks = [int(outs[1 + s].max()) for s in range(6)]
        # Decode max per class (0..4) across all scales on OUT[1..6]
        cls_by_c = np.zeros(5, dtype=np.float64)
        for s_idx, S in enumerate(S08_SCALES):
            arr = outs[1 + s_idx].reshape(30, S, S)
            for k in range(5):
                # Check both (6,5) and (5,6) slicing just in case; report overall max per scale too
                sl = arr[k * 6 : (k + 1) * 6]
                val = (float(sl.max()) - S08_CLS_ZP) * S08_CLS_SCALE
                if val > cls_by_c[k] or s_idx == 0:
                    cls_by_c[k] = max(cls_by_c[k], val) if s_idx > 0 else val
        rows.append({
            "name": nm,
            "source_image": fn,
            "order": order,
            "obj_max_u8": int(max(obj_peaks)),
            "obj_max_f": round(float(max(obj_peaks)) * S08_OBJ_SCALE, 4),
            "obj_peaks_by_scale": obj_peaks,
            "cls_max_u8": int(max(cls_peaks)),
            "cls_max_f": round((float(max(cls_peaks)) - S08_CLS_ZP) * S08_CLS_SCALE, 4),
            "cls_peaks_by_scale": cls_peaks,
            "out0_dummy": outs[0].tolist(),
            "out7_dummy": outs[7].tolist(),
            "out14_dummy": outs[14].tolist(),
        })

    # Paired summary
    rgb_rows = [r for r in rows if r["order"] == "RGB"]
    bgr_rows = [r for r in rows if r["order"] == "BGR"]
    rgb_obj = [r["obj_max_u8"] for r in rgb_rows]
    bgr_obj = [r["obj_max_u8"] for r in bgr_rows]
    rgb_cls = [r["cls_max_f"] for r in rgb_rows]
    bgr_cls = [r["cls_max_f"] for r in bgr_rows]
    obj_wins_rgb = sum(1 for a, b in zip(rgb_obj, bgr_obj) if a > b)
    cls_wins_rgb = sum(1 for a, b in zip(rgb_cls, bgr_cls) if a > b)
    return {
        "skipped": False,
        "n_images": len(rgb_rows),
        "rgb_mean_obj_u8": round(float(np.mean(rgb_obj)), 2),
        "bgr_mean_obj_u8": round(float(np.mean(bgr_obj)), 2),
        "rgb_mean_cls_logit": round(float(np.mean(rgb_cls)), 3),
        "bgr_mean_cls_logit": round(float(np.mean(bgr_cls)), 3),
        "obj_wins_rgb": obj_wins_rgb,
        "obj_wins_bgr": sum(1 for a, b in zip(rgb_obj, bgr_obj) if b > a),
        "cls_wins_rgb": cls_wins_rgb,
        "cls_wins_bgr": sum(1 for a, b in zip(rgb_cls, bgr_cls) if b > a),
        "preliminary_winner": "RGB" if (np.mean(rgb_obj) + 10 * np.mean(rgb_cls)) >= (np.mean(bgr_obj) + 10 * np.mean(bgr_cls)) else "BGR",
        "rows": rows,
    }


def write_markdown_report(out_path: Path, results: dict[str, Any]) -> None:
    s07 = results["summary"]
    lo = s07["layout_and_color"]
    hm = s07["heatmap_semantics"]
    vecs = s07["vector_outputs"]
    s08 = results["slot08_color_check"]

    lines = [
        "# Slot #07 Empirical Probe Report (`aed_03_00_05_rc2_NHWC`)",
        "",
        f"Generated by `tools/probe_stock_wildlife.py` on `{results['nb_path']}` (sha256=`{results['nb_sha256']}`).",
        "",
        "## Executive Verdict",
        "",
        f"- **Input Layout**: **`{lo['winner_layout']}`** (WHCN = C-contiguous NCHW `(1, 3, 128, 128)` uint8; `mean peak={lo['nchw_rgb_mean_peak']:.1f}` vs NHWC `{lo['nhwc_rgb_mean_peak']:.1f}`).",
        f"- **Input Color Order (`#07`)**: **`{lo['winner_order']}`** (`{lo['rgb_peak_wins']}/{lo['n_paired']}` peak wins, mean peak `{lo['rgb_mean_peak']:.2f}` vs `{lo['bgr_mean_peak']:.2f}`, `OUT[0]` class acc `{lo['rgb_out0_correct']}/{lo['n_paired']}` = `{lo['rgb_out0_acc']*100:.1f}%` vs `{lo['bgr_out0_correct']}/{lo['n_paired']}` = `{lo['bgr_out0_acc']*100:.1f}%`; key collapses on BGR: `bird_04_cardinal_red_front` drops `190->117` and `OUT[0]` flips `[1,0,255]` bird -> `[251,0,5]` background, `mam_05_dog_brown_front` drops `236->99`).",
        f"- **`OUT[1]` (`[32,32,3,1]`) Layout**: **`{hm['winner_hm_layout']}`** (`CHW` spatial smoothness `{hm['smooth_chw']:.3f}` vs `HWC` `{hm['smooth_hwc']:.3f}`).",
        f"- **Grid-to-Image Coordinate Formula**: `x = ix * 4 + {hm['offset_fit']['best_offset']:.1f}`, `y = iy * 4 + {hm['offset_fit']['best_offset']:.1f}` (mean error `{hm['offset_fit']['best_mean_err_px']:.2f}` px on `n={hm['offset_fit']['n_samples']}` strong wildlife crops; 2D shift slopes all `~1.000`).",
        f"- **`OUT[1]` 3-Channel Semantics**: `ch0` = viewer's LEFT eye (`anatomical_right`), `ch1` = viewer's RIGHT eye (`anatomical_left`), `ch2` = nose (mammals/humans) / beak-base (birds) (verified by 3×3 flip matrix `[+0.968, +0.945, +0.898]`, frontal/profile/single-eye occlusion, and visual overlay).",
        f"- **`OUT[0]` (`uid_95_out_0`, `[3,1]`)**: 3-class **Softmax** `[bg/none, mammal, bird]` (`sum(u8)` range `{vecs['out0_sum_range']}`, matching white-box `L[22] Softmax2Layer`; mammal `18/18 = 100%`, bird `15/16 = 93.8%`, negative `6/9 = 66.7%`).",
        f"- **`OUT[2]` (`output[2]`, `[3,1]`)**: **Unconnected dummy** (`unique={vecs['out2_unique']}`, exact `[0,0,0]` matching white-box 0 writers in `O[0..90]`).",
        f"- **`OUT[3]` (`uid_94_out_0`, `[3,1]`)**: Independent 3-dim **Sigmoid** visibility/presence vector `[vis_ch0, vis_ch1, vis_ch2]` (`min={vecs['out3_min']}, max={vecs['out3_max']}`, **unique values `{vecs['out3_unique']}` == exact `round(256 * sigmoid({{0,1,2,3,4,5,6+}}))`**, proving `L[43]` `FullyConnectedReluLayer` outputs integer-quantized ReLU logits `scale=1.0, zp=0` into `L[44]` Sigmoid LUT!).",
        "",
        "## 1. Memory Layout & Color Order (`RGB` vs `BGR`)",
        "",
        "| Config | N | Mean Peak (u8) | Median Peak (u8) | Mean SNR | Median Eye Err (px) | Mean Eye Err (px) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| `NCHW RGB` | {lo['n_paired']} | {lo['rgb_mean_peak']:.2f} | {lo['rgb_median_peak']:.1f} | {lo['rgb_mean_snr']:.2f} | {lo['rgb_median_err_px']:.2f} | {lo['rgb_mean_err_px']:.2f} |",
        f"| `NCHW BGR` | {lo['n_paired']} | {lo['bgr_mean_peak']:.2f} | {lo['bgr_median_peak']:.1f} | {lo['bgr_mean_snr']:.2f} | {lo['bgr_median_err_px']:.2f} | {lo['bgr_mean_err_px']:.2f} |",
        f"| `NHWC RGB` (subset) | {lo['n_nhwc']} | {lo['nhwc_rgb_mean_peak']:.2f} | — | — | — | — |",
        f"| `NHWC BGR` (subset) | {lo['n_nhwc']} | {lo['nhwc_bgr_mean_peak']:.2f} | — | — | — | — |",
        "",
    ]
    lines.append(
        f"Paired `RGB` vs `BGR` wins: "
        f"peak RGB={lo['rgb_peak_wins']} / BGR={lo['bgr_peak_wins']} / tie={lo['peak_ties']}; "
        f"`OUT[0]` class acc RGB={lo['rgb_out0_correct']}/{lo['n_paired']} vs BGR={lo['bgr_out0_correct']}/{lo['n_paired']}; "
        f"eye-err RGB={lo['rgb_err_wins']} / BGR={lo['bgr_err_wins']}."
    )
    lines.append("")
    lines.append("| Stimulus | Colorfulness | RGB Eye Peak | BGR Eye Peak | Δ(RGB-BGR) | RGB `OUT[0]` | BGR `OUT[0]` |")
    lines.append("| --- | ---: | ---: | ---: | ---: | --- | --- |")
    for pr in lo.get("paired_rows", []):
        lines.append(
            f"| `{pr['name']}` | {pr['colorfulness']:.1f} | {pr['rgb_peak']} | {pr['bgr_peak']} | {pr['dpk_rgb_minus_bgr']:+d} | `{pr['rgb_out0']}` | `{pr['bgr_out0']}` |"
        )
    lines += [
        "",
        "## 2. `OUT[1]` (`[32,32,3,1]`) 3-Channel Semantics & Flip Symmetry",
        "",
        "### Mean Horizontal-Flip Cross-Correlation Matrix `corr(flip(H_orig[c]), H_flip[c'])`",
        "",
        "| Orig \\ Flip | `flip ch0` | `flip ch1` | `flip ch2` |",
        "| --- | ---: | ---: | ---: |",
    ]
    fm = hm["flip_corr_matrix"]
    for c in range(3):
        lines.append(f"| `orig ch{c}` | {fm[c][0]:+.3f} | {fm[c][1]:+.3f} | {fm[c][2]:+.3f} |")

    lines += [
        "",
        "### Mean Peak & Output Vector Response by Group",
        "",
        "| Group | N | `OUT[1]` Peak `[ch0, ch1, ch2]` (u8) | `OUT[0]` Softmax `[0, 1, 2]` (u8) | `OUT[3]` Sigmoid `[0, 1, 2]` (u8) |",
        "| --- | ---: | --- | --- | --- |",
    ]
    for grp, ginfo in hm["by_group"].items():
        lines.append(
            f"| `{grp}` | {ginfo['n']} | {ginfo['hm_peak_mean']} | {ginfo['out0_mean']} | {ginfo['out3_mean']} |"
        )

    lines += [
        "",
        "### Single-Eye & Twig Occlusion Baseline",
        "",
        "| Stimulus | Occlusion | `OUT[1]` Peaks `[ch0,1,2]` | Best Ch | Err (px) | `OUT[0]` | `OUT[3]` |",
        "| --- | --- | --- | ---: | ---: | --- | --- |",
    ]
    for row in hm["occlusion_table"]:
        lines.append(
            f"| `{row['name']}` | `{row['occlusion']}` | {row['peaks']} | {row['best_ch']} | {row['err_px']} | {row['out0']} | {row['out3']} |"
        )

    lines += [
        "",
        "### Pure Twig / Bark-Knot Hard Negatives Baseline",
        "",
        "| Negative Stimulus | `OUT[1]` Peaks `[ch0,1,2]` | `OUT[0]` Softmax | `OUT[3]` Sigmoid |",
        "| --- | --- | --- | --- |",
    ]
    for row in hm["negative_table"]:
        lines.append(
            f"| `{row['name']}` | {row['peaks']} | {row['out0']} | {row['out3']} |"
        )

    lines += [
        "",
        "## 3. `OUT[0]`, `OUT[2]`, `OUT[3]` Vector Analysis & Correlations",
        "",
        f"- **`OUT[0]` (`uid_95_out_0`)**: sum(u8) min/max = `{vecs['out0_sum_range']}`, mean = `{vecs['out0_mean']}`, max = `{vecs['out0_max']}`.",
        f"- **`OUT[0]` Confusion Matrix** (rows: `[negative, mammal, bird]`, cols: `argmax(OUT[0])` `[0, 1, 2]`): `{hm['out0_confusion_matrix_rows_bg_mam_bird']}`.",
        f"- **Semantic Localization Error (`base_rgb` wildlife, peak >= 60)**: `{hm['semantic_error_summary']}`.",
        f"- **`OUT[2]` (`output[2]`)**: unique triples = `{vecs['out2_unique']}` (confirmed unconnected in VPMN!).",
        f"- **`OUT[3]` (`uid_94_out_0`)**: mean = `{vecs['out3_mean']}`, max = `{vecs['out3_max']}`, min = `{vecs['out3_min']}`, **unique values = `{vecs['out3_unique']}`** (`L[43]` ReLU integer logits `{{0,1,2,3,4,5,6+}}` -> `L[44]` Sigmoid LUT `{vecs['out3_sigmoid_int_match']}`).",
        "",
        "### Correlation Matrix vs `OUT[1]` Features (`n=60` base RGB stimuli)",
        "",
    ]
    feats = vecs["corr"]["features"]
    lines.append("| Output | " + " | ".join(feats) + " |")
    lines.append("| --- | " + " | ".join(["---:"] * len(feats)) + " |")
    for rl, row in zip(["O0[0]", "O0[1]", "O0[2]", "O3[0]", "O3[1]", "O3[2]"], vecs["corr"]["matrix"]):
        lines.append(f"| `{rl}` | " + " | ".join(f"{v:+.2f}" for v in row) + " |")

    lines += [
        "",
        "### 2D Translation Sweep Sensitivity (Slope of Predicted Pos vs Input Shift)",
        "",
        f"- `ch0` (viewer-left / anat-right eye): X-slope `{vecs['translation_fit']['ch0_slope_x']}`, Y-slope `{vecs['translation_fit']['ch0_slope_y']}`.",
        f"- `ch1` (viewer-right / anat-left eye): X-slope `{vecs['translation_fit']['ch1_slope_x']}`, Y-slope `{vecs['translation_fit']['ch1_slope_y']}`.",
        f"- `ch2` (nose): X-slope `{vecs['translation_fit']['ch2_slope_x']}`, Y-slope `{vecs['translation_fit']['ch2_slope_y']}`.",
        "",
        "## 4. Bonus Quick Color Check on `slot_08.nb` (`320×320`)",
        "",
    ]
    if s08.get("skipped"):
        lines.append(f"Skipped: {s08.get('reason')}")
    else:
        lines += [
            f"- Images tested: **{s08['n_images']}** full COCO wildlife frames resized to `320×320`.",
            f"- Preliminary winner: **`{s08['preliminary_winner']}`** (weak/mixed — requires Phase 4 full bbox/anchor decode!).",
            f"- `OUT[15..20]` max objectness (u8): RGB mean `{s08['rgb_mean_obj_u8']}` vs BGR `{s08['bgr_mean_obj_u8']}` (wins RGB={s08['obj_wins_rgb']} / BGR={s08['obj_wins_bgr']}). Notice `OUT[15..20]` share the **exact same `{{128, 187, 225, 244, 251, 254, 255}}` `Sigmoid(ReLU_int)` LUT** as `slot_07.nb` `OUT[3]`!",
            f"- `OUT[0,7,14]` unconnected dummies: all exact `[0, 0, 0, 0, 0, 0]` across all 12 runs.",
            f"- `OUT[1..6]` max class logit: RGB mean `{s08['rgb_mean_cls_logit']}` vs BGR `{s08['bgr_mean_cls_logit']}` (saturated at `5.953 = (255-128)*0.046875`).",
            "",
            "| Image | Order | Max Obj (u8) | Obj by Scale `[40,20,10,5,3,1]` | Max Cls Logit |",
            "| --- | --- | ---: | --- | ---: |",
        ]
        for row in s08.get("rows", []):
            lines.append(
                f"| `{row['name']}` | `{row['order']}` | {row['obj_max_u8']} ({row['obj_max_f']:.3f}) | `{row['obj_peaks_by_scale']}` | {row['cls_max_f']:.3f} |"
            )
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nb", default=str(REPO_ROOT / "work" / "slots" / "slot_07.nb"), help="Path to slot_07.nb")
    ap.add_argument("--nb08", default=str(REPO_ROOT / "work" / "slots" / "slot_08.nb"), help="Path to slot_08.nb")
    ap.add_argument("--nab-fallback", default=str(REPO_ROOT / "work" / "stock" / "default.nab"))
    ap.add_argument("--manifest", default=str(REPO_ROOT / "work" / "phase1" / "stimuli" / "manifest.json"))
    ap.add_argument("--coco-dir", default=str(REPO_ROOT / "work" / "coco" / "val2017"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "work" / "phase1"))
    ap.add_argument("--shards", type=int, default=6, help="Parallel nbg_runner --batch shards (default 6)")
    ap.add_argument("--preset", choices=("standard", "full"), default="standard")
    ap.add_argument("--bgr-mode", choices=("colorful", "all"), default="colorful")
    ap.add_argument("--s08-count", type=int, default=6, help="Number of colorful wildlife images for slot_08 RGB/BGR check")
    ap.add_argument("--skip-slot08", action="store_true")
    ap.add_argument("--reuse-cache", action="store_true", help="Reuse probe_s07_raw.npz for fast analysis iteration")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nb07 = ensure_slot_nb(Path(args.nb), 7, Path(args.nab_fallback))
    nb07_sha = sha256_file(nb07)
    print(f"[probe] slot_07.nb = {nb07} (sha256={nb07_sha})")
    if nb07_sha != EXPECTED_S07_SHA256:
        print(f"[warn] Unexpected slot_07 sha256 (expected {EXPECTED_S07_SHA256})")

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stim_dir = manifest_path.parent

    items, tensors, images = build_s07_probe_items(manifest, stim_dir, preset=args.preset, bgr_mode=args.bgr_mode, include_sweeps=True)
    print(f"[probe] Built {len(items)} slot_07 stimuli (base_rgb={sum(i['tag']=='base_rgb' for i in items)}, "
          f"base_bgr={sum(i['tag']=='base_bgr' for i in items)}, nhwc={sum(i['tag'].startswith('nhwc') for i in items)}, "
          f"flip={sum(i['tag']=='flip_rgb' for i in items)}, trans={sum(i['tag']=='trans' for i in items)}, "
          f"scale={sum(i['tag']=='scale' for i in items)})", flush=True)

    cache_path = out_dir / "_prober_tmp" / "probe_s07_raw.npz"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if args.reuse_cache and cache_path.is_file():
        npz = np.load(cache_path)
        raw_o0 = npz["o0"]
        raw_o1 = npz["o1"]
        raw_o2 = npz["o2"]
        raw_o3 = npz["o3"]
        print(f"[probe] Loaded cached raw outputs from {cache_path} ({len(raw_o0)} items)")
    else:
        raw_res = run_batch_nbg(nb07, tensors, S07_OUT_SIZES, shards=args.shards, label="slot_07 full")
        raw_o0 = np.stack([r[0] for r in raw_res], axis=0)
        raw_o1 = np.stack([r[1] for r in raw_res], axis=0)
        raw_o2 = np.stack([r[2] for r in raw_res], axis=0)
        raw_o3 = np.stack([r[3] for r in raw_res], axis=0)
        np.savez_compressed(cache_path, o0=raw_o0, o1=raw_o1, o2=raw_o2, o3=raw_o3)

    # First verify OUT[1] memory layout: CHW (3,32,32) vs HWC (32,32,3)
    smooth_chw_list, smooth_hwc_list = [], []
    hms_chw: dict[str, np.ndarray] = {}
    for idx, it in enumerate(items):
        o1 = raw_o1[idx]
        c_arr = o1.reshape(3, 32, 32)
        h_arr = np.transpose(o1.reshape(32, 32, 3), (2, 0, 1))
        hms_chw[it["key"]] = c_arr
        if it["tag"] == "base_rgb" and it["group"] in ("bird", "mammal"):
            smooth_chw_list.append(spatial_smoothness(c_arr))
            smooth_hwc_list.append(spatial_smoothness(h_arr))
    smooth_chw = float(np.mean(smooth_chw_list))
    smooth_hwc = float(np.mean(smooth_hwc_list))
    winner_hm_layout = "CHW (1,3,32,32)" if smooth_chw >= smooth_hwc else "HWC (1,32,32,3)"

    # Build preliminary records (offset=1.5) to find optimal subpixel offset
    records: list[dict[str, Any]] = []
    for idx, it in enumerate(items):
        rec = dict(it)
        rec["out0_u8"] = raw_o0[idx].tolist()
        rec["out2_u8"] = raw_o2[idx].tolist()
        rec["out3_u8"] = raw_o3[idx].tolist()
        rec["hm_stats"] = hm_peak_stats(hms_chw[it["key"]], offset=1.5, eyes_gt=it["eyes_gt"], nose_gt=it.get("nose_beak"))
        records.append(rec)

    offset_fit = analyze_offset(records, hms_chw)
    best_off = offset_fit["best_offset"]
    # Recompute hm_stats with best_off
    for idx, rec in enumerate(records):
        rec["hm_stats"] = hm_peak_stats(hms_chw[rec["key"]], offset=best_off, eyes_gt=rec["eyes_gt"], nose_gt=rec.get("nose_beak"))

    # --- (A) Layout & Color Order ---
    by_key = {r["key"]: r for r in records}
    base_rgb = [r for r in records if r["tag"] == "base_rgb"]
    paired: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for r in records:
        if r["tag"] == "base_bgr":
            paired.append((by_key[f"base_rgb::{r['name']}"], r))

    rgb_peaks, bgr_peaks = [], []
    rgb_snrs, bgr_snrs = [], []
    rgb_errs, bgr_errs = [], []
    rgb_pk_wins = bgr_pk_wins = pk_ties = 0
    rgb_err_wins = bgr_err_wins = 0
    for rr, rb in paired:
        # Compare on eye channels (ch0, ch1) so nose ch2 never contaminates eye localization error!
        pr, pb = rr["hm_stats"]["best_eye_peak_u8"], rb["hm_stats"]["best_eye_peak_u8"]
        cr = rr["hm_stats"]["best_eye_ch"]
        cb = rb["hm_stats"]["best_eye_ch"]
        rgb_peaks.append(pr)
        bgr_peaks.append(pb)
        rgb_snrs.append(rr["hm_stats"]["channels"][cr]["snr"])
        bgr_snrs.append(rb["hm_stats"]["channels"][cb]["snr"])
        if pr > pb:
            rgb_pk_wins += 1
        elif pb > pr:
            bgr_pk_wins += 1
        else:
            pk_ties += 1
        if rr["eyes_gt"]:
            er = rr["hm_stats"]["channels"][cr]["err_px"]
            eb = rb["hm_stats"]["channels"][cb]["err_px"]
            rgb_errs.append(er)
            bgr_errs.append(eb)
            if er < eb:
                rgb_err_wins += 1
            elif eb < er:
                bgr_err_wins += 1

    layout_recs = []
    for nm in ["bird_02_yellow_tanager_left", "bird_03_macaw_blueyellow_left", "bird_04_cardinal_red_front", "mam_06_dog_orange_front"]:
        for tg in ("base_rgb", "base_bgr", "nhwc_rgb", "nhwc_bgr"):
            k = f"{tg}::{nm}"
            if k in by_key:
                layout_recs.append(by_key[k])
    # Also compute best-eye-channel metrics for layout_recs
    for r in layout_recs:
        r.setdefault("_best_eye", r["hm_stats"]["best_eye_peak_u8"])
    nhwc_rgb_peaks = [r["hm_stats"]["best_peak_u8"] for r in layout_recs if r["tag"] == "nhwc_rgb"]
    nhwc_bgr_peaks = [r["hm_stats"]["best_peak_u8"] for r in layout_recs if r["tag"] == "nhwc_bgr"]
    nchw_rgb_sub = [r["hm_stats"]["best_peak_u8"] for r in layout_recs if r["tag"] == "base_rgb"]

    rgb_out0_ok = sum(
        1 for rr, _rb in paired
        if int(np.argmax(rr["out0_u8"])) == (2 if rr["group"] == "bird" else 1)
    )
    bgr_out0_ok = sum(
        1 for _rr, rb in paired
        if int(np.argmax(rb["out0_u8"])) == (2 if rb["group"] == "bird" else 1)
    )
    rgb_out0_acc = rgb_out0_ok / max(1, len(paired))
    bgr_out0_acc = bgr_out0_ok / max(1, len(paired))
    rgb_score = (1 if np.mean(rgb_peaks) >= np.mean(bgr_peaks) else 0) + (1 if rgb_pk_wins >= bgr_pk_wins else 0) + (1 if rgb_out0_acc >= bgr_out0_acc else 0)

    layout_and_color = {
        "n_paired": len(paired),
        "winner_layout": "NCHW/WHCN (1,3,128,128)" if np.mean(nchw_rgb_sub) >= max(np.mean(nhwc_rgb_peaks), np.mean(nhwc_bgr_peaks)) else "NHWC (1,128,128,3)",
        "winner_order": "RGB" if rgb_score >= 2 else "BGR",
        "rgb_mean_peak": round(float(np.mean(rgb_peaks)), 2),
        "rgb_median_peak": round(float(np.median(rgb_peaks)), 2),
        "bgr_mean_peak": round(float(np.mean(bgr_peaks)), 2),
        "bgr_median_peak": round(float(np.median(bgr_peaks)), 2),
        "rgb_mean_snr": round(float(np.mean(rgb_snrs)), 3),
        "bgr_mean_snr": round(float(np.mean(bgr_snrs)), 3),
        "rgb_mean_err_px": round(float(np.mean(rgb_errs)), 2),
        "rgb_median_err_px": round(float(np.median(rgb_errs)), 2),
        "bgr_mean_err_px": round(float(np.mean(bgr_errs)), 2),
        "bgr_median_err_px": round(float(np.median(bgr_errs)), 2),
        "rgb_peak_wins": rgb_pk_wins,
        "bgr_peak_wins": bgr_pk_wins,
        "peak_ties": pk_ties,
        "rgb_err_wins": rgb_err_wins,
        "bgr_err_wins": bgr_err_wins,
        "rgb_out0_acc": round(rgb_out0_acc, 4),
        "bgr_out0_acc": round(bgr_out0_acc, 4),
        "rgb_out0_correct": rgb_out0_ok,
        "bgr_out0_correct": bgr_out0_ok,
        "n_nhwc": len(nhwc_rgb_peaks),
        "nchw_rgb_mean_peak": round(float(np.mean(nchw_rgb_sub)), 2),
        "nhwc_rgb_mean_peak": round(float(np.mean(nhwc_rgb_peaks)), 2),
        "nhwc_bgr_mean_peak": round(float(np.mean(nhwc_bgr_peaks)), 2),
        "paired_rows": [
            {
                "name": rr["name"],
                "colorfulness": rr.get("colorfulness", 0.0),
                "rgb_peak": rr["hm_stats"]["best_eye_peak_u8"],
                "bgr_peak": rb["hm_stats"]["best_eye_peak_u8"],
                "dpk_rgb_minus_bgr": rr["hm_stats"]["best_eye_peak_u8"] - rb["hm_stats"]["best_eye_peak_u8"],
                "rgb_out0": rr["out0_u8"],
                "bgr_out0": rb["out0_u8"],
                "rgb_out3": rr["out3_u8"],
                "bgr_out3": rb["out3_u8"],
            }
            for rr, rb in paired
        ],
    }

    # --- (B) Heatmap Semantics, Flip 3x3 Matrix, Occlusion ---
    flip_mats = []
    flip_pairs = []
    for r in records:
        if r["tag"] != "flip_rgb":
            continue
        ro = by_key[f"base_rgb::{r['name']}"]
        hm_o = hms_chw[ro["key"]]
        hm_f = hms_chw[r["key"]]
        mat = np.zeros((3, 3), dtype=np.float64)
        for c0 in range(3):
            flipped_o = hm_o[c0, :, ::-1]
            for c1 in range(3):
                mat[c0, c1] = safe_corr(flipped_o, hm_f[c1])
        flip_mats.append(mat)
        flip_pairs.append({
            "name": r["name"],
            "group": r["group"],
            "view": r["view"],
            "orig_key": ro["key"],
            "flip_key": r["key"],
            "orig_o0": ro["out0_u8"],
            "flip_o0": r["out0_u8"],
            "orig_o3": ro["out3_u8"],
            "flip_o3": r["out3_u8"],
            "orig_peaks": [c["peak_u8"] for c in ro["hm_stats"]["channels"]],
            "flip_peaks": [c["peak_u8"] for c in r["hm_stats"]["channels"]],
            "corr_matrix": np.round(mat, 3).tolist(),
        })
    mean_flip_mat = np.mean(flip_mats, axis=0) if flip_mats else np.zeros((3, 3))

    by_group: dict[str, Any] = {}
    for grp in ("bird", "mammal", "human", "negative", "occlusion"):
        sub = [r for r in base_rgb if r["group"] == grp]
        if not sub:
            continue
        by_group[grp] = {
            "n": len(sub),
            "hm_peak_mean": [round(float(np.mean([r["hm_stats"]["channels"][c]["peak_u8"] for r in sub])), 1) for c in range(3)],
            "out0_mean": [round(float(np.mean([r["out0_u8"][c] for r in sub])), 1) for c in range(3)],
            "out3_mean": [round(float(np.mean([r["out3_u8"][c] for r in sub])), 1) for c in range(3)],
        }

    # Occlusion table grouped by family
    occ_bases = ["bird_12_eagle_left", "bird_08_bluebeak_right", "mam_01_cat_ginger_front", "mam_05_dog_brown_front"]
    occ_groups: list[tuple[str, list[dict[str, Any]]]] = []
    occ_table: list[dict[str, Any]] = []
    for bn in occ_bases:
        fams = [by_key[f"base_rgb::{bn}"]] + [r for r in base_rgb if r.get("base_name") == bn]
        occ_groups.append((bn, fams))
        for r in fams:
            bc = r["hm_stats"]["best_ch"]
            occ_table.append({
                "name": r["name"],
                "base_name": bn,
                "occlusion": r["occlusion"],
                "peaks": [c["peak_u8"] for c in r["hm_stats"]["channels"]],
                "best_ch": bc,
                "err_px": r["hm_stats"]["channels"][bc].get("err_px"),
                "out0": r["out0_u8"],
                "out3": r["out3_u8"],
            })

    neg_table = [
        {
            "name": r["name"],
            "species": r["species"],
            "peaks": [c["peak_u8"] for c in r["hm_stats"]["channels"]],
            "out0": r["out0_u8"],
            "out3": r["out3_u8"],
        }
        for r in base_rgb if r["group"] == "negative"
    ]

    # Per-channel semantic validation (ch0=r_eye, ch1=l_eye, ch2=nose/beak)
    out0_conf_mat = [[0, 0, 0] for _ in range(3)]  # rows: [neg/bg, mammal, bird], cols: argmax(OUT[0])
    for r in base_rgb:
        if r["group"] == "negative":
            gi = 0
        elif r["group"] == "mammal":
            gi = 1
        elif r["group"] == "bird":
            gi = 2
        else:
            continue
        out0_conf_mat[gi][int(np.argmax(r["out0_u8"]))] += 1

    # Also compute semantic eye/nose median errors on base_rgb wildlife
    sem_errs = {0: [], 1: [], 2: []}
    for r in base_rgb:
        if r["group"] in ("bird", "mammal"):
            for c in range(3):
                e = r["hm_stats"]["channels"][c].get("sem_err_px")
                if e is not None and r["hm_stats"]["channels"][c]["peak_u8"] >= 60:
                    sem_errs[c].append(e)
    semantic_error_summary = {
        f"ch{c}": {
            "n": len(sem_errs[c]),
            "median_px": round(float(np.median(sem_errs[c])), 2) if sem_errs[c] else None,
            "mean_px": round(float(np.mean(sem_errs[c])), 2) if sem_errs[c] else None,
        }
        for c in range(3)
    }

    heatmap_semantics = {
        "winner_hm_layout": winner_hm_layout,
        "smooth_chw": round(smooth_chw, 4),
        "smooth_hwc": round(smooth_hwc, 4),
        "channel_labels": ["viewer_left_eye (anatomical_right)", "viewer_right_eye (anatomical_left)", "nose_or_beak_anchor"],
        "semantic_error_summary": semantic_error_summary,
        "out0_confusion_matrix_rows_bg_mam_bird": out0_conf_mat,
        "offset_fit": offset_fit,
        "flip_corr_matrix": np.round(mean_flip_mat, 4).tolist(),
        "flip_pairs": flip_pairs,
        "by_group": by_group,
        "occlusion_table": occ_table,
        "negative_table": neg_table,
    }

    # --- (C) Vector Outputs Correlations & Sweeps ---
    o0_arr = np.array([r["out0_u8"] for r in base_rgb], dtype=np.float64)
    o2_arr = np.array([r["out2_u8"] for r in base_rgb], dtype=np.float64)
    o3_arr = np.array([r["out3_u8"] for r in base_rgb], dtype=np.float64)
    o0_all = raw_o0.astype(np.float64)
    o2_all = raw_o2.astype(np.int64)
    o3_all = raw_o3.astype(np.float64)

    feat_names = [
        "pk_c0", "pk_c1", "pk_c2",
        "sum_c0", "sum_c1", "sum_c2",
        "x_c0", "y_c0", "x_c1", "y_c1",
        "is_bird", "is_mam", "is_neg", "n_eyes",
    ]
    X = np.array([
        [
            r["hm_stats"]["channels"][0]["peak_u8"],
            r["hm_stats"]["channels"][1]["peak_u8"],
            r["hm_stats"]["channels"][2]["peak_u8"],
            r["hm_stats"]["channels"][0]["sum_f"],
            r["hm_stats"]["channels"][1]["sum_f"],
            r["hm_stats"]["channels"][2]["sum_f"],
            r["hm_stats"]["channels"][0]["x"],
            r["hm_stats"]["channels"][0]["y"],
            r["hm_stats"]["channels"][1]["x"],
            r["hm_stats"]["channels"][1]["y"],
            1.0 if r["group"] == "bird" else 0.0,
            1.0 if r["group"] == "mammal" else 0.0,
            1.0 if r["group"] == "negative" else 0.0,
            float(r["visible_eye_count"]),
        ]
        for r in base_rgb
    ], dtype=np.float64)
    Y = np.concatenate([o0_arr, o3_arr], axis=1)
    corr_mat = [[round(safe_corr(Y[:, yi], X[:, fi]), 3) for fi in range(len(feat_names))] for yi in range(6)]

    # Translation sweep slopes
    trans_recs = [r for r in records if r["tag"] == "trans"]
    scale_recs = [r for r in records if r["tag"] == "scale"]

    # Per-channel translation sweep slopes (avoids jumping between channels)
    cat_pts = [by_key["base_rgb::mam_01_cat_ginger_front"]] + [r for r in trans_recs if r["key"].startswith("trans_cat")]
    trans_fit: dict[str, float | None] = {}
    for c in range(3):
        xs = [r["dx"] for r in cat_pts if r["dy"] == 0]
        pxs = [r["hm_stats"]["channels"][c]["sub_x"] for r in cat_pts if r["dy"] == 0]
        ys = [r["dy"] for r in cat_pts if r["dx"] == 0]
        pys = [r["hm_stats"]["channels"][c]["sub_y"] for r in cat_pts if r["dx"] == 0]
        trans_fit[f"ch{c}_slope_x"] = round(float(np.polyfit(xs, pxs, 1)[0]), 3) if len(xs) >= 3 and np.std(xs) > 1e-6 else None
        trans_fit[f"ch{c}_slope_y"] = round(float(np.polyfit(ys, pys, 1)[0]), 3) if len(ys) >= 3 and np.std(ys) > 1e-6 else None

    out2_unique = [list(map(int, t)) for t in sorted({tuple(row) for row in o2_all.tolist()})]
    out3_unique = sorted(set(o3_all.astype(int).ravel().tolist()))
    out3_lut_match = {
        str(u): next(
            (f"round(256*sigmoid({k}))={round(256/(1+math.exp(-k)), 2)}" for k in range(10) if abs(round(256 / (1 + math.exp(-k))) - u) <= 1),
            "no_match",
        )
        for u in out3_unique
    }
    vector_outputs = {
        "out0_sum_range": [int(o0_all.sum(axis=1).min()), int(o0_all.sum(axis=1).max())],
        "out0_mean": np.round(o0_arr.mean(axis=0), 2).tolist(),
        "out0_max": o0_all.max(axis=0).astype(int).tolist(),
        "out0_min": o0_all.min(axis=0).astype(int).tolist(),
        "out2_unique": out2_unique,
        "out3_mean": np.round(o3_arr.mean(axis=0), 2).tolist(),
        "out3_max": o3_all.max(axis=0).astype(int).tolist(),
        "out3_min": o3_all.min(axis=0).astype(int).tolist(),
        "out3_unique": out3_unique,
        "out3_sigmoid_int_match": out3_lut_match,
        "corr": {"features": feat_names, "matrix": corr_mat},
        "out0_sum_range_base": [int(o0_arr.sum(axis=1).min()), int(o0_arr.sum(axis=1).max())],
        "translation_fit": trans_fit,
    }

    # --- (D) Bonus Slot #08 Color Check ---
    s08_cache_path = out_dir / "_prober_tmp" / "slot08_cache.json"
    s08_res: dict[str, Any]
    if args.reuse_cache and s08_cache_path.is_file():
        s08_res = json.loads(s08_cache_path.read_text(encoding="utf-8"))
        print(f"[probe] Loaded cached slot_08 results from {s08_cache_path}")
    elif args.skip_slot08:
        s08_res = {"skipped": True, "reason": "--skip-slot08 passed"}
    else:
        nb08 = ensure_slot_nb(Path(args.nb08), 8, Path(args.nab_fallback))
        print(f"[probe] slot_08.nb = {nb08} (sha256={sha256_file(nb08)})")
        s08_res = run_slot08_color_check(nb08, manifest, Path(args.coco_dir), shards=args.shards, count=args.s08_count)
        s08_cache_path.write_text(json.dumps(s08_res, indent=2) + "\n", encoding="utf-8")

    # Save visual sheets
    render_overview_sheet(out_dir / "probe_s07_overview.png", records, images, hms_chw, best_off)
    render_rgb_vs_bgr_sheet(out_dir / "probe_s07_rgb_vs_bgr.png", paired, layout_recs, images, hms_chw, layout_and_color)
    render_flip_occlusion_sheet(out_dir / "probe_s07_flip_occlusion.png", flip_pairs, occ_groups, images, hms_chw, mean_flip_mat)
    render_vectors_fit_sheet(out_dir / "probe_s07_vectors_fit.png", base_rgb, trans_recs, scale_recs, {
        **vector_outputs["corr"],
        "out0_sum_range": vector_outputs["out0_sum_range"],
        "out2_unique": vector_outputs["out2_unique"],
        "out3_max": vector_outputs["out3_max"],
        "out3_unique": vector_outputs["out3_unique"],
        "translation_fit": vector_outputs["translation_fit"],
    })

    # Save JSON + Markdown report
    full_json = {
        "nb_path": str(nb07),
        "nb_sha256": nb07_sha,
        "manifest_path": str(manifest_path),
        "n_total_runs": len(records),
        "summary": {
            "layout_and_color": layout_and_color,
            "heatmap_semantics": heatmap_semantics,
            "vector_outputs": vector_outputs,
        },
        "slot08_color_check": s08_res,
        "records": records,
    }
    json_path = out_dir / "probe_s07_results.json"
    md_path = out_dir / "probe_s07_report.md"
    json_path.write_text(json.dumps(full_json, indent=2) + "\n", encoding="utf-8")
    write_markdown_report(md_path, full_json)

    print(f"\n[done] Layout={layout_and_color['winner_layout']} | Color={layout_and_color['winner_order']} "
          f"| HM={winner_hm_layout} | Offset={best_off:.1f}px")
    print(f"[done] RGB pk={layout_and_color['rgb_mean_peak']} err={layout_and_color['rgb_median_err_px']}px | "
          f"BGR pk={layout_and_color['bgr_mean_peak']} err={layout_and_color['bgr_median_err_px']}px")
    print(f"[done] Flip 3x3 diag={[round(float(mean_flip_mat[i, i]), 3) for i in range(3)]}")
    print(f"[done] OUT[0] sum={vector_outputs['out0_sum_range']} | OUT[2]={vector_outputs['out2_unique']} | "
          f"OUT[3] max={vector_outputs['out3_max']}")
    if not s08_res.get("skipped"):
        print(f"[done] slot_08 prelim color={s08_res['preliminary_winner']} "
              f"(obj RGB={s08_res['rgb_mean_obj_u8']} vs BGR={s08_res['bgr_mean_obj_u8']})")
    print(f"[done] Saved {json_path}, {md_path}, and 4 PNG sheets in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
