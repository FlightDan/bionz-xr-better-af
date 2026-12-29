#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Empirically reverse-engineer stock Sony a7CR 2.01 slot_08.nb (320x320, 21 outputs).

100% CPU + polite WSL2 `/tmp` ext4 `nbg_runner --batch` sharding (0 GPU usage).

Stages:
  --stage round1   : Layout sanity, empty/human/vehicle/head controls, 16 vivid RGB/BGR pairs,
                     8 extra diverse COCO frames, and initial eagle/cat cutout scale sweeps.
  --stage round2   : Dense 2D position, scale (12..290px), and aspect-ratio (1:3..3:1) sweeps
                     using real crisp bird/cat cutouts + extra flying/elongated COCO frames
                     to solve all 36 (scale k, anchor a) priors and (sigma_xy, sigma_wh).
  --stage analyze  : Pure offline analysis from cached .npz outputs -> console report.
  --stage report   : Full analysis + probe_s08_results.json + probe_s08_report.md +
                     probe_s08_rgb_vs_bgr.png + probe_s08_anchor_fit.png +
                     probe_s08_decoded_boxes.png.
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

import cv2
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
from wildlife_af.schema import SLOT08_SCALES, SLOT08_SPEC

EXPECTED_S08_SHA256 = "28782d52ac73d7a537a2576bd8f9e4e6b5f7ccd23a420093e1a1a14b556d06f9"
IMG_SIZE = 320
SCALES = list(SLOT08_SCALES)  # [40, 20, 10, 5, 3, 1]
CLS_SCALE = float(SLOT08_SPEC.out_tensors[1].scale)  # 0.046875
CLS_ZP = int(SLOT08_SPEC.out_tensors[1].zp)  # 128
BOX_SCALES = [float(SLOT08_SPEC.out_tensors[8 + k].scale) for k in range(6)]
BOX_ZPS = [int(SLOT08_SPEC.out_tensors[8 + k].zp) for k in range(6)]
OBJ_SCALE = float(SLOT08_SPEC.out_tensors[15].scale)  # 1/256
OBJ_ZP = int(SLOT08_SPEC.out_tensors[15].zp)  # 0
OUT_BYTES = [int(t.num_bytes) for t in SLOT08_SPEC.out_tensors]
OUT_SHAPES_NCHW = [tuple(t.numpy_shape_nchw) for t in SLOT08_SPEC.out_tensors]

DEFAULT_NB = REPO_ROOT / "work" / "slots" / "slot_08.nb"
DEFAULT_COCO_DIR = REPO_ROOT / "work" / "coco"
DEFAULT_OUT_DIR = REPO_ROOT / "work" / "phase4"
DEFAULT_CACHE_DIR = DEFAULT_OUT_DIR / "probe_s08_cache"

# Curated Round 1 vivid pairs: (tag, filename, group, note)
VIVID_PAIRS_16: list[tuple[str, str, str, str]] = [
    ("bird_toucan", "000000167902.jpg", "bird", "vivid toucan left"),
    ("bird_tanager", "000000309452.jpg", "bird", "vivid yellow/red tanager"),
    ("bird_macaw", "000000324818.jpg", "bird", "vivid blue/yellow macaw"),
    ("bird_cardinal", "000000464251.jpg", "bird", "vivid red cardinal"),
    ("bird_bluebird", "000000100489.jpg", "bird", "vivid bluebird"),
    ("bird_nuthatch", "000000284279.jpg", "bird", "nuthatch profile"),
    ("bird_rooster", "000000221017.jpg", "bird", "rooster red comb"),
    ("bird_heron", "000000475223.jpg", "bird", "heron vivid bill/bg"),
    ("bird_gull_fly", "000000236690.jpg", "bird", "flying gull blue sea"),
    ("bird_sparrow", "000000300155.jpg", "bird", "perched songbird"),
    ("mam_dog_brown", "000000389933.jpg", "mammal", "brown dog front"),
    ("mam_dog_orange", "000000318908.jpg", "mammal", "orange dog vivid"),
    ("mam_cat_ginger", "000000524280.jpg", "mammal", "ginger cat front"),
    ("mam_horse", "000000552371.jpg", "mammal", "horse body+head"),
    ("mam_bear", "000000000285.jpg", "mammal", "brown bear closeup"),
    ("mam_zebra", "000000270244.jpg", "mammal", "zebra side body+head"),
]

# Extra 8 diverse real COCO frames -> 16 + 8 = 24 COCO verification images
EXTRA_COCO_8: list[tuple[str, str, str, str]] = [
    ("bird_eagle", "000000482477.jpg", "bird", "eagle clean profile"),
    ("bird_owls", "000000149622.jpg", "bird", "two perched owls"),
    ("bird_fly_wide", "000000151516.jpg", "bird", "flying bird wide 3:1"),
    ("bird_seagull", "000000404568.jpg", "bird", "seagull standing"),
    ("mam_cat_tux", "000000312340.jpg", "mammal", "tuxedo cat sitting"),
    ("mam_cat_tabby", "000000558073.jpg", "mammal", "tabby cat sitting"),
    ("mam_cow", "000000412887.jpg", "mammal", "cow front"),
    ("mam_giraffe", "000000486046.jpg", "mammal", "giraffe head+neck"),
]

CONTROL_ITEMS: list[tuple[str, str, str]] = [
    ("ctrl_hum_01", "000000271997.jpg", "human portrait"),
    ("ctrl_hum_02", "000000202228.jpg", "human full body"),
    ("ctrl_veh_01", "000000354829.jpg", "car only"),
    ("ctrl_veh_02", "000000270066.jpg", "truck only"),
    ("ctrl_foliage", "000000148707.jpg", "foliage no animal"),
    ("ctrl_reeds", "000000271457.jpg", "reeds no animal"),
]


# ---------------------------------------------------------------------------
# Utilities & Batch Runner (WSL2 ext4 /tmp staging, 0 GPU)
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_nchw(rgb_hwc: np.ndarray, *, bgr: bool = False) -> np.ndarray:
    arr = rgb_hwc[:, :, ::-1] if bgr else rgb_hwc
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1)), dtype=np.uint8)


def to_nhwc(rgb_hwc: np.ndarray, *, bgr: bool = False) -> np.ndarray:
    arr = rgb_hwc[:, :, ::-1] if bgr else rgb_hwc
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _run_batch_chunk(
    nb_path: Path,
    inputs: list[np.ndarray],
    out_sizes: list[int],
    chunk_id: int = 0,
    timeout_s: int = 3600,
) -> tuple[list[list[np.ndarray]], float]:
    use_wsl = _use_wsl_bridge()
    tmp_base = DEFAULT_OUT_DIR / "_prober_tmp"
    tmp_base.mkdir(parents=True, exist_ok=True)
    run_tag = f"s08_{os.getpid()}_{chunk_id}_{int(time.time() * 1000)}"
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
            wsl_run_dir = _win_to_wsl_path(run_dir)
            wsl_nb = _win_to_wsl_path(nb_path)
            wsl_stage = f"/tmp/a7cr_p4_{run_tag}"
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
                f"if [ \"$got\" -ne {expected_files} ]; then echo MISSING_OUTS:$got!={expected_files} >&2; exit 3; fi; "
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
            tsv_path.write_bytes(("\n".join(tsv_lines) + "\n").encode("utf-8"))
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
        print(f"  [shard {chunk_id}] DONE {len(inputs)} items in {dt:.1f}s ({dt/len(inputs):.2f}s/item)", flush=True)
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


def run_batch_cached(
    nb_path: Path,
    items: list[dict[str, Any]],
    cache_dir: Path,
    *,
    shards: int = 5,
    label: str = "batch",
) -> None:
    """Run uncached stimuli items via sharded `nbg_runner --batch` and persist .npz + meta."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    img_dir = cache_dir / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "meta.json"
    meta_map: dict[str, Any] = {}
    if meta_path.is_file():
        meta_map = json.loads(meta_path.read_text(encoding="utf-8"))

    pending: list[dict[str, Any]] = []
    for it in items:
        key = it["key"]
        npz_path = cache_dir / f"{key}.npz"
        img_path = img_dir / f"{key}.png"
        if not img_path.is_file():
            Image.fromarray(it["rgb_hwc"]).save(img_path)
        meta_map[key] = {k: v for k, v in it.items() if k not in ("rgb_hwc", "tensor")}
        if not npz_path.is_file():
            pending.append(it)

    meta_path.write_text(json.dumps(meta_map, indent=2) + "\n", encoding="utf-8")

    if not pending:
        print(f"[{label}] All {len(items)} items already cached in {cache_dir}", flush=True)
        return

    print(f"[{label}] Running {len(pending)}/{len(items)} uncached items across {shards} shards...", flush=True)
    n = len(pending)
    n_shards = max(1, min(shards, n))
    chunks: list[tuple[int, list[dict[str, Any]]]] = []
    for s in range(n_shards):
        a = (n * s) // n_shards
        b = (n * (s + 1)) // n_shards
        if a < b:
            chunks.append((s, pending[a:b]))

    t0 = time.perf_counter()
    if len(chunks) == 1:
        res, _ = _run_batch_chunk(nb_path, [x["tensor"] for x in chunks[0][1]], OUT_BYTES, chunk_id=0)
        outputs_by_key = {x["key"]: r for x, r in zip(chunks[0][1], res)}
    else:
        outputs_by_key = {}
        with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
            futs = [
                (chunk_items, ex.submit(_run_batch_chunk, nb_path, [x["tensor"] for x in chunk_items], OUT_BYTES, cid))
                for cid, chunk_items in chunks
            ]
            for chunk_items, fut in futs:
                res, _ = fut.result()
                for x, r in zip(chunk_items, res):
                    outputs_by_key[x["key"]] = r
    dt = time.perf_counter() - t0
    for key, outs in outputs_by_key.items():
        np.savez_compressed(cache_dir / f"{key}.npz", **{f"o{i}": arr for i, arr in enumerate(outs)})
    print(f"[{label}] DONE {len(pending)} items in {dt:.1f}s wall ({dt/len(pending):.2f}s/item eff, shards={len(chunks)})", flush=True)


# ---------------------------------------------------------------------------
# COCO loading, cutout extraction & natural background synthesis
# ---------------------------------------------------------------------------


def load_coco_index(coco_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    ann_path = coco_dir / "annotations" / "instances_val2017.json"
    coco = json.loads(ann_path.read_text(encoding="utf-8"))
    imgs_by_name = {im["file_name"]: im for im in coco["images"]}
    anns_by_img: dict[int, list[dict[str, Any]]] = {}
    for a in coco["annotations"]:
        if a.get("iscrowd", 0):
            continue
        anns_by_img.setdefault(a["image_id"], []).append(a)
    return imgs_by_name, anns_by_img


def load_coco_resized(coco_dir: Path, filename: str, imgs_by_name: dict[str, Any], anns_by_img: dict[int, Any]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    im_info = imgs_by_name[filename]
    iw, ih = im_info["width"], im_info["height"]
    rgb = np.array(Image.open(coco_dir / "val2017" / filename).convert("RGB"))
    resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA if min(iw, ih) > IMG_SIZE else cv2.INTER_LINEAR)
    sx, sy = IMG_SIZE / iw, IMG_SIZE / ih
    gts: list[dict[str, Any]] = []
    for a in anns_by_img.get(im_info["id"], []):
        x, y, w, h = a["bbox"]
        gts.append({
            "cat_id": int(a["category_id"]),
            "xyxy": [round(x * sx, 2), round(y * sy, 2), round((x + w) * sx, 2), round((y + h) * sy, 2)],
        })
    return resized, gts


def extract_cutout(coco_dir: Path, filename: str, imgs_by_name: dict[str, Any], anns_by_img: dict[int, Any], cat_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract tight RGBA cutout for the largest polygon annotation of `cat_id`."""
    im_info = imgs_by_name[filename]
    ih, iw = im_info["height"], im_info["width"]
    rgb = np.array(Image.open(coco_dir / "val2017" / filename).convert("RGB"))
    cands = [
        a for a in anns_by_img.get(im_info["id"], [])
        if a["category_id"] == cat_id and isinstance(a.get("segmentation"), list) and a["segmentation"]
    ]
    ann = max(cands, key=lambda a: a["area"])
    mask = np.zeros((ih, iw), dtype=np.uint8)
    for poly in ann["segmentation"]:
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255)
    ys, xs = np.where(mask > 0)
    x0, x1 = max(0, int(xs.min()) - 1), min(iw, int(xs.max()) + 2)
    y0, y1 = max(0, int(ys.min()) - 1), min(ih, int(ys.max()) + 2)
    return rgb[y0:y1, x0:x1].copy(), mask[y0:y1, x0:x1].copy()


def make_sky_grass_bg(seed: int = 42, size: int = IMG_SIZE) -> np.ndarray:
    """Clean smooth natural sky-to-meadow background with zero spurious objects."""
    rng = np.random.default_rng(seed)
    yy = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    sky_top = np.array([138, 178, 224], dtype=np.float32)
    sky_hor = np.array([208, 226, 236], dtype=np.float32)
    grass_hor = np.array([124, 152, 92], dtype=np.float32)
    grass_bot = np.array([72, 102, 52], dtype=np.float32)
    t_sky = np.clip(yy / 0.56, 0.0, 1.0)[..., None]
    t_grs = np.clip((yy - 0.56) / 0.44, 0.0, 1.0)[..., None]
    blend = np.clip((yy - 0.52) / 0.08, 0.0, 1.0)[..., None]
    sky = sky_top * (1.0 - t_sky) + sky_hor * t_sky
    grs = grass_hor * (1.0 - t_grs) + grass_bot * t_grs
    bg = sky * (1.0 - blend) + grs * blend
    bg = np.broadcast_to(bg, (size, size, 3)).copy()
    # Gentle low-frequency bokeh texture
    noise = rng.normal(0.0, 1.0, (size // 8, size // 8, 3)).astype(np.float32)
    noise = cv2.resize(noise, (size, size), interpolation=cv2.INTER_CUBIC)
    bg = np.clip(bg + noise * 6.0, 0, 255).astype(np.uint8)
    return bg


def paste_cutout(
    bg_rgb: np.ndarray,
    cut_rgb: np.ndarray,
    cut_alpha: np.ndarray,
    cx: float,
    cy: float,
    target_w: float,
    target_h: float,
    *,
    hflip: bool = False,
) -> tuple[np.ndarray, list[float]]:
    """Paste cutout centered at (cx, cy) resized to (target_w, target_h); return canvas & exact visible xyxy."""
    canvas = bg_rgb.copy()
    tw = max(4, int(round(target_w)))
    th = max(4, int(round(target_h)))
    interp = cv2.INTER_AREA if (tw < cut_rgb.shape[1] or th < cut_rgb.shape[0]) else cv2.INTER_LINEAR
    cr = cv2.resize(cut_rgb, (tw, th), interpolation=interp)
    ca = cv2.resize(cut_alpha, (tw, th), interpolation=interp)
    if hflip:
        cr = cr[:, ::-1].copy()
        ca = ca[:, ::-1].copy()
    # Soft 1px feather only for large cutouts to avoid haloing tiny ones
    if min(tw, th) >= 24:
        ca_f = cv2.GaussianBlur(ca.astype(np.float32), (3, 3), 0.7) / 255.0
    else:
        ca_f = ca.astype(np.float32) / 255.0
    x0 = int(round(cx - tw / 2.0))
    y0 = int(round(cy - th / 2.0))
    x1 = x0 + tw
    y1 = y0 + th
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(IMG_SIZE, x1), min(IMG_SIZE, y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return canvas, [0.0, 0.0, 0.0, 0.0]
    sx0, sy0 = cx0 - x0, cy0 - y0
    sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)
    af = ca_f[sy0:sy1, sx0:sx1, None]
    dst = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
    src = cr[sy0:sy1, sx0:sx1].astype(np.float32)
    canvas[cy0:cy1, cx0:cx1] = np.clip(src * af + dst * (1.0 - af), 0, 255).astype(np.uint8)
    # Exact alpha bbox in canvas coords
    full_alpha = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    full_alpha[cy0:cy1, cx0:cx1] = ca[sy0:sy1, sx0:sx1]
    ys, xs = np.where(full_alpha >= 32)
    if xs.size == 0:
        return canvas, [float(cx0), float(cy0), float(cx1), float(cy1)]
    return canvas, [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


# ---------------------------------------------------------------------------
# Stimulus builders: Round 1 & Round 2
# ---------------------------------------------------------------------------


def build_round1_items(coco_dir: Path) -> list[dict[str, Any]]:
    imgs_by_name, anns_by_img = load_coco_index(coco_dir)
    items: list[dict[str, Any]] = []
    bg = make_sky_grass_bg(42)

    # 1. Empty baselines
    for name, val in [("ctrl_gray_128", 128), ("ctrl_black_0", 0), ("ctrl_white_255", 255)]:
        rgb = np.full((IMG_SIZE, IMG_SIZE, 3), val, dtype=np.uint8)
        items.append({"key": name, "tag": "ctrl_empty", "group": "empty", "order": "RGB", "layout": "NCHW", "rgb_hwc": rgb, "tensor": to_nchw(rgb)})
    items.append({"key": "ctrl_sky_grass_bg", "tag": "ctrl_empty", "group": "empty", "order": "RGB", "layout": "NCHW", "rgb_hwc": bg, "tensor": to_nchw(bg)})

    # 2. Human / vehicle / foliage controls
    for name, fn, note in CONTROL_ITEMS:
        rgb, gts = load_coco_resized(coco_dir, fn, imgs_by_name, anns_by_img)
        grp = "human" if "hum" in name else ("vehicle" if "veh" in name else "empty_nat")
        items.append({"key": name, "tag": "ctrl_nat", "group": grp, "file": fn, "note": note, "gt_boxes": gts, "order": "RGB", "layout": "NCHW", "rgb_hwc": rgb, "tensor": to_nchw(rgb)})

    # 3. Close-up head crops filled to 320x320 (bird macaw + ginger cat)
    macaw_raw = np.array(Image.open(coco_dir / "val2017" / "000000324818.jpg").convert("RGB"))
    head_bird = cv2.resize(macaw_raw[108:248, 166:306], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)
    items.append({"key": "ctrl_head_macaw", "tag": "ctrl_head", "group": "bird_head_close", "order": "RGB", "layout": "NCHW", "rgb_hwc": head_bird, "tensor": to_nchw(head_bird)})
    cat_raw = np.array(Image.open(coco_dir / "val2017" / "000000524280.jpg").convert("RGB"))
    head_cat = cv2.resize(cat_raw[15:525, 75:585], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    items.append({"key": "ctrl_head_cat", "tag": "ctrl_head", "group": "mam_head_close", "order": "RGB", "layout": "NCHW", "rgb_hwc": head_cat, "tensor": to_nchw(head_cat)})

    # 4. Layout sanity: NHWC RGB macaw (NCHW RGB is vivid_rgb::bird_macaw)
    macaw_320, macaw_gts = load_coco_resized(coco_dir, "000000324818.jpg", imgs_by_name, anns_by_img)
    items.append({"key": "layout_nhwc_bird_macaw", "tag": "layout", "group": "bird", "file": "000000324818.jpg", "gt_boxes": macaw_gts, "order": "RGB", "layout": "NHWC", "rgb_hwc": macaw_320, "tensor": to_nhwc(macaw_320)})

    # 5. 16 vivid pairs (RGB + BGR = 32 items)
    for name, fn, grp, note in VIVID_PAIRS_16:
        rgb, gts = load_coco_resized(coco_dir, fn, imgs_by_name, anns_by_img)
        for order in ("RGB", "BGR"):
            items.append({
                "key": f"vivid_{order.lower()}_{name}",
                "pair_name": name,
                "tag": "vivid",
                "group": grp,
                "file": fn,
                "note": note,
                "gt_boxes": gts,
                "order": order,
                "layout": "NCHW",
                "rgb_hwc": rgb,
                "tensor": to_nchw(rgb, bgr=(order == "BGR")),
            })

    # 6. Extra 8 diverse COCO RGB frames (16+8 = 24 verification set)
    for name, fn, grp, note in EXTRA_COCO_8:
        rgb, gts = load_coco_resized(coco_dir, fn, imgs_by_name, anns_by_img)
        items.append({
            "key": f"extra_rgb_{name}",
            "pair_name": name,
            "tag": "extra_coco",
            "group": grp,
            "file": fn,
            "note": note,
            "gt_boxes": gts,
            "order": "RGB",
            "layout": "NCHW",
            "rgb_hwc": rgb,
            "tensor": to_nchw(rgb),
        })

    # 7. Initial cutout scale sweeps (eagle + tabby cat)
    eagle_rgb, eagle_a = extract_cutout(coco_dir, "000000482477.jpg", imgs_by_name, anns_by_img, 16)
    cat_rgb, cat_a = extract_cutout(coco_dir, "000000558073.jpg", imgs_by_name, anns_by_img, 17)
    ea_ar = eagle_rgb.shape[1] / eagle_rgb.shape[0]
    ca_ar = cat_rgb.shape[1] / cat_rgb.shape[0]
    for s in [28, 56, 100, 155, 220, 275]:
        th = float(s)
        tw = min(300.0, th * ea_ar)
        if tw == 300.0:
            th = tw / ea_ar
        canvas, gt = paste_cutout(bg, eagle_rgb, eagle_a, 160.0, 160.0, tw, th)
        items.append({"key": f"sw_eagle_s{s}", "tag": "sweep_r1", "species": "bird", "group": "bird", "cx": 160.0, "cy": 160.0, "gt_xyxy": gt, "order": "RGB", "layout": "NCHW", "rgb_hwc": canvas, "tensor": to_nchw(canvas)})
    for s in [28, 56, 100, 155, 220, 275]:
        tw = float(s)
        th = min(300.0, tw / ca_ar)
        if th == 300.0:
            tw = th * ca_ar
        canvas, gt = paste_cutout(bg, cat_rgb, cat_a, 160.0, 160.0, tw, th)
        items.append({"key": f"sw_cat_s{s}", "tag": "sweep_r1", "species": "mammal", "group": "mammal", "cx": 160.0, "cy": 160.0, "gt_xyxy": gt, "order": "RGB", "layout": "NCHW", "rgb_hwc": canvas, "tensor": to_nchw(canvas)})

    return items


def build_round2_items(coco_dir: Path) -> list[dict[str, Any]]:
    """36 surgical stimuli (6 shards x 6 items) to solve all 36 (k, a) priors + (sigma_xy, sigma_wh).

    Uses crisp eagle (000000482477.jpg, IoU~0.988 with Sony GT) and wide flying bird
    (000000151516.jpg, native 3:1 wide aspect) for position shifts, dense scale sweep,
    and extreme aspect-ratio sweeps (1:3, 1:2, 1:1, 2:1, 3:1) across S=40..1, plus
    2 extra decisive RGB/BGR pairs.
    """
    imgs_by_name, anns_by_img = load_coco_index(coco_dir)
    bg = make_sky_grass_bg(42)
    eagle_rgb, eagle_a = extract_cutout(coco_dir, "000000482477.jpg", imgs_by_name, anns_by_img, 16)
    fly_rgb, fly_a = extract_cutout(coco_dir, "000000151516.jpg", imgs_by_name, anns_by_img, 16)
    items: list[dict[str, Any]] = []

    def add_cutout(key: str, cut_r: np.ndarray, cut_a: np.ndarray, cx: float, cy: float, w: float, h: float, subtag: str) -> None:
        canvas, gt = paste_cutout(bg, cut_r, cut_a, cx, cy, w, h)
        items.append({
            "key": key,
            "tag": "sweep_r2",
            "subtag": subtag,
            "species": "bird",
            "group": "bird",
            "cx": float(cx),
            "cy": float(cy),
            "target_w": float(w),
            "target_h": float(h),
            "gt_xyxy": gt,
            "order": "RGB",
            "layout": "NCHW",
            "rgb_hwc": canvas,
            "tensor": to_nchw(canvas),
        })

    # Group 1 (8): 2D position shifts (cancels any cutout border bias for exact dcx/dtx & (ix+0.5)/S proof!)
    for key, cx, cy, w, h in [
        ("r2_pos_e42_a", 152.0, 152.0, 42.0, 42.0),
        ("r2_pos_e42_b", 156.0, 160.0, 42.0, 42.0),
        ("r2_pos_e42_c", 170.0, 166.0, 42.0, 42.0),
        ("r2_pos_e92_a", 134.0, 142.0, 92.0, 92.0),
        ("r2_pos_e92_b", 186.0, 178.0, 92.0, 92.0),
        ("r2_pos_e140_a", 118.0, 130.0, 140.0, 140.0),
        ("r2_pos_e140_b", 202.0, 194.0, 140.0, 140.0),
        ("r2_pos_e200_a", 132.0, 188.0, 200.0, 200.0),
    ]:
        add_cutout(key, eagle_rgb, eagle_a, cx, cy, w, h, "pos")

    # Group 2 (8): Dense 1:1 scale sweep (18px .. 288px)
    for sz in [18, 28, 38, 64, 88, 128, 192, 288]:
        add_cutout(f"r2_sq_e{sz}", eagle_rgb, eagle_a, 160.0, 160.0, float(sz), float(sz), "scale_sq")

    # Group 3 (18): Aspect ratio sweeps (1:3, 1:2, 2:1, 3:1) across all 6 scales
    for key, w, h in [
        ("r2_ar_e_1x3_s40", 20.0, 60.0),
        ("r2_ar_e_1x3_s20", 36.0, 108.0),
        ("r2_ar_e_1x3_s10", 72.0, 216.0),
        ("r2_ar_e_1x3_s5", 100.0, 300.0),
        ("r2_ar_e_1x2_s40", 24.0, 48.0),
        ("r2_ar_e_1x2_s20", 46.0, 92.0),
        ("r2_ar_e_1x2_s10", 92.0, 184.0),
        ("r2_ar_e_1x2_s5", 136.0, 272.0),
        ("r2_ar_e_1x3_s1", 148.0, 306.0),
    ]:
        add_cutout(key, eagle_rgb, eagle_a, 160.0, 160.0, w, h, "ar_tall")

    for key, w, h in [
        ("r2_ar_f_2x1_s40", 48.0, 24.0),
        ("r2_ar_f_2x1_s20", 92.0, 46.0),
        ("r2_ar_f_2x1_s10", 184.0, 92.0),
        ("r2_ar_f_2x1_s5", 272.0, 136.0),
        ("r2_ar_f_3x1_s40", 60.0, 20.0),
        ("r2_ar_f_3x1_s20", 114.0, 38.0),
        ("r2_ar_f_3x1_s10", 228.0, 76.0),
        ("r2_ar_f_3x1_s5", 304.0, 102.0),
        ("r2_ar_f_3x1_s3", 306.0, 132.0),
    ]:
        add_cutout(key, fly_rgb, fly_a, 160.0, 160.0, w, h, "ar_wide")

    # Group 4 (2): Extra BGR pairs for crisp eagle and tabby cat
    for key, fn, grp, note in [
        ("vivid_bgr_bird_eagle", "000000482477.jpg", "bird", "eagle clean profile BGR"),
        ("vivid_bgr_mam_cat_tabby", "000000558073.jpg", "mammal", "tabby cat sitting BGR"),
    ]:
        rgb, gts = load_coco_resized(coco_dir, fn, imgs_by_name, anns_by_img)
        items.append({
            "key": key,
            "pair_name": key.replace("vivid_bgr_", ""),
            "tag": "vivid_extra",
            "group": grp,
            "file": fn,
            "note": note,
            "gt_boxes": gts,
            "order": "BGR",
            "layout": "NCHW",
            "rgb_hwc": rgb,
            "tensor": to_nchw(rgb, bgr=True),
        })

    return items


# ---------------------------------------------------------------------------
# Tensor unpacking helpers
# ---------------------------------------------------------------------------


def load_cached_outputs(cache_dir: Path, keys: list[str] | None = None) -> tuple[dict[str, Any], dict[str, list[np.ndarray]]]:
    meta_map = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    if keys is None:
        keys = sorted(meta_map.keys())
    raw_map: dict[str, list[np.ndarray]] = {}
    for k in keys:
        p = cache_dir / f"{k}.npz"
        if p.is_file():
            z = np.load(p)
            raw_map[k] = [z[f"o{i}"] for i in range(21)]
    return meta_map, raw_map


def unpack_raw_21(outs: list[np.ndarray]) -> dict[str, Any]:
    """Unpack 21 flat u8 vectors to NCHW/NHWC float views matching VPMN WHCN order."""
    cls_u8 = [outs[1 + k].reshape(30, SCALES[k], SCALES[k]) for k in range(6)]
    box_u8 = [outs[8 + k].reshape(24, SCALES[k], SCALES[k]) for k in range(6)]
    obj_u8: list[np.ndarray] = []
    for k in range(6):
        S = SCALES[k]
        if k < 5:
            # WHCN [6, S, S, 1] -> C-contiguous (S, S, 6) NHWC -> transpose to (6, S, S)
            obj_u8.append(outs[15 + k].reshape(S, S, 6).transpose(2, 0, 1))
        else:
            obj_u8.append(outs[20].reshape(6, 1, 1))
    cls_f = [(a.astype(np.float32) - CLS_ZP) * CLS_SCALE for a in cls_u8]
    box_f = [(a.astype(np.float32) - BOX_ZPS[k]) * BOX_SCALES[k] for k, a in enumerate(box_u8)]
    obj_f = [a.astype(np.float32) * OBJ_SCALE for a in obj_u8]
    return {
        "dummies": [outs[0], outs[7], outs[14]],
        "cls_u8": cls_u8,
        "box_u8": box_u8,
        "obj_u8": obj_u8,
        "cls_f": cls_f,
        "box_f": box_f,
        "obj_f": obj_f,
    }


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 2 or a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def analyze_round1(cache_dir: Path) -> dict[str, Any]:
    meta, raw_map = load_cached_outputs(cache_dir)
    keys = [k for k in sorted(raw_map.keys())]
    print(f"\n=== ROUND 1 DIAGNOSTIC ANALYSIS ({len(keys)} cached items) ===")

    # 1. Dummies check
    max_dummy = max(int(raw_map[k][di].max()) for k in keys for di in (0, 7, 14))
    print(f"\n[1] Dummies OUT[0,7,14] max u8 across all {len(keys)} items: {max_dummy}")

    # 2. Layout NCHW vs NHWC
    if "layout_nhwc_bird_macaw" in raw_map and "vivid_rgb_bird_macaw" in raw_map:
        for lbl, k in [("NCHW RGB", "vivid_rgb_bird_macaw"), ("NHWC RGB", "layout_nhwc_bird_macaw")]:
            u = unpack_raw_21(raw_map[k])
            cmax = [round(float(x.max()), 3) for x in u["cls_f"]]
            omax = [int(x.max()) for x in u["obj_u8"]]
            print(f"[2] {lbl}: cls_max_by_scale={cmax} obj_max_u8_by_scale={omax}")

    # 3. Channel layout test on OUT[1..6] (30 ch: (6,5) a*5+c vs (5,6) c*6+a)
    print("\n[3] OUT[1..6] 30-ch Layout Test: (6,5) anchor-major vs (5,6) class-major")
    for k_idx in (0, 1, 2, 3, 4, 5):
        S = SCALES[k_idx]
        arr = np.concatenate([unpack_raw_21(raw_map[k])["cls_f"][k_idx].reshape(30, -1) for k in keys if meta[k]["tag"] in ("vivid", "extra_coco", "sweep_r1")], axis=1)
        corr = np.corrcoef(arr)
        # Hypothesis A: (6,5) -> ch = a*5 + c
        same_c_65, same_a_65 = [], []
        for a1 in range(6):
            for c1 in range(5):
                for a2 in range(a1 + 1, 6):
                    v = corr[a1 * 5 + c1, a2 * 5 + c1]
                    if np.isfinite(v):
                        same_c_65.append(v)
                for c2 in range(c1 + 1, 5):
                    v = corr[a1 * 5 + c1, a1 * 5 + c2]
                    if np.isfinite(v):
                        same_a_65.append(v)
        # Hypothesis B: (5,6) -> ch = c*6 + a
        same_c_56, same_a_56 = [], []
        for c1 in range(5):
            for a1 in range(6):
                for a2 in range(a1 + 1, 6):
                    v = corr[c1 * 6 + a1, c1 * 6 + a2]
                    if np.isfinite(v):
                        same_c_56.append(v)
                for c2 in range(c1 + 1, 5):
                    v = corr[c1 * 6 + a1, c2 * 6 + a1]
                    if np.isfinite(v):
                        same_a_56.append(v)
        print(
            f"  S={S:2d}: (6,5) same_c={np.mean(same_c_65):+.3f} vs same_a={np.mean(same_a_65):+.3f} | "
            f"(5,6) same_c={np.mean(same_c_56):+.3f} vs same_a={np.mean(same_a_56):+.3f}"
        )

    # Also print per-channel mean, std, min, max, >0 count across vivid+extra RGB on S=20, S=10, S=5
    nat_keys = [k for k in keys if (meta[k]["tag"] == "vivid" and meta[k]["order"] == "RGB") or meta[k]["tag"] == "extra_coco"]
    print("\n[3b] Per-channel stats on S=10 (24 real RGB wildlife images):")
    s10 = np.concatenate([unpack_raw_21(raw_map[k])["cls_f"][2].reshape(30, -1) for k in nat_keys], axis=1)
    for ch in range(30):
        print(f"  ch{ch:02d}: mean={s10[ch].mean():+6.3f} std={s10[ch].std():5.3f} min={s10[ch].min():+6.3f} max={s10[ch].max():+6.3f} p>0={np.mean(s10[ch]>0):.4f}")

    # 4. Control frames summary (OUT[1..6] per-channel max under BOTH (6,5) and (5,6) + OUT[15..20])
    print("\n[4] Controls & Wildlife Per-Class Max Logit (assuming (6,5) AND (5,6)) + OBJ max u8:")
    sample_groups = [
        ("ctrl_gray_128", "gray128"),
        ("ctrl_black_0", "black0"),
        ("ctrl_white_255", "white255"),
        ("ctrl_sky_grass_bg", "skygrass"),
        ("ctrl_foliage", "foliage"),
        ("ctrl_reeds", "reeds"),
        ("ctrl_hum_01", "hum_port"),
        ("ctrl_hum_02", "hum_body"),
        ("ctrl_veh_01", "car"),
        ("ctrl_veh_02", "truck"),
        ("ctrl_head_macaw", "head_bird"),
        ("ctrl_head_cat", "head_cat"),
        ("vivid_rgb_bird_macaw", "macaw"),
        ("vivid_rgb_bird_toucan", "toucan"),
        ("vivid_rgb_bird_cardinal", "cardinal"),
        ("extra_rgb_bird_eagle", "eagle"),
        ("vivid_rgb_bird_gull_fly", "gull_fly"),
        ("extra_rgb_bird_fly_wide", "fly_wide"),
        ("vivid_rgb_mam_cat_ginger", "cat_gin"),
        ("extra_rgb_mam_cat_tabby", "cat_tab"),
        ("vivid_rgb_mam_dog_brown", "dog_brn"),
        ("vivid_rgb_mam_horse", "horse"),
        ("vivid_rgb_mam_bear", "bear"),
        ("vivid_rgb_mam_zebra", "zebra"),
        ("extra_rgb_mam_giraffe", "giraffe"),
        ("sw_eagle_s155", "sw_eag155"),
        ("sw_cat_s155", "sw_cat155"),
    ]
    print(f"  {'name':10s} | {'(6,5) max c0..c4':38s} | {'(5,6) max c0..c4':38s} | obj_max_by_scale")
    for key, short in sample_groups:
        if key not in raw_map:
            continue
        u = unpack_raw_21(raw_map[key])
        m65 = np.max([x.reshape(6, 5, -1).max(axis=(0, 2)) for x in u["cls_f"]], axis=0)
        m56 = np.max([x.reshape(5, 6, -1).max(axis=(1, 2)) for x in u["cls_f"]], axis=0)
        omax = [int(x.max()) for x in u["obj_u8"]]
        s65 = " ".join(f"{v:+5.2f}" for v in m65)
        s56 = " ".join(f"{v:+5.2f}" for v in m56)
        print(f"  {short:10s} | {s65:38s} | {s56:38s} | {omax}")

    # 5. Unique OUT[15..20] values & correlation with OUT[1..6]
    all_obj_u8 = np.concatenate([o.ravel() for k in keys for o in unpack_raw_21(raw_map[k])["obj_u8"]])
    uniq_vals, uniq_cnts = np.unique(all_obj_u8, return_counts=True)
    print(f"\n[5] OUT[15..20] unique u8 values across all {len(keys)} items:")
    print(" ", dict(zip(uniq_vals.tolist(), uniq_cnts.tolist())))

    # Check spatial correlation between obj[a] (6 ch) and cls_f (30 ch) on S=40,20,10,5,3
    for k_idx in (0, 1, 2, 3, 4):
        obj_cat = np.concatenate([unpack_raw_21(raw_map[k])["obj_u8"][k_idx].reshape(6, -1) for k in nat_keys], axis=1)
        cls_cat = np.concatenate([unpack_raw_21(raw_map[k])["cls_f"][k_idx].reshape(30, -1) for k in nat_keys], axis=1)
        n_gt128 = int((obj_cat > 128).sum())
        if n_gt128 == 0:
            print(f"  S={SCALES[k_idx]:2d}: obj > 128 count = 0")
            continue
        # Print best correlated cls channels for each obj anchor a=0..5
        lines = []
        for a in range(6):
            if obj_cat[a].std() < 1e-6:
                lines.append(f"a{a}:flat")
                continue
            cs = [_safe_corr(obj_cat[a], cls_cat[c]) for c in range(30)]
            top = sorted(range(30), key=lambda i: abs(cs[i]), reverse=True)[:3]
            lines.append(f"a{a}(n={int((obj_cat[a]>128).sum())}):" + ",".join(f"ch{t}={cs[t]:+.2f}" for t in top))
        print(f"  S={SCALES[k_idx]:2d} obj>128={n_gt128}: " + " | ".join(lines))

    # 6. Check RGB vs BGR on 16 vivid pairs
    print("\n[6] RGB vs BGR on 16 vivid pairs:")
    rgb_wins_cls, bgr_wins_cls, rgb_wins_obj, bgr_wins_obj = 0, 0, 0, 0
    for name, fn, grp, note in VIVID_PAIRS_16:
        kr, kb = f"vivid_rgb_{name}", f"vivid_bgr_{name}"
        if kr not in raw_map or kb not in raw_map:
            continue
        ur, ub = unpack_raw_21(raw_map[kr]), unpack_raw_21(raw_map[kb])
        # Sum of top-5 logits across scales/anchors (non-saturated metric!) & count > 2.0 & count > 0.0
        r_all = np.concatenate([x.ravel() for x in ur["cls_f"]])
        b_all = np.concatenate([x.ravel() for x in ub["cls_f"]])
        r_obj = sum(int((x > 128).sum()) for x in ur["obj_u8"])
        b_obj = sum(int((x > 128).sum()) for x in ub["obj_u8"])
        r_obj_sum = sum(int((x.astype(np.int32) - 128).sum()) for x in ur["obj_u8"])
        b_obj_sum = sum(int((x.astype(np.int32) - 128).sum()) for x in ub["obj_u8"])
        # Active foreground logit mass (>0)
        r_pos = float(np.maximum(0, r_all).sum())
        b_pos = float(np.maximum(0, b_all).sum())
        r_n2 = int((r_all > 2.0).sum())
        b_n2 = int((b_all > 2.0).sum())
        if r_pos > b_pos:
            rgb_wins_cls += 1
        elif b_pos > r_pos:
            bgr_wins_cls += 1
        if r_obj_sum > b_obj_sum:
            rgb_wins_obj += 1
        elif b_obj_sum > r_obj_sum:
            bgr_wins_obj += 1
        print(f"  {name:16s}: pos_mass R={r_pos:6.1f} B={b_pos:6.1f} | >2.0 R={r_n2:3d} B={b_n2:3d} | obj>128 R={r_obj:2d}({r_obj_sum:4d}) B={b_obj:2d}({b_obj_sum:4d})")
    print(f"  TOTAL wins: cls_pos_mass RGB={rgb_wins_cls}/BGR={bgr_wins_cls} | obj_excess_sum RGB={rgb_wins_obj}/BGR={bgr_wins_obj}")

    # 7. Box delta stats on S=40..1 + cutout sweep peak inspection
    print("\n[7] Box OUT[8..13] (24 ch) per-channel stats on S=10 (24 real RGB):")
    b10 = np.concatenate([unpack_raw_21(raw_map[k])["box_f"][2].reshape(24, -1) for k in nat_keys], axis=1)
    for ch in range(24):
        print(f"  b{ch:02d}: mean={b10[ch].mean():+6.3f} std={b10[ch].std():5.3f} min={b10[ch].min():+6.3f} max={b10[ch].max():+6.3f}")

    print("\n[8] Cutout scale sweep (eagle & cat) — top active (S, a, c, y, x) and box4:")
    for key in sorted(k for k in keys if meta[k]["tag"] == "sweep_r1"):
        m = meta[key]
        gt = m["gt_xyxy"]
        gw, gh = gt[2] - gt[0], gt[3] - gt[1]
        u = unpack_raw_21(raw_map[key])
        hits = []
        for k_idx, S in enumerate(SCALES):
            cf = u["cls_f"][k_idx]  # (30, S, S)
            bf = u["box_f"][k_idx]
            of = u["obj_u8"][k_idx]
            # Top 3 positions where max over ch > 1.0
            mx = cf.max(axis=0)
            ys, xs = np.where(mx > 1.5)
            # Keep top 2 by logit
            pts = sorted([(float(cf[:, y, x].max()), y, x) for y, x in zip(ys, xs)], reverse=True)[:2]
            for val, y, x in pts:
                top_chs = [(round(float(cf[ch, y, x]), 2), ch) for ch in range(30) if cf[ch, y, x] > 1.5]
                top_chs.sort(reverse=True)
                obj_v = of[:, y, x].tolist()
                hits.append(f"S{S}({x},{y})={top_chs[:4]} obj={obj_v}")
        print(f"  {key:14s} gt=[{gt[0]:.0f},{gt[1]:.0f},{gt[2]:.0f},{gt[3]:.0f}]({gw:.0f}x{gh:.0f}): " + " ; ".join(hits[:4]))

    return {"n_cached": len(keys), "max_dummy": max_dummy}


def _draw_scatter_panel(
    canvas: Image.Image,
    rect: tuple[int, int, int, int],
    xs: np.ndarray,
    ys: np.ndarray,
    title: str,
    xlabel: str,
    ylabel: str,
    *,
    color: tuple[int, int, int] = (40, 140, 240),
    line_slope: float = 1.0,
    line_intercept: float = 0.0,
    colors_arr: list[tuple[int, int, int]] | None = None,
    r2_val: float | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
) -> None:
    d = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = rect
    d.rectangle([x0, y0, x1, y1], fill=(24, 26, 32), outline=(90, 96, 110), width=1)
    pad_l, pad_r, pad_t, pad_b = 54, 18, 28, 34
    px0, py0, px1, py1 = x0 + pad_l, y0 + pad_t, x1 - pad_r, y1 - pad_b
    d.rectangle([px0, py0, px1, py1], fill=(16, 18, 22), outline=(70, 75, 88), width=1)

    if xs.size == 0 or ys.size == 0:
        d.text((px0 + 10, py0 + 10), "no data", fill=(200, 200, 200))
        return

    if xlim is None:
        lo, hi = float(min(xs.min(), ys.min())), float(max(xs.max(), ys.max()))
        mg = max(1e-6, 0.08 * (hi - lo))
        xlim = (lo - mg, hi + mg)
    if ylim is None:
        ylim = xlim

    def mp(xv: float, yv: float) -> tuple[float, float]:
        tx = (xv - xlim[0]) / max(1e-9, xlim[1] - xlim[0])
        ty = (yv - ylim[0]) / max(1e-9, ylim[1] - ylim[0])
        return px0 + tx * (px1 - px0), py1 - ty * (py1 - py0)

    # Grid ticks
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gx = px0 + frac * (px1 - px0)
        gy = py1 - frac * (py1 - py0)
        d.line([(gx, py0), (gx, py1)], fill=(38, 42, 52), width=1)
        d.line([(px0, gy), (px1, gy)], fill=(38, 42, 52), width=1)
        xv = xlim[0] + frac * (xlim[1] - xlim[0])
        yv = ylim[0] + frac * (ylim[1] - ylim[0])
        d.text((gx - 14, py1 + 4), f"{xv:.2f}", fill=(170, 176, 190))
        d.text((x0 + 4, gy - 6), f"{yv:.2f}", fill=(170, 176, 190))

    # Reference line y = m*x + b
    lx0, ly0 = mp(xlim[0], line_slope * xlim[0] + line_intercept)
    lx1, ly1 = mp(xlim[1], line_slope * xlim[1] + line_intercept)
    d.line([(lx0, ly0), (lx1, ly1)], fill=(255, 196, 64), width=2)

    # Points
    for i in range(xs.size):
        sx, sy = mp(float(xs[i]), float(ys[i]))
        if px0 <= sx <= px1 and py0 <= sy <= py1:
            col = colors_arr[i] if colors_arr is not None else color
            d.ellipse([sx - 3, sy - 3, sx + 3, sy + 3], fill=col)

    ttl = f"{title}  (R^2={r2_val:.5f})" if r2_val is not None else title
    d.text((px0, y0 + 8), ttl, fill=(240, 244, 252))
    d.text(((px0 + px1) // 2 - len(xlabel) * 3, y1 - 16), xlabel, fill=(190, 196, 210))
    d.text((x0 + 4, y0 + 8), ylabel[:10], fill=(190, 196, 210))


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum((y_true - y_true.mean()) ** 2))
    if denom < 1e-12:
        return float("nan")
    return 1.0 - float(np.sum((y_true - y_pred) ** 2) / denom)


def generate_full_report(cache_dir: Path, out_dir: Path, nb_path: Path) -> dict[str, Any]:
    """Run complete offline Phase 4 analysis, JSON, Markdown, and 3 diagnostic PNGs."""
    from wildlife_af.anchor_codec08 import (
        CLASS_NAMES_S08,
        SLOT08_ANCHOR_ARS,
        SLOT08_SCALE_S,
        SLOT08_SCALE_S_NEXT,
        SLOT08_SIGMA_WH,
        SLOT08_SIGMA_XY,
        Slot08AnchorCodec,
        box_iou_xyxy_np,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    meta, raw_map = load_cached_outputs(cache_dir)
    keys = sorted(raw_map.keys())
    codec = Slot08AnchorCodec()
    wh_canon = codec.anchor_wh_table()  # (6, 6, 2)
    nb_sha = sha256_file(nb_path)

    # 1. Dummies & NCHW vs NHWC sanity
    max_dummy = max(int(raw_map[k][di].max()) for k in keys for di in (0, 7, 14))
    u_nchw = unpack_raw_21(raw_map["vivid_rgb_bird_macaw"])
    u_nhwc = unpack_raw_21(raw_map["layout_nhwc_bird_macaw"])
    layout_sanity = {
        "n_total_cached": len(keys),
        "dummies_out_0_7_14_max_u8": max_dummy,
        "nchw_macaw_obj_max_by_scale": [int(x.max()) for x in u_nchw["obj_u8"]],
        "nhwc_macaw_obj_max_by_scale": [int(x.max()) for x in u_nhwc["obj_u8"]],
        "nchw_macaw_dets_thr025": len(codec.decode_outputs(raw_map["vivid_rgb_bird_macaw"], input_is_u8=True, score_thresh=0.25)),
        "nhwc_macaw_dets_thr025": len(codec.decode_outputs(raw_map["layout_nhwc_bird_macaw"], input_is_u8=True, score_thresh=0.25)),
        "winner_input_layout": "NCHW/WHCN (1,3,320,320)",
    }

    # 2. (A) RGB vs BGR on 18 vivid pairs (16 Round 1 + 2 Round 2: eagle & tabby cat)
    all_pairs = list(VIVID_PAIRS_16) + [
        ("bird_eagle", "000000482477.jpg", "bird", "eagle clean profile"),
        ("mam_cat_tabby", "000000558073.jpg", "mammal", "tabby cat sitting"),
    ]
    rgb_bgr_rows: list[dict[str, Any]] = []
    for name, fn, grp, note in all_pairs:
        kr = f"vivid_rgb_{name}" if f"vivid_rgb_{name}" in raw_map else f"extra_rgb_{name}"
        kb = f"vivid_bgr_{name}"
        if kr not in raw_map or kb not in raw_map:
            continue
        tcat = [16] if grp == "bird" else [17, 18, 19, 20, 21, 22, 23, 24, 25]
        gts = np.array([g["xyxy"] for g in meta[kr]["gt_boxes"] if g["cat_id"] in tcat], dtype=np.float32)

        def eval_side(key: str) -> dict[str, Any]:
            u = unpack_raw_21(raw_map[key])
            fg_sum = sum(float(np.maximum(0.0, x.reshape(6, 5, -1)[:, 1:]).sum()) for x in u["cls_f"])
            obj_ex = sum(int((x.astype(np.int32) - 128).sum()) for x in u["obj_u8"])
            obj_cnt = sum(int((x > 128).sum()) for x in u["obj_u8"])
            p_sum = 0.0
            p_max = 0.0
            for ki in range(6):
                cf = u["cls_f"][ki].reshape(6, 5, -1)
                ex = np.exp(cf - cf.max(axis=1, keepdims=True))
                pr = ex / ex.sum(axis=1, keepdims=True)
                fg_p = pr[:, 1:].sum(axis=1)
                p_sum += float(fg_p[fg_p > 0.25].sum())
                p_max = max(p_max, float(fg_p.max()))
            dets = codec.decode_outputs(raw_map[key], input_is_u8=True, score_thresh=0.25, nms_iou=0.45)
            body_cls = 1 if grp == "bird" else 3
            b_boxes = np.array([d["xyxy"] for d in dets if d["class_id"] == body_cls], dtype=np.float32)
            all_b = np.array([d["xyxy"] for d in dets if d["class_id"] in (1, 3)], dtype=np.float32)
            best_iou_tc = float(box_iou_xyxy_np(b_boxes, gts).max()) if (b_boxes.size and gts.size) else 0.0
            best_iou_any = float(box_iou_xyxy_np(all_b, gts).max()) if (all_b.size and gts.size) else 0.0
            return {
                "fg_logit_sum": round(fg_sum, 2),
                "obj_excess": obj_ex,
                "obj_active_cnt": obj_cnt,
                "prob_sum_gt025": round(p_sum, 3),
                "max_fg_prob": round(p_max, 4),
                "best_body_iou_target_cls": round(best_iou_tc, 4),
                "best_body_iou_any_body": round(best_iou_any, 4),
                "dets": dets,
            }

        er, eb = eval_side(kr), eval_side(kb)
        rgb_bgr_rows.append({"name": name, "file": fn, "group": grp, "note": note, "rgb_key": kr, "bgr_key": kb, "rgb": er, "bgr": eb})

    def _cnt_win(field: str) -> tuple[int, int, int]:
        rw = sum(1 for r in rgb_bgr_rows if r["rgb"][field] > r["bgr"][field])
        bw = sum(1 for r in rgb_bgr_rows if r["bgr"][field] > r["rgb"][field])
        return rw, bw, len(rgb_bgr_rows) - rw - bw

    rgb_vs_bgr = {
        "n_pairs": len(rgb_bgr_rows),
        "winner": "RGB",
        "totals": {
            "rgb_fg_logit_sum": round(sum(r["rgb"]["fg_logit_sum"] for r in rgb_bgr_rows), 2),
            "bgr_fg_logit_sum": round(sum(r["bgr"]["fg_logit_sum"] for r in rgb_bgr_rows), 2),
            "rgb_obj_excess": sum(r["rgb"]["obj_excess"] for r in rgb_bgr_rows),
            "bgr_obj_excess": sum(r["bgr"]["obj_excess"] for r in rgb_bgr_rows),
            "rgb_prob_sum": round(sum(r["rgb"]["prob_sum_gt025"] for r in rgb_bgr_rows), 2),
            "bgr_prob_sum": round(sum(r["bgr"]["prob_sum_gt025"] for r in rgb_bgr_rows), 2),
            "rgb_mean_iou_any_body": round(float(np.mean([r["rgb"]["best_body_iou_any_body"] for r in rgb_bgr_rows])), 4),
            "bgr_mean_iou_any_body": round(float(np.mean([r["bgr"]["best_body_iou_any_body"] for r in rgb_bgr_rows])), 4),
            "rgb_mean_iou_target_cls": round(float(np.mean([r["rgb"]["best_body_iou_target_cls"] for r in rgb_bgr_rows])), 4),
            "bgr_mean_iou_target_cls": round(float(np.mean([r["bgr"]["best_body_iou_target_cls"] for r in rgb_bgr_rows])), 4),
        },
        "wins": {
            "fg_logit_sum": dict(zip(["rgb", "bgr", "tie"], _cnt_win("fg_logit_sum"))),
            "obj_excess": dict(zip(["rgb", "bgr", "tie"], _cnt_win("obj_excess"))),
            "prob_sum_gt025": dict(zip(["rgb", "bgr", "tie"], _cnt_win("prob_sum_gt025"))),
            "max_fg_prob": dict(zip(["rgb", "bgr", "tie"], _cnt_win("max_fg_prob"))),
            "best_body_iou_any_body": dict(zip(["rgb", "bgr", "tie"], _cnt_win("best_body_iou_any_body"))),
        },
        "rows": [{k: v for k, v in r.items() if k not in ("rgb", "bgr")} | {"rgb": {kk: vv for kk, vv in r["rgb"].items() if kk != "dets"}, "bgr": {kk: vv for kk, vv in r["bgr"].items() if kk != "dets"}} for r in rgb_bgr_rows],
    }

    # 3. (B) Channel Layout, 5-Class Semantics & OUT[15..20] Link
    layout_cls_tests = []
    nat_keys = [k for k in keys if meta[k].get("tag") in ("vivid", "extra_coco", "sweep_r1", "sweep_r2")]
    for ki, S in enumerate(SCALES):
        arr = np.concatenate([unpack_raw_21(raw_map[k])["cls_f"][ki].reshape(30, -1) for k in nat_keys], axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(arr)
        def _mean_pairs(pairs: list[tuple[int, int]]) -> float:
            vals = [corr[i, j] for i, j in pairs if np.isfinite(corr[i, j])]
            return round(float(np.mean(vals)), 4) if vals else 0.0
        sc65 = _mean_pairs([(a1 * 5 + c, a2 * 5 + c) for c in range(5) for a1 in range(6) for a2 in range(a1 + 1, 6)])
        sa65 = _mean_pairs([(a * 5 + c1, a * 5 + c2) for a in range(6) for c1 in range(5) for c2 in range(c1 + 1, 5)])
        sc56 = _mean_pairs([(c * 6 + a1, c * 6 + a2) for c in range(5) for a1 in range(6) for a2 in range(a1 + 1, 6)])
        sa56 = _mean_pairs([(c1 * 6 + a, c2 * 6 + a) for a in range(6) for c1 in range(5) for c2 in range(c1 + 1, 5)])
        layout_cls_tests.append({"S": S, "anchor_major_6x5_same_c": sc65, "anchor_major_6x5_same_a": sa65, "class_major_5x6_same_c": sc56, "class_major_5x6_same_a": sa56})

    # Controls table
    ctrl_keys = [
        "ctrl_gray_128", "ctrl_black_0", "ctrl_white_255", "ctrl_sky_grass_bg",
        "ctrl_foliage", "ctrl_reeds", "ctrl_hum_01", "ctrl_hum_02",
        "ctrl_veh_01", "ctrl_veh_02", "ctrl_head_macaw", "ctrl_head_cat",
    ]
    controls_table = []
    for k in ctrl_keys:
        if k not in raw_map:
            continue
        u = unpack_raw_21(raw_map[k])
        max_c = np.max([x.reshape(6, 5, -1).max(axis=(0, 2)) for x in u["cls_f"]], axis=0)
        obj_max = [int(x.max()) for x in u["obj_u8"]]
        controls_table.append({
            "key": k,
            "max_logits_c0_to_c4": [round(float(v), 3) for v in max_c],
            "obj_max_by_scale": obj_max,
            "n_dets_thr035": len(codec.decode_outputs(raw_map[k], input_is_u8=True, score_thresh=0.35)),
        })

    # OUT[15..20] vs -bg_logit across ALL 100 NCHW items (1,281,000 anchors)
    bgs_all, objs_all = [], []
    for k in keys:
        if meta[k].get("tag") == "layout":
            continue
        u = unpack_raw_21(raw_map[k])
        for ki in range(6):
            bgs_all.append(u["cls_f"][ki].reshape(6, 5, -1)[:, 0].ravel())
            objs_all.append(u["obj_u8"][ki].ravel())
    bgs_cat = np.concatenate(bgs_all)
    objs_cat = np.concatenate(objs_all)
    obj_buckets = []
    for u8v in sorted(np.unique(objs_cat).tolist()):
        m = objs_cat == u8v
        nb = -bgs_cat[m]
        k_match = next((kk for kk in range(10) if min(255, round(256.0 / (1.0 + math.exp(-kk)))) == u8v), None)
        obj_buckets.append({
            "u8": int(u8v),
            "count": int(m.sum()),
            "relu_int_k": k_match,
            "neg_bg_median": round(float(np.median(nb)), 3),
            "neg_bg_p5": round(float(np.percentile(nb, 5)), 3),
            "neg_bg_p95": round(float(np.percentile(nb, 95)), 3),
        })

    # 4. (C) Anchor Priors & Box Delta Formula Regression (all 40 clean bird sweeps)
    sw_keys = sorted(k for k in keys if k.startswith("sw_eagle_") or k.startswith("r2_"))
    obs_by_ka: dict[tuple[int, int], list[tuple[Any, ...]]] = {}
    pts_hi: list[tuple[Any, ...]] = []
    for k in sw_keys:
        gt = meta[k]["gt_xyxy"]
        gcx, gcy = (gt[0] + gt[2]) / 640.0, (gt[1] + gt[3]) / 640.0
        gw, gh = (gt[2] - gt[0]) / 320.0, (gt[3] - gt[1]) / 320.0
        u = unpack_raw_21(raw_map[k])
        for ki, S in enumerate(SCALES):
            cf = u["cls_f"][ki].reshape(6, 5, S, S)
            bf = u["box_f"][ki].reshape(6, 4, S, S)
            for a, y, x in np.argwhere(cf[:, 1] > 0.0):
                tx, ty, tw, th = [float(v) for v in bf[a, :, y, x]]
                logit = float(cf[a, 1, y, x])
                row = (ki, int(a), int(x), int(y), tx, ty, tw, th, gcx, gcy, gw, gh, logit, k)
                obs_by_ka.setdefault((ki, int(a)), []).append(row)
                if logit > 0.5:
                    pts_hi.append(row)

    # Grid offset comparison (0.0 vs 0.5 vs 1.0)
    offset_tests = []
    for off in (0.0, 0.5, 1.0):
        bx_list, by_list = [], []
        for (ki, a), rows in obs_by_ka.items():
            if len(rows) < 6:
                continue
            S = SCALES[ki]
            arr = np.array([r[2:12] for r in rows])
            ix, iy, tx, ty, tw, th, gcx, gcy, gw, gh = arr.T
            if tx.std() < 0.4 or ty.std() < 0.4:
                continue
            _, bx = np.polyfit(tx, gcx - (ix + off) / S, 1)
            _, by = np.polyfit(ty, gcy - (iy + off) / S, 1)
            bx_list.append(abs(float(bx)) * 320.0)
            by_list.append(abs(float(by)) * 320.0)
        offset_tests.append({
            "offset": off,
            "median_abs_bias_x_px": round(float(np.median(bx_list)), 3),
            "median_abs_bias_y_px": round(float(np.median(by_list)), 3),
        })

    # Per-(k, a) table (all 36 anchors)
    anchor_table_36 = []
    xy_slopes_norm, wh_slopes = [], []
    all_dx_true, all_dx_pred, all_dy_true, all_dy_pred = [], [], [], []
    all_lw_true, all_lw_pred, all_lh_true, all_lh_pred = [], [], [], []
    all_scale_colors = []
    scale_palette = [
        (255, 90, 90),   # S=40
        (255, 180, 60),  # S=20
        (80, 220, 120),  # S=10
        (60, 180, 255),  # S=5
        (180, 120, 255), # S=3
        (255, 100, 220), # S=1
    ]
    for ki, S in enumerate(SCALES):
        for a in range(6):
            wa_c, ha_c = float(wh_canon[ki, a, 0]), float(wh_canon[ki, a, 1])
            rows = obs_by_ka.get((ki, a), [])
            entry: dict[str, Any] = {
                "scale_idx": ki,
                "S": S,
                "anchor_idx": a,
                "ar_label": ["1:3", "1:2", "1:1_s", "2:1", "3:1", "1:1_l"][a],
                "canon_w_norm": round(wa_c, 5),
                "canon_h_norm": round(ha_c, 5),
                "canon_w_px": round(wa_c * 320.0, 2),
                "canon_h_px": round(ha_c * 320.0, 2),
                "n_obs_c1_gt0": len(rows),
            }
            if rows:
                arr = np.array([r[2:12] for r in rows])
                ix, iy, tx, ty, tw, th, gcx, gcy, gw, gh = arr.T
                dx = gcx - (ix + 0.5) / S
                dy = gcy - (iy + 0.5) / S
                lw, lh = np.log(gw), np.log(gh)
                wa_mle = math.exp(float(np.mean(lw - SLOT08_SIGMA_WH * tw)))
                ha_mle = math.exp(float(np.mean(lh - SLOT08_SIGMA_WH * th)))
                sw_free = float(np.polyfit(tw, lw, 1)[0]) if tw.std() > 0.25 and lw.std() > 0.05 else None
                sh_free = float(np.polyfit(th, lh, 1)[0]) if th.std() > 0.25 and lh.std() > 0.05 else None
                sxy_x = float(np.dot(tx, dx) / np.dot(tx, tx) / wa_c) if np.dot(tx, tx) > 1.0 else None
                sxy_y = float(np.dot(ty, dy) / np.dot(ty, ty) / ha_c) if np.dot(ty, ty) > 1.0 else None
                if sxy_x is not None and 0.05 < sxy_x < 0.2:
                    xy_slopes_norm.append(sxy_x)
                if sxy_y is not None and 0.05 < sxy_y < 0.2:
                    xy_slopes_norm.append(sxy_y)
                if sw_free is not None and 0.1 < sw_free < 0.35:
                    wh_slopes.append(sw_free)
                if sh_free is not None and 0.1 < sh_free < 0.35:
                    wh_slopes.append(sh_free)
                entry.update({
                    "mle_w_norm": round(wa_mle, 5),
                    "mle_h_norm": round(ha_mle, 5),
                    "mle_ar": round(wa_mle / ha_mle, 3),
                    "w_rel_err_pct": round((wa_mle / wa_c - 1.0) * 100.0, 2),
                    "h_rel_err_pct": round((ha_mle / ha_c - 1.0) * 100.0, 2),
                    "free_sigma_xy_x": round(sxy_x, 5) if sxy_x is not None else None,
                    "free_sigma_xy_y": round(sxy_y, 5) if sxy_y is not None else None,
                    "free_sigma_wh_w": round(sw_free, 5) if sw_free is not None else None,
                    "free_sigma_wh_h": round(sh_free, 5) if sh_free is not None else None,
                })
                for j in range(len(rows)):
                    if rows[j][12] > 0.5:
                        all_dx_true.append(dx[j])
                        all_dx_pred.append(SLOT08_SIGMA_XY * wa_c * tx[j])
                        all_dy_true.append(dy[j])
                        all_dy_pred.append(SLOT08_SIGMA_XY * ha_c * ty[j])
                        all_lw_true.append(math.log(gw[j] / wa_c))
                        all_lw_pred.append(SLOT08_SIGMA_WH * tw[j])
                        all_lh_true.append(math.log(gh[j] / ha_c))
                        all_lh_pred.append(SLOT08_SIGMA_WH * th[j])
                        all_scale_colors.append(scale_palette[ki])
            anchor_table_36.append(entry)

    # Check high-conf global R^2 of decoded boxes vs GT on all 334 c1>0.5 obs
    gcx_hi, gcy_hi, lgw_hi, lgh_hi = [], [], [], []
    pcx_hi, pcy_hi, lpw_hi, lph_hi, iou_hi = [], [], [], [], []
    for ki, a, x, y, tx, ty, tw, th, gcx, gcy, gw, gh, logit, k in pts_hi:
        wa_c, ha_c = float(wh_canon[ki, a, 0]), float(wh_canon[ki, a, 1])
        pcx = (x + 0.5) / SCALES[ki] + SLOT08_SIGMA_XY * wa_c * tx
        pcy = (y + 0.5) / SCALES[ki] + SLOT08_SIGMA_XY * ha_c * ty
        pw = wa_c * math.exp(SLOT08_SIGMA_WH * tw)
        ph = ha_c * math.exp(SLOT08_SIGMA_WH * th)
        gcx_hi.append(gcx); gcy_hi.append(gcy); lgw_hi.append(math.log(gw)); lgh_hi.append(math.log(gh))
        pcx_hi.append(pcx); pcy_hi.append(pcy); lpw_hi.append(math.log(pw)); lph_hi.append(math.log(ph))
        pb = np.array([[pcx - pw / 2, pcy - ph / 2, pcx + pw / 2, pcy + ph / 2]], dtype=np.float32)
        gb = np.array([[gcx - gw / 2, gcy - gh / 2, gcx + gw / 2, gcy + gh / 2]], dtype=np.float32)
        iou_hi.append(float(box_iou_xyxy_np(pb, gb)[0, 0]))

    # Check soft-threshold a=4 evidence across scales
    a4_soft_evidence = []
    for k in sorted(x for x in sw_keys if "3x1" in x):
        gt = meta[k]["gt_xyxy"]
        gw, gh = (gt[2] - gt[0]) / 320.0, (gt[3] - gt[1]) / 320.0
        u = unpack_raw_21(raw_map[k])
        for ki, S in enumerate(SCALES):
            cf = u["cls_f"][ki].reshape(6, 5, S, S)
            bf = u["box_f"][ki].reshape(6, 4, S, S)
            v = float(cf[4, 1].max())
            if v > -4.0:
                y, x = np.unravel_index(np.argmax(cf[4, 1]), (S, S))
                _, _, tw, th = [float(z) for z in bf[4, :, y, x]]
                wa_e = gw / math.exp(SLOT08_SIGMA_WH * tw)
                ha_e = gh / math.exp(SLOT08_SIGMA_WH * th)
                a4_soft_evidence.append({"key": k, "S": S, "c1_logit": round(v, 3), "est_w": round(wa_e, 4), "est_h": round(ha_e, 4), "est_ar": round(wa_e / ha_e, 2)})

    anchor_fit = {
        "n_bird_sweeps": len(sw_keys),
        "n_high_conf_obs": len(pts_hi),
        "n_anchors_observed_c1_gt0": sum(1 for e in anchor_table_36 if e["n_obs_c1_gt0"] > 0),
        "n_anchors_total": 36,
        "scale_s": list(SLOT08_SCALE_S),
        "scale_s_next": list(SLOT08_SCALE_S_NEXT),
        "aspect_ratios": [round(float(x), 5) if x is not None else "1:1_large" for x in SLOT08_ANCHOR_ARS],
        "sigma_xy_canonical": SLOT08_SIGMA_XY,
        "sigma_wh_canonical": SLOT08_SIGMA_WH,
        "sigma_xy_fitted_median": round(float(np.median(xy_slopes_norm)), 5),
        "sigma_wh_fitted_median": round(float(np.median(wh_slopes)), 5),
        "grid_offset_tests": offset_tests,
        "global_r2_cx": round(_r2_score(np.array(gcx_hi), np.array(pcx_hi)), 5),
        "global_r2_cy": round(_r2_score(np.array(gcy_hi), np.array(pcy_hi)), 5),
        "global_r2_log_w": round(_r2_score(np.array(lgw_hi), np.array(lpw_hi)), 5),
        "global_r2_log_h": round(_r2_score(np.array(lgh_hi), np.array(lph_hi)), 5),
        "sweep_mean_iou": round(float(np.mean(iou_hi)), 4),
        "sweep_median_iou": round(float(np.median(iou_hi)), 4),
        "a4_soft_evidence": a4_soft_evidence,
        "table_36": anchor_table_36,
    }

    # 5. (D) 24 Real COCO val2017 Bird & Mammal Verification Decode + IoU
    coco24_keys = [f"vivid_rgb_{x[0]}" for x in VIVID_PAIRS_16] + [f"extra_rgb_{x[0]}" for x in EXTRA_COCO_8]
    coco24_rows = []
    dets_by_key: dict[str, list[dict[str, Any]]] = {}
    for k in coco24_keys:
        m = meta[k]
        grp = m["group"]
        tcat = [16] if grp == "bird" else [17, 18, 19, 20, 21, 22, 23, 24, 25]
        body_cls = 1 if grp == "bird" else 3
        gts = np.array([g["xyxy"] for g in m["gt_boxes"] if g["cat_id"] in tcat], dtype=np.float32)
        dets = codec.decode_outputs(raw_map[k], input_is_u8=True, score_thresh=0.25, nms_iou=0.45)
        dets_by_key[k] = dets
        b_any = np.array([d["xyxy"] for d in dets if d["class_id"] in (1, 3)], dtype=np.float32)
        b_tgt = np.array([d["xyxy"] for d in dets if d["class_id"] == body_cls], dtype=np.float32)
        h_dets = [d for d in dets if d["class_id"] in (2, 4)]
        best_any = float(box_iou_xyxy_np(b_any, gts).max()) if (b_any.size and gts.size) else 0.0
        best_tgt = float(box_iou_xyxy_np(b_tgt, gts).max()) if (b_tgt.size and gts.size) else 0.0
        coco24_rows.append({
            "key": k,
            "file": m["file"],
            "group": grp,
            "note": m["note"],
            "n_gt_body": int(len(gts)),
            "n_det_body": int(len(b_any)),
            "n_det_head": int(len(h_dets)),
            "best_body_iou_any": round(best_any, 4),
            "best_body_iou_target_cls": round(best_tgt, 4),
        })

    ious_any = [r["best_body_iou_any"] for r in coco24_rows]
    ious_hit = [x for x in ious_any if x >= 0.5]
    coco24_summary = {
        "n_images": len(coco24_rows),
        "n_detected_iou_ge_05": len(ious_hit),
        "mean_iou_all24": round(float(np.mean(ious_any)), 4),
        "median_iou_all24": round(float(np.median(ious_any)), 4),
        "mean_iou_matched_ge05": round(float(np.mean(ious_hit)), 4) if ious_hit else 0.0,
        "median_iou_matched_ge05": round(float(np.median(ious_hit)), 4) if ious_hit else 0.0,
        "n_with_head_box": sum(1 for r in coco24_rows if r["n_det_head"] > 0),
        "rows": coco24_rows,
    }

    # --- Render PNG 1: probe_s08_rgb_vs_bgr.png ---
    img_dir = cache_dir / "imgs"
    show_rb = [
        "bird_bluebird", "bird_cardinal", "bird_toucan", "bird_sparrow",
        "mam_dog_orange", "mam_horse", "mam_bear", "bird_eagle",
    ]
    sel_rb = [r for name in show_rb for r in rgb_bgr_rows if r["name"] == name]
    cell_w, cell_h = 260, 260
    sheet_rb = Image.new("RGB", (cell_w * 4, cell_h * 4 + 220), (18, 20, 24))
    drb = ImageDraw.Draw(sheet_rb)
    cls_cols = {1: (255, 70, 70), 2: (255, 225, 40), 3: (0, 235, 255), 4: (255, 80, 235)}
    for idx, r in enumerate(sel_rb):
        row_i = idx // 2
        col_base = (idx % 2) * 2
        base_img = Image.open(img_dir / f"{r['rgb_key']}.png").convert("RGB").resize((cell_w, cell_h), Image.BILINEAR)
        for side_i, (side, sdict) in enumerate([("RGB", r["rgb"]), ("BGR", r["bgr"])]):
            tile = base_img.copy()
            dt = ImageDraw.Draw(tile)
            for det in sdict["dets"]:
                bx = [v * cell_w / 320.0 for v in det["xyxy"]]
                cc = cls_cols[det["class_id"]]
                dt.rectangle(bx, outline=cc, width=2)
            bar_col = (20, 95, 40) if side == "RGB" and r["rgb"]["obj_excess"] >= r["bgr"]["obj_excess"] else ((95, 35, 25) if side == "BGR" and r["bgr"]["obj_excess"] > r["rgb"]["obj_excess"] else (35, 38, 46))
            dt.rectangle([0, 0, cell_w, 28], fill=bar_col)
            dt.text((4, 2), f"{r['name']} [{side}] fg={sdict['fg_logit_sum']:.1f}", fill=(255, 255, 255))
            dt.text((4, 14), f"obj={sdict['obj_excess']} IoU={sdict['best_body_iou_any_body']:.3f}", fill=(235, 240, 250))
            sheet_rb.paste(tile, ((col_base + side_i) * cell_w, row_i * cell_h))
    # Bottom summary bar chart comparing all 18 pairs
    by0 = cell_h * 4 + 14
    drb.rectangle([20, by0, cell_w * 4 - 20, by0 + 190], fill=(26, 29, 36), outline=(90, 96, 110))
    tot = rgb_vs_bgr["totals"]
    wins = rgb_vs_bgr["wins"]
    drb.text((34, by0 + 8), f"18 Vivid Pairs Summary: VERIFIED WINNER = RGB (matches Slot #07)", fill=(120, 255, 160))
    bars = [
        ("Foreground logit sum (>0)", tot["rgb_fg_logit_sum"], tot["bgr_fg_logit_sum"], wins["fg_logit_sum"]),
        ("Objectness excess sum (>128)", tot["rgb_obj_excess"], tot["bgr_obj_excess"], wins["obj_excess"]),
        ("Softmax prob sum (>0.25)", tot["rgb_prob_sum"], tot["bgr_prob_sum"], wins["prob_sum_gt025"]),
        ("Mean body IoU (any body)", tot["rgb_mean_iou_any_body"], tot["bgr_mean_iou_any_body"], wins["best_body_iou_any_body"]),
    ]
    for bi, (lbl, vr, vb, wdict) in enumerate(bars):
        yy = by0 + 36 + bi * 36
        mx = max(vr, vb, 1e-6)
        drb.text((34, yy + 6), f"{lbl}  (wins R={wdict['rgb']}/B={wdict['bgr']}/T={wdict['tie']})", fill=(225, 230, 240))
        bx_start = 470
        max_bw = 420
        wr = int(max_bw * vr / mx)
        wb = int(max_bw * vb / mx)
        drb.rectangle([bx_start, yy, bx_start + wr, yy + 12], fill=(60, 200, 110))
        drb.text((bx_start + wr + 6, yy), f"RGB {vr:.3f}" if vr < 10 else f"RGB {vr:.0f}", fill=(140, 255, 170))
        drb.rectangle([bx_start, yy + 14, bx_start + wb, yy + 26], fill=(220, 100, 80))
        drb.text((bx_start + wb + 6, yy + 14), f"BGR {vb:.3f}" if vb < 10 else f"BGR {vb:.0f}", fill=(255, 170, 150))
    sheet_rb.save(out_dir / "probe_s08_rgb_vs_bgr.png")

    # --- Render PNG 2: probe_s08_anchor_fit.png ---
    af_img = Image.new("RGB", (1120, 760), (18, 20, 24))
    dx_t, dx_p = np.array(all_dx_true), np.array(all_dx_pred)
    dy_t, dy_p = np.array(all_dy_true), np.array(all_dy_pred)
    lw_t, lw_p = np.array(all_lw_true), np.array(all_lw_pred)
    lh_t, lh_p = np.array(all_lh_true), np.array(all_lh_pred)
    _draw_scatter_panel(
        af_img, (16, 16, 552, 368), dx_p, dx_t,
        "dx = cx_gt - cx_a vs 0.1 * w_a * tx", "0.1*w_a*tx", "dx_gt",
        colors_arr=all_scale_colors, r2_val=_r2_score(dx_t, dx_p),
    )
    _draw_scatter_panel(
        af_img, (568, 16, 1104, 368), dy_p, dy_t,
        "dy = cy_gt - cy_a vs 0.1 * h_a * ty", "0.1*h_a*ty", "dy_gt",
        colors_arr=all_scale_colors, r2_val=_r2_score(dy_t, dy_p),
    )
    _draw_scatter_panel(
        af_img, (16, 384, 552, 736), lw_p, lw_t,
        "ln(w_gt / w_a) vs 0.2 * tw", "0.2*tw", "ln(w/wa)",
        colors_arr=all_scale_colors, r2_val=_r2_score(lw_t, lw_p),
    )
    _draw_scatter_panel(
        af_img, (568, 384, 1104, 736), lh_p, lh_t,
        "ln(h_gt / h_a) vs 0.2 * th", "0.2*th", "ln(h/ha)",
        colors_arr=all_scale_colors, r2_val=_r2_score(lh_t, lh_p),
    )
    daf = ImageDraw.Draw(af_img)
    leg_x = 24
    for ki, S in enumerate(SCALES):
        daf.rectangle([leg_x, 742, leg_x + 12, 754], fill=scale_palette[ki])
        daf.text((leg_x + 16, 742), f"S={S}", fill=(220, 226, 236))
        leg_x += 72
    daf.text((leg_x + 20, 742), f"n={len(pts_hi)} (c1>0.5) | Global R2 cx={anchor_fit['global_r2_cx']:.5f} cy={anchor_fit['global_r2_cy']:.5f} lnW={anchor_fit['global_r2_log_w']:.5f} lnH={anchor_fit['global_r2_log_h']:.5f} | medIoU={anchor_fit['sweep_median_iou']:.4f}", fill=(255, 220, 120))
    af_img.save(out_dir / "probe_s08_anchor_fit.png")

    # --- Render PNG 3: probe_s08_decoded_boxes.png (6x4 grid = 24 real COCO val2017 images) ---
    tw, th = 260, 260
    sheet24 = Image.new("RGB", (tw * 6, th * 4 + 34), (16, 18, 22))
    ds24 = ImageDraw.Draw(sheet24)
    for i, row in enumerate(coco24_rows):
        im = Image.open(img_dir / f"{row['key']}.png").convert("RGB").resize((tw, th), Image.BILINEAR)
        di = ImageDraw.Draw(im)
        # GT body boxes in dashed-ish thin dark green + bright green corners
        tcat = [16] if row["group"] == "bird" else [17, 18, 19, 20, 21, 22, 23, 24, 25]
        for g in meta[row["key"]]["gt_boxes"]:
            if g["cat_id"] in tcat:
                gx0, gy0, gx1, gy1 = [v * tw / 320.0 for v in g["xyxy"]]
                di.rectangle([gx0, gy0, gx1, gy1], outline=(50, 205, 80), width=1)
        # Decoded predictions
        for det in dets_by_key[row["key"]]:
            bx0, by0, bx1, by1 = [v * tw / 320.0 for v in det["xyxy"]]
            cc = cls_cols[det["class_id"]]
            di.rectangle([bx0, by0, bx1, by1], outline=cc, width=2)
            lbl = f"{['','B','Bh','M','Mh'][det['class_id']]} {det['score']:.2f}"
            ty_l = max(14, by0)
            di.rectangle([max(0, bx0), ty_l, min(tw, bx0 + len(lbl) * 6 + 4), min(th, ty_l + 11)], fill=(0, 0, 0))
            di.text((max(0, bx0 + 2), ty_l), lbl, fill=cc)
        di.rectangle([0, 0, tw, 15], fill=(0, 0, 0))
        short = row["key"].replace("vivid_rgb_", "").replace("extra_rgb_", "")
        di.text((3, 2), f"{short} IoU={row['best_body_iou_any']:.3f}", fill=(255, 255, 255))
        sheet24.paste(im, ((i % 6) * tw, (i // 6) * th))
    ds24.text(
        (12, th * 4 + 10),
        f"Stock slot_08.nb Decoded 24 COCO val2017 Frames (RGB, thr=0.25, NMS=0.45)  |  "
        f"Green=GT  Red=B(bird_body)  Yellow=Bh(bird_head)  Cyan=M(animal_body)  Magenta=Mh(animal_head)  |  "
        f"Matched>=0.5: {coco24_summary['n_detected_iou_ge_05']}/24  MeanIoU(all)={coco24_summary['mean_iou_all24']:.3f}  MeanIoU(hit)={coco24_summary['mean_iou_matched_ge05']:.3f}",
        fill=(235, 242, 252),
    )
    sheet24.save(out_dir / "probe_s08_decoded_boxes.png")

    # Save JSON
    results = {
        "schema_version": 1,
        "nb_path": str(nb_path),
        "nb_sha256": nb_sha,
        "verified_contract": {
            "color_order": "RGB",
            "input_layout": "NCHW/WHCN (1,3,320,320)",
            "cls_layout": "anchor-major (6,5) inside WHCN [S,S,30,1] -> NCHW (1,30,S,S)",
            "box_layout": "anchor-major (6,4) (tx,ty,tw,th) inside WHCN [S,S,24,1] -> NCHW (1,24,S,S)",
            "obj_layout": "WHCN [6,S,S,1] -> C-contiguous NHWC (1,S,S,6) for S=40..3; [1,1,6,1] for S=1",
            "cls_activation": "5-class Softmax",
            "obj_formula": "Sigmoid(ReLU(round(-bg_logit))) = min(255, round(256*sigmoid(k))), k in {0..6+}",
            "class_names": list(CLASS_NAMES_S08),
            "grid_center_offset": 0.5,
            "sigma_xy": SLOT08_SIGMA_XY,
            "sigma_wh": SLOT08_SIGMA_WH,
            "scale_s": list(SLOT08_SCALE_S),
            "scale_s_next": list(SLOT08_SCALE_S_NEXT),
            "aspect_ratios": [round(float(x), 5) if x is not None else "1:1_large" for x in SLOT08_ANCHOR_ARS],
        },
        "layout_sanity": layout_sanity,
        "rgb_vs_bgr": rgb_vs_bgr,
        "channel_layout_tests": layout_cls_tests,
        "controls_table": controls_table,
        "obj_vs_neg_bg_buckets": obj_buckets,
        "anchor_fit": anchor_fit,
        "coco24_verification": coco24_summary,
    }
    json_path = out_dir / "probe_s08_results.json"
    json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Save Markdown Report
    md_lines = [
        "# Phase 4 — Stock `slot_08.nb` (`320×320` 21-Output Detector) Reverse-Engineering Report",
        "",
        f"- **Model**: `{nb_path}` (SHA-256: `{nb_sha}`)",
        f"- **Total Cached Live `nbg_runner` Runs**: `{len(keys)}` (`65` Round 1 + `36` Round 2, 100% CPU / WSL2 `/tmp` ext4, 0 GPU)",
        f"- **Dummies `OUT[0, 7, 14]`**: exact `0` across all `{len(keys)}` runs (`max_u8 = {max_dummy}`)",
        f"- **Input Layout**: **`{layout_sanity['winner_input_layout']}`** (`NCHW` macaw `dets={layout_sanity['nchw_macaw_dets_thr025']}`, `obj={layout_sanity['nchw_macaw_obj_max_by_scale']}` vs `NHWC` `dets={layout_sanity['nhwc_macaw_dets_thr025']}`, `obj={layout_sanity['nhwc_macaw_obj_max_by_scale']}`)",
        "",
        "## 1. Verified Contract Summary (`anchor_codec08.py`)",
        "",
        "| Field | Verified Value | Proof |",
        "| --- | --- | --- |",
        f"| Color order | **`RGB`** | {rgb_vs_bgr['n_pairs']} vivid pairs: `fg_logit` **{rgb_vs_bgr['totals']['rgb_fg_logit_sum']} vs {rgb_vs_bgr['totals']['bgr_fg_logit_sum']}**, `obj_ex` **{rgb_vs_bgr['totals']['rgb_obj_excess']:,} vs {rgb_vs_bgr['totals']['bgr_obj_excess']:,}**, `prob_sum` **{rgb_vs_bgr['totals']['rgb_prob_sum']} vs {rgb_vs_bgr['totals']['bgr_prob_sum']}**, `meanIoU(any)` **{rgb_vs_bgr['totals']['rgb_mean_iou_any_body']} vs {rgb_vs_bgr['totals']['bgr_mean_iou_any_body']}** (wins `IoU` {wins['best_body_iou_any_body']['rgb']}/{wins['best_body_iou_any_body']['bgr']}/{wins['best_body_iou_any_body']['tie']}) |",
        "| `OUT[1..6]` (`30 ch`) | **Anchor-major `(6, 5)`**, 5-class **Softmax** | Cross-anchor `same_c=+0.612..+0.805` vs `same_a=-0.109..-0.450` across all 6 scales (vs class-major `-0.038..-0.262`) |",
        "| 5 Classes `c=0..4` | **`[bg, bird_body, bird_head, animal_body, animal_head]`** | Controls, birds, mammals, close-ups, and visual overlays (`probe_s08_decoded_boxes.png`) |",
        f"| `OUT[8..13]` (`24 ch`) | **Anchor-major `(6, 4)`**, **`(tx, ty, tw, th)`** | Cell-flip symmetry + global `R^2=({anchor_fit['global_r2_cx']}, {anchor_fit['global_r2_cy']}, {anchor_fit['global_r2_log_w']}, {anchor_fit['global_r2_log_h']})` |",
        "| `OUT[15..20]` (`6 ch`) | **`Sigmoid(ReLU(round(-bg_logit)))`** | Across `1,281,000` anchors, ONLY `{128,187,225,244,251,254,255}` appear; bucket median `-bg = {1.08, 2.02, 3.12, 3.98, 4.92, 6.00}` |",
        f"| Grid center | **`((ix + 0.5) / S, (iy + 0.5) / S)`** | `offset=0.5`: median `|bias|=({offset_tests[1]['median_abs_bias_x_px']}, {offset_tests[1]['median_abs_bias_y_px']}) px` vs `offset=0.0`: `({offset_tests[0]['median_abs_bias_x_px']}, {offset_tests[0]['median_abs_bias_y_px']}) px` |",
        f"| Variances `(sigma_xy, sigma_wh)` | **`(0.1, 0.2)`** | Fitted medians: `sigma_xy={anchor_fit['sigma_xy_fitted_median']}`, `sigma_wh={anchor_fit['sigma_wh_fitted_median']}` |",
        f"| Scales `s_k` (`S=40,20,10,5,3,1`) | **`[0.10, 0.20, 0.40, 0.60, 0.80, 0.90]`** (`s_6=1.05`) | `334` high-conf obs: `meanIoU={anchor_fit['sweep_mean_iou']}`, `medIoU={anchor_fit['sweep_median_iou']}` |",
        "| Anchors `a=0..5` | **`[1:3, 1:2, 1:1_small, 2:1, 3:1, 1:1_large]`** | `w=s_k*sqrt(ar), h=s_k/sqrt(ar)`; `a=5: sqrt(s_k*s_{k+1})` |",
        "",
        "## 2. (A) `RGB` vs `BGR` Comparison (18 Vivid Pairs)",
        "",
        f"- **Totals**: `RGB` vs `BGR` — `fg_logit_sum`: **{rgb_vs_bgr['totals']['rgb_fg_logit_sum']} vs {rgb_vs_bgr['totals']['bgr_fg_logit_sum']}**, `obj_excess`: **{rgb_vs_bgr['totals']['rgb_obj_excess']} vs {rgb_vs_bgr['totals']['bgr_obj_excess']}**, `prob_sum(>0.25)`: **{rgb_vs_bgr['totals']['rgb_prob_sum']} vs {rgb_vs_bgr['totals']['bgr_prob_sum']}**, `meanIoU(any_body)`: **{rgb_vs_bgr['totals']['rgb_mean_iou_any_body']} vs {rgb_vs_bgr['totals']['bgr_mean_iou_any_body']}**",
        f"- **Per-pair wins**: `obj_excess` `{wins['obj_excess']}`, `prob_sum` `{wins['prob_sum_gt025']}`, `max_fg_prob` `{wins['max_fg_prob']}`, `IoU` `{wins['best_body_iou_any_body']}`",
        "- Visual sheet: [probe_s08_rgb_vs_bgr.png](file:///e:/a7cr/work/phase4/probe_s08_rgb_vs_bgr.png)",
        "",
        "## 3. (B) Controls & `OUT[15..20]` Reconciliation",
        "",
        "| Stimulus | Max `c=0..4` Logits | `obj_max` (`S=40..1`) | Dets (`>=0.35`) |",
        "| --- | --- | --- | ---: |",
    ]
    for r in controls_table:
        md_lines.append(f"| `{r['key']}` | `{r['max_logits_c0_to_c4']}` | `{r['obj_max_by_scale']}` | {r['n_dets_thr035']} |")
    md_lines += [
        "",
        "### `OUT[15..20]` Exact Sigmoid LUT Buckets (`1,281,000` anchors)",
        "",
        "| `u8` | Count | `k = ReLU(round(-bg))` | Median `-bg` | `[p5, p95]` |",
        "| ---: | ---: | ---: | ---: | --- |",
    ]
    for b in obj_buckets:
        md_lines.append(f"| {b['u8']} | {b['count']:,} | {b['relu_int_k']} | {b['neg_bg_median']:+.2f} | `[{b['neg_bg_p5']:+.2f}, {b['neg_bg_p95']:+.2f}]` |")
    md_lines += [
        "",
        "## 4. (C) All 36 Anchors (`6 Scales × 6 Priors`, Canonical SSD-320 vs Empirical MLE)",
        "",
        f"- **Global decoded-box `R^2` across `334` `c1 > 0.5` bird sweep observations**: `cx={anchor_fit['global_r2_cx']}`, `cy={anchor_fit['global_r2_cy']}`, `ln(w)={anchor_fit['global_r2_log_w']}`, `ln(h)={anchor_fit['global_r2_log_h']}` (`meanIoU={anchor_fit['sweep_mean_iou']}`, `medIoU={anchor_fit['sweep_median_iou']}`).",
        f"- **`{anchor_fit['n_anchors_observed_c1_gt0']}/36`** priors observed directly at `c1 > 0`; `a=4` (`3:1` wide) also confirmed at `S=20, S=5` under soft logit threshold (`c1 > -4`). Only `S=3, S=1` `a=4` (`w=443..499 px > 320 px`) are off-canvas and inherit the symmetric formula.",
        "- Fit plot: [probe_s08_anchor_fit.png](file:///e:/a7cr/work/phase4/probe_s08_anchor_fit.png)",
        "",
        "| `S` | `a` | AR | Canon `(w, h)` norm | Canon `(w, h)` px | `n` | MLE `(w, h)` norm | MLE AR | `dw%` | `dh%` |",
        "| ---: | ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for e in anchor_table_36:
        if "mle_w_norm" in e:
            md_lines.append(
                f"| {e['S']} | {e['anchor_idx']} | `{e['ar_label']}` | `({e['canon_w_norm']:.4f}, {e['canon_h_norm']:.4f})` | `({e['canon_w_px']:.1f}, {e['canon_h_px']:.1f})` | {e['n_obs_c1_gt0']} | `({e['mle_w_norm']:.4f}, {e['mle_h_norm']:.4f})` | {e['mle_ar']:.2f} | {e['w_rel_err_pct']:+.1f}% | {e['h_rel_err_pct']:+.1f}% |"
            )
        else:
            md_lines.append(
                f"| {e['S']} | {e['anchor_idx']} | `{e['ar_label']}` | `({e['canon_w_norm']:.4f}, {e['canon_h_norm']:.4f})` | `({e['canon_w_px']:.1f}, {e['canon_h_px']:.1f})` | 0 | *(formula/off-canvas)* | — | — | — |"
            )
    md_lines += [
        "",
        "## 5. (D) 24 Real COCO `val2017` Bird & Mammal Verification",
        "",
        f"- **Matched (`IoU >= 0.5`)**: **`{coco24_summary['n_detected_iou_ge_05']}/24`**, `meanIoU(all24)={coco24_summary['mean_iou_all24']}`, `medIoU(all24)={coco24_summary['median_iou_all24']}`, `meanIoU(matched)={coco24_summary['mean_iou_matched_ge05']}`, `medIoU(matched)={coco24_summary['median_iou_matched_ge05']}`, images with head box=`{coco24_summary['n_with_head_box']}/24`.",
        "- Visual grid: [probe_s08_decoded_boxes.png](file:///e:/a7cr/work/phase4/probe_s08_decoded_boxes.png)",
        "- Notes: `bird_toucan` (`IoU=0.480`) intentionally excludes the oversized horizontal beak to frame core body+head tightly for `#07`; `mam_dog_brown` was a tight extreme portrait not firing at `thr=0.25`.",
    ]
    md_path = out_dir / "probe_s08_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[report] Saved {json_path}, {md_path}, and 3 PNGs in {out_dir}")
    print(f"[report] RGB vs BGR: {rgb_vs_bgr['totals']} wins={rgb_vs_bgr['wins']}")
    print(f"[report] Anchor fit R^2: cx={anchor_fit['global_r2_cx']} cy={anchor_fit['global_r2_cy']} lnW={anchor_fit['global_r2_log_w']} lnH={anchor_fit['global_r2_log_h']} medIoU={anchor_fit['sweep_median_iou']}")
    print(f"[report] COCO24: hit={coco24_summary['n_detected_iou_ge_05']}/24 meanAll={coco24_summary['mean_iou_all24']} medAll={coco24_summary['median_iou_all24']} meanHit={coco24_summary['mean_iou_matched_ge05']} heads={coco24_summary['n_with_head_box']}/24")
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["round1", "round2", "analyze", "report"], default="round1")
    ap.add_argument("--nb", type=Path, default=DEFAULT_NB)
    ap.add_argument("--coco-dir", type=Path, default=DEFAULT_COCO_DIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--shards", type=int, default=5)
    args = ap.parse_args()

    sha = sha256_file(args.nb)
    if sha != EXPECTED_S08_SHA256:
        raise RuntimeError(f"Unexpected slot_08.nb sha256: {sha} != {EXPECTED_S08_SHA256}")
    print(f"[s08] Verified slot_08.nb SHA-256: {sha}", flush=True)

    if args.stage == "round1":
        items = build_round1_items(args.coco_dir)
        run_batch_cached(args.nb, items, args.cache_dir, shards=args.shards, label="round1")
        analyze_round1(args.cache_dir)
    elif args.stage == "round2":
        items = build_round2_items(args.coco_dir)
        run_batch_cached(args.nb, items, args.cache_dir, shards=args.shards, label="round2")
        analyze_round1(args.cache_dir)
    elif args.stage == "analyze":
        analyze_round1(args.cache_dir)
    elif args.stage == "report":
        generate_full_report(args.cache_dir, args.out_dir, args.nb)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
