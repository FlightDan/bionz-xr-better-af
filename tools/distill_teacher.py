#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Batch-run stock α7CR 2.01 pose NBG (.nb) over human images to save distillation targets (.npz).

Saves raw UINT8 outputs (`paf_u8`, `hm_u8`) matching the exact stock slot contract so
training can apply teacher-student MSE distillation to prevent human pose forgetting.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from fursuit_pose.schema import SLOT_SPECS
from fursuit_pose.timvx_bridge import run_nbg_raw


def preprocess_letterbox(img: Image.Image, dst_w: int, dst_h: int, color_order: str) -> np.ndarray:
    src_w, src_h = img.size
    scale = min(dst_w / max(1, src_w), dst_h / max(1, src_h))
    new_w, new_h = max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))
    resized = img.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (dst_w, dst_h), (114, 114, 114))
    pad_x = int(round((dst_w - new_w) * 0.5))
    pad_y = int(round((dst_h - new_h) * 0.5))
    canvas.paste(resized, (pad_x, pad_y))
    arr = np.asarray(canvas, dtype=np.uint8)
    if color_order == "BGR":
        arr = arr[:, :, ::-1].copy()
    # Contiguous NCHW matches TIM-VX WHCN memory layout
    return np.transpose(arr, (2, 0, 1))[None, ...]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nb", required=True, help="Unpacked stock slot_12.nb / slot_13.nb / slot_01.nb")
    ap.add_argument("--slot", type=int, default=12, choices=sorted(SLOT_SPECS))
    ap.add_argument("--image-dir", required=True, help="Directory of human training images")
    ap.add_argument("--out-dir", required=True, help="Output directory for .npz teacher maps")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on processed images (0 = all)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    spec = SLOT_SPECS[args.slot]
    img_dir = Path(args.image_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in exts)
    if args.limit > 0:
        images = images[: args.limit]

    gh, gw = spec.in_h // 8, spec.in_w // 8
    done = 0
    for img_path in images:
        out_npz = out_dir / f"{img_path.stem}.npz"
        if out_npz.exists() and not args.overwrite:
            continue
        img = Image.open(img_path).convert("RGB")
        inp = preprocess_letterbox(img, spec.in_w, spec.in_h, spec.color_order)
        paf_u8, hm_u8 = run_nbg_raw(
            args.nb,
            [inp],
            [(1, 40, gh, gw), (1, 19, gh, gw)],
        )
        np.savez_compressed(
            out_npz,
            paf_u8=paf_u8,
            hm_u8=hm_u8,
            slot_id=np.int32(spec.slot_id),
            color_order=np.array(spec.color_order),
        )
        done += 1
        print(f"[distill-teacher] {done}/{len(images)} -> {out_npz.name}")
    print(f"[distill-teacher] Finished ({done} new files in {out_dir})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
