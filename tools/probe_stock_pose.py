#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Empirically probe stock α7CR 2.01 pose NBG (slot_12.nb) via TIM-VX emulator.

Determines:
  1. RGB vs BGR channel order
  2. Heatmap channel index (0..18) -> anatomical keypoint mapping
  3. PAF channel pair (0..39) -> limb direction & sign mapping
  4. Left/right symmetry via horizontal flip
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from fursuit_pose.timvx_bridge import run_nbg_raw

# Stock slot #12 contract from default.nab
SLOT12_W, SLOT12_H = 416, 288
OUT_W, OUT_H = 52, 36
PAF_SCALE, PAF_ZP = 0.0072685247, 127
HM_SCALE, HM_ZP = 0.0042567574, 8


def draw_person(w: int = SLOT12_W, h: int = SLOT12_H, *, flip: bool = False) -> tuple[Image.Image, dict[str, tuple[float, float]]]:
    """Render an asymmetric shaded human figure with known ground-truth part locations."""
    img = Image.new("RGB", (w, h), (225, 228, 232))
    draw = ImageDraw.Draw(img)
    # Soft studio floor band
    draw.rectangle([0, int(h * 0.86), w, h], fill=(180, 175, 168))

    cx = w * 0.5
    # Anatomical ground truth (subject's own left/right facing the camera)
    # On unflipped image: subject's RIGHT side is on viewer's LEFT (x < cx).
    pts = {
        "nose": (cx, 66),
        "neck": (cx, 96),
        "r_eye": (cx - 8, 58),
        "l_eye": (cx + 8, 58),
        "r_ear": (cx - 17, 63),
        "l_ear": (cx + 17, 63),
        "r_sho": (cx - 32, 102),
        "l_sho": (cx + 32, 102),
        # Asymmetric pose: subject's LEFT arm raised up, RIGHT arm hanging down-out
        "l_elb": (cx + 62, 76),
        "l_wri": (cx + 84, 46),
        "r_elb": (cx - 46, 146),
        "r_wri": (cx - 56, 186),
        "r_hip": (cx - 20, 178),
        "l_hip": (cx + 20, 178),
        "r_knee": (cx - 24, 224),
        "l_knee": (cx + 28, 222),
        "r_ank": (cx - 26, 268),
        "l_ank": (cx + 34, 266),
    }

    # Draw legs (jeans)
    for hip, knee, ank in (("r_hip", "r_knee", "r_ank"), ("l_hip", "l_knee", "l_ank")):
        draw.line([pts[hip], pts[knee]], fill=(45, 72, 120), width=22)
        draw.line([pts[knee], pts[ank]], fill=(38, 60, 105), width=18)
        x, y = pts[ank]
        draw.ellipse([x - 10, y - 5, x + 12, y + 8], fill=(35, 35, 40))

    # Draw torso (dark sweater)
    draw.polygon(
        [
            (pts["r_sho"][0] - 8, pts["r_sho"][1] - 4),
            (pts["l_sho"][0] + 8, pts["l_sho"][1] - 4),
            (pts["l_hip"][0] + 4, pts["l_hip"][1] + 6),
            (pts["r_hip"][0] - 4, pts["r_hip"][1] + 6),
        ],
        fill=(48, 56, 70),
    )

    # Draw arms (sleeves + skin hands)
    for sho, elb, wri in (("r_sho", "r_elb", "r_wri"), ("l_sho", "l_elb", "l_wri")):
        draw.line([pts[sho], pts[elb]], fill=(48, 56, 70), width=16)
        draw.line([pts[elb], pts[wri]], fill=(224, 184, 152), width=13)
        for j in (sho, elb):
            x, y = pts[j]
            draw.ellipse([x - 8, y - 8, x + 8, y + 8], fill=(48, 56, 70))
        x, y = pts[wri]
        draw.ellipse([x - 7, y - 7, x + 7, y + 7], fill=(224, 184, 152))

    # Neck
    draw.rectangle([cx - 9, 78, cx + 9, 100], fill=(212, 170, 138))

    # Head + hair + face features
    hx, hy = pts["nose"]
    # Hair back/top
    draw.ellipse([hx - 21, hy - 28, hx + 21, hy + 10], fill=(42, 32, 26))
    # Ears
    for ek in ("r_ear", "l_ear"):
        ex, ey = pts[ek]
        draw.ellipse([ex - 4, ey - 7, ex + 4, ey + 7], fill=(218, 176, 144))
    # Face oval
    draw.ellipse([hx - 17, hy - 18, hx + 17, hy + 20], fill=(232, 192, 160))
    # Bangs
    draw.pieslice([hx - 18, hy - 27, hx + 18, hy - 2], 180, 360, fill=(42, 32, 26))
    # Eyes (dark iris on white sclera)
    for ek in ("r_eye", "l_eye"):
        ex, ey = pts[ek]
        draw.ellipse([ex - 4, ey - 3, ex + 4, ey + 3], fill=(248, 248, 248))
        draw.ellipse([ex - 2, ey - 2, ex + 2, ey + 2], fill=(25, 22, 20))
    # Nose shadow
    draw.polygon([(hx, hy - 4), (hx - 3, hy + 3), (hx + 3, hy + 3)], fill=(198, 152, 122))
    # Mouth
    draw.line([(hx - 6, hy + 10), (hx + 6, hy + 10)], fill=(168, 92, 86), width=2)

    if flip:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        swapped = {}
        for k, (x, y) in pts.items():
            nk = k
            if k.startswith("l_"):
                nk = "r_" + k[2:]
            elif k.startswith("r_"):
                nk = "l_" + k[2:]
            swapped[nk] = (w - 1 - x, y)
        pts = swapped
    return img, pts


def nearest_part(x: float, y: float, pts: dict[str, tuple[float, float]]) -> tuple[str, float]:
    best_name, best_d = "?", 1e9
    for name, (px, py) in pts.items():
        d = float(np.hypot(x - px, y - py))
        if d < best_d:
            best_name, best_d = name, d
    return best_name, best_d


def probe_one(nb_path: Path, img: Image.Image, pts: dict[str, tuple[float, float]], order: str, label: str) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(img, dtype=np.uint8)  # HWC RGB
    if order == "BGR":
        arr = arr[:, :, ::-1].copy()
    inp = np.transpose(arr, (2, 0, 1))[None, ...]  # NCHW -> identical memory order to TIM-VX WHCN
    paf_u8, hm_u8 = run_nbg_raw(
        nb_path,
        [inp],
        [(1, 40, OUT_H, OUT_W), (1, 19, OUT_H, OUT_W)],
    )
    paf = (paf_u8[0].astype(np.float32) - PAF_ZP) * PAF_SCALE
    hm = (hm_u8[0].astype(np.float32) - HM_ZP) * HM_SCALE

    print(f"\n=== {label} ({order}) ===")
    print(f"paf_u8 range=[{paf_u8.min()},{paf_u8.max()}] deq=[{paf.min():.3f},{paf.max():.3f}]")
    print(f"hm_u8  range=[{hm_u8.min()},{hm_u8.max()}]  deq=[{hm.min():.3f},{hm.max():.3f}]")
    fg_sum = float(hm[:18].clip(min=0).max(axis=(1, 2)).sum())
    print(f"sum of 18-ch peak confidences = {fg_sum:.3f}")
    print("Heatmaps (ch: max_val @ (x, y) -> nearest GT part, dist):")
    from fursuit_pose.schema import KEYPOINT_NAMES, PAF_LIMB_PAIRS
    for c in range(19):
        ch = hm[c]
        iy, ix = np.unravel_index(int(np.argmax(ch)), ch.shape)
        x = (ix + 0.5) * (SLOT12_W / OUT_W)
        y = (iy + 0.5) * (SLOT12_H / OUT_H)
        part, dist = nearest_part(x, y, pts)
        print(f"  ch{c:2d} [{KEYPOINT_NAMES[c]:<10s}]: val={ch[iy, ix]:.3f} (u8={int(hm_u8[0, c, iy, ix]):3d}) @ ({x:5.1f},{y:5.1f}) [grid {ix:2d},{iy:2d}] -> {part:<7s} (d={dist:4.1f}px)")

    print("PAFs (pair p: peak |v| @ (x, y) vec=(vx, vy)):")
    for p in range(20):
        vx_map, vy_map = paf[2 * p], paf[2 * p + 1]
        mag = np.hypot(vx_map, vy_map)
        iy, ix = np.unravel_index(int(np.argmax(mag)), mag.shape)
        x = (ix + 0.5) * (SLOT12_W / OUT_W)
        y = (iy + 0.5) * (SLOT12_H / OUT_H)
        part, dist = nearest_part(x, y, pts)
        a, b = PAF_LIMB_PAIRS[p]
        edge = f"{KEYPOINT_NAMES[a]}->{KEYPOINT_NAMES[b]}"
        print(f"  p{p:2d} [{edge:<22s}]: |v|={mag[iy, ix]:.3f} @ ({x:5.1f},{y:5.1f}) v=({vx_map[iy, ix]:+.2f},{vy_map[iy, ix]:+.2f}) near={part:<7s} (d={dist:4.1f})")
    return paf, hm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb", required=True, help="Path to unpacked stock slot_12.nb")
    ap.add_argument("--image", help="Optional real image path to also test")
    args = ap.parse_args()

    nb = Path(args.nb)
    img, pts = draw_person(flip=False)
    probe_one(nb, img, pts, "RGB", "synthetic_unflipped")
    probe_one(nb, img, pts, "BGR", "synthetic_unflipped")

    img_f, pts_f = draw_person(flip=True)
    probe_one(nb, img_f, pts_f, "RGB", "synthetic_flipped")

    if args.image:
        real = Image.open(args.image).convert("RGB").resize((SLOT12_W, SLOT12_H))
        probe_one(nb, real, pts, "RGB", f"real:{args.image}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
