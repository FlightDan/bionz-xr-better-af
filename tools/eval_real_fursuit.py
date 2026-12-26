#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Evaluate and visualize Stock vs Plan-A pose NBG predictions on real fursuit & human photos."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from fursuit_pose.schema import KEYPOINT_NAMES, PAF_LIMB_PAIRS, SLOT_SPECS

CATEGORY_TITLES = {
    "toony": "Western Toony Fursuit",
    "kemono": "Japanese Kemono Fursuit",
    "realistic": "Realistic Fursuit",
    "human": "Human Control",
}

KP_COLORS = {
    "nose": (255, 70, 70),
    "l_eye": (0, 255, 130),
    "r_eye": (0, 200, 255),
    "l_ear": (255, 225, 0),
    "r_ear": (255, 150, 0),
    "neck": (255, 0, 255),
}


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def load_annotations(json_paths: list[Path]) -> dict[str, dict]:
    records: dict[str, dict] = {}
    for jp in json_paths:
        if not jp.is_file():
            continue
        data = json.loads(jp.read_text())
        by_id = {im["id"]: im for im in data["images"]}
        for ann in data["annotations"]:
            im_info = by_id[ann["image_id"]]
            stem = Path(im_info["file_name"]).stem
            kps = np.asarray(ann["keypoints"], dtype=np.float32).reshape(19, 3)
            if stem not in records:
                records[stem] = {
                    "file": im_info["file_name"],
                    "category": im_info.get("category", "unknown"),
                    "split": im_info.get("split", "unknown"),
                    "kps": kps,
                    "kps_list": [kps],
                }
            else:
                records[stem]["kps_list"].append(kps)
    return records


def decode_hm_peaks(npz_path: Path, slot_id: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Return (hm_deq [19, H/8, W/8], peaks [19, 3] with cols (x_px, y_px, conf))."""
    spec = SLOT_SPECS[slot_id]
    z = np.load(npz_path)
    hm_u8 = z["hm_u8"][0]  # [19, gh, gw]
    hm = (hm_u8.astype(np.float32) - spec.hm_zp) * spec.hm_scale
    gh, gw = hm.shape[1], hm.shape[2]
    sx, sy = spec.in_w / gw, spec.in_h / gh
    peaks = np.zeros((19, 3), dtype=np.float32)
    for c in range(19):
        iy, ix = np.unravel_index(int(np.argmax(hm[c])), (gh, gw))
        peaks[c, 0] = (ix + 0.5) * sx
        peaks[c, 1] = (iy + 0.5) * sy
        peaks[c, 2] = hm[c, iy, ix]
    return hm, peaks


def compute_image_metrics(gt_kps_or_list: np.ndarray | list[np.ndarray], peaks: np.ndarray) -> dict:
    if isinstance(gt_kps_or_list, list):
        candidates = [compute_image_metrics(g, peaks) for g in gt_kps_or_list]
        best = min(
            enumerate(candidates),
            key=lambda it: (
                it[1]["head"]["err_px"] if it[1]["head"]["err_px"] is not None else 1e9,
                it[1]["body"]["err_px"] if it[1]["body"]["err_px"] is not None else 1e9,
            ),
        )
        res = dict(best[1])
        res["matched_instance"] = best[0]
        res["n_instances"] = len(candidates)
        return res

    gt_kps = gt_kps_or_list
    # Shoulder width normalization (fallback to 100px if missing)
    if gt_kps[5, 2] > 0 and gt_kps[6, 2] > 0:
        d_norm = float(np.hypot(gt_kps[5, 0] - gt_kps[6, 0], gt_kps[5, 1] - gt_kps[6, 1]))
    else:
        d_norm = 100.0
    pck_thresh = 0.2 * d_norm

    def group_stats(indices: list[int]) -> dict:
        errs, confs, hits = [], [], []
        for idx in indices:
            if gt_kps[idx, 2] <= 0:
                continue
            err = float(np.hypot(peaks[idx, 0] - gt_kps[idx, 0], peaks[idx, 1] - gt_kps[idx, 1]))
            errs.append(err)
            confs.append(float(peaks[idx, 2]))
            hits.append(1.0 if err <= pck_thresh else 0.0)
        return {
            "n": len(errs),
            "conf_mean": float(np.mean(confs)) if confs else None,
            "err_px": float(np.mean(errs)) if errs else None,
            "pck20": float(np.mean(hits)) if hits else None,
            "err_by_idx": {KEYPOINT_NAMES[i]: round(float(np.hypot(peaks[i, 0] - gt_kps[i, 0], peaks[i, 1] - gt_kps[i, 1])), 1)
                           for i in indices if gt_kps[i, 2] > 0},
            "conf_by_idx": {KEYPOINT_NAMES[i]: round(float(peaks[i, 2]), 3)
                            for i in indices if gt_kps[i, 2] > 0},
        }

    return {
        "shoulder_px": round(d_norm, 1),
        "pck20_thresh_px": round(pck_thresh, 1),
        "nose": group_stats([0]),
        "eyes": group_stats([1, 2]),
        "ears": group_stats([3, 4]),
        "head": group_stats([0, 1, 2, 3, 4]),
        "neck": group_stats([17]),
        "body": group_stats([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]),
    }


def summarize_group(items: list[dict], group_key: str) -> dict:
    errs, confs, hits = [], [], []
    for it in items:
        g = it[group_key]
        if g["n"] > 0:
            errs.extend([g["err_px"]] * g["n"])
            confs.extend([g["conf_mean"]] * g["n"])
            hits.extend([g["pck20"]] * g["n"])
    return {
        "n_kps": len(errs),
        "conf_mean": round(float(np.mean(confs)), 3) if confs else None,
        "err_px": round(float(np.mean(errs)), 1) if errs else None,
        "pck20": round(float(np.mean(hits)) * 100.0, 1) if hits else None,
    }


def overlay_heatmap(base: Image.Image, hm: np.ndarray) -> Image.Image:
    """Blend max(nose, l_eye, r_eye) heatmap glow onto the RGB image."""
    face_hm = np.clip(hm[[0, 1, 2]].max(axis=0), 0.0, 1.0)
    up = np.asarray(
        Image.fromarray((face_hm * 255.0).astype(np.uint8)).resize(base.size, Image.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    rgb = np.asarray(base, dtype=np.float32)
    # Warm red-yellow-green overlay weighted by heatmap strength
    alpha = np.clip((up - 0.05) * 0.72, 0.0, 0.58)[:, :, None]
    heat = np.zeros_like(rgb)
    heat[:, :, 0] = np.clip(up * 2.0, 0.0, 1.0) * 255.0
    heat[:, :, 1] = np.clip(up * 1.4 - 0.25, 0.0, 1.0) * 255.0
    heat[:, :, 2] = 20.0
    out = rgb * (1.0 - alpha) + heat * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def draw_pose_tile(
    base: Image.Image,
    kps_or_peaks: np.ndarray | list[np.ndarray],
    *,
    is_gt: bool,
    hm: np.ndarray | None = None,
    header: str = "",
    badge: str = "",
    conf_thresh: float = 0.05,
) -> Image.Image:
    im = overlay_heatmap(base, hm) if hm is not None else base.copy()
    d = ImageDraw.Draw(im)
    f_hdr = _load_font(12)
    f_bdg = _load_font(11)

    inst_list = kps_or_peaks if isinstance(kps_or_peaks, list) else [kps_or_peaks]
    for arr in inst_list:
        def visible(i: int) -> bool:
            return (arr[i, 2] > 0) if is_gt else (arr[i, 2] >= conf_thresh)

        for a, b in PAF_LIMB_PAIRS:
            if visible(a) and visible(b):
                xa, ya = float(arr[a, 0]), float(arr[a, 1])
                xb, yb = float(arr[b, 0]), float(arr[b, 1])
                lcol = (255, 240, 60) if (a < 5 or b < 5) else (100, 210, 255)
                d.line([(xa, ya), (xb, yb)], fill=lcol, width=2)

        for i, name in enumerate(KEYPOINT_NAMES):
            if not visible(i):
                continue
            x, y = float(arr[i, 0]), float(arr[i, 1])
            col = KP_COLORS.get(name, (235, 235, 235))
            rad = 4 if name in KP_COLORS else 3
            d.ellipse([x - rad, y - rad, x + rad, y + rad], fill=col, outline=(0, 0, 0), width=1)

    if header:
        d.rectangle([0, 0, im.width, 19], fill=(15, 18, 24))
        d.text((6, 3), header, fill=(245, 245, 245), font=f_hdr)
    if badge:
        d.rectangle([0, im.height - 19, im.width, im.height], fill=(15, 18, 24))
        d.text((6, im.height - 16), badge, fill=(140, 245, 180) if "Plan-A" in header else (255, 220, 120), font=f_bdg)
    return im


def print_summary_table(title: str, results: dict[str, dict], recs: dict[str, dict]) -> dict:
    print(f"\n=== {title} ===")
    print(f"{'ID':<15} {'Split':<6} {'EyeC':>6} {'EyeE':>6} {'NosC':>6} {'NosE':>6} {'EarC':>6} {'EarE':>6} {'BodC':>6} {'BodE':>6} {'HdPCK':>6} {'BdPCK':>6}")
    summary = {}
    for stem in sorted(recs.keys()):
        if stem not in results:
            continue
        m = results[stem]
        sp = recs[stem]["split"]
        def _f(v, fmt=".3f"):
            return f"{v:{fmt}}" if v is not None else "  -  "
        print(
            f"{stem:<15} {sp:<6} "
            f"{_f(m['eyes']['conf_mean']):>6} {_f(m['eyes']['err_px'], '.1f'):>6} "
            f"{_f(m['nose']['conf_mean']):>6} {_f(m['nose']['err_px'], '.1f'):>6} "
            f"{_f(m['ears']['conf_mean']):>6} {_f(m['ears']['err_px'], '.1f'):>6} "
            f"{_f(m['body']['conf_mean']):>6} {_f(m['body']['err_px'], '.1f'):>6} "
            f"{_f(m['head']['pck20']*100 if m['head']['pck20'] is not None else None, '.0f'):>5}% "
            f"{_f(m['body']['pck20']*100 if m['body']['pck20'] is not None else None, '.0f'):>5}%"
        )

    for cat in ("toony", "kemono", "realistic", "human"):
        for sp in ("train", "test", "all"):
            items = [
                results[s] for s, r in recs.items()
                if r["category"] == cat and s in results and (sp == "all" or r["split"] == sp)
            ]
            if not items:
                continue
            key = f"{cat}_{sp}"
            summary[key] = {
                "n_imgs": len(items),
                "eyes": summarize_group(items, "eyes"),
                "nose": summarize_group(items, "nose"),
                "ears": summarize_group(items, "ears"),
                "head": summarize_group(items, "head"),
                "body": summarize_group(items, "body"),
            }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--ann-json", action="append", required=True, help="COCO JSON path(s)")
    ap.add_argument("--stock-preds", required=True)
    ap.add_argument("--custom-preds", help="Optional Plan-A custom_slot_12.nb prediction dir")
    ap.add_argument("--slot", type=int, default=12)
    ap.add_argument("--out-json", help="Save metrics JSON")
    ap.add_argument("--render-dir", help="Save side-by-side eval_<cat>.png panels")
    args = ap.parse_args()

    img_dir = Path(args.img_dir)
    recs = load_annotations([Path(p) for p in args.ann_json])
    stock_dir = Path(args.stock_preds)
    custom_dir = Path(args.custom_preds) if args.custom_preds else None

    stock_res, stock_raw = {}, {}
    custom_res, custom_raw = {}, {}
    for stem, r in sorted(recs.items()):
        sp = stock_dir / f"{stem}.npz"
        if sp.is_file():
            hm, peaks = decode_hm_peaks(sp, args.slot)
            stock_res[stem] = compute_image_metrics(r["kps_list"], peaks)
            stock_raw[stem] = (hm, peaks)
        if custom_dir is not None:
            cp = custom_dir / f"{stem}.npz"
            if cp.is_file():
                hm, peaks = decode_hm_peaks(cp, args.slot)
                custom_res[stem] = compute_image_metrics(r["kps_list"], peaks)
                custom_raw[stem] = (hm, peaks)

    stock_sum = print_summary_table("Stock a7CR 2.01 slot_12.nb", stock_res, recs)
    custom_sum = print_summary_table("Plan-A Custom custom_slot_12.nb", custom_res, recs) if custom_res else {}

    if args.out_json:
        payload = {
            "stock_per_image": stock_res,
            "stock_summary": stock_sum,
            "custom_per_image": custom_res,
            "custom_summary": custom_sum,
        }
        Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nSaved metrics -> {args.out_json}")

    if args.render_dir:
        rdir = Path(args.render_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        tw, th = 416, 288
        gap = 6
        title_h = 34
        f_title = _load_font(18)
        ncols = 3 if custom_raw else 2

        for cat in ("toony", "kemono", "realistic", "human"):
            stems = sorted(
                (s for s, r in recs.items() if r["category"] == cat),
                key=lambda s: (0 if recs[s]["split"] == "train" else 1, s),
            )
            if not stems:
                continue
            cw = ncols * tw + (ncols + 1) * gap
            ch = title_h + len(stems) * th + (len(stems) + 1) * gap
            canvas = Image.new("RGB", (cw, ch), (20, 22, 28))
            dc = ImageDraw.Draw(canvas)
            dc.text((gap + 4, 8), f"{CATEGORY_TITLES[cat]}  —  Red=Nose  Green=L_Eye  Cyan=R_Eye  Yellow/Orange=Ears  Magenta=Neck", fill=(240, 240, 245), font=f_title)

            for row, stem in enumerate(stems):
                r = recs[stem]
                base = Image.open(img_dir / r["file"]).convert("RGB")
                y0 = title_h + gap + row * (th + gap)
                tag = "TRAIN" if r["split"] == "train" else "UNSEEN TEST"

                t_gt = draw_pose_tile(
                    base, r["kps_list"], is_gt=True,
                    header=f"{stem} [{tag}] — GT Manual" + (f" ({len(r['kps_list'])} inst)" if len(r["kps_list"]) > 1 else ""),
                    badge=f"shoulder={stock_res[stem]['shoulder_px']:.0f}px  pck20<={stock_res[stem]['pck20_thresh_px']:.0f}px",
                )
                canvas.paste(t_gt, (gap, y0))

                if stem in stock_raw:
                    hm_s, pk_s = stock_raw[stem]
                    ms = stock_res[stem]
                    t_st = draw_pose_tile(
                        base, pk_s, is_gt=False, hm=hm_s,
                        header=f"Stock a7CR 2.01 (slot_12.nb)",
                        badge=f"Eye:{ms['eyes']['conf_mean']:.2f}/{ms['eyes']['err_px']:.0f}px  Nose:{ms['nose']['conf_mean']:.2f}/{ms['nose']['err_px']:.0f}px  HdPCK:{ms['head']['pck20']*100:.0f}%",
                    )
                    canvas.paste(t_st, (gap * 2 + tw, y0))

                if custom_raw and stem in custom_raw:
                    hm_c, pk_c = custom_raw[stem]
                    mc = custom_res[stem]
                    t_cu = draw_pose_tile(
                        base, pk_c, is_gt=False, hm=hm_c,
                        header=f"Plan-A Custom (custom_slot_12.nb)",
                        badge=f"Eye:{mc['eyes']['conf_mean']:.2f}/{mc['eyes']['err_px']:.0f}px  Nose:{mc['nose']['conf_mean']:.2f}/{mc['nose']['err_px']:.0f}px  HdPCK:{mc['head']['pck20']*100:.0f}%",
                    )
                    canvas.paste(t_cu, (gap * 3 + tw * 2, y0))

            out_png = rdir / f"eval_{cat}.png"
            canvas.save(out_png)
            print(f"Rendered {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
