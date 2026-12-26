#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Local dataset preparation helper for Sony α7CR Plan-A Fursuit + Human training.

Subcommands:
  resize        Downscale large camera originals (EXIF-aware) to compact RGB JPGs (~60-120 KB)
  prelabel-yolo Run optional YOLO-Pose to generate X-AnyLabeling / LabelMe point JSONs for body joints
  merge         Merge LabelMe/X-AnyLabeling JSONs and/or fursuit COCO JSON + sampled COCO human subset
                into a unified 19-keypoint (COCO-17 + neck + mid_hip) training dataset
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from fursuit_pose.dataset import _parse_kp_list
from fursuit_pose.schema import KEYPOINT_NAMES, NUM_KEYPOINTS

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _iter_images(root: Path, recursive: bool) -> list[Path]:
    it = root.rglob("*") if recursive else root.iterdir()
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _save_resized_jpg(src: Path, dst: Path, max_side: int, quality: int) -> tuple[int, int]:
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    if max_side > 0 and max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, format="JPEG", quality=quality, optimize=True)
    return im.size


def cmd_resize(args: argparse.Namespace) -> int:
    src_dir = Path(args.src_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    files = _iter_images(src_dir, recursive=args.recursive)
    if not files:
        raise SystemExit(f"No images found under {src_dir}")

    total_bytes = 0
    for idx, src in enumerate(files, 1):
        rel = src.relative_to(src_dir)
        dst_name = "_".join(rel.with_suffix(".jpg").parts) if args.recursive else src.with_suffix(".jpg").name
        dst = out_dir / dst_name
        w, h = _save_resized_jpg(src, dst, args.max_side, args.quality)
        total_bytes += dst.stat().st_size
        if idx % 25 == 0 or idx == len(files):
            print(f"[resize] {idx}/{len(files)} latest={dst.name} ({w}x{h})")
    print(
        f"[resize] Done: {len(files)} JPGs in {out_dir} "
        f"(total {total_bytes / 1024 / 1024:.2f} MiB, avg {total_bytes / len(files) / 1024:.1f} KiB/img)"
    )
    return 0


def cmd_prelabel_yolo(args: argparse.Namespace) -> int:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "ultralytics is required for prelabel-yolo.\n"
            "Install it with: pip install ultralytics"
        ) from exc

    img_dir = Path(args.img_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else img_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    files = _iter_images(img_dir, recursive=False)
    if not files:
        raise SystemExit(f"No images found in {img_dir}")

    model = YOLO(args.model)
    done = 0
    for p in files:
        dst_json = out_dir / f"{p.stem}.json"
        if dst_json.exists() and not args.overwrite:
            continue
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        w, h = im.size
        results = model.predict(source=str(p), conf=args.conf, verbose=False)
        shapes: list[dict] = []
        if results and results[0].keypoints is not None and len(results[0].keypoints) > 0:
            kp_xy = results[0].keypoints.xy.cpu().numpy()   # [N, 17, 2]
            kp_cf = results[0].keypoints.conf.cpu().numpy() # [N, 17]
            # Sort by largest bbox area so group_id=0 is primary subject
            boxes = results[0].boxes.xyxy.cpu().numpy() if results[0].boxes is not None else None
            order = list(range(len(kp_xy)))
            if boxes is not None and len(boxes) == len(kp_xy):
                order.sort(key=lambda i: (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1]), reverse=True)
            for gid, inst_i in enumerate(order[: args.max_instances]):
                xy = kp_xy[inst_i]
                cf = kp_cf[inst_i]
                for k_i in range(17):
                    if cf[k_i] < args.kp_conf:
                        continue
                    shapes.append({
                        "label": KEYPOINT_NAMES[k_i],
                        "points": [[round(float(xy[k_i, 0]), 1), round(float(xy[k_i, 1]), 1)]],
                        "group_id": gid,
                        "shape_type": "point",
                        "flags": {},
                    })
                # Add derived neck/mid_hip helper points when both shoulders/hips exist
                if cf[5] >= args.kp_conf and cf[6] >= args.kp_conf:
                    nx, ny = 0.5 * (xy[5] + xy[6])
                    shapes.append({
                        "label": "neck",
                        "points": [[round(float(nx), 1), round(float(ny), 1)]],
                        "group_id": gid,
                        "shape_type": "point",
                        "flags": {},
                    })
                if cf[11] >= args.kp_conf and cf[12] >= args.kp_conf:
                    hx, hy = 0.5 * (xy[11] + xy[12])
                    shapes.append({
                        "label": "mid_hip",
                        "points": [[round(float(hx), 1), round(float(hy), 1)]],
                        "group_id": gid,
                        "shape_type": "point",
                        "flags": {},
                    })

        payload = {
            "version": "5.3.1",
            "flags": {},
            "shapes": shapes,
            "imagePath": p.name,
            "imageData": None,
            "imageHeight": h,
            "imageWidth": w,
        }
        dst_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        done += 1
    print(
        f"[prelabel-yolo] Wrote {done} LabelMe/X-AnyLabeling JSON files to {out_dir}. "
        "Open in X-AnyLabeling/LabelMe to adjust the 5 fursuit head points: nose, l_eye, r_eye, l_ear, r_ear."
    )
    return 0


def _derive_midpoints(arr: np.ndarray) -> np.ndarray:
    """Auto-derive neck (17) and mid_hip (18) when missing."""
    if arr[17, 2] <= 0 and arr[5, 2] > 0 and arr[6, 2] > 0:
        arr[17, :2] = 0.5 * (arr[5, :2] + arr[6, :2])
        arr[17, 2] = min(arr[5, 2], arr[6, 2])
    if arr[18, 2] <= 0 and arr[11, 2] > 0 and arr[12, 2] > 0:
        arr[18, :2] = 0.5 * (arr[11, :2] + arr[12, :2])
        arr[18, 2] = min(arr[11, 2], arr[12, 2])
    return arr


def _copy_or_resize_img(src: Path, dst: Path, max_side: int) -> tuple[int, int, float, float]:
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    ow, oh = im.size
    if max_side > 0 and max(ow, oh) > max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
        nw, nh = im.size
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, format="JPEG", quality=92, optimize=True)
        return nw, nh, nw / ow, nh / oh
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() in (".jpg", ".jpeg"):
        shutil.copyfile(src, dst)
    else:
        im.save(dst, format="JPEG", quality=92, optimize=True)
    return ow, oh, 1.0, 1.0


def cmd_merge(args: argparse.Namespace) -> int:
    out_json = Path(args.out_json).expanduser().resolve()
    out_img_dir = Path(args.out_img_dir).expanduser().resolve()
    out_img_dir.mkdir(parents=True, exist_ok=True)

    images_out: list[dict] = []
    anns_out: list[dict] = []
    next_img_id = 1
    next_ann_id = 1
    used_names: set[str] = set()

    def _unique_name(base_stem: str) -> str:
        name = f"{base_stem}.jpg"
        k = 1
        while name in used_names:
            name = f"{base_stem}_{k}.jpg"
            k += 1
        used_names.add(name)
        return name

    # 1. LabelMe / X-AnyLabeling JSONs
    if args.labelme_dir:
        lm_dir = Path(args.labelme_dir).expanduser().resolve()
        json_files = sorted(lm_dir.glob("*.json"))
        added_lm = 0
        for jp in json_files:
            data = json.loads(jp.read_text(encoding="utf-8"))
            img_name = data.get("imagePath")
            src_img = lm_dir / img_name if img_name else None
            if src_img is None or not src_img.is_file():
                for ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
                    cand = lm_dir / f"{jp.stem}{ext}"
                    if cand.is_file():
                        src_img = cand
                        break
            if src_img is None or not src_img.is_file():
                print(f"[merge] Skip {jp.name}: matching image not found")
                continue

            grouped: dict[int, np.ndarray] = {}
            for sh in data.get("shapes", []):
                if sh.get("shape_type") != "point":
                    continue
                lbl = sh.get("label", "").strip()
                if lbl not in KEYPOINT_NAMES:
                    continue
                pts = sh.get("points") or []
                if not pts:
                    continue
                gid = int(sh.get("group_id") or 0)
                if gid not in grouped:
                    grouped[gid] = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)
                kidx = KEYPOINT_NAMES.index(lbl)
                x, y = pts[0]
                vis = 1 if (sh.get("flags") or {}).get("occluded") else 2
                grouped[gid][kidx] = [float(x), float(y), float(vis)]

            if not grouped:
                continue

            out_fname = _unique_name(f"fursuit_{jp.stem}")
            nw, nh, sx, sy = _copy_or_resize_img(src_img, out_img_dir / out_fname, args.max_side)
            scaled_anns: list[dict] = []
            for arr in grouped.values():
                arr = _derive_midpoints(arr)
                valid = arr[:, 2] > 0
                if not valid.any():
                    continue
                arr[valid, 0] *= sx
                arr[valid, 1] *= sy
                xs, ys = arr[valid, 0], arr[valid, 1]
                x0, y0, x1, y1 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
                scaled_anns.append({
                    "category_id": 1,
                    "keypoints": [round(float(v), 2) if (i % 3 != 2) else int(v) for i, v in enumerate(arr.ravel())],
                    "num_keypoints": int(valid.sum()),
                    "bbox": [round(x0, 1), round(y0, 1), round(max(1.0, x1 - x0), 1), round(max(1.0, y1 - y0), 1)],
                    "area": round(max(1.0, (x1 - x0) * (y1 - y0)), 1),
                    "iscrowd": 0,
                })
            if not scaled_anns:
                continue
            for _ in range(max(1, args.fursuit_repeat)):
                images_out.append({"id": next_img_id, "file_name": out_fname, "width": nw, "height": nh, "source": "labelme"})
                for sa in scaled_anns:
                    anns_out.append({"id": next_ann_id, "image_id": next_img_id, **sa})
                    next_ann_id += 1
                next_img_id += 1
            added_lm += 1
        print(f"[merge] Added {added_lm} LabelMe/X-AnyLabeling fursuit images (repeat={max(1, args.fursuit_repeat)})")

    # 2. Optional fursuit COCO JSON
    if args.fursuit_coco_json:
        if not args.fursuit_img_dir:
            raise SystemExit("--fursuit-img-dir is required with --fursuit-coco-json")
        fc_data = json.loads(Path(args.fursuit_coco_json).read_text(encoding="utf-8"))
        fc_img_dir = Path(args.fursuit_img_dir).expanduser().resolve()
        anns_by_img: dict[int, list[dict]] = {}
        for ann in fc_data.get("annotations", []):
            if ann.get("keypoints"):
                anns_by_img.setdefault(ann["image_id"], []).append(ann)
        added_fc = 0
        for im_info in fc_data.get("images", []):
            anns = anns_by_img.get(im_info["id"], [])
            src_img = fc_img_dir / im_info["file_name"]
            if not anns or not src_img.is_file():
                continue
            out_fname = _unique_name(f"fursuit_{Path(im_info['file_name']).stem}")
            nw, nh, sx, sy = _copy_or_resize_img(src_img, out_img_dir / out_fname, args.max_side)
            scaled_anns = []
            for ann in anns:
                raw_kps = ann["keypoints"]
                arr = _parse_kp_list(raw_kps, len(raw_kps) // 3)
                valid = arr[:, 2] > 0
                if not valid.any():
                    continue
                arr[valid, 0] *= sx
                arr[valid, 1] *= sy
                xs, ys = arr[valid, 0], arr[valid, 1]
                x0, y0, x1, y1 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
                scaled_anns.append({
                    "category_id": 1,
                    "keypoints": [round(float(v), 2) if (i % 3 != 2) else int(v) for i, v in enumerate(arr.ravel())],
                    "num_keypoints": int(valid.sum()),
                    "bbox": [round(x0, 1), round(y0, 1), round(max(1.0, x1 - x0), 1), round(max(1.0, y1 - y0), 1)],
                    "area": round(max(1.0, (x1 - x0) * (y1 - y0)), 1),
                    "iscrowd": 0,
                })
            if not scaled_anns:
                continue
            for _ in range(max(1, args.fursuit_repeat)):
                images_out.append({"id": next_img_id, "file_name": out_fname, "width": nw, "height": nh, "source": "fursuit_coco"})
                for sa in scaled_anns:
                    anns_out.append({"id": next_ann_id, "image_id": next_img_id, **sa})
                    next_ann_id += 1
                next_img_id += 1
            added_fc += 1
        print(f"[merge] Added {added_fc} fursuit COCO images (repeat={max(1, args.fursuit_repeat)})")

    # 3. Optional COCO human person_keypoints subset
    if args.coco_human_json:
        if not args.coco_human_img_dir:
            raise SystemExit("--coco-human-img-dir is required with --coco-human-json")
        ch_data = json.loads(Path(args.coco_human_json).read_text(encoding="utf-8"))
        ch_img_dir = Path(args.coco_human_img_dir).expanduser().resolve()
        anns_by_img = {}
        for ann in ch_data.get("annotations", []):
            kps = ann.get("keypoints")
            if kps and not ann.get("iscrowd", 0) and int(ann.get("num_keypoints", 0)) >= args.min_human_kps:
                anns_by_img.setdefault(ann["image_id"], []).append(ann)
        eligible = [im for im in ch_data.get("images", []) if im["id"] in anns_by_img and (ch_img_dir / im["file_name"]).is_file()]
        rng = random.Random(args.seed)
        if args.human_count > 0 and len(eligible) > args.human_count:
            eligible = rng.sample(eligible, args.human_count)
        added_h = 0
        for im_info in eligible:
            src_img = ch_img_dir / im_info["file_name"]
            out_fname = _unique_name(f"coco_{Path(im_info['file_name']).stem}")
            nw, nh, sx, sy = _copy_or_resize_img(src_img, out_img_dir / out_fname, args.max_side)
            images_out.append({"id": next_img_id, "file_name": out_fname, "width": nw, "height": nh, "source": "coco_human"})
            for ann in anns_by_img[im_info["id"]]:
                raw_kps = ann["keypoints"]
                arr = _parse_kp_list(raw_kps, len(raw_kps) // 3)
                valid = arr[:, 2] > 0
                if not valid.any():
                    continue
                arr[valid, 0] *= sx
                arr[valid, 1] *= sy
                xs, ys = arr[valid, 0], arr[valid, 1]
                x0, y0, x1, y1 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
                anns_out.append({
                    "id": next_ann_id,
                    "image_id": next_img_id,
                    "category_id": 1,
                    "keypoints": [round(float(v), 2) if (i % 3 != 2) else int(v) for i, v in enumerate(arr.ravel())],
                    "num_keypoints": int(valid.sum()),
                    "bbox": [round(x0, 1), round(y0, 1), round(max(1.0, x1 - x0), 1), round(max(1.0, y1 - y0), 1)],
                    "area": round(max(1.0, (x1 - x0) * (y1 - y0)), 1),
                    "iscrowd": 0,
                })
                next_ann_id += 1
            next_img_id += 1
            added_h += 1
        print(f"[merge] Sampled and added {added_h} COCO human images (min_kps={args.min_human_kps})")

    if not images_out:
        raise SystemExit("No images were merged; check input directories/JSON paths.")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    merged = {
        "images": images_out,
        "annotations": anns_out,
        "categories": [{"id": 1, "name": "person_or_fursuit", "keypoints": KEYPOINT_NAMES}],
    }
    out_json.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[merge] Wrote {out_json} ({len(images_out)} images, {len(anns_out)} annotations) -> {out_img_dir}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_r = sub.add_parser("resize", help="Downscale large originals to compact EXIF-corrected JPGs")
    p_r.add_argument("--src-dir", required=True)
    p_r.add_argument("--out-dir", required=True)
    p_r.add_argument("--max-side", type=int, default=800)
    p_r.add_argument("--quality", type=int, default=90)
    p_r.add_argument("--recursive", action="store_true")
    p_r.set_defaults(func=cmd_resize)

    p_p = sub.add_parser("prelabel-yolo", help="Auto-prelabel body skeleton into LabelMe/X-AnyLabeling JSONs")
    p_p.add_argument("--img-dir", required=True)
    p_p.add_argument("--out-dir", help="Defaults to --img-dir")
    p_p.add_argument(
        "--model",
        default="yolo26x-pose.pt",
        help="Ultralytics pose model (e.g. yolo26x-pose.pt, yolo26n-pose.pt, yolo11x-pose.pt)",
    )
    p_p.add_argument("--conf", type=float, default=0.3)
    p_p.add_argument("--kp-conf", type=float, default=0.35)
    p_p.add_argument("--max-instances", type=int, default=3)
    p_p.add_argument("--overwrite", action="store_true")
    p_p.set_defaults(func=cmd_prelabel_yolo)

    p_m = sub.add_parser("merge", help="Merge LabelMe/fursuit COCO + COCO human subset into 19-pt COCO JSON")
    p_m.add_argument("--labelme-dir", help="Directory containing fursuit images + .json point labels")
    p_m.add_argument("--fursuit-coco-json", help="Optional fursuit COCO keypoints JSON")
    p_m.add_argument("--fursuit-img-dir", help="Image root for --fursuit-coco-json")
    p_m.add_argument("--fursuit-repeat", type=int, default=1, help="Repeat fursuit JSON entries N times to balance vs humans (reuses same JPG)")
    p_m.add_argument("--coco-human-json", help="Optional COCO person_keypoints_train2017.json / val2017.json")
    p_m.add_argument("--coco-human-img-dir", help="Image root for --coco-human-json (e.g. train2017/ or val2017/)")
    p_m.add_argument("--human-count", type=int, default=600)
    p_m.add_argument("--min-human-kps", type=int, default=8)
    p_m.add_argument("--max-side", type=int, default=800)
    p_m.add_argument("--seed", type=int, default=42)
    p_m.add_argument("--out-json", required=True)
    p_m.add_argument("--out-img-dir", required=True)
    p_m.set_defaults(func=cmd_merge)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
