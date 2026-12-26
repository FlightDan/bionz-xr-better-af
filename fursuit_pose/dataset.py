# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""COCO-format Human + Fursuit 19-keypoint (COCO-17 + neck + mid_hip) pose dataset."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

from fursuit_pose.schema import (
    COCO17_TO_KP19,
    FLIP_PAIRS,
    KEYPOINT_NAMES,
    NUM_KEYPOINTS,
    PAF_CROSS_LR_PAIRS,
    PAF_FLIP_PAIRS,
    PAF_LIMB_PAIRS,
)


def _resize_letterbox_params(src_w: int, src_h: int, dst_w: int, dst_h: int) -> tuple[float, float, float]:
    scale = min(dst_w / max(1, src_w), dst_h / max(1, src_h))
    pad_x = (dst_w - src_w * scale) * 0.5
    pad_y = (dst_h - src_h * scale) * 0.5
    return scale, pad_x, pad_y


def render_targets(
    instances: list[np.ndarray],
    in_h: int,
    in_w: int,
    *,
    stride: int = 8,
    sigma: float = 1.5,
    paf_width: float = 1.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate target PAF [40, H/s, W/s] and heatmap [19, H/s, W/s].

    Each item in `instances` is shape [19, 3] with columns (x, y, visibility) in input pixel coords.
    Visibility: 0=unlabeled, 1=occluded, 2=visible.
    Matches empirically verified Sony α7CR Ver. 2.01 slot_12/13/1 contract:
    channels 0..16 = COCO-17, channel 17 = neck, channel 18 = mid_hip (no background channel).
    """
    gh, gw = in_h // stride, in_w // stride
    hm = np.zeros((NUM_KEYPOINTS, gh, gw), dtype=np.float32)
    paf = np.zeros((40, gh, gw), dtype=np.float32)
    paf_cnt = np.zeros((20, gh, gw), dtype=np.float32)

    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    cx = (xx + 0.5) * stride
    cy = (yy + 0.5) * stride
    inv_2s2 = 1.0 / (2.0 * (sigma * stride) ** 2)
    limb_thresh = paf_width * stride

    for kps in instances:
        for k in range(NUM_KEYPOINTS):
            x, y, v = kps[k]
            if v <= 0:
                continue
            g = np.exp(-((cx - x) ** 2 + (cy - y) ** 2) * inv_2s2)
            hm[k] = np.maximum(hm[k], g)

        for p_idx, (a, b) in enumerate(PAF_LIMB_PAIRS):
            xa, ya, va = kps[a]
            xb, yb, vb = kps[b]
            if va <= 0 or vb <= 0:
                continue
            dx, dy = xb - xa, yb - ya
            length = float(np.hypot(dx, dy))
            if length < 1e-3:
                continue
            ux, uy = dx / length, dy / length
            proj = (cx - xa) * ux + (cy - ya) * uy
            perp = np.abs((cx - xa) * (-uy) + (cy - ya) * ux)
            mask = (proj >= 0.0) & (proj <= length) & (perp <= limb_thresh)
            paf[2 * p_idx][mask] += ux
            paf[2 * p_idx + 1][mask] += uy
            paf_cnt[p_idx][mask] += 1.0

    nz = paf_cnt > 0
    for p_idx in range(20):
        m = nz[p_idx]
        paf[2 * p_idx][m] /= paf_cnt[p_idx][m]
        paf[2 * p_idx + 1][m] /= paf_cnt[p_idx][m]

    return paf, hm


def _parse_kp_list(raw_kps: list[float], num_kp_in: int) -> np.ndarray:
    """Parse COCO-17 (51), 18-pt (54, COCO-17+neck), or 19-pt (57, COCO-17+neck+mid_hip) into [19, 3]."""
    out = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)
    if num_kp_in == 19:
        out[:] = np.asarray(raw_kps, dtype=np.float32).reshape(19, 3)
    elif num_kp_in == 18:
        out[:18] = np.asarray(raw_kps, dtype=np.float32).reshape(18, 3)
    elif num_kp_in == 17:
        arr = np.asarray(raw_kps, dtype=np.float32).reshape(17, 3)
        for src_i, dst_i in COCO17_TO_KP19.items():
            out[dst_i] = arr[src_i]
    else:
        raise ValueError(f"Unsupported keypoint count: {num_kp_in} (expected 17, 18, or 19)")

    # Auto-derive neck (17) from shoulders (5, 6) when omitted
    if out[17, 2] <= 0 and out[5, 2] > 0 and out[6, 2] > 0:
        out[17, 0] = 0.5 * (out[5, 0] + out[6, 0])
        out[17, 1] = 0.5 * (out[5, 1] + out[6, 1])
        out[17, 2] = min(out[5, 2], out[6, 2])
    # Auto-derive mid_hip (18) from hips (11, 12) when omitted
    if out[18, 2] <= 0 and out[11, 2] > 0 and out[12, 2] > 0:
        out[18, 0] = 0.5 * (out[11, 0] + out[12, 0])
        out[18, 1] = 0.5 * (out[11, 1] + out[12, 1])
        out[18, 2] = min(out[11, 2], out[12, 2])
    return out


class FursuitPoseDataset(Dataset):
    """Loads COCO-format JSON containing human + fursuit annotations plus optional teacher .npz."""

    def __init__(
        self,
        coco_json: Path,
        image_dir: Path,
        in_h: int,
        in_w: int,
        *,
        color_order: str = "RGB",
        teacher_dir: Path | None = None,
        neg_dir: Path | None = None,
        neg_list_json: Path | None = None,
        coco_neg_count: int = 0,
        min_keypoints: int = 1,
        seed: int = 42,
        paf_scale: float = 0.00726852472871542,
        paf_zp: int = 127,
        hm_scale: float = 0.004256757441908121,
        hm_zp: int = 8,
        hflip_prob: float = 0.5,
        augment: bool = False,
    ):
        self.image_dir = Path(image_dir)
        self.in_h = in_h
        self.in_w = in_w
        self.color_order = color_order
        self.teacher_dir = Path(teacher_dir) if teacher_dir else None
        self.paf_scale = paf_scale
        self.paf_zp = paf_zp
        self.hm_scale = hm_scale
        self.hm_zp = hm_zp
        self.hflip_prob = hflip_prob
        self.augment = augment

        data = json.loads(Path(coco_json).read_text(encoding="utf-8"))
        ann_by_img: dict[int, list[dict]] = {}
        for ann in data.get("annotations", []):
            ann_by_img.setdefault(ann["image_id"], []).append(ann)

        self.samples: list[dict] = []
        person_free_candidates: list[tuple[Path, str]] = []
        for img_info in data.get("images", []):
            img_path = self.image_dir / img_info["file_name"]
            if not img_path.is_file():
                continue
            anns = ann_by_img.get(img_info["id"], [])
            if not anns:
                if coco_neg_count > 0:
                    person_free_candidates.append((img_path, Path(img_info["file_name"]).stem))
                continue

            labeled_anns: list[dict] = []
            ignore_bboxes: list[list[float]] = []
            for ann in anns:
                kps = ann.get("keypoints")
                is_crowd = bool(ann.get("iscrowd", 0))
                n_vis = sum(1 for i in range(2, len(kps), 3) if float(kps[i]) > 0) if kps else 0
                if not is_crowd and n_vis >= max(1, min_keypoints):
                    labeled_anns.append(ann)
                else:
                    bbox = ann.get("bbox")
                    if bbox and len(bbox) == 4 and float(bbox[2]) > 0 and float(bbox[3]) > 0:
                        ignore_bboxes.append([float(v) for v in bbox])

            if not labeled_anns:
                # Never train on crowd-only or zero-keypoint images as all-zero targets
                continue
            self.samples.append({
                "path": img_path,
                "anns": labeled_anns,
                "ignore_bboxes": ignore_bboxes,
                "is_neg": False,
                "stem": Path(img_info["file_name"]).stem,
            })

        if coco_neg_count > 0 and person_free_candidates:
            rng = random.Random(seed)
            rng.shuffle(person_free_candidates)
            for p, stem in person_free_candidates[:coco_neg_count]:
                self.samples.append({
                    "path": p,
                    "anns": [],
                    "ignore_bboxes": [],
                    "is_neg": True,
                    "stem": stem,
                })

        if neg_dir and Path(neg_dir).is_dir():
            exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            for p in sorted(Path(neg_dir).iterdir()):
                if p.suffix.lower() in exts:
                    self.samples.append({
                        "path": p,
                        "anns": [],
                        "ignore_bboxes": [],
                        "is_neg": True,
                        "stem": p.stem,
                    })

        if neg_list_json and Path(neg_list_json).is_file():
            raw_list = json.loads(Path(neg_list_json).read_text(encoding="utf-8"))
            for item in raw_list:
                p = Path(item)
                if p.is_file():
                    self.samples.append({
                        "path": p,
                        "anns": [],
                        "ignore_bboxes": [],
                        "is_neg": True,
                        "stem": p.stem,
                    })

        if not self.samples:
            raise ValueError(f"No valid training samples found in {coco_json}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.samples[idx]
        img = Image.open(rec["path"]).convert("RGB")
        src_w, src_h = img.size
        scale, pad_x, pad_y = _resize_letterbox_params(src_w, src_h, self.in_w, self.in_h)
        new_w, new_h = max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))
        resized = img.resize((new_w, new_h), Image.BILINEAR)
        canvas = Image.new("RGB", (self.in_w, self.in_h), (114, 114, 114))
        canvas.paste(resized, (int(round(pad_x)), int(round(pad_y))))

        instances: list[np.ndarray] = []
        for ann in rec["anns"]:
            raw_kps = ann["keypoints"]
            nkp = len(raw_kps) // 3
            kps = _parse_kp_list(raw_kps, nkp)
            valid = kps[:, 2] > 0
            kps[valid, 0] = kps[valid, 0] * scale + pad_x
            kps[valid, 1] = kps[valid, 1] * scale + pad_y
            instances.append(kps)

        # Track ignore_bboxes (iscrowd / zero-keypoint person regions) as 4 corner points
        ignore_polys: list[np.ndarray] = []
        for bx, by, bw, bh in rec.get("ignore_bboxes", ()):
            corners = np.array(
                [
                    [bx, by],
                    [bx + bw, by],
                    [bx + bw, by + bh],
                    [bx, by + bh],
                ],
                dtype=np.float32,
            )
            corners[:, 0] = corners[:, 0] * scale + pad_x
            corners[:, 1] = corners[:, 1] * scale + pad_y
            ignore_polys.append(corners)

        do_flip = self.hflip_prob > 0 and random.random() < self.hflip_prob
        teacher_paf = np.zeros((40, self.in_h // 8, self.in_w // 8), dtype=np.float32)
        teacher_hm = np.zeros((NUM_KEYPOINTS, self.in_h // 8, self.in_w // 8), dtype=np.float32)
        has_teacher = False

        if self.teacher_dir is not None and not rec["is_neg"]:
            npz_path = self.teacher_dir / f"{rec['stem']}.npz"
            if npz_path.is_file():
                tz = np.load(npz_path)
                tp = tz["paf_u8"].astype(np.float32)
                th = tz["hm_u8"].astype(np.float32)
                if tp.shape == (1, 40, self.in_h // 8, self.in_w // 8):
                    teacher_paf = (tp[0] - self.paf_zp) * self.paf_scale
                    teacher_hm = (th[0] - self.hm_zp) * self.hm_scale
                    has_teacher = True

        if do_flip:
            canvas = canvas.transpose(Image.FLIP_LEFT_RIGHT)
            for kps in instances:
                valid = kps[:, 2] > 0
                kps[valid, 0] = self.in_w - kps[valid, 0]
                for a, b in FLIP_PAIRS:
                    kps[[a, b]] = kps[[b, a]]
            for poly in ignore_polys:
                poly[:, 0] = self.in_w - poly[:, 0]
            if has_teacher:
                teacher_hm = teacher_hm[:, :, ::-1].copy()
                for a, b in FLIP_PAIRS:
                    teacher_hm[[a, b]] = teacher_hm[[b, a]]
                teacher_paf = teacher_paf[:, :, ::-1].copy()
                for p in range(20):
                    if p in PAF_CROSS_LR_PAIRS:
                        # Cross-L/R edge (l_hip -> r_hip): endpoint swap cancels vx flip, negate vy
                        teacher_paf[2 * p + 1] = -teacher_paf[2 * p + 1]
                    else:
                        teacher_paf[2 * p] = -teacher_paf[2 * p]
                for pa, pb in PAF_FLIP_PAIRS:
                    teacher_paf[[2 * pa, 2 * pa + 1, 2 * pb, 2 * pb + 1]] = teacher_paf[
                        [2 * pb, 2 * pb + 1, 2 * pa, 2 * pa + 1]
                    ]

        if self.augment:
            from PIL import ImageEnhance
            canvas = ImageEnhance.Brightness(canvas).enhance(random.uniform(0.80, 1.20))
            canvas = ImageEnhance.Contrast(canvas).enhance(random.uniform(0.80, 1.20))
            canvas = ImageEnhance.Color(canvas).enhance(random.uniform(0.80, 1.20))

            # Apply mild scale/shift on 50% of draws; disable teacher alignment only when shifted
            if random.random() < 0.5:
                s_aff = random.uniform(0.88, 1.12)
                tx = random.uniform(-18.0, 18.0)
                ty = random.uniform(-18.0, 18.0)
                cx_i, cy_i = self.in_w * 0.5, self.in_h * 0.5
                inv_s = 1.0 / s_aff
                c_off = cx_i - inv_s * (cx_i + tx)
                f_off = cy_i - inv_s * (cy_i + ty)
                canvas = canvas.transform(
                    (self.in_w, self.in_h),
                    Image.AFFINE,
                    (inv_s, 0.0, c_off, 0.0, inv_s, f_off),
                    resample=Image.BILINEAR,
                    fillcolor=(114, 114, 114),
                )
                for kps in instances:
                    valid = kps[:, 2] > 0
                    kps[valid, 0] = (kps[valid, 0] - cx_i) * s_aff + cx_i + tx
                    kps[valid, 1] = (kps[valid, 1] - cy_i) * s_aff + cy_i + ty
                for poly in ignore_polys:
                    poly[:, 0] = (poly[:, 0] - cx_i) * s_aff + cx_i + tx
                    poly[:, 1] = (poly[:, 1] - cy_i) * s_aff + cy_i + ty
                has_teacher = False

        paf, hm = render_targets(instances, self.in_h, self.in_w)
        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        if self.color_order == "BGR":
            arr = arr[:, :, ::-1].copy()
        img_t = torch.from_numpy(np.transpose(arr, (2, 0, 1)))
        gh, gw = self.in_h // 8, self.in_w // 8
        mask_np = np.ones((1, gh, gw), dtype=np.float32)
        if ignore_polys:
            for poly in ignore_polys:
                x0 = int(np.floor(float(poly[:, 0].min()) / 8.0))
                y0 = int(np.floor(float(poly[:, 1].min()) / 8.0))
                x1 = int(np.ceil(float(poly[:, 0].max()) / 8.0))
                y1 = int(np.ceil(float(poly[:, 1].max()) / 8.0))
                x0, x1 = max(0, x0), min(gw, x1)
                y0, y1 = max(0, y0), min(gh, y1)
                if x1 > x0 and y1 > y0:
                    mask_np[0, y0:y1, x0:x1] = 0.0
            # Keep labeled foreground keypoints overlapping a crowd box supervised
            fg = hm.max(axis=0) > 0.05
            mask_np[0, fg] = 1.0
        mask_t = torch.from_numpy(mask_np)

        return {
            "image": img_t,
            "paf": torch.from_numpy(paf),
            "hm": torch.from_numpy(hm),
            "mask": mask_t,
            "teacher_paf": torch.from_numpy(teacher_paf),
            "teacher_hm": torch.from_numpy(teacher_hm),
            "has_teacher": torch.tensor(1.0 if has_teacher else 0.0, dtype=torch.float32),
            "is_neg": torch.tensor(1.0 if rec["is_neg"] else 0.0, dtype=torch.float32),
        }


class SyntheticPoseDataset(Dataset):
    """Generates synthetic fursuit-like figures matching the verified 19-keypoint schema."""

    def __init__(self, num_samples: int = 32, in_h: int = 288, in_w: int = 416, color_order: str = "RGB"):
        self.num_samples = num_samples
        self.in_h = in_h
        self.in_w = in_w
        self.color_order = color_order

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = random.Random(1000 + idx)
        img = Image.new("RGB", (self.in_w, self.in_h), (210, 214, 220))
        draw = ImageDraw.Draw(img)

        cx = rng.uniform(self.in_w * 0.3, self.in_w * 0.7)
        s = min(self.in_w, self.in_h) / 288.0
        top = rng.uniform(self.in_h * 0.14, self.in_h * 0.25)

        coords: dict[str, tuple[float, float]] = {
            "nose": (cx + rng.uniform(-4, 4) * s, top + 20 * s),
            "l_eye": (cx + 9 * s, top + 12 * s),
            "r_eye": (cx - 9 * s, top + 12 * s),
            "l_ear": (cx + 19 * s, top + 2 * s),
            "r_ear": (cx - 19 * s, top + 2 * s),
            "neck": (cx, top + 52 * s),
            "l_shoulder": (cx + 28 * s, top + 58 * s),
            "r_shoulder": (cx - 28 * s, top + 58 * s),
            "l_elbow": (cx + 46 * s, top + 86 * s),
            "r_elbow": (cx - 42 * s, top + 96 * s),
            "l_wrist": (cx + 60 * s, top + 62 * s),
            "r_wrist": (cx - 50 * s, top + 132 * s),
            "l_hip": (cx + 18 * s, top + 128 * s),
            "r_hip": (cx - 18 * s, top + 128 * s),
            "l_knee": (cx + 22 * s, top + 174 * s),
            "r_knee": (cx - 22 * s, top + 174 * s),
            "l_ankle": (cx + 24 * s, top + 216 * s),
            "r_ankle": (cx - 24 * s, top + 216 * s),
        }
        coords["mid_hip"] = (
            0.5 * (coords["l_hip"][0] + coords["r_hip"][0]),
            0.5 * (coords["l_hip"][1] + coords["r_hip"][1]),
        )

        fur_color = (rng.randint(150, 230), rng.randint(120, 200), rng.randint(90, 180))
        for a, b in PAF_LIMB_PAIRS[5:]:
            na, nb = KEYPOINT_NAMES[a], KEYPOINT_NAMES[b]
            draw.line([coords[na], coords[nb]], fill=(55, 75, 110), width=max(4, int(14 * s)))
        hx, hy = coords["nose"]
        for ek in ("r_ear", "l_ear"):
            ex, ey = coords[ek]
            draw.polygon([(ex, ey - 18 * s), (ex - 9 * s, ey + 8 * s), (ex + 9 * s, ey + 8 * s)], fill=fur_color)
        draw.ellipse([hx - 22 * s, hy - 22 * s, hx + 22 * s, hy + 22 * s], fill=fur_color)
        for ek in ("r_eye", "l_eye"):
            ex, ey = coords[ek]
            draw.ellipse([ex - 5 * s, ey - 4 * s, ex + 5 * s, ey + 4 * s], fill=(20, 20, 20))
        draw.ellipse([hx - 5 * s, hy - 3 * s, hx + 5 * s, hy + 4 * s], fill=(35, 30, 30))

        kps = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)
        for i, name in enumerate(KEYPOINT_NAMES):
            kps[i, 0], kps[i, 1] = coords[name]
            kps[i, 2] = 2.0

        paf, hm = render_targets([kps], self.in_h, self.in_w)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        if self.color_order == "BGR":
            arr = arr[:, :, ::-1].copy()
        return {
            "image": torch.from_numpy(np.transpose(arr, (2, 0, 1))),
            "paf": torch.from_numpy(paf),
            "hm": torch.from_numpy(hm),
            "mask": torch.ones((1, self.in_h // 8, self.in_w // 8), dtype=torch.float32),
            "teacher_paf": torch.zeros_like(torch.from_numpy(paf)),
            "teacher_hm": torch.zeros_like(torch.from_numpy(hm)),
            "has_teacher": torch.tensor(0.0, dtype=torch.float32),
            "is_neg": torch.tensor(0.0, dtype=torch.float32),
        }
