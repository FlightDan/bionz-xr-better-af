# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""GPU-vectorized FurNet v5.0 (`#12 / #13`) trainer with DINOv2-Large MGD, obstacle aug, QAT & OHEM.

Strict category isolation: raises `RuntimeError("CATEGORY ISOLATION REDLINE VIOLATION")` if any
`--coco-json`, `--image-dir`, or `--neg-*` path (case-insensitive) contains any forbidden wildlife
or animal dataset token.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fursuit_pose.model_v5 import (
    DEFAULT_BACKBONE_CHANNELS,
    DEFAULT_FPN_CH,
    DEFAULT_P5_CH,
    DEFAULT_STAGE_CH,
    WIDTH_PRESETS,
    FurNetPoseV5,
    build_v5_from_config,
    convert_pose_v5_to_folded_qat,
    count_parameters,
    graft_v4_1_into_v5,
    graft_v5_into_wider_v5,
    load_v5_checkpoint,
    resolve_width_preset,
)
from fursuit_pose.schema import (
    COCO17_TO_KP19,
    FLIP_PAIRS,
    KEYPOINT_NAMES,
    NUM_KEYPOINTS,
    PAF_LIMB_PAIRS,
    SLOT_SPECS,
)
from wildlife_af.blocks import IMAGENET_MEAN, IMAGENET_STD
from wildlife_af.train_aed import DinoV2ViTL14

FORBIDDEN_DATA_TOKENS: tuple[str, ...] = (
    "wildlife",
    "nabirds",
    "cub",
    "ap10k",
    "animal",
    "bird",
    "cat_dataset",
)
MAX_INST = 16
MAX_IGNORE = 16
DEFAULT_DINO_WEIGHTS = REPO_ROOT / "work" / "phase3" / "train_run" / "dinov2_vitl14_pretrain.pth"
DEFAULT_PATCH_DIR = REPO_ROOT / "work" / "datasets" / "anti_twig" / "patches_rgba"
DEFAULT_VAL_COCO_S12_JSON = REPO_ROOT / "work" / "val_coco_32.json"
DEFAULT_VAL_COCO_S13_JSON = REPO_ROOT / "work" / "phase6_v5_pose" / "coco_portrait_120.json"
DEFAULT_VAL_COCO_DIR = REPO_ROOT / "work" / "coco" / "val2017"
DEFAULT_VAL_NEG_JSON = REPO_ROOT / "work" / "v4_1_human" / "valneg200.json"
DEFAULT_VAL_FURSUIT_DIR = REPO_ROOT / "work" / "val_fursuit"


def assert_category_isolation(paths: list[str | Path | None]) -> None:
    for p in paths:
        if not p:
            continue
        low = str(p).lower()
        for tok in FORBIDDEN_DATA_TOKENS:
            if tok in low:
                raise RuntimeError(
                    f"CATEGORY ISOLATION REDLINE VIOLATION: forbidden token {tok!r} in path {p!r}"
                )


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Fast Dataset (returns lightweight uint8 image + raw padded kps/ignore boxes)
# ---------------------------------------------------------------------------


def _parse_kp_list_fast(raw_kps: list[float], num_kp_in: int) -> np.ndarray:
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

    if out[17, 2] <= 0 and out[5, 2] > 0 and out[6, 2] > 0:
        out[17, 0] = 0.5 * (out[5, 0] + out[6, 0])
        out[17, 1] = 0.5 * (out[5, 1] + out[6, 1])
        out[17, 2] = min(out[5, 2], out[6, 2])
    if out[18, 2] <= 0 and out[11, 2] > 0 and out[12, 2] > 0:
        out[18, 0] = 0.5 * (out[11, 0] + out[12, 0])
        out[18, 1] = 0.5 * (out[11, 1] + out[12, 1])
        out[18, 2] = min(out[11, 2], out[12, 2])
    return out


class FastPoseV5Dataset(Dataset):
    """Lightweight pose dataset returning `image_u8 [3,H,W]`, `kps [16,19,3]`, `num_inst`, `ignore_boxes [16,4]`, `is_neg`."""

    def __init__(
        self,
        coco_json: Path | str,
        image_dir: Path | str,
        in_h: int,
        in_w: int,
        *,
        color_order: str = "RGB",
        neg_dir: Path | str | None = None,
        neg_list_jsons: list[Path | str] | None = None,
        coco_neg_count: int = 0,
        min_keypoints: int = 1,
        hflip_prob: float = 0.5,
        augment: bool = True,
        seed: int = 42,
        max_samples: int | None = None,
    ):
        all_cli_paths: list[str | Path | None] = [coco_json, image_dir, neg_dir]
        if neg_list_jsons:
            all_cli_paths.extend(neg_list_jsons)
        assert_category_isolation(all_cli_paths)

        self.image_dir = Path(image_dir)
        self.in_h = int(in_h)
        self.in_w = int(in_w)
        self.color_order = color_order
        self.hflip_prob = float(hflip_prob)
        self.augment = bool(augment)

        data = json.loads(Path(coco_json).read_text(encoding="utf-8"))
        ann_by_img: dict[int, list[dict[str, Any]]] = {}
        for ann in data.get("annotations", []):
            ann_by_img.setdefault(ann["image_id"], []).append(ann)

        self.samples: list[dict[str, Any]] = []
        person_free_candidates: list[Path] = []
        for img_info in data.get("images", []):
            img_path = self.image_dir / img_info["file_name"]
            if not img_path.is_file():
                continue
            anns = ann_by_img.get(img_info["id"], [])
            if not anns:
                if coco_neg_count > 0:
                    person_free_candidates.append(img_path)
                continue

            labeled_anns: list[dict[str, Any]] = []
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
                continue

            # Prioritize instances with more visible keypoints & larger area if > MAX_INST
            if len(labeled_anns) > MAX_INST:
                labeled_anns.sort(
                    key=lambda a: (
                        sum(1 for i in range(2, len(a["keypoints"]), 3) if float(a["keypoints"][i]) > 0),
                        float(a.get("area", 0.0)),
                    ),
                    reverse=True,
                )
                for extra_ann in labeled_anns[MAX_INST:]:
                    bbox = extra_ann.get("bbox")
                    if bbox and len(bbox) == 4 and float(bbox[2]) > 0 and float(bbox[3]) > 0:
                        ignore_bboxes.append([float(v) for v in bbox])
                labeled_anns = labeled_anns[:MAX_INST]

            self.samples.append(
                {
                    "path": str(img_path),
                    "anns": [
                        (a["keypoints"], len(a["keypoints"]) // 3)
                        for a in labeled_anns
                    ],
                    "ignore_bboxes": ignore_bboxes[:MAX_IGNORE],
                    "is_neg": False,
                }
            )

        if coco_neg_count > 0 and person_free_candidates:
            rng = random.Random(seed)
            rng.shuffle(person_free_candidates)
            for p in person_free_candidates[:coco_neg_count]:
                self.samples.append({"path": str(p), "anns": [], "ignore_bboxes": [], "is_neg": True})

        if neg_dir and Path(neg_dir).is_dir():
            exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            for p in sorted(Path(neg_dir).iterdir()):
                if p.suffix.lower() in exts:
                    assert_category_isolation([p])
                    self.samples.append({"path": str(p), "anns": [], "ignore_bboxes": [], "is_neg": True})

        seen_neg: set[str] = set()
        if neg_list_jsons:
            for nj in neg_list_jsons:
                p_nj = Path(nj)
                if not p_nj.is_file():
                    continue
                raw_list = json.loads(p_nj.read_text(encoding="utf-8"))
                assert_category_isolation(raw_list)
                for item in raw_list:
                    sp = str(item)
                    if sp in seen_neg:
                        continue
                    p = Path(sp)
                    if p.is_file():
                        seen_neg.add(sp)
                        self.samples.append({"path": sp, "anns": [], "ignore_bboxes": [], "is_neg": True})

        if max_samples is not None and len(self.samples) > max_samples:
            rng = random.Random(seed)
            pos_s = [s for s in self.samples if not s["is_neg"]]
            neg_s = [s for s in self.samples if s["is_neg"]]
            n_neg = min(len(neg_s), max(1, max_samples // 4)) if neg_s else 0
            n_pos = min(len(pos_s), max_samples - n_neg)
            rng.shuffle(pos_s)
            rng.shuffle(neg_s)
            self.samples = pos_s[:n_pos] + neg_s[:n_neg]

        if not self.samples:
            raise ValueError(f"No valid training samples found in {coco_json}")

        self.neg_indices: list[int] = [i for i, s in enumerate(self.samples) if s["is_neg"]]
        self.pos_count = len(self.samples) - len(self.neg_indices)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        cv2.setNumThreads(0)
        rec = self.samples[idx]
        bgr = cv2.imread(rec["path"], cv2.IMREAD_COLOR)
        if bgr is None:
            rgb = np.asarray(Image.open(rec["path"]).convert("RGB"), dtype=np.uint8)
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        src_h, src_w = rgb.shape[:2]
        scale = min(self.in_w / max(1, src_w), self.in_h / max(1, src_h))
        new_w, new_h = max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))
        pad_x = (self.in_w - new_w) * 0.5
        pad_y = (self.in_h - new_h) * 0.5
        px_i, py_i = int(round(pad_x)), int(round(pad_y))

        resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.in_h, self.in_w, 3), 114, dtype=np.uint8)
        canvas[py_i : py_i + new_h, px_i : px_i + new_w] = resized

        # Use float exact scale/pad matching PIL letterbox
        exact_px = (self.in_w - src_w * scale) * 0.5
        exact_py = (self.in_h - src_h * scale) * 0.5

        kps_arr = np.zeros((MAX_INST, NUM_KEYPOINTS, 3), dtype=np.float32)
        num_inst = len(rec["anns"])
        for m_i, (raw_kps, nkp) in enumerate(rec["anns"]):
            kps = _parse_kp_list_fast(raw_kps, nkp)
            valid = kps[:, 2] > 0
            kps[valid, 0] = kps[valid, 0] * scale + exact_px
            kps[valid, 1] = kps[valid, 1] * scale + exact_py
            kps_arr[m_i] = kps

        ign_arr = np.zeros((MAX_IGNORE, 4), dtype=np.float32)
        ign_polys: list[np.ndarray] = []
        for bx, by, bw, bh in rec["ignore_bboxes"]:
            corners = np.array(
                [[bx, by], [bx + bw, by], [bx + bw, by + bh], [bx, by + bh]],
                dtype=np.float32,
            )
            corners[:, 0] = corners[:, 0] * scale + exact_px
            corners[:, 1] = corners[:, 1] * scale + exact_py
            ign_polys.append(corners)

        if self.hflip_prob > 0.0 and random.random() < self.hflip_prob:
            canvas = np.ascontiguousarray(canvas[:, ::-1, :])
            for m_i in range(num_inst):
                valid = kps_arr[m_i, :, 2] > 0
                kps_arr[m_i, valid, 0] = float(self.in_w) - kps_arr[m_i, valid, 0]
                for a, b in FLIP_PAIRS:
                    kps_arr[m_i, [a, b]] = kps_arr[m_i, [b, a]]
            for poly in ign_polys:
                poly[:, 0] = float(self.in_w) - poly[:, 0]

        if self.augment and random.random() < 0.5:
            s_aff = random.uniform(0.88, 1.12)
            tx = random.uniform(-18.0, 18.0)
            ty = random.uniform(-18.0, 18.0)
            cx_i, cy_i = self.in_w * 0.5, self.in_h * 0.5
            mat = np.array(
                [
                    [s_aff, 0.0, cx_i - s_aff * cx_i + tx],
                    [0.0, s_aff, cy_i - s_aff * cy_i + ty],
                ],
                dtype=np.float32,
            )
            canvas = cv2.warpAffine(
                canvas,
                mat,
                (self.in_w, self.in_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(114, 114, 114),
            )
            for m_i in range(num_inst):
                valid = kps_arr[m_i, :, 2] > 0
                kps_arr[m_i, valid, 0] = (kps_arr[m_i, valid, 0] - cx_i) * s_aff + cx_i + tx
                kps_arr[m_i, valid, 1] = (kps_arr[m_i, valid, 1] - cy_i) * s_aff + cy_i + ty
            for poly in ign_polys:
                poly[:, 0] = (poly[:, 0] - cx_i) * s_aff + cx_i + tx
                poly[:, 1] = (poly[:, 1] - cy_i) * s_aff + cy_i + ty

        for j, poly in enumerate(ign_polys[:MAX_IGNORE]):
            ign_arr[j, 0] = float(poly[:, 0].min())
            ign_arr[j, 1] = float(poly[:, 1].min())
            ign_arr[j, 2] = float(poly[:, 0].max())
            ign_arr[j, 3] = float(poly[:, 1].max())

        if self.color_order == "BGR":
            canvas = np.ascontiguousarray(canvas[:, :, ::-1])
        img_chw = np.transpose(canvas, (2, 0, 1)).copy()
        return {
            "image_u8": torch.from_numpy(img_chw),
            "kps": torch.from_numpy(kps_arr),
            "num_inst": torch.tensor(num_inst, dtype=torch.int64),
            "ignore_boxes": torch.from_numpy(ign_arr),
            "is_neg": torch.tensor(1.0 if rec["is_neg"] else 0.0, dtype=torch.float32),
        }


class LabelMePoseValDataset(Dataset):
    """Frozen LabelMe keypoint validation dataset (e.g. `work/val_fursuit/`)."""

    def __init__(
        self,
        labelme_dir: Path | str,
        in_h: int,
        in_w: int,
        *,
        color_order: str = "RGB",
        max_samples: int | None = None,
    ):
        assert_category_isolation([labelme_dir])
        self.in_h = int(in_h)
        self.in_w = int(in_w)
        self.color_order = color_order
        self.samples: list[dict[str, Any]] = []
        ldir = Path(labelme_dir)
        for jp in sorted(ldir.glob("*.json")):
            data = json.loads(jp.read_text(encoding="utf-8"))
            img_p = ldir / (data.get("imagePath") or f"{jp.stem}.jpg")
            if not img_p.is_file():
                continue
            assert_category_isolation([img_p])
            grouped: dict[int, np.ndarray] = {}
            for sh in data.get("shapes", []):
                if sh.get("shape_type") != "point":
                    continue
                lbl = str(sh.get("label", "")).strip()
                if lbl not in KEYPOINT_NAMES:
                    continue
                pts = sh.get("points") or []
                if not pts:
                    continue
                gid = int(sh.get("group_id") or 0)
                if gid not in grouped:
                    grouped[gid] = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)
                kidx = KEYPOINT_NAMES.index(lbl)
                grouped[gid][kidx] = [float(pts[0][0]), float(pts[0][1]), 2.0]
            insts: list[np.ndarray] = []
            for arr in grouped.values():
                if arr[17, 2] <= 0 and arr[5, 2] > 0 and arr[6, 2] > 0:
                    arr[17, :2] = 0.5 * (arr[5, :2] + arr[6, :2])
                    arr[17, 2] = min(arr[5, 2], arr[6, 2])
                if arr[18, 2] <= 0 and arr[11, 2] > 0 and arr[12, 2] > 0:
                    arr[18, :2] = 0.5 * (arr[11, :2] + arr[12, :2])
                    arr[18, 2] = min(arr[11, 2], arr[12, 2])
                if (arr[:, 2] > 0).any():
                    insts.append(arr)
            if insts:
                self.samples.append({"path": str(img_p), "insts": insts[:MAX_INST]})
            if max_samples is not None and len(self.samples) >= max_samples:
                break

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        cv2.setNumThreads(0)
        rec = self.samples[idx]
        bgr = cv2.imread(rec["path"], cv2.IMREAD_COLOR)
        rgb = np.asarray(Image.open(rec["path"]).convert("RGB"), dtype=np.uint8) if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        src_h, src_w = rgb.shape[:2]
        scale = min(self.in_w / max(1, src_w), self.in_h / max(1, src_h))
        new_w, new_h = max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))
        px_i, py_i = int(round((self.in_w - new_w) * 0.5)), int(round((self.in_h - new_h) * 0.5))
        resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.in_h, self.in_w, 3), 114, dtype=np.uint8)
        canvas[py_i : py_i + new_h, px_i : px_i + new_w] = resized

        exact_px = (self.in_w - src_w * scale) * 0.5
        exact_py = (self.in_h - src_h * scale) * 0.5
        kps_arr = np.zeros((MAX_INST, NUM_KEYPOINTS, 3), dtype=np.float32)
        for m_i, inst in enumerate(rec["insts"]):
            kps = inst.copy()
            valid = kps[:, 2] > 0
            kps[valid, 0] = kps[valid, 0] * scale + exact_px
            kps[valid, 1] = kps[valid, 1] * scale + exact_py
            kps_arr[m_i] = kps
        if self.color_order == "BGR":
            canvas = np.ascontiguousarray(canvas[:, :, ::-1])
        return {
            "image_u8": torch.from_numpy(np.transpose(canvas, (2, 0, 1)).copy()),
            "kps": torch.from_numpy(kps_arr),
            "num_inst": torch.tensor(len(rec["insts"]), dtype=torch.int64),
            "ignore_boxes": torch.zeros((MAX_IGNORE, 4), dtype=torch.float32),
            "is_neg": torch.tensor(0.0, dtype=torch.float32),
        }


class NegListValDataset(Dataset):
    """Frozen negative-only validation dataset loaded from a JSON list of image paths."""

    def __init__(
        self,
        neg_list_json: Path | str,
        in_h: int,
        in_w: int,
        *,
        color_order: str = "RGB",
        max_samples: int | None = None,
    ):
        assert_category_isolation([neg_list_json])
        self.in_h = int(in_h)
        self.in_w = int(in_w)
        self.color_order = color_order
        raw = json.loads(Path(neg_list_json).read_text(encoding="utf-8"))
        assert_category_isolation(raw)
        self.paths: list[str] = []
        for item in raw:
            p = Path(str(item))
            if p.is_file():
                self.paths.append(str(p))
            if max_samples is not None and len(self.paths) >= max_samples:
                break

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        cv2.setNumThreads(0)
        path = self.paths[idx]
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8) if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        src_h, src_w = rgb.shape[:2]
        scale = min(self.in_w / max(1, src_w), self.in_h / max(1, src_h))
        new_w, new_h = max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))
        px_i, py_i = int(round((self.in_w - new_w) * 0.5)), int(round((self.in_h - new_h) * 0.5))
        resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.in_h, self.in_w, 3), 114, dtype=np.uint8)
        canvas[py_i : py_i + new_h, px_i : px_i + new_w] = resized
        if self.color_order == "BGR":
            canvas = np.ascontiguousarray(canvas[:, :, ::-1])
        return {
            "image_u8": torch.from_numpy(np.transpose(canvas, (2, 0, 1)).copy()),
            "kps": torch.zeros((MAX_INST, NUM_KEYPOINTS, 3), dtype=torch.float32),
            "num_inst": torch.tensor(0, dtype=torch.int64),
            "ignore_boxes": torch.zeros((MAX_IGNORE, 4), dtype=torch.float32),
            "is_neg": torch.tensor(1.0, dtype=torch.float32),
        }


# ---------------------------------------------------------------------------
# GPU-Vectorized Color Jitter, Obstacle Occlusion, and Target Rendering
# ---------------------------------------------------------------------------


def apply_gpu_color_jitter(img_01: torch.Tensor) -> torch.Tensor:
    """Fast batched brightness/contrast/saturation jitter matching PIL ImageEnhance ranges [0.8, 1.2]."""
    bsz = img_01.shape[0]
    dev = img_01.device
    dt = img_01.dtype
    bri = torch.empty((bsz, 1, 1, 1), device=dev, dtype=dt).uniform_(0.80, 1.20)
    con = torch.empty((bsz, 1, 1, 1), device=dev, dtype=dt).uniform_(0.80, 1.20)
    sat = torch.empty((bsz, 1, 1, 1), device=dev, dtype=dt).uniform_(0.80, 1.20)

    x = (img_01 * bri).clamp(0.0, 1.0)
    mean_c = x.mean(dim=(2, 3), keepdim=True)
    x = ((x - mean_c) * con + mean_c).clamp(0.0, 1.0)
    gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    return (gray + (x - gray) * sat).clamp(0.0, 1.0)


def load_rgba_patch_bank(patch_dir: Path | str, *, min_alpha_frac: float = 0.005, device: torch.device) -> torch.Tensor | None:
    """Preload non-empty RGBA obstacle patches into a compact `[N, 4, P, P]` uint8 tensor on `device`."""
    pdir = Path(patch_dir)
    if not pdir.is_dir():
        return None
    exts = {".png", ".webp", ".tiff"}
    patches: list[np.ndarray] = []
    target_size = 256
    for p in sorted(pdir.iterdir()):
        if p.suffix.lower() not in exts:
            continue
        im = Image.open(p).convert("RGBA")
        if im.size != (target_size, target_size):
            im = im.resize((target_size, target_size), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.uint8)
        alpha_frac = float((arr[:, :, 3] >= 128).mean())
        if alpha_frac < min_alpha_frac:
            continue
        patches.append(np.transpose(arr, (2, 0, 1)))
    if not patches:
        return None
    bank = np.stack(patches, axis=0)
    return torch.from_numpy(bank).to(device=device)


def apply_gpu_obstacle_occlusion(
    img_01: torch.Tensor,
    kps: torch.Tensor,
    is_neg: torch.Tensor,
    patch_bank_u8: torch.Tensor | None,
    *,
    occ_prob: float = 0.30,
    alpha_occ_thresh: float = 0.90,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Composite non-empty RGBA obstacle overlays on GPU and mark heavily occluded keypoints `v=0`.

    Marks an individual keypoint occluded (`v=0`) iff the `5x5` window centered at `(x, y)` has
    mean alpha `>= alpha_occ_thresh` (`0.90`); thin see-through obstacles preserve `v > 0`.
    """
    if patch_bank_u8 is None or occ_prob <= 0.0 or patch_bank_u8.shape[0] == 0:
        return img_01, kps

    bsz, _, h, w = img_01.shape
    dev = img_01.device
    sel = (torch.rand(bsz, device=dev) < float(occ_prob)) & (is_neg < 0.5)
    if not bool(sel.any().item()):
        return img_01, kps

    out_img = img_01.clone()
    out_kps = kps.clone()
    sel_idx = torch.where(sel)[0]
    m = int(sel_idx.numel())
    n_p = int(patch_bank_u8.shape[0])

    # Composite 1 patch per selected image (with 40% chance of a second patch)
    alpha_total = torch.zeros((m, 1, h, w), device=dev, dtype=torch.float32)
    cur_img = out_img[sel_idx].float()

    for pass_i in range(2):
        if pass_i == 1:
            active_mask = torch.rand(m, device=dev) < 0.40
            if not bool(active_mask.any().item()):
                break
        else:
            active_mask = torch.ones(m, device=dev, dtype=torch.bool)

        a_idx = torch.where(active_mask)[0]
        ma = int(a_idx.numel())
        p_ids = torch.randint(0, n_p, (ma,), device=dev)
        rgba = patch_bank_u8[p_ids].float() * (1.0 / 255.0)  # (ma, 4, P, P)

        # Random flips + slight RGB brightness jitter on patch
        hflip = torch.rand(ma, device=dev) < 0.5
        if hflip.any():
            rgba[hflip] = torch.flip(rgba[hflip], dims=[3])
        vflip = torch.rand(ma, device=dev) < 0.5
        if vflip.any():
            rgba[vflip] = torch.flip(rgba[vflip], dims=[2])
        p_bri = torch.empty((ma, 1, 1, 1), device=dev).uniform_(0.75, 1.25)
        rgba[:, :3] = (rgba[:, :3] * p_bri).clamp(0.0, 1.0)

        # Affine warp into (H, W) with random rotation, scale, and shift
        angles = torch.empty((ma,), device=dev).uniform_(-math.pi, math.pi)
        scales = torch.empty((ma,), device=dev).uniform_(0.55, 1.35)
        tx = torch.empty((ma,), device=dev).uniform_(-0.35, 0.35)
        ty = torch.empty((ma,), device=dev).uniform_(-0.35, 0.35)
        cos_a = torch.cos(angles) / scales
        sin_a = torch.sin(angles) / scales
        aspect = float(w) / float(h)
        theta = torch.zeros((ma, 2, 3), device=dev, dtype=torch.float32)
        theta[:, 0, 0] = cos_a
        theta[:, 0, 1] = sin_a / aspect
        theta[:, 0, 2] = tx
        theta[:, 1, 0] = -sin_a * aspect
        theta[:, 1, 1] = cos_a
        theta[:, 1, 2] = ty

        grid = F.affine_grid(theta, size=(ma, 4, h, w), align_corners=False)
        warped = F.grid_sample(rgba, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        p_rgb = warped[:, :3]
        p_a = warped[:, 3:4].clamp(0.0, 1.0)

        cur_img[a_idx] = cur_img[a_idx] * (1.0 - p_a) + p_rgb * p_a
        alpha_total[a_idx] = 1.0 - (1.0 - alpha_total[a_idx]) * (1.0 - p_a)

    out_img[sel_idx] = cur_img.clamp(0.0, 1.0).to(dtype=img_01.dtype)

    # Check 5x5 alpha window at each valid keypoint and mark v=0 if covered >= alpha_occ_thresh
    alpha_5x5 = F.avg_pool2d(alpha_total, kernel_size=5, stride=1, padding=2).squeeze(1)  # (m, H, W)
    k_sub = out_kps[sel_idx]  # (m, M, 19, 3)
    kx = torch.round(k_sub[..., 0]).long().clamp(0, w - 1)
    ky = torch.round(k_sub[..., 1]).long().clamp(0, h - 1)
    bi = torch.arange(m, device=dev)[:, None, None].expand_as(kx)
    cov = alpha_5x5[bi, ky, kx]
    occluded = (k_sub[..., 2] > 0) & (cov >= float(alpha_occ_thresh))
    k_sub[..., 2] = torch.where(occluded, torch.zeros_like(k_sub[..., 2]), k_sub[..., 2])
    out_kps[sel_idx] = k_sub
    return out_img, out_kps


def render_targets_gpu(
    kps: torch.Tensor,
    num_inst: torch.Tensor | None,
    ignore_boxes: torch.Tensor | None,
    in_h: int,
    in_w: int,
    *,
    stride: int = 8,
    sigma: float = 1.5,
    paf_width: float = 1.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU-vectorized PAF/HM/valid_mask renderer matching CPU `fursuit_pose.dataset.render_targets` (`< 1e-4`)."""
    bsz, max_m, num_kp, _ = kps.shape
    assert num_kp == NUM_KEYPOINTS
    dev = kps.device
    gh, gw = in_h // stride, in_w // stride

    if num_inst is not None:
        m_eff = max(1, int(num_inst.max().item()))
    else:
        m_eff = max_m
    m_eff = min(m_eff, max_m)
    k_eff = kps[:, :m_eff].float()  # (B, M, 19, 3)

    if num_inst is not None:
        inst_valid = (torch.arange(m_eff, device=dev)[None, :] < num_inst[:, None]).unsqueeze(-1)  # (B, M, 1)
    else:
        inst_valid = torch.ones((bsz, m_eff, 1), device=dev, dtype=torch.bool)

    ys = (torch.arange(gh, device=dev, dtype=torch.float32) + 0.5) * float(stride)
    xs = (torch.arange(gw, device=dev, dtype=torch.float32) + 0.5) * float(stride)
    cy, cx = torch.meshgrid(ys, xs, indexing="ij")  # (gh, gw)

    inv_2s2 = 1.0 / (2.0 * (float(sigma) * float(stride)) ** 2)
    limb_thresh = float(paf_width) * float(stride)

    # Heatmaps: max over valid instances
    kx = k_eff[..., 0][:, :, :, None, None]
    ky = k_eff[..., 1][:, :, :, None, None]
    kv = (k_eff[..., 2] > 0) & inst_valid  # (B, M, 19)
    dist2 = (cx[None, None, None] - kx).pow(2) + (cy[None, None, None] - ky).pow(2)
    g = torch.exp(-dist2 * inv_2s2) * kv[:, :, :, None, None].float()
    hm = g.amax(dim=1)  # (B, 19, gh, gw)

    # PAFs: average unit vectors over overlapping valid limbs
    src_idx = torch.tensor([a for a, _ in PAF_LIMB_PAIRS], device=dev, dtype=torch.long)
    dst_idx = torch.tensor([b for _, b in PAF_LIMB_PAIRS], device=dev, dtype=torch.long)
    ka = k_eff[:, :, src_idx]  # (B, M, 20, 3)
    kb = k_eff[:, :, dst_idx]
    iva = inst_valid.expand(bsz, m_eff, 20)

    xa, ya, va = ka[..., 0], ka[..., 1], (ka[..., 2] > 0) & iva
    xb, yb, vb = kb[..., 0], kb[..., 1], (kb[..., 2] > 0) & iva
    dx = xb - xa
    dy = yb - ya
    length = torch.hypot(dx, dy)
    valid_limb = va & vb & (length >= 1e-3)
    safe_len = length.clamp(min=1e-3)
    ux = torch.where(valid_limb, dx / safe_len, torch.zeros_like(dx))
    uy = torch.where(valid_limb, dy / safe_len, torch.zeros_like(dy))

    xa_e, ya_e = xa[:, :, :, None, None], ya[:, :, :, None, None]
    ux_e, uy_e = ux[:, :, :, None, None], uy[:, :, :, None, None]
    len_e = length[:, :, :, None, None]
    rel_x = cx[None, None, None] - xa_e
    rel_y = cy[None, None, None] - ya_e
    proj = rel_x * ux_e + rel_y * uy_e
    perp = torch.abs(rel_x * (-uy_e) + rel_y * ux_e)
    mask = (
        valid_limb[:, :, :, None, None]
        & (proj >= 0.0)
        & (proj <= len_e)
        & (perp <= limb_thresh)
    ).float()

    cnt = mask.sum(dim=1)  # (B, 20, gh, gw)
    sum_x = (ux_e * mask).sum(dim=1)
    sum_y = (uy_e * mask).sum(dim=1)
    denom = torch.where(cnt > 0, cnt, torch.ones_like(cnt))
    paf_x = torch.where(cnt > 0, sum_x / denom, torch.zeros_like(sum_x))
    paf_y = torch.where(cnt > 0, sum_y / denom, torch.zeros_like(sum_y))
    paf = torch.stack([paf_x, paf_y], dim=2).reshape(bsz, 40, gh, gw)

    valid_mask = torch.ones((bsz, 1, gh, gw), device=dev, dtype=torch.float32)
    if ignore_boxes is not None and ignore_boxes.numel() > 0:
        bx0 = ignore_boxes[..., 0]
        by0 = ignore_boxes[..., 1]
        bx1 = ignore_boxes[..., 2]
        by1 = ignore_boxes[..., 3]
        valid_box = (bx1 > bx0) & (by1 > by0)
        if bool(valid_box.any().item()):
            gx0 = torch.floor(bx0 / float(stride)).clamp(0, gw)[:, :, None, None]
            gy0 = torch.floor(by0 / float(stride)).clamp(0, gh)[:, :, None, None]
            gx1 = torch.ceil(bx1 / float(stride)).clamp(0, gw)[:, :, None, None]
            gy1 = torch.ceil(by1 / float(stride)).clamp(0, gh)[:, :, None, None]
            gy_g, gx_g = torch.meshgrid(
                torch.arange(gh, device=dev, dtype=torch.float32),
                torch.arange(gw, device=dev, dtype=torch.float32),
                indexing="ij",
            )
            in_box = (
                valid_box[:, :, None, None]
                & (gx_g[None, None] >= gx0)
                & (gx_g[None, None] < gx1)
                & (gy_g[None, None] >= gy0)
                & (gy_g[None, None] < gy1)
            )
            ignored = in_box.any(dim=1, keepdim=True)
            valid_mask = torch.where(ignored, torch.zeros_like(valid_mask), valid_mask)
            fg = hm.amax(dim=1, keepdim=True) > 0.05
            valid_mask = torch.where(fg, torch.ones_like(valid_mask), valid_mask)

    return paf, hm, valid_mask


# ---------------------------------------------------------------------------
# DINOv2-Large Teacher (exact rectangular pos-encoding fix for 364x252 / 252x364)
# ---------------------------------------------------------------------------


class RectDinoV2ViTL14(DinoV2ViTL14):
    """DINOv2 ViT-L/14 with exact (H_p, W_p) bicubic pos-embed interpolation for rectangular inputs."""

    def interpolate_pos_encoding(self, x: torch.Tensor, w: int, h: int) -> torch.Tensor:
        prev_dtype = x.dtype
        npatch = x.shape[1] - 1
        n_pos = self.pos_embed.shape[1] - 1
        if npatch == n_pos and w == h:
            return self.pos_embed.to(dtype=prev_dtype)
        pos_f = self.pos_embed.float()
        class_pos = pos_f[:, 0:1]
        patch_pos = pos_f[:, 1:]
        dim = x.shape[-1]
        hp = h // self.patch_size
        wp = w // self.patch_size
        m = int(math.sqrt(n_pos))
        assert m * m == n_pos
        patch_pos = patch_pos.reshape(1, m, m, dim).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(
            patch_pos,
            size=(hp, wp),
            mode="bicubic",
            align_corners=False,
        )
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, hp * wp, dim)
        return torch.cat((class_pos, patch_pos), dim=1).to(dtype=prev_dtype)


class SameDeviceDinoV2Teacher:
    """Frozen FP16 DINOv2-Large loaded on the exact same device as the student (no DataParallel)."""

    def __init__(self, device: torch.device, weights_path: Path | str = DEFAULT_DINO_WEIGHTS):
        wp = Path(weights_path)
        if not wp.is_file():
            raise FileNotFoundError(f"Missing local DINOv2-Large weights: {wp}")
        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        model = RectDinoV2ViTL14()
        sd = torch.load(str(wp), map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model.to(device=device, dtype=self.dtype)

    @torch.inference_mode()
    def extract_s8_tokens(self, clean_img_01: torch.Tensor, in_h: int, in_w: int) -> torch.Tensor:
        """Resize positive images to `(round(H/16)*14, round(W/16)*14)` and upsample grid to `(H/8, W/8)`."""
        gh, gw = in_h // 8, in_w // 8
        dh = int(round(in_h / 16.0)) * 14
        dw = int(round(in_w / 16.0)) * 14
        hp, wp = dh // 14, dw // 14

        x = F.interpolate(clean_img_01.float(), size=(dh, dw), mode="bilinear", align_corners=False)
        mean = torch.tensor(IMAGENET_MEAN, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        x = ((x - mean) / std).to(device=self.device, dtype=self.dtype)
        feats = self.model.forward_features(x)
        tokens = feats["x_norm_patchtokens"]  # (B, hp*wp, 1024)
        bsz, n_tok, dim = tokens.shape
        assert n_tok == hp * wp, f"Expected {hp*wp} tokens, got {n_tok}"
        grid = tokens.transpose(1, 2).reshape(bsz, dim, hp, wp)
        return F.interpolate(grid, size=(gh, gw), mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------
# EMA + Losses (Multi-stage Pose + 5x5 DSNT + Focal FG + DINO MGD + neg_peak)
# ---------------------------------------------------------------------------


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.998):
        self.ema = copy.deepcopy(model).eval()
        self.ema.float()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 2000.0))
        d = min(d, self.decay)
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if k not in msd:
                continue
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src.to(device=v.device, dtype=v.dtype), alpha=1.0 - d)
            else:
                v.copy_(src.to(device=v.device, dtype=v.dtype))


def compute_isolated_dsnt_loss_5x5(
    pred_hm: torch.Tensor,
    kps: torch.Tensor,
    num_inst: torch.Tensor,
    in_h: int,
    in_w: int,
    *,
    stride: int = 8,
    min_iso_px: float = 16.0,
    temperature: float = 12.0,
    beta_px: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Local 5x5 DSNT Smooth-L1 loss on isolated visible keypoints (no duplicate kp within 16px) with positive energy."""
    bsz, max_m, num_kp, _ = kps.shape
    gh, gw = pred_hm.shape[-2], pred_hm.shape[-1]
    dev = pred_hm.device
    hm_f = pred_hm.float()

    m_eff = min(max_m, max(1, int(num_inst.max().item())))
    k_eff = kps[:, :m_eff].float()
    inst_valid = (torch.arange(m_eff, device=dev)[None, :] < num_inst[:, None]).unsqueeze(-1)
    vis = (
        inst_valid
        & (k_eff[..., 2] > 0)
        & (k_eff[..., 0] >= 0.0)
        & (k_eff[..., 0] < float(in_w))
        & (k_eff[..., 1] >= 0.0)
        & (k_eff[..., 1] < float(in_h))
    )
    if not bool(vis.any().item()):
        z = hm_f.sum() * 0.0
        return z, z

    # Isolation check: exclude any (b, m, k) with another valid instance (b, m2 != m, k) within min_iso_px
    xy = k_eff[..., :2]  # (B, M, K, 2)
    if m_eff > 1:
        xy_k = xy.permute(0, 2, 1, 3)  # (B, K, M, 2)
        vis_k = vis.permute(0, 2, 1)  # (B, K, M)
        dists = torch.cdist(xy_k, xy_k)  # (B, K, M, M)
        eye = torch.eye(m_eff, device=dev, dtype=torch.bool)[None, None]
        other_valid = vis_k[:, :, None, :] & (~eye)
        dists_masked = dists.masked_fill(~other_valid, 1e9)
        too_close = (dists_masked.amin(dim=-1) < float(min_iso_px)).permute(0, 2, 1)  # (B, M, K)
        isolated = vis & (~too_close)
    else:
        isolated = vis

    b_idx, m_idx, k_idx = torch.where(isolated)
    if b_idx.numel() == 0:
        z = hm_f.sum() * 0.0
        return z, z

    gt_xy = k_eff[b_idx, m_idx, k_idx, :2]  # (P, 2)
    hm_sel = hm_f[b_idx, k_idx]  # (P, gh, gw)
    p_cnt = gt_xy.shape[0]

    gx0 = torch.round(gt_xy[:, 0] / float(stride) - 0.5).long().clamp(0, gw - 1)
    gy0 = torch.round(gt_xy[:, 1] / float(stride) - 0.5).long().clamp(0, gh - 1)

    offs = torch.arange(-2, 3, device=dev, dtype=torch.long)
    oy, ox = torch.meshgrid(offs, offs, indexing="ij")
    gy = gy0[:, None, None] + oy[None, :, :]
    gx = gx0[:, None, None] + ox[None, :, :]
    in_bounds = (gx >= 0) & (gx < gw) & (gy >= 0) & (gy < gh)
    gx_c = gx.clamp(0, gw - 1)
    gy_c = gy.clamp(0, gh - 1)
    ar = torch.arange(p_cnt, device=dev, dtype=torch.long)[:, None, None]
    patch = hm_sel[ar, gy_c, gx_c]

    # Gate strictly to keypoints where positive energy exists inside the 5x5 window
    has_pos = (F.relu(patch.detach()) * in_bounds.float()).amax(dim=(1, 2)) > 0.05
    if not bool(has_pos.any().item()):
        z = hm_f.sum() * 0.0
        return z, z

    patch = patch[has_pos]
    in_bounds = in_bounds[has_pos]
    gx_c = gx_c[has_pos]
    gy_c = gy_c[has_pos]
    gt_xy = gt_xy[has_pos]
    n_ok = int(gt_xy.shape[0])

    logits = (patch * float(temperature)).masked_fill(~in_bounds, -1e4)
    probs = F.softmax(logits.reshape(n_ok, 25), dim=1).reshape(n_ok, 5, 5)
    x_coords = (gx_c.float() + 0.5) * float(stride)
    y_coords = (gy_c.float() + 0.5) * float(stride)
    pred_xy = torch.stack([(probs * x_coords).sum(dim=(1, 2)), (probs * y_coords).sum(dim=(1, 2))], dim=1)

    loss = F.smooth_l1_loss(pred_xy, gt_xy, beta=beta_px, reduction="mean") / float(stride)
    with torch.no_grad():
        px_err = torch.linalg.norm(pred_xy - gt_xy, dim=1).mean()
    return loss, px_err


def compute_fg_focal_loss(
    fg_logits_list: list[torch.Tensor],
    target_paf: torch.Tensor,
    target_hm: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    if not fg_logits_list:
        return torch.zeros((), device=target_hm.device, dtype=torch.float32)
    with torch.no_grad():
        fg_hm = target_hm.max(dim=1, keepdim=True).values > 0.05
        fg_paf = target_paf.abs().max(dim=1, keepdim=True).values > 0.05
        tgt_f = (fg_hm | fg_paf).float()
        mask_f = valid_mask.float()
    denom = mask_f.sum().clamp(min=1.0)
    total = torch.zeros((), device=target_hm.device, dtype=torch.float32)
    for lg in fg_logits_list:
        lg_f = lg.float()
        bce = F.binary_cross_entropy_with_logits(lg_f, tgt_f, reduction="none")
        prob = torch.sigmoid(lg_f)
        p_t = tgt_f * prob + (1.0 - tgt_f) * (1.0 - prob)
        alpha_t = tgt_f * alpha + (1.0 - tgt_f) * (1.0 - alpha)
        total = total + ((alpha_t * (1.0 - p_t).pow(gamma) * bce * mask_f).sum() / denom)
    return total / float(len(fg_logits_list))


def compute_dino_mgd_loss(
    student_feat: torch.Tensor | None,
    teacher_feat: torch.Tensor | None,
    keep_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if student_feat is None or teacher_feat is None:
        return torch.zeros(()), torch.zeros(())
    s = student_feat.float()
    t = teacher_feat.float()
    cos_sim = F.cosine_similarity(s, t, dim=1, eps=1e-6)
    if keep_mask is not None:
        masked = (1.0 - keep_mask.float()).squeeze(1)
        w = 0.5 + 1.0 * masked
        l_cos = ((1.0 - cos_sim) * w).sum() / w.sum().clamp(min=1.0)
    else:
        w = None
        l_cos = (1.0 - cos_sim).mean()

    t_n = (t - t.mean(dim=1, keepdim=True)) / t.std(dim=1, keepdim=True).clamp(min=1e-4)
    s_n = (s - s.mean(dim=1, keepdim=True)) / s.std(dim=1, keepdim=True).clamp(min=1e-4)
    l2_map = (s_n - t_n).pow(2).mean(dim=1)
    if w is not None:
        l_l2 = (l2_map * w).sum() / w.sum().clamp(min=1.0)
    else:
        l_l2 = l2_map.mean()
    return l_cos, l_l2


def compute_neg_peak_loss(
    stage_outputs: list[tuple[torch.Tensor, torch.Tensor]],
    fg_logits_list: list[torch.Tensor] | None,
    is_neg: torch.Tensor,
    *,
    margin_hm: float = 0.025,
    margin_paf: float = 0.035,
) -> torch.Tensor:
    dev = stage_outputs[0][1].device
    neg_mask = is_neg.view(-1) > 0.5
    if not bool(neg_mask.any().item()):
        return torch.zeros((), device=dev, dtype=torch.float32)
    ratio = float(neg_mask.float().mean().item())
    n_stages = float(len(stage_outputs))
    stage_loss = torch.zeros((), device=dev, dtype=torch.float32)
    for pred_paf, pred_hm in stage_outputs:
        hm_n = pred_hm[neg_mask].float()
        paf_n = pred_paf[neg_mask].float()
        ex_hm = F.relu(hm_n.abs() - margin_hm).pow(2)
        ex_paf = F.relu(paf_n.abs() - margin_paf).pow(2)
        flat_all = ex_hm.flatten(1)
        top_all = flat_all.topk(min(16, flat_all.shape[1]), dim=1).values.mean()
        flat_ch = ex_hm.flatten(2)
        top_ch = flat_ch.topk(min(8, flat_ch.shape[2]), dim=2).values.mean()
        flat_paf = ex_paf.flatten(1)
        top_paf = flat_paf.topk(min(32, flat_paf.shape[1]), dim=1).values.mean()
        stage_loss = stage_loss + (top_all + 0.5 * top_ch + 0.5 * top_paf)
    stage_loss = stage_loss / n_stages

    fg_loss = torch.zeros((), device=dev, dtype=torch.float32)
    if fg_logits_list:
        for lg in fg_logits_list:
            lg_n = lg[neg_mask].float()
            bce_n = F.binary_cross_entropy_with_logits(lg_n, torch.zeros_like(lg_n), reduction="none").flatten(1)
            fg_loss = fg_loss + bce_n.topk(min(16, bce_n.shape[1]), dim=1).values.mean()
        fg_loss = 0.25 * (fg_loss / float(len(fg_logits_list)))
    return ratio * (stage_loss + fg_loss)


def compute_clean_feat_cos_loss(
    stud_feat: torch.Tensor | None,
    teacher_clean_feat: torch.Tensor | None,
    occ_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Self-EMA Clean -> Obstacle-Occluded stride-8 feature cosine distillation loss."""
    if stud_feat is None or teacher_clean_feat is None:
        return torch.zeros(())
    s = stud_feat[occ_mask].float() if occ_mask is not None else stud_feat.float()
    t = teacher_clean_feat.detach().float()
    if s.shape[0] == 0 or t.shape[0] == 0:
        return stud_feat.sum() * 0.0
    cos_sim = F.cosine_similarity(s, t, dim=1, eps=1e-6)
    return (1.0 - cos_sim).mean()


def compute_v5_loss(
    stage_outputs: list[tuple[torch.Tensor, torch.Tensor]],
    fg_logits: list[torch.Tensor],
    dino_feat: torch.Tensor | None,
    keep_mask: torch.Tensor | None,
    teacher_dino: torch.Tensor | None,
    target_paf: torch.Tensor,
    target_hm: torch.Tensor,
    valid_mask: torch.Tensor,
    kps: torch.Tensor,
    num_inst: torch.Tensor,
    is_neg: torch.Tensor,
    in_h: int,
    in_w: int,
    *,
    pos_weight: float = 3.5,
    dsnt_weight: float = 0.08,
    fg_aux_weight: float = 0.25,
    dino_weight: float = 0.15,
    neg_peak_weight: float = 0.65,
    clean_feat_weight: float = 0.0,
    stud_feat: torch.Tensor | None = None,
    teacher_clean_feat: torch.Tensor | None = None,
    clean_feat_occ_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    dev = target_hm.device
    gt_paf_loss = torch.zeros((), device=dev, dtype=torch.float32)
    gt_hm_loss = torch.zeros((), device=dev, dtype=torch.float32)
    w_mask = valid_mask.float()
    hm_w = w_mask * (1.0 + pos_weight * (target_hm > 0.05).float())
    paf_w = w_mask * (1.0 + 0.5 * pos_weight * (target_paf.abs() > 0.05).float())

    for pred_paf, pred_hm in stage_outputs:
        gt_paf_loss = gt_paf_loss + (((pred_paf.float() - target_paf.float()) ** 2) * paf_w).mean()
        gt_hm_loss = gt_hm_loss + (((pred_hm.float() - target_hm.float()) ** 2) * hm_w).mean()
    n_s = float(len(stage_outputs))
    gt_paf_loss = gt_paf_loss / n_s
    gt_hm_loss = gt_hm_loss / n_s

    if dsnt_weight > 0.0:
        l_dsnt, dsnt_px = compute_isolated_dsnt_loss_5x5(stage_outputs[-1][1], kps, num_inst, in_h, in_w)
    else:
        l_dsnt = torch.zeros((), device=dev, dtype=torch.float32)
        dsnt_px = l_dsnt

    if fg_aux_weight > 0.0 and fg_logits:
        l_fg = compute_fg_focal_loss(fg_logits, target_paf, target_hm, valid_mask)
    else:
        l_fg = torch.zeros((), device=dev, dtype=torch.float32)

    if dino_weight > 0.0 and dino_feat is not None and teacher_dino is not None:
        l_dcos, l_dl2 = compute_dino_mgd_loss(dino_feat, teacher_dino, keep_mask)
        l_dino = l_dcos + 0.17 * l_dl2
    else:
        l_dino = torch.zeros((), device=dev, dtype=torch.float32)

    if neg_peak_weight > 0.0:
        l_neg = compute_neg_peak_loss(stage_outputs, fg_logits, is_neg, margin_hm=0.025, margin_paf=0.035)
    else:
        l_neg = torch.zeros((), device=dev, dtype=torch.float32)

    if clean_feat_weight > 0.0 and stud_feat is not None and teacher_clean_feat is not None:
        l_clean = compute_clean_feat_cos_loss(stud_feat, teacher_clean_feat, clean_feat_occ_mask)
    else:
        l_clean = torch.zeros((), device=dev, dtype=torch.float32)

    total = (
        gt_paf_loss
        + gt_hm_loss
        + dsnt_weight * l_dsnt
        + fg_aux_weight * l_fg
        + dino_weight * l_dino
        + neg_peak_weight * l_neg
        + clean_feat_weight * l_clean
    )
    return total, {
        "total": float(total.detach().item()),
        "gt_paf": float(gt_paf_loss.detach().item()),
        "gt_hm": float(gt_hm_loss.detach().item()),
        "dsnt": float(l_dsnt.detach().item()),
        "dsnt_px": float(dsnt_px.detach().item()),
        "fg_aux": float(l_fg.detach().item()),
        "dino": float(l_dino.detach().item()),
        "neg_peak": float(l_neg.detach().item()),
        "clean_feat": float(l_clean.detach().item()),
    }


def _warmup_cosine_lambda(epochs: int, warmup_epochs: int, min_lr_ratio: float):
    total = max(1, epochs)
    warm = max(0, min(warmup_epochs, total - 1))

    def lr_lambda(ep_idx: int) -> float:
        if warm > 0 and ep_idx < warm:
            return max(1e-3, float(ep_idx + 1) / float(warm))
        if total <= warm:
            return 1.0
        prog = min(max(float(ep_idx - warm) / float(max(1, total - warm)), 0.0), 1.0)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    return lr_lambda


def _save_v5_checkpoint(
    path: Path,
    model: FurNetPoseV5,
    *,
    state_dict: dict[str, torch.Tensor] | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = state_dict if state_dict is not None else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({"config": model.config_dict(), "state_dict": sd, "extra": extra or {}}, path)


@torch.no_grad()
def mine_hard_negatives_ohem(
    model: FurNetPoseV5,
    dataset: FastPoseV5Dataset,
    device: torch.device,
    *,
    batch_size: int = 16,
    head_thresh: float = 0.12,
    top_frac: float = 0.25,
    max_scan: int | None = None,
) -> tuple[list[int], dict[str, float]]:
    """Mine top-25% hardest `is_neg==1` samples with `head_max > 0.12` (ch 0..4)."""
    neg_ids = dataset.neg_indices
    if not neg_ids:
        return [], {"n_neg_scanned": 0, "n_above_thresh": 0, "n_mined": 0, "head_max_max": 0.0}
    if max_scan is not None and len(neg_ids) > max_scan:
        neg_ids = neg_ids[:max_scan]

    was_training = model.training
    model.eval()
    scores: list[tuple[float, int]] = []
    max_seen = 0.0
    for start in range(0, len(neg_ids), batch_size):
        chunk = neg_ids[start : start + batch_size]
        imgs = torch.stack([dataset[i]["image_u8"] for i in chunk], dim=0).to(device=device, dtype=torch.float32) * (1.0 / 255.0)
        _paf, hm = model(imgs)
        head_max = hm[:, :5].amax(dim=(1, 2, 3)).cpu().numpy()
        for val, ds_idx in zip(head_max, chunk):
            fv = float(val)
            if fv > max_seen:
                max_seen = fv
            if fv > head_thresh:
                scores.append((fv, ds_idx))
    if was_training:
        model.train()

    scores.sort(key=lambda x: x[0], reverse=True)
    n_keep = max(1, int(math.ceil(len(scores) * top_frac))) if scores else 0
    mined = [ds_idx for _v, ds_idx in scores[:n_keep]]
    return mined, {
        "n_neg_scanned": len(neg_ids),
        "n_above_thresh": len(scores),
        "n_mined": len(mined),
        "head_max_max": max_seen,
    }


@torch.no_grad()
def _eval_pos_val_mse(
    model: FurNetPoseV5,
    val_loader: DataLoader | None,
    device: torch.device,
    in_h: int,
    in_w: int,
) -> tuple[float, float, int]:
    if val_loader is None:
        return 0.0, 0.0, 0
    p_sum = h_sum = 0.0
    n_pos = 0
    for batch in val_loader:
        pos_mask = batch["is_neg"] < 0.5
        if not bool(pos_mask.any().item()):
            continue
        img = batch["image_u8"][pos_mask].to(device=device, dtype=torch.float32) * (1.0 / 255.0)
        kps = batch["kps"][pos_mask].to(device=device)
        n_i = batch["num_inst"][pos_mask].to(device=device)
        ign = batch["ignore_boxes"][pos_mask].to(device=device)
        t_paf, t_hm, mask = render_targets_gpu(kps, n_i, ign, in_h, in_w)
        p_paf, p_hm = model(img)
        bsz = int(img.shape[0])
        p_sum += float((((p_paf.float() - t_paf) ** 2) * mask).mean(dim=(1, 2, 3)).sum().item())
        h_sum += float((((p_hm.float() - t_hm) ** 2) * mask).mean(dim=(1, 2, 3)).sum().item())
        n_pos += bsz
    if n_pos == 0:
        return 0.0, 0.0, 0
    return p_sum / n_pos, h_sum / n_pos, n_pos


@torch.no_grad()
def _eval_neg_val_peaks(
    model: FurNetPoseV5,
    neg_loader: DataLoader | None,
    device: torch.device,
) -> tuple[list[float], int]:
    if neg_loader is None:
        return [], 0
    peaks: list[float] = []
    for batch in neg_loader:
        img = batch["image_u8"].to(device=device, dtype=torch.float32) * (1.0 / 255.0)
        _paf, p_hm = model(img)
        head_max = p_hm[:, :5].amax(dim=(1, 2, 3)).cpu().tolist()
        peaks.extend(float(v) for v in head_max)
    return peaks, len(peaks)


@torch.no_grad()
def _quick_val_loss(
    model: FurNetPoseV5,
    val_loader: DataLoader | None,
    device: torch.device,
    in_h: int,
    in_w: int,
    *,
    val_neg_loader: DataLoader | None = None,
    val_fursuit_loader: DataLoader | None = None,
    include_fursuit_in_gate: bool = False,
) -> dict[str, float] | None:
    if val_loader is None and val_neg_loader is None and val_fursuit_loader is None:
        return None
    was_training = model.training
    model.eval()
    p_coco, h_coco, n_coco = _eval_pos_val_mse(model, val_loader, device, in_h, in_w)
    p_fs, h_fs, n_fs = _eval_pos_val_mse(model, val_fursuit_loader, device, in_h, in_w)
    neg_peaks, n_neg = _eval_neg_val_peaks(model, val_neg_loader, device)
    if was_training:
        model.train()

    if n_coco == 0 and n_fs == 0 and n_neg == 0:
        return None

    if include_fursuit_in_gate and n_fs > 0 and n_coco > 0:
        val_paf_mse = (p_coco * n_coco + p_fs * n_fs) / (n_coco + n_fs)
        val_hm_mse = (h_coco * n_coco + h_fs * n_fs) / (n_coco + n_fs)
    elif n_coco > 0:
        val_paf_mse = p_coco
        val_hm_mse = h_coco
    else:
        val_paf_mse = p_fs
        val_hm_mse = h_fs

    if n_neg > 0:
        arr = np.asarray(neg_peaks, dtype=np.float32)
        neg_mean = float(arr.mean())
        neg_p95 = float(np.percentile(arr, 95))
        neg_max = float(arr.max())
        neg_fp_012 = float((arr > 0.12).mean())
    else:
        neg_mean = neg_p95 = neg_max = neg_fp_012 = 0.0

    val_gate_loss = float(val_hm_mse + val_paf_mse + 0.05 * max(0.0, neg_mean - 0.08))
    out: dict[str, float] = {
        "val_paf_mse": float(val_paf_mse),
        "val_hm_mse": float(val_hm_mse),
        "val_coco_paf_mse": float(p_coco),
        "val_coco_hm_mse": float(h_coco),
        "val_fursuit_paf_mse": float(p_fs),
        "val_fursuit_hm_mse": float(h_fs),
        "val_neg_head_max_mean": neg_mean,
        "val_neg_head_max_p95": neg_p95,
        "val_neg_head_max_max": neg_max,
        "val_neg_fp_rate_012": neg_fp_012,
        "val_gate_loss": val_gate_loss,
        "val_coco_count": float(n_coco),
        "val_fursuit_count": float(n_fs),
        "val_neg_count": float(n_neg),
    }
    return out


def run_phase(
    model: FurNetPoseV5,
    loader: DataLoader,
    *,
    phase_name: str,
    epochs: int,
    lr: float,
    weight_decay: float,
    warmup_epochs: int,
    device: torch.device,
    in_h: int,
    in_w: int,
    patch_bank_u8: torch.Tensor | None,
    occ_prob: float,
    dino_teacher: SameDeviceDinoV2Teacher | None,
    mask_prob: float,
    pos_weight: float,
    dsnt_weight: float,
    fg_aux_weight: float,
    dino_weight: float,
    neg_peak_weight: float,
    use_amp: bool,
    use_ema: bool,
    ema_decay: float,
    freeze_bn_in_phase: bool,
    best_out: Path | None,
    max_steps: int | None,
    val_loader: DataLoader | None,
    log_every: int,
    clean_feat_weight: float = 0.12,
    patience: int = 3,
    val_neg_loader: DataLoader | None = None,
    val_fursuit_loader: DataLoader | None = None,
    include_fursuit_in_gate: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, torch.Tensor] | None]:
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _warmup_cosine_lambda(epochs, warmup_epochs, 0.02))
    amp_on = bool(use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_on) if amp_on else None
    ema = ModelEMA(model, decay=ema_decay) if use_ema else None

    history: list[dict[str, Any]] = []
    best_loss = float("inf")
    best_gate_source = "val_gate_loss" if (val_loader is not None or val_neg_loader is not None or val_fursuit_loader is not None) else "train_total_fallback"
    no_improve_epochs = 0
    global_step = 0

    for ep in range(epochs):
        model.train()
        if freeze_bn_in_phase:
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()

        ep_stats: dict[str, float] = {
            "total": 0.0,
            "gt_paf": 0.0,
            "gt_hm": 0.0,
            "dsnt": 0.0,
            "dsnt_px": 0.0,
            "fg_aux": 0.0,
            "dino": 0.0,
            "neg_peak": 0.0,
            "clean_feat": 0.0,
        }
        n_batches = 0
        n_imgs = 0
        t0 = time.perf_counter()

        for batch in loader:
            img_01 = batch["image_u8"].to(device=device, non_blocking=device.type == "cuda").float() * (1.0 / 255.0)
            kps = batch["kps"].to(device=device, non_blocking=device.type == "cuda")
            num_inst = batch["num_inst"].to(device=device, non_blocking=device.type == "cuda")
            ign_boxes = batch["ignore_boxes"].to(device=device, non_blocking=device.type == "cuda")
            is_neg = batch["is_neg"].to(device=device, non_blocking=device.type == "cuda")

            clean_01 = apply_gpu_color_jitter(img_01)
            stud_01, occ_kps = apply_gpu_obstacle_occlusion(
                clean_01, kps, is_neg, patch_bank_u8, occ_prob=occ_prob, alpha_occ_thresh=0.90
            )
            tgt_paf, tgt_hm, valid_mask = render_targets_gpu(occ_kps, num_inst, ign_boxes, in_h, in_w)

            teacher_dino = None
            run_dino = bool(dino_teacher is not None and model.use_dino_distill and dino_weight > 0.0)
            pos_mask = is_neg < 0.5
            if run_dino and bool(pos_mask.any().item()):
                assert dino_teacher is not None
                teacher_dino = dino_teacher.extract_s8_tokens(clean_01[pos_mask], in_h, in_w)
            else:
                run_dino = False

            # Self-EMA Clean -> Obstacle-Occluded stride-8 feature distillation
            teacher_clean_feat = None
            occ_pos_mask = None
            use_clean_feat = bool(ema is not None and clean_feat_weight > 0.0 and occ_prob > 0.0)
            if use_clean_feat:
                occ_pos_mask = pos_mask & ((stud_01 - clean_01).abs().amax(dim=(1, 2, 3)) > 1e-4)
                if bool(occ_pos_mask.any().item()):
                    assert ema is not None
                    with torch.no_grad():
                        teacher_clean_feat = ema.ema.extract_features(clean_01[occ_pos_mask])
                else:
                    use_clean_feat = False

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_on):
                if use_clean_feat:
                    stage_outs, fg_logits, dino_feat, keep_mask, stud_feat = model.forward_train(
                        stud_01,
                        mask_prob=mask_prob,
                        run_dino=run_dino,
                        dino_pos_mask=pos_mask if run_dino else None,
                        return_feat=True,
                    )
                else:
                    stage_outs, fg_logits, dino_feat, keep_mask = model.forward_train(
                        stud_01,
                        mask_prob=mask_prob,
                        run_dino=run_dino,
                        dino_pos_mask=pos_mask if run_dino else None,
                    )
                    stud_feat = None
                loss, stats = compute_v5_loss(
                    stage_outs,
                    fg_logits,
                    dino_feat,
                    keep_mask,
                    teacher_dino,
                    tgt_paf,
                    tgt_hm,
                    valid_mask,
                    occ_kps,
                    num_inst,
                    is_neg,
                    in_h,
                    in_w,
                    pos_weight=pos_weight,
                    dsnt_weight=dsnt_weight,
                    fg_aux_weight=fg_aux_weight,
                    dino_weight=dino_weight if run_dino else 0.0,
                    neg_peak_weight=neg_peak_weight,
                    clean_feat_weight=clean_feat_weight if use_clean_feat else 0.0,
                    stud_feat=stud_feat,
                    teacher_clean_feat=teacher_clean_feat,
                    clean_feat_occ_mask=occ_pos_mask,
                )

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()

            if ema is not None:
                ema.update(model)

            for k, v in stats.items():
                ep_stats[k] += v
            n_batches += 1
            n_imgs += int(img_01.shape[0])
            global_step += 1
            if max_steps is not None and global_step >= max_steps:
                break

        dt = max(1e-6, time.perf_counter() - t0)
        ips = float(n_imgs) / dt
        cur_lr = float(opt.param_groups[-1]["lr"])
        sched.step()

        if n_batches > 0:
            avg: dict[str, Any] = {k: v / n_batches for k, v in ep_stats.items()}
            avg["phase"] = phase_name
            avg["epoch"] = ep + 1
            avg["lr"] = cur_lr
            avg["img_per_s"] = ips
            avg["elapsed_s"] = dt
            val_m = _quick_val_loss(
                ema.ema if ema is not None else model,
                val_loader,
                device,
                in_h,
                in_w,
                val_neg_loader=val_neg_loader,
                val_fursuit_loader=val_fursuit_loader,
                include_fursuit_in_gate=include_fursuit_in_gate,
            )
            if val_m:
                avg.update(val_m)
                gate_metric = float(val_m["val_gate_loss"])
                gate_source = "val_gate_loss"
            else:
                gate_metric = float(avg["total"])
                gate_source = "train_total_fallback"
            avg["gate_metric"] = gate_metric
            avg["gate_source"] = gate_source
            best_gate_source = gate_source
            history.append(avg)

            improved = gate_metric < (best_loss - 1e-7)
            if improved:
                best_loss = gate_metric
                no_improve_epochs = 0
                if best_out is not None:
                    src_sd = ema.ema.state_dict() if ema is not None else model.state_dict()
                    extra_ckpt: dict[str, Any] = {
                        "phase": phase_name,
                        "best_epoch": ep + 1,
                        "best_loss": best_loss,
                        "best_gate_metric": best_loss,
                        "best_gate_source": gate_source,
                        "ema": use_ema,
                    }
                    if val_m:
                        extra_ckpt["val_metrics"] = val_m
                    _save_v5_checkpoint(
                        best_out,
                        model,
                        state_dict={k: v.detach().cpu().clone() for k, v in src_sd.items()},
                        extra=extra_ckpt,
                    )
            else:
                no_improve_epochs += 1

            if (ep + 1) % log_every == 0 or ep == 0 or (ep + 1) == epochs or improved:
                val_str = ""
                if val_m:
                    val_str = (
                        f" | val_gate={val_m['val_gate_loss']:.5f}"
                        f" (hm={val_m['val_hm_mse']:.5f} paf={val_m['val_paf_mse']:.5f}"
                        f" fs_hm={val_m['val_fursuit_hm_mse']:.5f}"
                        f" neg_mean={val_m['val_neg_head_max_mean']:.4f}"
                        f" p95={val_m['val_neg_head_max_p95']:.4f}"
                        f" max={val_m['val_neg_head_max_max']:.4f}"
                        f" fp12={val_m['val_neg_fp_rate_012']:.3f})"
                    )
                mark = " *" if improved else f" (no_imp={no_improve_epochs})"
                print(
                    f"[{phase_name} ep {ep + 1:03d}/{epochs:03d}] lr={cur_lr:.2e} {ips:.1f} img/s "
                    f"loss={avg['total']:.5f} (paf={avg['gt_paf']:.5f} hm={avg['gt_hm']:.5f} "
                    f"dsnt={avg['dsnt']:.4f}[{avg['dsnt_px']:.1f}px] fg={avg['fg_aux']:.4f} "
                    f"dino={avg['dino']:.4f} clean={avg['clean_feat']:.4f} neg={avg['neg_peak']:.4f})"
                    f"{val_str}{mark}"
                )

            if val_m is not None and patience > 0 and no_improve_epochs >= patience and max_steps is None:
                print(
                    f"[{phase_name}] Early stopping at epoch {ep + 1} "
                    f"(patience={patience}, best_{best_gate_source}={best_loss:.5f})"
                )
                break
        if max_steps is not None and global_step >= max_steps:
            break

    final_sd = (
        {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}
        if ema is not None
        else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    )
    return history, final_sd


def _parse_backbone_channels(spec_str: str, fallback: tuple[int, int, int, int] = DEFAULT_BACKBONE_CHANNELS) -> tuple[int, int, int, int]:
    if not spec_str or not spec_str.strip():
        return fallback
    vals = [int(tok.strip()) for tok in spec_str.split(",") if tok.strip()]
    if len(vals) != 4:
        raise ValueError(f"--backbone-channels must have 4 comma-separated ints, got {spec_str!r}")
    return (vals[0], vals[1], vals[2], vals[3])


def _guard_ohem_weights(
    n_total: int,
    n_neg_total: int,
    mined_idx: list[int],
    requested_mult: float,
    *,
    min_mult: float = 1.0,
    max_mult: float = 4.0,
    max_neg_share: float = 0.45,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build guarded WeightedRandomSampler weights so OHEM cannot overwhelm positive pose samples."""
    clamped = min(max(float(requested_mult), min_mult), max_mult)
    weights = np.ones((n_total,), dtype=np.float64)
    eff_mult = clamped
    guard_triggered = abs(clamped - float(requested_mult)) > 1e-9
    guard_reason = "clamped_range" if guard_triggered else ""

    if mined_idx:
        n_mined = len(mined_idx)
        n_non_mined = max(1, n_total - n_mined)
        n_neg_unmined = max(0, n_neg_total - n_mined)
        n_pos = max(1, n_total - n_neg_total)
        # Ensure (n_neg_unmined + eff_mult * n_mined) / (n_pos + n_neg_unmined + eff_mult * n_mined) <= max_neg_share
        base_share = float(n_neg_total) / max(1.0, float(n_total))
        share_cap = max(max_neg_share, base_share)
        max_neg_w = (share_cap / max(1e-6, 1.0 - share_cap)) * float(n_pos)
        allowed_mult = (max_neg_w - float(n_neg_unmined)) / max(1.0, float(n_mined))
        if allowed_mult < eff_mult:
            eff_mult = max(min_mult, allowed_mult)
            guard_triggered = True
            guard_reason = f"neg_share_cap_{share_cap:.2f}"
        weights[mined_idx] = eff_mult
        est_neg_share = float(n_neg_unmined + eff_mult * n_mined) / max(1.0, float(weights.sum()))
    else:
        est_neg_share = float(n_neg_total) / max(1.0, float(n_total))

    return weights, {
        "requested_ohem_mult": float(requested_mult),
        "eff_ohem_mult": float(eff_mult),
        "guard_triggered": bool(guard_triggered),
        "guard_reason": guard_reason,
        "est_neg_share": float(est_neg_share),
    }


def _expand_neg_list_args(args_list: list[str]) -> list[str]:
    out: list[str] = []
    for entry in args_list:
        for tok in entry.split(","):
            t = tok.strip()
            if t:
                out.append(t)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--coco-json", required=True)
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--neg-dir", default="")
    ap.add_argument("--neg-list-json", action="append", default=[], help="Repeatable or comma-separated JSON list(s) of negative paths")
    ap.add_argument("--coco-neg-count", type=int, default=0)
    ap.add_argument("--min-keypoints", type=int, default=1)
    ap.add_argument("--slot", type=int, default=12, choices=sorted(SLOT_SPECS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-prefix", required=True, help="Output prefix (writes *_pre_qat_best.pt, *_qat_best.pt, *_history.json)")
    ap.add_argument("--init-from-v4", default="", help="Surgical graft from a trained v4.1 FursuitPoseNet checkpoint")
    ap.add_argument("--init-from-v5", default="", help="Warm-start or Net2WiderNet graft from a trained pre-QAT v5 checkpoint")
    ap.add_argument("--width-preset", default="wide", choices=sorted(WIDTH_PRESETS), help="Channel width preset: wide (default), narrow (32,64,96,128 / 64 / 96 / 64), or v50 (32,64,96,96 / 64 / 96 / 64)")
    ap.add_argument("--backbone-channels", default="", help="Optional comma-separated (c1,c2,c3,c4) overriding --width-preset")
    ap.add_argument("--fpn-ch", type=int, default=None, help="FPN stride-16 width overriding --width-preset")
    ap.add_argument("--p5-ch", type=int, default=None, help="FPN stride-32 width overriding --width-preset")
    ap.add_argument("--stage-ch", type=int, default=None, help="Pose stage hidden width overriding --width-preset")
    ap.add_argument("--patch-dir", default=str(DEFAULT_PATCH_DIR))
    ap.add_argument("--dino-weights", default=str(DEFAULT_DINO_WEIGHTS))
    ap.add_argument("--no-dino", action="store_true")
    ap.add_argument("--dino-weight", type=float, default=0.15)
    ap.add_argument("--clean-feat-weight", type=float, default=0.12, help="Self-EMA clean->occ stride-8 feat cosine distillation weight")
    ap.add_argument("--mask-prob", type=float, default=0.35)
    ap.add_argument("--pos-weight", type=float, default=3.5)
    ap.add_argument("--dsnt-weight", type=float, default=0.08)
    ap.add_argument("--fg-aux-weight", type=float, default=0.25)
    ap.add_argument("--neg-peak-weight", type=float, default=0.65)
    ap.add_argument("--occ-prob", type=float, default=0.30)
    ap.add_argument("--qat-occ-prob", type=float, default=0.15)
    ap.add_argument("--epochs-main", type=int, default=12)
    ap.add_argument("--epochs-qat", type=int, default=4)
    ap.add_argument("--patience", type=int, default=3, help="Early stopping patience on val_gate_loss (<=0 disables)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--qat-lr", type=float, default=8e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-epochs", type=int, default=1)
    ap.add_argument("--ema-decay", type=float, default=0.998)
    ap.add_argument("--ohem-mult", type=float, default=2.2, help="Hard-negative sampling multiplier (guarded to [1.0, 4.0] and neg-share cap)")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="Limit steps for smoke tests")
    ap.add_argument("--eval-val-json", default="")
    ap.add_argument("--eval-val-dir", default="")
    ap.add_argument("--eval-val-max", type=int, default=64)
    ap.add_argument("--val-neg-json", default="", help="Override frozen negative val list JSON (default auto valneg200.json)")
    ap.add_argument("--val-neg-max", type=int, default=200)
    ap.add_argument("--val-fursuit-dir", default="", help="Override frozen LabelMe fursuit val dir (default auto work/val_fursuit)")
    ap.add_argument("--gate-include-fursuit", action="store_true", help="Include val_fursuit MSE in val_gate_loss (auto-enabled when fursuit in --coco-json)")
    ap.add_argument("--no-auto-val", action="store_true", help="Disable auto-loading default frozen validation manifests")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=1)
    args = ap.parse_args()

    preset_cfg = resolve_width_preset(args.width_preset)
    bb_channels = _parse_backbone_channels(args.backbone_channels, fallback=preset_cfg["backbone_channels"])
    fpn_ch = int(args.fpn_ch) if args.fpn_ch is not None else int(preset_cfg["fpn_ch"])
    p5_ch = int(args.p5_ch) if args.p5_ch is not None else int(preset_cfg["p5_ch"])
    stage_ch = int(args.stage_ch) if args.stage_ch is not None else int(preset_cfg["stage_ch"])
    neg_jsons = _expand_neg_list_args(args.neg_list_json)
    assert_category_isolation(
        [
            args.coco_json,
            args.image_dir,
            args.neg_dir,
            *neg_jsons,
            args.eval_val_json,
            args.eval_val_dir,
            args.val_neg_json,
            args.val_fursuit_dir,
        ]
    )

    seed_all(args.seed)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    spec = SLOT_SPECS[args.slot]
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    pre_qat_best = out_prefix.with_name(f"{out_prefix.name}_pre_qat_best.pt")
    qat_best = out_prefix.with_name(f"{out_prefix.name}_qat_best.pt")
    hist_path = out_prefix.with_name(f"{out_prefix.name}_history.json")

    ds = FastPoseV5Dataset(
        coco_json=args.coco_json,
        image_dir=args.image_dir,
        in_h=spec.in_h,
        in_w=spec.in_w,
        color_order=spec.color_order,
        neg_dir=args.neg_dir or None,
        neg_list_jsons=neg_jsons,
        coco_neg_count=args.coco_neg_count,
        min_keypoints=args.min_keypoints,
        augment=True,
        seed=args.seed,
        max_samples=args.max_samples,
    )
    nw = max(0, int(args.num_workers)) if device.type == "cuda" else 0
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=nw,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(nw > 0),
        drop_last=False,
    )

    val_loader = None
    val_neg_loader = None
    val_fursuit_loader = None
    val_sources: dict[str, str] = {}

    val_coco_json = Path(args.eval_val_json) if args.eval_val_json else None
    val_coco_dir = Path(args.eval_val_dir) if args.eval_val_dir else None
    if not val_coco_json and not args.no_auto_val:
        cand_json = DEFAULT_VAL_COCO_S13_JSON if args.slot == 13 and DEFAULT_VAL_COCO_S13_JSON.is_file() else DEFAULT_VAL_COCO_S12_JSON
        if cand_json.is_file() and DEFAULT_VAL_COCO_DIR.is_dir():
            val_coco_json = cand_json
            val_coco_dir = DEFAULT_VAL_COCO_DIR
    if val_coco_json and val_coco_dir and val_coco_json.is_file() and val_coco_dir.is_dir():
        assert_category_isolation([val_coco_json, val_coco_dir])
        vds = FastPoseV5Dataset(
            coco_json=val_coco_json,
            image_dir=val_coco_dir,
            in_h=spec.in_h,
            in_w=spec.in_w,
            color_order=spec.color_order,
            hflip_prob=0.0,
            augment=False,
            seed=args.seed,
            max_samples=args.eval_val_max,
        )
        val_loader = DataLoader(vds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        val_sources["coco_val"] = f"{val_coco_json} (n={len(vds)})"

    val_neg_path = Path(args.val_neg_json) if args.val_neg_json else (DEFAULT_VAL_NEG_JSON if (not args.no_auto_val and DEFAULT_VAL_NEG_JSON.is_file()) else None)
    if val_neg_path and val_neg_path.is_file():
        vneg = NegListValDataset(
            val_neg_path,
            spec.in_h,
            spec.in_w,
            color_order=spec.color_order,
            max_samples=args.val_neg_max,
        )
        if len(vneg) > 0:
            val_neg_loader = DataLoader(vneg, batch_size=args.batch_size, shuffle=False, num_workers=0)
            val_sources["neg_val"] = f"{val_neg_path} (n={len(vneg)})"

    val_fs_dir = Path(args.val_fursuit_dir) if args.val_fursuit_dir else (DEFAULT_VAL_FURSUIT_DIR if (not args.no_auto_val and DEFAULT_VAL_FURSUIT_DIR.is_dir()) else None)
    if val_fs_dir and val_fs_dir.is_dir():
        vfs = LabelMePoseValDataset(val_fs_dir, spec.in_h, spec.in_w, color_order=spec.color_order)
        if len(vfs) > 0:
            val_fursuit_loader = DataLoader(vfs, batch_size=args.batch_size, shuffle=False, num_workers=0)
            val_sources["fursuit_val"] = f"{val_fs_dir} (n={len(vfs)})"

    include_fs_in_gate = bool(args.gate_include_fursuit or ("fursuit" in str(args.coco_json).lower()) or bool(args.val_fursuit_dir))

    patch_bank_u8 = load_rgba_patch_bank(args.patch_dir, min_alpha_frac=0.005, device=device)
    print(
        f"[train_v5] slot=#{args.slot} ({spec.in_w}x{spec.in_h}) | device={device} | "
        f"preset={args.width_preset} channels={list(bb_channels)} fpn={fpn_ch} p5={p5_ch} stage={stage_ch} | "
        f"samples={len(ds)} (pos={ds.pos_count}, neg={len(ds.neg_indices)}) | "
        f"patches={0 if patch_bank_u8 is None else patch_bank_u8.shape[0]} | "
        f"val={val_sources} (gate_fs={include_fs_in_gate}, patience={args.patience})"
    )

    use_dino = (not args.no_dino) and (args.dino_weight > 0.0) and (args.epochs_main > 0)
    model = FurNetPoseV5(
        backbone_channels=bb_channels,
        stage_ch=stage_ch,
        fpn_ch=fpn_ch,
        p5_ch=p5_ch,
        use_fg_aux=True,
        use_dino_distill=use_dino,
    )
    if args.init_from_v4:
        info = graft_v4_1_into_v5(model, args.init_from_v4)
        print(f"[train_v5] Surgically grafted v4.1 -> v5: {info}")
    elif args.init_from_v5:
        src_m, src_ck = load_v5_checkpoint(args.init_from_v5)
        if src_m.qat_mode:
            raise ValueError("--init-from-v5 expects a pre-QAT checkpoint for Stage-2 warm-start / Net2WiderNet graft")
        same_arch = (
            tuple(src_m.backbone_channels) == tuple(model.backbone_channels)
            and src_m.stage_ch == model.stage_ch
            and src_m.fpn_ch == model.fpn_ch
            and src_m.p5_ch == model.p5_ch
        )
        if same_arch:
            missing, unexpected = model.load_state_dict(src_ck["state_dict"], strict=False)
            print(f"[train_v5] Warm-started from v5 {args.init_from_v5} (missing={len(missing)}, unexpected={len(unexpected)})")
        else:
            info = graft_v5_into_wider_v5(model, src_m)
            print(f"[train_v5] Net2WiderNet grafted v5 -> wider v5: {info}")

    print(
        f"[train_v5] params={count_parameters(model):,} "
        f"(dino_distill={use_dino}, clean_feat_weight={args.clean_feat_weight})"
    )

    dino_teacher: SameDeviceDinoV2Teacher | None = None
    if use_dino:
        dino_teacher = SameDeviceDinoV2Teacher(device=device, weights_path=args.dino_weights)
        print(f"[train_v5] Loaded frozen FP16 DINOv2-Large on {device}")

    all_hist: list[dict[str, Any]] = []
    if args.epochs_main > 0:
        hist_a, _sd_a = run_phase(
            model,
            loader,
            phase_name="main",
            epochs=args.epochs_main,
            lr=args.lr,
            weight_decay=args.weight_decay,
            warmup_epochs=args.warmup_epochs,
            device=device,
            in_h=spec.in_h,
            in_w=spec.in_w,
            patch_bank_u8=patch_bank_u8,
            occ_prob=args.occ_prob,
            dino_teacher=dino_teacher,
            mask_prob=args.mask_prob,
            pos_weight=args.pos_weight,
            dsnt_weight=args.dsnt_weight,
            fg_aux_weight=args.fg_aux_weight,
            dino_weight=args.dino_weight,
            neg_peak_weight=args.neg_peak_weight,
            use_amp=True,
            use_ema=True,
            ema_decay=args.ema_decay,
            freeze_bn_in_phase=False,
            best_out=pre_qat_best,
            max_steps=args.max_steps,
            val_loader=val_loader,
            log_every=args.log_every,
            clean_feat_weight=args.clean_feat_weight,
            patience=args.patience,
            val_neg_loader=val_neg_loader,
            val_fursuit_loader=val_fursuit_loader,
            include_fursuit_in_gate=include_fs_in_gate,
        )
        all_hist.extend(hist_a)
    else:
        _save_v5_checkpoint(pre_qat_best, model, extra={"phase": "init"})

    # Free DINOv2 teacher VRAM before Phase B QAT
    dino_teacher = None
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ohem_info: dict[str, Any] = {}
    if args.epochs_qat > 0:
        best_pre_ckpt = torch.load(pre_qat_best, map_location="cpu", weights_only=False)
        qat_model = build_v5_from_config(best_pre_ckpt["config"])
        qat_model.load_state_dict(best_pre_ckpt["state_dict"], strict=True)
        qat_model.to(device)

        mined_idx, ohem_info = mine_hard_negatives_ohem(
            qat_model,
            ds,
            device,
            batch_size=max(4, args.batch_size),
            head_thresh=0.12,
            top_frac=0.25,
            max_scan=64 if args.max_steps is not None else None,
        )
        weights, guard_info = _guard_ohem_weights(len(ds), len(ds.neg_indices), mined_idx, args.ohem_mult)
        ohem_info.update(guard_info)
        print(f"[train_v5] OHEM mined hard negs: {ohem_info}")

        replaced = convert_pose_v5_to_folded_qat(
            qat_model,
            paf_scale=spec.paf_scale,
            paf_zp=spec.paf_zp,
            hm_scale=spec.hm_scale,
            hm_zp=spec.hm_zp,
        )
        print(f"[train_v5] Converted to Folded-Graph QAT ({len(replaced)} modules replaced)")

        if mined_idx:
            sampler = WeightedRandomSampler(weights.tolist(), num_samples=len(ds), replacement=True)
            qat_loader = DataLoader(
                ds,
                batch_size=args.batch_size,
                sampler=sampler,
                num_workers=nw,
                pin_memory=(device.type == "cuda"),
                persistent_workers=(nw > 0),
                drop_last=False,
            )
        else:
            qat_loader = loader

        qat_steps = max(1, args.max_steps // 2) if args.max_steps is not None else None
        hist_b, _sd_b = run_phase(
            qat_model,
            qat_loader,
            phase_name="qat",
            epochs=args.epochs_qat,
            lr=args.qat_lr,
            weight_decay=args.weight_decay * 0.5,
            warmup_epochs=0,
            device=device,
            in_h=spec.in_h,
            in_w=spec.in_w,
            patch_bank_u8=patch_bank_u8,
            occ_prob=args.qat_occ_prob,
            dino_teacher=None,
            mask_prob=0.0,
            pos_weight=args.pos_weight,
            dsnt_weight=args.dsnt_weight,
            fg_aux_weight=args.fg_aux_weight,
            dino_weight=0.0,
            neg_peak_weight=args.neg_peak_weight,
            use_amp=False,  # FP32-safe STE QAT
            use_ema=True,
            ema_decay=args.ema_decay,
            freeze_bn_in_phase=True,
            best_out=qat_best,
            max_steps=qat_steps,
            val_loader=val_loader,
            log_every=args.log_every,
            clean_feat_weight=args.clean_feat_weight,
            patience=args.patience,
            val_neg_loader=val_neg_loader,
            val_fursuit_loader=val_fursuit_loader,
            include_fursuit_in_gate=include_fs_in_gate,
        )
        all_hist.extend(hist_b)

    hist_payload = {
        "slot": args.slot,
        "width_preset": args.width_preset,
        "channels": {
            "backbone_channels": list(bb_channels),
            "fpn_ch": fpn_ch,
            "p5_ch": p5_ch,
            "stage_ch": stage_ch,
        },
        "val_sources": val_sources,
        "gate_include_fursuit": include_fs_in_gate,
        "args": vars(args),
        "neg_list_jsons": neg_jsons,
        "ohem": ohem_info,
        "history": all_hist,
    }
    hist_path.write_text(json.dumps(hist_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[train_v5] Done -> pre_qat={pre_qat_best}, qat={qat_best}, history={hist_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
