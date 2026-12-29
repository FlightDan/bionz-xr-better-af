# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Verified Sony a7CR (Ver. 2.01) Slot #08 (320x320) 6-scale x 6-anchor codec.

All tensor layouts, class semantics, color order, anchor priors, and box delta
equations are reverse-engineered empirically from stock `slot_08.nb`
(`work/phase4/probe_s08_report.md`, `work/phase4/probe_s08_results.json`).

Stock Slot #08 Output Contract (`SLOT08_SPEC`):
  - `IN[0]`       : `[320, 320, 3, 1]` WHCN (= NCHW `(1, 3, 320, 320)`), **RGB**, `scale=1/127.5, zp=128`
  - `OUT[0,7,14]` : `[1, 1, 6, 1]` unconnected zero dummies
  - `OUT[1..6]`   : `[S, S, 30, 1]` WHCN (= NCHW `(1, 30, S, S)`), anchor-major `(6, 5)`
                    5-class Softmax logits: `[bg, bird_body, bird_head, animal_body, animal_head]`
                    (`scale=0.046875, zp=128`)
  - `OUT[8..13]`  : `[S, S, 24, 1]` WHCN (= NCHW `(1, 24, S, S)`), anchor-major `(6, 4)`
                    SSD box deltas `(tx, ty, tw, th)` relative to cell center `((ix+0.5)/S, (iy+0.5)/S)`
                    with per-scale asymmetric uint8 `(scale, zp)` from `SLOT08_SPEC`
  - `OUT[15..19]` : `[6, S, S, 1]` WHCN (= C-contiguous NHWC `(1, S, S, 6)`), `scale=1/256, zp=0`
                    foreground objectness `Sigmoid(ReLU(round(-bg_logit)))` (`~ 1 - P(bg)`)
  - `OUT[20]`     : `[1, 1, 6, 1]` WHCN, `scale=1/256, zp=0` (same Sigmoid LUT at S=1)

Strict redline isolation: serves wildlife slots #07/#08 (`AAAAABY/I/Q.rsc`, cat=2,3,4) only.
Human slots #12/#13 (`AAAAAAY.rsc`, cat=1) are NEVER referenced here.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
import torch

from wildlife_af.schema import SLOT08_SCALES, SLOT08_SPEC

VERIFIED_COLOR_ORDER_S08: str = "RGB"
CLASS_NAMES_S08: tuple[str, ...] = (
    "bg",
    "bird_body",
    "bird_head",
    "animal_body",
    "animal_head",
)
SLOT08_IMG_SIZE: int = 320
SLOT08_NUM_CLASSES: int = 5
SLOT08_NUM_ANCHORS_PER_CELL: int = 6
SLOT08_TOTAL_ANCHORS: int = sum(s * s * SLOT08_NUM_ANCHORS_PER_CELL for s in SLOT08_SCALES)  # 12810

# Verified Round 1/2 SSD-320 priors (locked by tools/probe_stock_detector08.py OLS fit)
# Anchor order per cell a=0..5: [1:3 tall, 1:2 tall, 1:1 small, 2:1 wide, 3:1 wide, 1:1 large]
SLOT08_ANCHOR_ARS: tuple[float | None, ...] = (1.0 / 3.0, 1.0 / 2.0, 1.0, 2.0, 3.0, None)
SLOT08_SCALE_S: tuple[float, ...] = (0.10, 0.20, 0.40, 0.60, 0.80, 0.90)
SLOT08_SCALE_S_NEXT: tuple[float, ...] = (0.20, 0.40, 0.60, 0.80, 0.90, 1.05)
SLOT08_SIGMA_XY: float = 0.1
SLOT08_SIGMA_WH: float = 0.2

# Exact IEEE-754 quantization parameters from SLOT08_SPEC
SLOT08_CLS_SCALE: float = float(SLOT08_SPEC.out_tensors[1].scale)
SLOT08_CLS_ZP: int = int(SLOT08_SPEC.out_tensors[1].zp)
SLOT08_BOX_SCALES: tuple[float, ...] = tuple(float(SLOT08_SPEC.out_tensors[8 + k].scale) for k in range(6))
SLOT08_BOX_ZPS: tuple[int, ...] = tuple(int(SLOT08_SPEC.out_tensors[8 + k].zp) for k in range(6))
SLOT08_OBJ_SCALE: float = float(SLOT08_SPEC.out_tensors[15].scale)
SLOT08_OBJ_ZP: int = int(SLOT08_SPEC.out_tensors[15].zp)


def _quant_u8_np(arr: np.ndarray, scale: float, zp: int) -> np.ndarray:
    return np.clip(np.rint(arr / scale + zp), 0, 255).astype(np.uint8)


def _dequant_u8_np(arr: np.ndarray, scale: float, zp: int) -> np.ndarray:
    return (arr.astype(np.float32) - float(zp)) * float(scale)


def _quant_u8_torch(arr: torch.Tensor, scale: float, zp: int) -> torch.Tensor:
    return torch.clamp(torch.round(arr / scale + float(zp)), 0.0, 255.0).to(torch.uint8)


def _dequant_u8_torch(arr: torch.Tensor, scale: float, zp: int) -> torch.Tensor:
    return (arr.to(torch.float32) - float(zp)) * float(scale)


def box_iou_xyxy_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (N, 4) and (M, 4) xyxy boxes."""
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
    ix0 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy0 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix1 - ix0) * np.maximum(0.0, iy1 - iy0)
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    ab = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def box_iou_xyxy_torch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU between (N, 4) and (M, 4) xyxy boxes on any device."""
    if a.shape[0] == 0 or b.shape[0] == 0:
        return torch.zeros((a.shape[0], b.shape[0]), dtype=a.dtype, device=a.device)
    ix0 = torch.maximum(a[:, None, 0], b[None, :, 0])
    iy0 = torch.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = torch.minimum(a[:, None, 2], b[None, :, 2])
    iy1 = torch.minimum(a[:, None, 3], b[None, :, 3])
    inter = torch.clamp(ix1 - ix0, min=0.0) * torch.clamp(iy1 - iy0, min=0.0)
    aa = torch.clamp(a[:, 2] - a[:, 0], min=0.0) * torch.clamp(a[:, 3] - a[:, 1], min=0.0)
    ab = torch.clamp(b[:, 2] - b[:, 0], min=0.0) * torch.clamp(b[:, 3] - b[:, 1], min=0.0)
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def nms_xyxy_np(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45, top_k: int = 100) -> np.ndarray:
    if boxes.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64)
    order = np.argsort(-scores)
    keep: list[int] = []
    while order.size > 0 and len(keep) < top_k:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ious = box_iou_xyxy_np(boxes[i : i + 1], boxes[rest])[0]
        order = rest[ious <= iou_thresh]
    return np.asarray(keep, dtype=np.int64)


@dataclass(frozen=True)
class Slot08AnchorCodec:
    """Encoder/decoder for Sony a7CR Slot #08 (320x320, 6 scales x 6 anchors, 5 classes)."""

    img_size: int = SLOT08_IMG_SIZE
    scales: tuple[int, ...] = SLOT08_SCALES
    scale_s: tuple[float, ...] = SLOT08_SCALE_S
    scale_s_next: tuple[float, ...] = SLOT08_SCALE_S_NEXT
    aspect_ratios: tuple[float | None, ...] = SLOT08_ANCHOR_ARS
    sigma_xy: float = SLOT08_SIGMA_XY
    sigma_wh: float = SLOT08_SIGMA_WH
    num_classes: int = SLOT08_NUM_CLASSES
    verified_color_order: str = VERIFIED_COLOR_ORDER_S08
    class_names: tuple[str, ...] = CLASS_NAMES_S08
    cls_scale: float = SLOT08_CLS_SCALE
    cls_zp: int = SLOT08_CLS_ZP
    box_scales: tuple[float, ...] = SLOT08_BOX_SCALES
    box_zps: tuple[int, ...] = SLOT08_BOX_ZPS
    obj_scale: float = SLOT08_OBJ_SCALE
    obj_zp: int = SLOT08_OBJ_ZP

    @property
    def num_anchors_per_cell(self) -> int:
        return len(self.aspect_ratios)

    @property
    def total_anchors(self) -> int:
        return sum(s * s * self.num_anchors_per_cell for s in self.scales)

    def scale_slice(self, scale_idx: int) -> slice:
        start = sum(self.scales[k] * self.scales[k] * self.num_anchors_per_cell for k in range(scale_idx))
        size = self.scales[scale_idx] * self.scales[scale_idx] * self.num_anchors_per_cell
        return slice(start, start + size)

    def anchor_wh_table(self) -> np.ndarray:
        """Return (6, 6, 2) normalized (w_a, h_a) prior table indexed by [scale_idx, anchor_idx]."""
        table = np.zeros((len(self.scales), self.num_anchors_per_cell, 2), dtype=np.float32)
        for k in range(len(self.scales)):
            sk = float(self.scale_s[k])
            sn = float(self.scale_s_next[k])
            for a, ar in enumerate(self.aspect_ratios):
                if ar is None:
                    w = h = math.sqrt(sk * sn)
                else:
                    sq = math.sqrt(float(ar))
                    w = sk * sq
                    h = sk / sq
                table[k, a, 0] = w
                table[k, a, 1] = h
        return table

    def get_anchors_320(self, *, normalized: bool = False) -> np.ndarray:
        """Return flat (12810, 4) anchor priors (cx, cy, w, h) matching flatten order [k, a, y, x]."""
        wh_tab = self.anchor_wh_table()
        chunks: list[np.ndarray] = []
        mul = 1.0 if normalized else float(self.img_size)
        for k, S in enumerate(self.scales):
            xs = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
            ys = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
            gy, gx = np.meshgrid(ys, xs, indexing="ij")  # (S, S)
            A = self.num_anchors_per_cell
            out_k = np.zeros((A, S, S, 4), dtype=np.float32)
            out_k[:, :, :, 0] = gx[None, :, :]
            out_k[:, :, :, 1] = gy[None, :, :]
            out_k[:, :, :, 2] = wh_tab[k, :, 0][:, None, None]
            out_k[:, :, :, 3] = wh_tab[k, :, 1][:, None, None]
            chunks.append(out_k.reshape(-1, 4) * mul)
        return np.concatenate(chunks, axis=0)

    def get_anchors_torch(
        self,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        *,
        normalized: bool = False,
    ) -> torch.Tensor:
        """Return flat (12810, 4) anchor priors (cx, cy, w, h) on `device`."""
        return torch.from_numpy(self.get_anchors_320(normalized=normalized)).to(device=device, dtype=dtype)

    # ------------------------------------------------------------------
    # Packing / unpacking between flat (N, 12810, ...) and 21-output VPMN tensors
    # ------------------------------------------------------------------

    def pack_per_scale_np(
        self,
        cls_flat: np.ndarray,
        box_flat: np.ndarray,
        obj_flat: np.ndarray | None = None,
        *,
        quantize_u8: bool = False,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """Pack (12810, 5), (12810, 4), optional (12810,) into VPMN-order per-scale tensors.

        Returns `(cls_list, box_list, obj_list)` where:
          - `cls_list[k]`: `(30, S, S)` (WHCN `[S, S, 30, 1]`, anchor-major `(6, 5)`)
          - `box_list[k]`: `(24, S, S)` (WHCN `[S, S, 24, 1]`, anchor-major `(6, 4)`)
          - `obj_list[k]`: `(S, S, 6)` for `k<5` (WHCN `[6, S, S, 1]`) and `(6, 1, 1)` for `k=5`
        """
        A, C = self.num_anchors_per_cell, self.num_classes
        cls_list: list[np.ndarray] = []
        box_list: list[np.ndarray] = []
        obj_list: list[np.ndarray] = []
        if obj_flat is None:
            # Exact stock Slot #08 formula: Sigmoid(ReLU(round(-bg_logit)))
            bg = cls_flat[:, 0]
            k_int = np.maximum(0.0, np.rint(-bg))
            obj_flat = 1.0 / (1.0 + np.exp(-np.clip(k_int, -20.0, 20.0)))

        for k, S in enumerate(self.scales):
            sl = self.scale_slice(k)
            ck = cls_flat[sl].reshape(A, S, S, C).transpose(0, 3, 1, 2).reshape(A * C, S, S)
            bk = box_flat[sl].reshape(A, S, S, 4).transpose(0, 3, 1, 2).reshape(A * 4, S, S)
            ok_chw = obj_flat[sl].reshape(A, S, S)
            ok = ok_chw.transpose(1, 2, 0) if k < 5 else ok_chw.reshape(A, 1, 1)
            if quantize_u8:
                ck = _quant_u8_np(ck, self.cls_scale, self.cls_zp)
                bk = _quant_u8_np(bk, self.box_scales[k], self.box_zps[k])
                ok = _quant_u8_np(ok, self.obj_scale, self.obj_zp)
            cls_list.append(np.ascontiguousarray(ck))
            box_list.append(np.ascontiguousarray(bk))
            obj_list.append(np.ascontiguousarray(ok))
        return cls_list, box_list, obj_list

    def unpack_raw21_np(self, outs_21: Sequence[np.ndarray], *, input_is_u8: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Unpack stock 21 flat/shaped NBG outputs into `(12810, 5), (12810, 4), (12810,)` float32."""
        if len(outs_21) != 21:
            raise ValueError(f"Expected 21 Slot #08 outputs, got {len(outs_21)}")
        A, C = self.num_anchors_per_cell, self.num_classes
        cls_chunks: list[np.ndarray] = []
        box_chunks: list[np.ndarray] = []
        obj_chunks: list[np.ndarray] = []
        for k, S in enumerate(self.scales):
            ck = np.asarray(outs_21[1 + k]).reshape(A * C, S, S)
            bk = np.asarray(outs_21[8 + k]).reshape(A * 4, S, S)
            if k < 5:
                # WHCN [6, S, S, 1] -> C-contiguous (S, S, 6) -> transpose to (6, S, S)
                ok = np.asarray(outs_21[15 + k]).reshape(S, S, A).transpose(2, 0, 1)
            else:
                ok = np.asarray(outs_21[20]).reshape(A, 1, 1)
            if input_is_u8:
                ck = _dequant_u8_np(ck, self.cls_scale, self.cls_zp)
                bk = _dequant_u8_np(bk, self.box_scales[k], self.box_zps[k])
                ok = _dequant_u8_np(ok, self.obj_scale, self.obj_zp)
            else:
                ck = ck.astype(np.float32)
                bk = bk.astype(np.float32)
                ok = ok.astype(np.float32)
            cls_chunks.append(ck.reshape(A, C, S, S).transpose(0, 2, 3, 1).reshape(-1, C))
            box_chunks.append(bk.reshape(A, 4, S, S).transpose(0, 2, 3, 1).reshape(-1, 4))
            obj_chunks.append(ok.reshape(-1))
        return (
            np.concatenate(cls_chunks, axis=0),
            np.concatenate(box_chunks, axis=0),
            np.concatenate(obj_chunks, axis=0),
        )

    def unpack_per_scale_torch(
        self,
        cls_outputs: Sequence[torch.Tensor],
        box_outputs: Sequence[torch.Tensor],
        obj_outputs: Sequence[torch.Tensor] | None = None,
        *,
        input_is_u8: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Flatten batched per-scale tensors to `(B, 12810, 5)`, `(B, 12810, 4)`, `(B, 12810)`."""
        A, C = self.num_anchors_per_cell, self.num_classes
        cls_chunks: list[torch.Tensor] = []
        box_chunks: list[torch.Tensor] = []
        obj_chunks: list[torch.Tensor] = []
        for k, S in enumerate(self.scales):
            ck = cls_outputs[k]
            bk = box_outputs[k]
            if input_is_u8:
                ck = _dequant_u8_torch(ck, self.cls_scale, self.cls_zp)
                bk = _dequant_u8_torch(bk, self.box_scales[k], self.box_zps[k])
            B = ck.shape[0]
            ck = ck.reshape(B, A, C, S, S).permute(0, 1, 3, 4, 2).reshape(B, A * S * S, C)
            bk = bk.reshape(B, A, 4, S, S).permute(0, 1, 3, 4, 2).reshape(B, A * S * S, 4)
            cls_chunks.append(ck)
            box_chunks.append(bk)
            if obj_outputs is not None:
                ok = obj_outputs[k]
                if input_is_u8:
                    ok = _dequant_u8_torch(ok, self.obj_scale, self.obj_zp)
                if k < 5:
                    # Handle either (B, S, S, 6) NHWC or (B, 6, S, S) NCHW
                    if ok.ndim == 4 and ok.shape[-1] == A and ok.shape[1] == S:
                        ok = ok.permute(0, 3, 1, 2)
                ok = ok.reshape(B, A * S * S)
                obj_chunks.append(ok)
        cls_flat = torch.cat(cls_chunks, dim=1)
        box_flat = torch.cat(box_chunks, dim=1)
        obj_flat = torch.cat(obj_chunks, dim=1) if obj_outputs is not None else None
        return cls_flat, box_flat, obj_flat

    # ------------------------------------------------------------------
    # Decode (NumPy & PyTorch)
    # ------------------------------------------------------------------

    def decode_deltas_np(self, deltas: np.ndarray, *, clip: bool = False) -> np.ndarray:
        """Decode `(..., 12810, 4)` `(tx, ty, tw, th)` into `[x0, y0, x1, y1]` pixel boxes."""
        anc = self.get_anchors_320(normalized=True)  # (12810, 4)
        cxa, cya, wa, ha = anc[..., 0], anc[..., 1], anc[..., 2], anc[..., 3]
        tx, ty, tw, th = deltas[..., 0], deltas[..., 1], deltas[..., 2], deltas[..., 3]
        pcx = cxa + self.sigma_xy * wa * tx
        pcy = cya + self.sigma_xy * ha * ty
        pw = wa * np.exp(np.clip(self.sigma_wh * tw, -10.0, 10.0))
        ph = ha * np.exp(np.clip(self.sigma_wh * th, -10.0, 10.0))
        x0 = (pcx - 0.5 * pw) * float(self.img_size)
        y0 = (pcy - 0.5 * ph) * float(self.img_size)
        x1 = (pcx + 0.5 * pw) * float(self.img_size)
        y1 = (pcy + 0.5 * ph) * float(self.img_size)
        boxes = np.stack([x0, y0, x1, y1], axis=-1).astype(np.float32)
        if clip:
            boxes = np.clip(boxes, 0.0, float(self.img_size))
        return boxes

    def decode_deltas_torch(self, deltas: torch.Tensor, *, clip: bool = False) -> torch.Tensor:
        """GPU-vectorized decode `(..., 12810, 4)` `(tx, ty, tw, th)` -> `[x0, y0, x1, y1]` pixels."""
        anc = self.get_anchors_torch(device=deltas.device, dtype=deltas.dtype, normalized=True)
        cxa, cya, wa, ha = anc[:, 0], anc[:, 1], anc[:, 2], anc[:, 3]
        tx, ty, tw, th = deltas[..., 0], deltas[..., 1], deltas[..., 2], deltas[..., 3]
        pcx = cxa + self.sigma_xy * wa * tx
        pcy = cya + self.sigma_xy * ha * ty
        pw = wa * torch.exp(torch.clamp(self.sigma_wh * tw, min=-10.0, max=10.0))
        ph = ha * torch.exp(torch.clamp(self.sigma_wh * th, min=-10.0, max=10.0))
        scale = float(self.img_size)
        boxes = torch.stack(
            [
                (pcx - 0.5 * pw) * scale,
                (pcy - 0.5 * ph) * scale,
                (pcx + 0.5 * pw) * scale,
                (pcy + 0.5 * ph) * scale,
            ],
            dim=-1,
        )
        if clip:
            boxes = torch.clamp(boxes, 0.0, scale)
        return boxes

    def decode_outputs(
        self,
        cls_outputs: Sequence[Any],
        box_outputs: Sequence[Any] | None = None,
        obj_outputs: Sequence[Any] | None = None,
        *,
        input_is_u8: bool = False,
        score_thresh: float = 0.35,
        nms_iou: float = 0.45,
        top_k: int = 100,
        clip: bool = False,
        use_obj_gate: bool = False,
        obj_thresh: float = 0.5,
    ) -> list[dict[str, Any]]:
        """Decode either stock 21 raw NBG outputs (single image) or per-scale NumPy/PyTorch batches.

        When `box_outputs is None`, `cls_outputs` is treated as the raw 21-output list from `nbg_runner`.
        Returns a list of detections for single-image inputs (or list-of-lists for batched PyTorch).
        """
        if box_outputs is None:
            cls_flat, box_flat, obj_flat = self.unpack_raw21_np(cls_outputs, input_is_u8=input_is_u8)
            return self._decode_flat_np(
                cls_flat,
                box_flat,
                obj_flat,
                score_thresh=score_thresh,
                nms_iou=nms_iou,
                top_k=top_k,
                clip=clip,
                use_obj_gate=use_obj_gate,
                obj_thresh=obj_thresh,
            )

        if isinstance(cls_outputs[0], torch.Tensor):
            cls_flat, box_flat, obj_flat = self.unpack_per_scale_torch(
                cls_outputs, box_outputs, obj_outputs, input_is_u8=input_is_u8
            )
            probs = torch.softmax(cls_flat.to(torch.float32), dim=-1).cpu().numpy()
            boxes = self.decode_deltas_torch(box_flat.to(torch.float32), clip=clip).cpu().numpy()
            objs = obj_flat.cpu().numpy() if obj_flat is not None else None
            results: list[dict[str, Any]] = []
            for bi in range(probs.shape[0]):
                ok = objs[bi] if objs is not None else None
                results.append(
                    {
                        "detections": self._nms_single_np(
                            probs[bi],
                            boxes[bi],
                            ok,
                            score_thresh=score_thresh,
                            nms_iou=nms_iou,
                            top_k=top_k,
                            use_obj_gate=use_obj_gate,
                            obj_thresh=obj_thresh,
                        )
                    }
                )
            return results

        # Per-scale NumPy single-image lists
        outs21: list[np.ndarray] = [np.zeros((6,), dtype=np.uint8)]
        outs21.extend(cls_outputs)
        outs21.append(np.zeros((6,), dtype=np.uint8))
        outs21.extend(box_outputs)
        outs21.append(np.zeros((6,), dtype=np.uint8))
        if obj_outputs is not None:
            outs21.extend(obj_outputs)
        else:
            for k, S in enumerate(self.scales):
                outs21.append(np.zeros((S, S, 6) if k < 5 else (6,), dtype=np.uint8 if input_is_u8 else np.float32))
        cls_flat, box_flat, obj_flat = self.unpack_raw21_np(outs21, input_is_u8=input_is_u8)
        return self._decode_flat_np(
            cls_flat,
            box_flat,
            obj_flat,
            score_thresh=score_thresh,
            nms_iou=nms_iou,
            top_k=top_k,
            clip=clip,
            use_obj_gate=use_obj_gate,
            obj_thresh=obj_thresh,
        )

    def _decode_flat_np(
        self,
        cls_flat: np.ndarray,
        box_flat: np.ndarray,
        obj_flat: np.ndarray | None,
        *,
        score_thresh: float,
        nms_iou: float,
        top_k: int,
        clip: bool,
        use_obj_gate: bool,
        obj_thresh: float,
    ) -> list[dict[str, Any]]:
        ex = np.exp(cls_flat - cls_flat.max(axis=-1, keepdims=True))
        probs = ex / ex.sum(axis=-1, keepdims=True)
        boxes = self.decode_deltas_np(box_flat, clip=clip)
        return self._nms_single_np(
            probs,
            boxes,
            obj_flat,
            score_thresh=score_thresh,
            nms_iou=nms_iou,
            top_k=top_k,
            use_obj_gate=use_obj_gate,
            obj_thresh=obj_thresh,
        )

    def _nms_single_np(
        self,
        probs: np.ndarray,
        boxes: np.ndarray,
        obj_flat: np.ndarray | None,
        *,
        score_thresh: float,
        nms_iou: float,
        top_k: int,
        use_obj_gate: bool,
        obj_thresh: float,
    ) -> list[dict[str, Any]]:
        # Precompute (scale_idx, anchor_idx, y, x) lookup lazily via scale slices
        keep_all: list[dict[str, Any]] = []
        obj_mask = (obj_flat >= obj_thresh) if (use_obj_gate and obj_flat is not None) else None
        for c in range(1, self.num_classes):
            scores = probs[:, c]
            mask = scores >= score_thresh
            if obj_mask is not None:
                mask = mask & obj_mask
            idxs = np.where(mask)[0]
            if idxs.size == 0:
                continue
            kept = nms_xyxy_np(boxes[idxs], scores[idxs], iou_thresh=nms_iou, top_k=top_k)
            for ki in kept:
                gidx = int(idxs[ki])
                sk_i, an_i, gy, gx = self._flat_idx_to_meta(gidx)
                keep_all.append(
                    {
                        "class_id": c,
                        "class_name": self.class_names[c],
                        "score": float(scores[gidx]),
                        "obj_prob": float(obj_flat[gidx]) if obj_flat is not None else None,
                        "xyxy": [float(v) for v in boxes[gidx]],
                        "scale_idx": sk_i,
                        "grid_s": int(self.scales[sk_i]),
                        "anchor_idx": an_i,
                        "grid_x": gx,
                        "grid_y": gy,
                    }
                )
        keep_all.sort(key=lambda d: d["score"], reverse=True)
        return keep_all[:top_k]

    def _flat_idx_to_meta(self, gidx: int) -> tuple[int, int, int, int]:
        rem = gidx
        A = self.num_anchors_per_cell
        for k, S in enumerate(self.scales):
            cnt = A * S * S
            if rem < cnt:
                a = rem // (S * S)
                yx = rem % (S * S)
                return k, a, yx // S, yx % S
            rem -= cnt
        raise IndexError(f"Anchor index out of range: {gidx}")

    # ------------------------------------------------------------------
    # Encode (NumPy & GPU-vectorized PyTorch)
    # ------------------------------------------------------------------

    def encode_targets(
        self,
        gt_boxes_xyxy: np.ndarray | torch.Tensor,
        gt_labels: np.ndarray | torch.Tensor,
        *,
        iou_pos_thresh: float = 0.5,
        iou_neg_thresh: float = 0.4,
        force_best_anchor: bool = True,
        pos_logit: float = 4.5,
        neg_logit: float = -4.5,
    ) -> dict[str, Any]:
        """Encode GT boxes `[N, 4]` (xyxy in `[0, 320]`) & labels `[N]` (`1..4`) to anchor targets.

        Dispatches to GPU-vectorized PyTorch when `gt_boxes_xyxy` is a `torch.Tensor`, else NumPy.
        """
        if isinstance(gt_boxes_xyxy, torch.Tensor):
            return self._encode_torch(
                gt_boxes_xyxy,
                gt_labels if isinstance(gt_labels, torch.Tensor) else torch.as_tensor(gt_labels, device=gt_boxes_xyxy.device),
                iou_pos_thresh=iou_pos_thresh,
                iou_neg_thresh=iou_neg_thresh,
                force_best_anchor=force_best_anchor,
                pos_logit=pos_logit,
                neg_logit=neg_logit,
            )
        return self._encode_np(
            np.asarray(gt_boxes_xyxy, dtype=np.float32),
            np.asarray(gt_labels, dtype=np.int64),
            iou_pos_thresh=iou_pos_thresh,
            iou_neg_thresh=iou_neg_thresh,
            force_best_anchor=force_best_anchor,
            pos_logit=pos_logit,
            neg_logit=neg_logit,
        )

    def _encode_np(
        self,
        gt_boxes: np.ndarray,
        gt_labels: np.ndarray,
        *,
        iou_pos_thresh: float,
        iou_neg_thresh: float,
        force_best_anchor: bool,
        pos_logit: float,
        neg_logit: float,
    ) -> dict[str, np.ndarray]:
        anc_n = self.get_anchors_320(normalized=True)  # (12810, 4) cx,cy,w,h
        anc_xyxy = np.stack(
            [
                anc_n[:, 0] - 0.5 * anc_n[:, 2],
                anc_n[:, 1] - 0.5 * anc_n[:, 3],
                anc_n[:, 0] + 0.5 * anc_n[:, 2],
                anc_n[:, 1] + 0.5 * anc_n[:, 3],
            ],
            axis=-1,
        ) * float(self.img_size)
        M = anc_n.shape[0]
        cls_targets = np.zeros((M,), dtype=np.int64)
        cls_logits = np.full((M, self.num_classes), neg_logit, dtype=np.float32)
        cls_logits[:, 0] = pos_logit
        box_deltas = np.zeros((M, 4), dtype=np.float32)
        pos_mask = np.zeros((M,), dtype=bool)
        neg_mask = np.ones((M,), dtype=bool)
        obj_targets = np.zeros((M,), dtype=np.float32)

        if gt_boxes.shape[0] == 0:
            return {
                "cls_targets": cls_targets,
                "cls_logits": cls_logits,
                "box_deltas": box_deltas,
                "obj_targets": obj_targets,
                "pos_mask": pos_mask,
                "neg_mask": neg_mask,
            }

        ious = box_iou_xyxy_np(anc_xyxy, gt_boxes)  # (M, G)
        best_gt_for_anc = ious.argmax(axis=1)
        best_iou_for_anc = ious[np.arange(M), best_gt_for_anc]
        pos_mask = best_iou_for_anc >= iou_pos_thresh
        neg_mask = best_iou_for_anc < iou_neg_thresh

        if force_best_anchor:
            for g in range(gt_boxes.shape[0]):
                bi = int(ious[:, g].argmax())
                best_gt_for_anc[bi] = g
                pos_mask[bi] = True
                neg_mask[bi] = False
        neg_mask = neg_mask & (~pos_mask)

        mg = gt_boxes[best_gt_for_anc]
        s = float(self.img_size)
        gcx = 0.5 * (mg[:, 0] + mg[:, 2]) / s
        gcy = 0.5 * (mg[:, 1] + mg[:, 3]) / s
        gw = np.maximum(1e-6, (mg[:, 2] - mg[:, 0]) / s)
        gh = np.maximum(1e-6, (mg[:, 3] - mg[:, 1]) / s)
        box_deltas[:, 0] = (gcx - anc_n[:, 0]) / (self.sigma_xy * anc_n[:, 2])
        box_deltas[:, 1] = (gcy - anc_n[:, 1]) / (self.sigma_xy * anc_n[:, 3])
        box_deltas[:, 2] = np.log(gw / anc_n[:, 2]) / self.sigma_wh
        box_deltas[:, 3] = np.log(gh / anc_n[:, 3]) / self.sigma_wh

        pos_idx = np.where(pos_mask)[0]
        if pos_idx.size > 0:
            lbls = gt_labels[best_gt_for_anc[pos_idx]]
            cls_targets[pos_idx] = lbls
            cls_logits[pos_idx, :] = neg_logit
            cls_logits[pos_idx, lbls] = pos_logit
            obj_targets[pos_idx] = 1.0

        return {
            "cls_targets": cls_targets,
            "cls_logits": cls_logits,
            "box_deltas": box_deltas,
            "obj_targets": obj_targets,
            "pos_mask": pos_mask,
            "neg_mask": neg_mask,
        }

    def _encode_torch(
        self,
        gt_boxes: torch.Tensor,
        gt_labels: torch.Tensor,
        *,
        iou_pos_thresh: float,
        iou_neg_thresh: float,
        force_best_anchor: bool,
        pos_logit: float,
        neg_logit: float,
    ) -> dict[str, torch.Tensor]:
        device = gt_boxes.device
        anc_n = self.get_anchors_torch(device=device, dtype=torch.float32, normalized=True)
        s = float(self.img_size)
        anc_xyxy = torch.stack(
            [
                anc_n[:, 0] - 0.5 * anc_n[:, 2],
                anc_n[:, 1] - 0.5 * anc_n[:, 3],
                anc_n[:, 0] + 0.5 * anc_n[:, 2],
                anc_n[:, 1] + 0.5 * anc_n[:, 3],
            ],
            dim=-1,
        ) * s
        M = anc_n.shape[0]
        cls_targets = torch.zeros((M,), dtype=torch.long, device=device)
        cls_logits = torch.full((M, self.num_classes), neg_logit, dtype=torch.float32, device=device)
        cls_logits[:, 0] = pos_logit
        box_deltas = torch.zeros((M, 4), dtype=torch.float32, device=device)
        pos_mask = torch.zeros((M,), dtype=torch.bool, device=device)
        neg_mask = torch.ones((M,), dtype=torch.bool, device=device)
        obj_targets = torch.zeros((M,), dtype=torch.float32, device=device)

        if gt_boxes.shape[0] == 0:
            return {
                "cls_targets": cls_targets,
                "cls_logits": cls_logits,
                "box_deltas": box_deltas,
                "obj_targets": obj_targets,
                "pos_mask": pos_mask,
                "neg_mask": neg_mask,
            }

        gt_f = gt_boxes.to(torch.float32)
        gt_l = gt_labels.to(torch.long)
        ious = box_iou_xyxy_torch(anc_xyxy, gt_f)
        best_iou_for_anc, best_gt_for_anc = ious.max(dim=1)
        pos_mask = best_iou_for_anc >= iou_pos_thresh
        neg_mask = best_iou_for_anc < iou_neg_thresh

        if force_best_anchor:
            best_anc_for_gt = ious.argmax(dim=0)
            g_idx = torch.arange(gt_f.shape[0], device=device)
            best_gt_for_anc[best_anc_for_gt] = g_idx
            pos_mask[best_anc_for_gt] = True
            neg_mask[best_anc_for_gt] = False
        neg_mask = neg_mask & (~pos_mask)

        mg = gt_f[best_gt_for_anc]
        gcx = 0.5 * (mg[:, 0] + mg[:, 2]) / s
        gcy = 0.5 * (mg[:, 1] + mg[:, 3]) / s
        gw = torch.clamp((mg[:, 2] - mg[:, 0]) / s, min=1e-6)
        gh = torch.clamp((mg[:, 3] - mg[:, 1]) / s, min=1e-6)
        box_deltas[:, 0] = (gcx - anc_n[:, 0]) / (self.sigma_xy * anc_n[:, 2])
        box_deltas[:, 1] = (gcy - anc_n[:, 1]) / (self.sigma_xy * anc_n[:, 3])
        box_deltas[:, 2] = torch.log(gw / anc_n[:, 2]) / self.sigma_wh
        box_deltas[:, 3] = torch.log(gh / anc_n[:, 3]) / self.sigma_wh

        pos_idx = torch.nonzero(pos_mask, as_tuple=False).squeeze(-1)
        if pos_idx.numel() > 0:
            lbls = gt_l[best_gt_for_anc[pos_idx]]
            cls_targets[pos_idx] = lbls
            cls_logits[pos_idx, :] = neg_logit
            cls_logits[pos_idx, lbls] = pos_logit
            obj_targets[pos_idx] = 1.0

        return {
            "cls_targets": cls_targets,
            "cls_logits": cls_logits,
            "box_deltas": box_deltas,
            "obj_targets": obj_targets,
            "pos_mask": pos_mask,
            "neg_mask": neg_mask,
        }


def run_self_test(codec: Slot08AnchorCodec | None = None) -> dict[str, Any]:
    """Verify encode -> quantize_u8 -> dequantize -> decode mean IoU > 0.97 across all 6 scales."""
    if codec is None:
        codec = Slot08AnchorCodec()
    anc_px = codec.get_anchors_320(normalized=False)
    assert anc_px.shape == (SLOT08_TOTAL_ANCHORS, 4) == (12810, 4)

    # Test all 6 scales x 6 aspect ratios (36 anchor types) x 10 jitters (360 round-trips)
    rng = np.random.default_rng(12345)
    scale_ious_primary: dict[int, list[float]] = {s: [] for s in codec.scales}
    scale_ious_all_pos: dict[int, list[float]] = {s: [] for s in codec.scales}
    wh_tab = codec.anchor_wh_table()
    s_img = float(codec.img_size)

    for k, S in enumerate(codec.scales):
        sl = codec.scale_slice(k)
        cell_idx = (S // 2) * S + (S // 2)
        for a in range(codec.num_anchors_per_cell):
            wa_px = float(wh_tab[k, a, 0]) * s_img
            ha_px = float(wh_tab[k, a, 1]) * s_img
            primary_gidx = sl.start + a * S * S + cell_idx
            for _ in range(10):
                cx = (S // 2 + 0.5) / S * s_img + float(rng.uniform(-0.22, 0.22)) * min(wa_px, s_img / S)
                cy = (S // 2 + 0.5) / S * s_img + float(rng.uniform(-0.22, 0.22)) * min(ha_px, s_img / S)
                bw = wa_px * float(rng.uniform(0.85, 1.15))
                bh = ha_px * float(rng.uniform(0.85, 1.15))
                gt = np.array([[cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh]], dtype=np.float32)
                lbl = np.array([1 + ((k + a) % 4)], dtype=np.int64)
                enc = codec.encode_targets(gt, lbl, iou_pos_thresh=0.55)
                cls_q, box_q, obj_q = codec.pack_per_scale_np(
                    enc["cls_logits"], enc["box_deltas"], enc["obj_targets"], quantize_u8=True
                )
                # Round-trip through exact 21-output VPMN uint8 contract
                outs21 = (
                    [np.zeros((6,), dtype=np.uint8)]
                    + cls_q
                    + [np.zeros((6,), dtype=np.uint8)]
                    + box_q
                    + [np.zeros((6,), dtype=np.uint8)]
                    + obj_q
                )
                _, box_d, _ = codec.unpack_raw21_np(outs21, input_is_u8=True)
                boxes_dec = codec.decode_deltas_np(box_d, clip=False)
                iou_p = float(box_iou_xyxy_np(boxes_dec[primary_gidx : primary_gidx + 1], gt)[0, 0])
                scale_ious_primary[S].append(iou_p)
                pos_k = np.where(enc["pos_mask"])[0]
                pos_in_k = pos_k[(pos_k >= sl.start) & (pos_k < sl.stop)]
                if pos_in_k.size > 0:
                    scale_ious_all_pos[S].extend(box_iou_xyxy_np(boxes_dec[pos_in_k], gt)[:, 0].tolist())

    # Check NumPy vs PyTorch parity on a multi-object sample (incl. decode_outputs)
    gt_multi = np.array(
        [[40.0, 50.0, 120.0, 170.0], [180.0, 90.0, 260.0, 150.0], [150.0, 150.0, 175.0, 180.0]],
        dtype=np.float32,
    )
    lbl_multi = np.array([1, 3, 2], dtype=np.int64)
    enc_np = codec.encode_targets(gt_multi, lbl_multi)
    enc_pt = codec.encode_targets(torch.from_numpy(gt_multi), torch.from_numpy(lbl_multi))
    max_delta_diff = float(np.max(np.abs(enc_np["box_deltas"] - enc_pt["box_deltas"].numpy())))
    max_cls_diff = float(np.max(np.abs(enc_np["cls_logits"] - enc_pt["cls_logits"].numpy())))
    dec_box_np = codec.decode_deltas_np(enc_np["box_deltas"])
    dec_box_pt = codec.decode_deltas_torch(enc_pt["box_deltas"]).numpy()
    max_dec_diff = float(np.max(np.abs(dec_box_np - dec_box_pt)))
    assert max_delta_diff < 1e-4 and max_cls_diff < 1e-4 and max_dec_diff < 1e-3, (
        f"NumPy/PyTorch parity failed: d={max_delta_diff}, c={max_cls_diff}, box={max_dec_diff}"
    )

    # Check WHCN [6, S, S, 1] objectness pack/unpack round-trip & decode_outputs API
    rng_obj = np.zeros((codec.total_anchors,), dtype=np.float32)
    rng_obj[123] = 0.75
    rng_obj[12809] = 0.50
    cls_q, box_q, obj_q = codec.pack_per_scale_np(enc_np["cls_logits"], enc_np["box_deltas"], rng_obj, quantize_u8=True)
    for k, S in enumerate(codec.scales):
        exp_shape = (S, S, 6) if k < 5 else (6, 1, 1)
        assert obj_q[k].shape == exp_shape, f"obj[{k}] shape {obj_q[k].shape} != {exp_shape}"
    outs21 = [np.zeros((6,), dtype=np.uint8)] + cls_q + [np.zeros((6,), dtype=np.uint8)] + box_q + [np.zeros((6,), dtype=np.uint8)] + obj_q
    dets = codec.decode_outputs(outs21, input_is_u8=True, score_thresh=0.5, nms_iou=0.45)
    assert len(dets) >= 3, f"Expected >=3 decoded detections, got {len(dets)}"
    cls_t = [torch.from_numpy(x).unsqueeze(0) for x in cls_q]
    box_t = [torch.from_numpy(x).unsqueeze(0) for x in box_q]
    obj_t = [torch.from_numpy(x).unsqueeze(0) for x in obj_q]
    dets_t = codec.decode_outputs(cls_t, box_t, obj_t, input_is_u8=True, score_thresh=0.5, nms_iou=0.45)
    assert len(dets_t[0]["detections"]) == len(dets), "PyTorch batched decode_outputs count mismatch"

    min_by_scale = {s: min(v) for s, v in scale_ious_primary.items()}
    mean_by_scale = {s: float(np.mean(v)) for s, v in scale_ious_primary.items()}
    all_pos_mean = {s: float(np.mean(v)) if v else 0.0 for s, v in scale_ious_all_pos.items()}
    overall_mean = float(np.mean([x for v in scale_ious_primary.values() for x in v]))
    overall_min = float(min(x for v in scale_ious_primary.values() for x in v))
    summary = {
        "total_anchors": codec.total_anchors,
        "n_trials_per_scale": 60,
        "min_iou_by_scale": {str(k): round(v, 5) for k, v in min_by_scale.items()},
        "mean_iou_by_scale": {str(k): round(v, 5) for k, v in mean_by_scale.items()},
        "all_pos_mean_iou_by_scale": {str(k): round(v, 5) for k, v in all_pos_mean.items()},
        "overall_mean_iou": round(overall_mean, 5),
        "overall_min_iou": round(overall_min, 5),
        "decoded_multi_dets": len(dets),
        "np_pt_max_delta_diff": max_delta_diff,
        "np_pt_max_cls_diff": max_cls_diff,
        "np_pt_max_dec_diff": max_dec_diff,
    }
    print("[anchor_codec08 self-test]", summary)
    for s, mv in mean_by_scale.items():
        assert mv > 0.97, f"Scale S={s} mean round-trip IoU {mv:.4f} <= 0.97"
    assert overall_min > 0.94, f"Worst-case 4-axis rounding IoU {overall_min:.4f} <= 0.94"
    print("[anchor_codec08 self-test] PASS")
    return summary


if __name__ == "__main__":
    run_self_test()
