# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Static PTQ calibration (MSE), per-channel/asymmetric TVX1 export, and reference simulator for FurNet-Wild v5."""
from __future__ import annotations

import math
import struct
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fursuit_pose.timvx_bridge import compile_dag
from wildlife_af.blocks import ConvBNReLU, DeconvBNReLU, FusedQATConv2d, QARepDBBBlock
from wildlife_af.model_aed import FurNetWildAEDv5
from wildlife_af.schema import SLOT07_SPEC, SlotContract

# TVX1 constants (must match native/pose_nbg_compiler.cpp)
ATTR_TRANSIENT = 0
ATTR_CONSTANT = 1
ATTR_INPUT = 2
ATTR_OUTPUT = 3

DTYPE_FP32 = 0
DTYPE_FP16 = 1
DTYPE_UINT8 = 2
DTYPE_INT8 = 3
DTYPE_INT32 = 4

QTYPE_NONE = 0
QTYPE_ASYMM = 1
QTYPE_PER_CH = 2

OP_CONV2D = 1
OP_RELU = 2
OP_RELU6 = 3
OP_MAXPOOL2D = 4
OP_CONCAT = 5
OP_AVGPOOL2D = 6
OP_DECONV2D = 7
OP_SIGMOID = 8
OP_SOFTMAX = 9
OP_RESHAPE = 10
OP_TRANSPOSE = 11
OP_ADD = 12
OP_FULLY_CONNECTED = 13


@dataclass(frozen=True)
class QParams:
    scale: float
    zp: int

    def quantize_u8(self, x: np.ndarray) -> np.ndarray:
        return np.clip(np.rint(x / np.float32(self.scale) + np.float32(self.zp)), 0, 255).astype(np.uint8)

    def dequantize(self, q: np.ndarray) -> np.ndarray:
        return (q.astype(np.float32) - np.float32(self.zp)) * np.float32(self.scale)


def float32_to_i32_bits(val: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(val)))[0]


def i32_bits_to_float32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<i", int(bits)))[0]


def calc_u8_qparams(min_val: float, max_val: float, *, force_nonneg: bool = False) -> QParams:
    mn = 0.0 if force_nonneg else min(float(min_val), 0.0)
    mx = max(float(max_val), 0.0)
    if mx - mn < 1e-6:
        mx = mn + 1e-4
    scale = float(np.float32((mx - mn) / 255.0))
    zp = int(np.clip(round(-mn / scale), 0, 255))
    return QParams(scale=scale, zp=zp)


def calc_u8_qparams_mse(
    samples: np.ndarray,
    *,
    force_nonneg: bool = False,
    n_candidates: int = 21,
) -> tuple[QParams, dict[str, float]]:
    """Grid-search activation clip thresholds minimizing float32 quantization MSE vs naive min/max."""
    flat = np.asarray(samples, dtype=np.float32).ravel()
    if flat.size == 0:
        qp = calc_u8_qparams(0.0, 1.0, force_nonneg=force_nonneg)
        return qp, {"naive_mse": 0.0, "best_mse": 0.0, "naive_min": 0.0, "naive_max": 1.0, "best_min": 0.0, "best_max": 1.0}

    raw_min = float(flat.min())
    raw_max = float(flat.max())
    naive_mn = 0.0 if force_nonneg else min(raw_min, 0.0)
    naive_mx = max(raw_max, 0.0)
    if naive_mx - naive_mn < 1e-6:
        naive_mx = naive_mn + 1e-4

    # Subsample deterministically for fast MSE evaluation on large activation maps
    max_eval = 131072
    if flat.size > max_eval:
        step = max(1, flat.size // max_eval)
        sub = flat[::step]
    else:
        sub = flat

    def _eval_mse(mn: float, mx: float) -> tuple[QParams, float]:
        qp = calc_u8_qparams(mn, mx, force_nonneg=force_nonneg)
        q = np.clip(np.rint(sub / np.float32(qp.scale) + np.float32(qp.zp)), 0, 255)
        xq = (q - np.float32(qp.zp)) * np.float32(qp.scale)
        diff = sub - xq
        return qp, float(np.mean(diff * diff))

    best_qp, naive_mse = _eval_mse(naive_mn, naive_mx)
    best_mse = naive_mse
    best_mn, best_mx = naive_mn, naive_mx

    candidates: list[tuple[float, float]] = []
    for r in np.linspace(0.55, 1.0, n_candidates):
        if force_nonneg:
            candidates.append((0.0, naive_mx * float(r)))
        else:
            candidates.append((naive_mn * float(r), naive_mx * float(r)))
    for q_hi in (0.99, 0.995, 0.998, 0.999, 0.9995):
        if force_nonneg:
            hi = float(np.quantile(sub, q_hi))
            candidates.append((0.0, hi))
        else:
            lo = float(np.quantile(sub, 1.0 - q_hi))
            hi = float(np.quantile(sub, q_hi))
            candidates.append((min(lo, 0.0), max(hi, 0.0)))

    for mn, mx in candidates:
        if mx - mn < 1e-6:
            continue
        qp, mse = _eval_mse(mn, mx)
        if mse < best_mse:
            best_mse = mse
            best_qp = qp
            best_mn, best_mx = mn, mx

    stats = {
        "naive_mse": naive_mse,
        "best_mse": best_mse,
        "naive_min": naive_mn,
        "naive_max": naive_mx,
        "best_min": best_mn,
        "best_max": best_mx,
    }
    return best_qp, stats


def quantize_weights_per_ch_i8(
    w_f32: np.ndarray,
    *,
    channel_axis: int = 0,
    qmax: int = 127,
) -> tuple[np.ndarray, list[float], list[int]]:
    """Symmetric per-channel INT8 weight quantization (`zp=0`)."""
    axes = tuple(i for i in range(w_f32.ndim) if i != channel_axis)
    max_abs = np.max(np.abs(w_f32), axis=axes).astype(np.float32)
    scales_arr = np.where(max_abs > 1e-8, max_abs / np.float32(qmax), np.float32(1e-4)).astype(np.float32)
    bcast_shape = [1] * w_f32.ndim
    bcast_shape[channel_axis] = w_f32.shape[channel_axis]
    scales_b = scales_arr.reshape(bcast_shape)
    w_q = np.clip(np.rint(w_f32.astype(np.float32) / scales_b), -qmax, qmax).astype(np.int8)
    scales = [float(s) for s in scales_arr]
    zps = [0] * len(scales)
    return w_q, scales, zps


def fold_conv_like(block: nn.Module) -> tuple[np.ndarray, np.ndarray]:
    """Fold ConvBNReLU, QARepDBBBlock, or FusedQATConv2d into (OIHW, O) float32 numpy arrays."""
    if isinstance(block, (ConvBNReLU, QARepDBBBlock, FusedQATConv2d)):
        return block.get_equivalent_kernel_bias()
    raise TypeError(f"Unsupported conv-like module: {type(block)}")


def _pack_str64(s: str) -> bytes:
    raw = s.encode("ascii", errors="replace")[:63]
    return raw + b"\x00" * (64 - len(raw))


@dataclass
class WildlifeDagBuilder:
    network_name: str
    default_weight_qtype: str = "per_channel"
    deconv_weight_qtype: str = "auto_per_channel"
    per_ch_bias_qtype: int = QTYPE_PER_CH
    per_ch_conv_channel_dim: int = 3
    per_ch_deconv_channel_dim: int = 3
    per_ch_bias_channel_dim: int = 0
    tensors: list[dict[str, Any]] = field(default_factory=list)
    ops: list[dict[str, Any]] = field(default_factory=list)
    num_inputs: int = 0
    num_outputs: int = 0

    def add_tensor(
        self,
        name: str,
        attr: int,
        dtype: int,
        qtype: int,
        dims_whcn: tuple[int, ...],
        scales: list[float] | None = None,
        zps: list[int] | None = None,
        channel_dim: int = -1,
        data: bytes = b"",
    ) -> int:
        tid = len(self.tensors)
        if attr == ATTR_INPUT:
            self.num_inputs += 1
        elif attr == ATTR_OUTPUT:
            self.num_outputs += 1
        self.tensors.append(
            {
                "id": tid,
                "name": name,
                "attr": attr,
                "dtype": dtype,
                "qtype": qtype,
                "channel_dim": int(channel_dim),
                "dims": [int(d) for d in dims_whcn],
                "scales": [float(s) for s in (scales or [])],
                "zps": [int(z) for z in (zps or [])],
                "data": data,
            }
        )
        return tid

    def add_conv2d(
        self,
        name: str,
        in_id: int,
        in_qp: QParams,
        in_shape_nchw: tuple[int, int, int, int],
        w_f32: np.ndarray,
        b_f32: np.ndarray,
        out_qp: QParams,
        *,
        stride: int = 1,
        pad: int | None = None,
        has_relu: bool = False,
        out_attr: int = ATTR_TRANSIENT,
        out_name: str | None = None,
        weight_qtype: str | None = None,
    ) -> tuple[int, tuple[int, int, int, int]]:
        oc, ic, kh, kw = w_f32.shape
        if pad is None:
            pad = kw // 2
        n, _, h_in, w_in = in_shape_nchw
        h_out = (h_in + 2 * pad - kh) // stride + 1
        w_out = (w_in + 2 * pad - kw) // stride + 1
        out_shape = (n, oc, h_out, w_out)

        wq_mode = weight_qtype or self.default_weight_qtype
        if wq_mode == "per_channel":
            w_q, w_scales, w_zps = quantize_weights_per_ch_i8(w_f32, channel_axis=0)
            b_scales = [float(np.float32(in_qp.scale) * np.float32(ws)) for ws in w_scales]
            b_q = np.rint(b_f32.astype(np.float32) / np.maximum(np.asarray(b_scales, dtype=np.float32), 1e-12)).astype(np.int32)
            wid = self.add_tensor(
                f"{name}_w",
                ATTR_CONSTANT,
                DTYPE_INT8,
                QTYPE_PER_CH,
                (kw, kh, ic, oc),
                scales=w_scales,
                zps=w_zps,
                channel_dim=self.per_ch_conv_channel_dim,
                data=np.ascontiguousarray(w_q).tobytes(),
            )
            if self.per_ch_bias_qtype == QTYPE_NONE:
                bid = self.add_tensor(
                    f"{name}_b",
                    ATTR_CONSTANT,
                    DTYPE_INT32,
                    QTYPE_NONE,
                    (oc,),
                    data=np.ascontiguousarray(b_q).tobytes(),
                )
            else:
                bid = self.add_tensor(
                    f"{name}_b",
                    ATTR_CONSTANT,
                    DTYPE_INT32,
                    QTYPE_PER_CH,
                    (oc,),
                    scales=b_scales,
                    zps=[0] * oc,
                    channel_dim=self.per_ch_bias_channel_dim,
                    data=np.ascontiguousarray(b_q).tobytes(),
                )
        elif wq_mode == "asymmetric":
            w_qp = calc_u8_qparams(float(w_f32.min()), float(w_f32.max()), force_nonneg=False)
            w_q = w_qp.quantize_u8(w_f32)
            b_scale = float(np.float32(in_qp.scale) * np.float32(w_qp.scale))
            b_q = np.rint(b_f32.astype(np.float32) / max(b_scale, 1e-12)).astype(np.int32)
            wid = self.add_tensor(
                f"{name}_w",
                ATTR_CONSTANT,
                DTYPE_UINT8,
                QTYPE_ASYMM,
                (kw, kh, ic, oc),
                scales=[w_qp.scale],
                zps=[w_qp.zp],
                data=np.ascontiguousarray(w_q).tobytes(),
            )
            bid = self.add_tensor(
                f"{name}_b",
                ATTR_CONSTANT,
                DTYPE_INT32,
                QTYPE_ASYMM,
                (oc,),
                scales=[b_scale],
                zps=[0],
                data=np.ascontiguousarray(b_q).tobytes(),
            )
        else:
            raise ValueError(f"Unsupported weight_qtype: {wq_mode}")

        conv_out_attr = ATTR_TRANSIENT if has_relu else out_attr
        conv_out_name = f"{name}_conv" if has_relu else (out_name or name)
        oid = self.add_tensor(
            conv_out_name,
            conv_out_attr,
            DTYPE_UINT8,
            QTYPE_ASYMM,
            (w_out, h_out, oc, n),
            scales=[out_qp.scale],
            zps=[out_qp.zp],
        )
        self.ops.append(
            {
                "op_type": OP_CONV2D,
                "in_ids": [in_id, wid, bid],
                "out_ids": [oid],
                "params": [oc, kw, kh, stride, stride, pad, pad, pad, pad, 1, 1, 0],
            }
        )
        if has_relu:
            rid = self.add_tensor(
                out_name or f"{name}_relu",
                out_attr,
                DTYPE_UINT8,
                QTYPE_ASYMM,
                (w_out, h_out, oc, n),
                scales=[out_qp.scale],
                zps=[out_qp.zp],
            )
            self.ops.append({"op_type": OP_RELU, "in_ids": [oid], "out_ids": [rid], "params": []})
            return rid, out_shape
        return oid, out_shape

    def add_deconv2d(
        self,
        name: str,
        in_id: int,
        in_qp: QParams,
        in_shape_nchw: tuple[int, int, int, int],
        w_f32: np.ndarray,
        b_f32: np.ndarray,
        out_qp: QParams,
        *,
        stride: int = 2,
        pad: int = 0,
        out_pad: int = 0,
        group: int = 1,
        has_relu: bool = True,
        out_attr: int = ATTR_TRANSIENT,
        out_name: str | None = None,
        weight_qtype: str | None = None,
    ) -> tuple[int, tuple[int, int, int, int]]:
        """Transposed conv2d; w_f32 is PyTorch (Ic, Oc, kH, kW) == OpenVX WHCN {kW, kH, Oc, Ic}."""
        ic, oc, kh, kw = w_f32.shape
        n, _, h_in, w_in = in_shape_nchw
        h_out = (h_in - 1) * stride - 2 * pad + kh + out_pad
        w_out = (w_in - 1) * stride - 2 * pad + kw + out_pad
        out_shape = (n, oc, h_out, w_out)

        wq_mode = weight_qtype or self.deconv_weight_qtype
        # TIM-VX v1.1.34 bug: vsi_nn_op_deconvolution.c op_setup permutes (kw,kh,oc,ic)->(kw,kh,ic,oc)
        # without updating channel_dim, so per-channel INT8 is ONLY safe when ic == oc with channel_dim=3.
        if wq_mode == "auto_per_channel":
            wq_mode = "per_channel" if (ic == oc) else "asymmetric"
        if wq_mode == "per_channel":
            if ic != oc:
                raise ValueError(
                    f"DeConv2d per_channel is unsafe on TIM-VX v1.1.34 when ic({ic}) != oc({oc}); "
                    "use deconv_weight_qtype='auto_per_channel' or 'asymmetric'"
                )
            w_q, w_scales, w_zps = quantize_weights_per_ch_i8(w_f32, channel_axis=1)
            b_scales = [float(np.float32(in_qp.scale) * np.float32(ws)) for ws in w_scales]
            b_q = np.rint(b_f32.astype(np.float32) / np.maximum(np.asarray(b_scales, dtype=np.float32), 1e-12)).astype(np.int32)
            wid = self.add_tensor(
                f"{name}_w",
                ATTR_CONSTANT,
                DTYPE_INT8,
                QTYPE_PER_CH,
                (kw, kh, oc, ic),
                scales=w_scales,
                zps=w_zps,
                channel_dim=self.per_ch_deconv_channel_dim,
                data=np.ascontiguousarray(w_q).tobytes(),
            )
            if self.per_ch_bias_qtype == QTYPE_NONE:
                bid = self.add_tensor(
                    f"{name}_b",
                    ATTR_CONSTANT,
                    DTYPE_INT32,
                    QTYPE_NONE,
                    (oc,),
                    data=np.ascontiguousarray(b_q).tobytes(),
                )
            else:
                bid = self.add_tensor(
                    f"{name}_b",
                    ATTR_CONSTANT,
                    DTYPE_INT32,
                    QTYPE_PER_CH,
                    (oc,),
                    scales=b_scales,
                    zps=[0] * oc,
                    channel_dim=self.per_ch_bias_channel_dim,
                    data=np.ascontiguousarray(b_q).tobytes(),
                )
        elif wq_mode == "asymmetric":
            w_qp = calc_u8_qparams(float(w_f32.min()), float(w_f32.max()), force_nonneg=False)
            w_q = w_qp.quantize_u8(w_f32)
            b_scale = float(np.float32(in_qp.scale) * np.float32(w_qp.scale))
            b_q = np.rint(b_f32.astype(np.float32) / max(b_scale, 1e-12)).astype(np.int32)
            wid = self.add_tensor(
                f"{name}_w",
                ATTR_CONSTANT,
                DTYPE_UINT8,
                QTYPE_ASYMM,
                (kw, kh, oc, ic),
                scales=[w_qp.scale],
                zps=[w_qp.zp],
                data=np.ascontiguousarray(w_q).tobytes(),
            )
            bid = self.add_tensor(
                f"{name}_b",
                ATTR_CONSTANT,
                DTYPE_INT32,
                QTYPE_ASYMM,
                (oc,),
                scales=[b_scale],
                zps=[0],
                data=np.ascontiguousarray(b_q).tobytes(),
            )
        else:
            raise ValueError(f"Unsupported weight_qtype: {wq_mode}")

        dc_out_attr = ATTR_TRANSIENT if has_relu else out_attr
        dc_out_name = f"{name}_deconv" if has_relu else (out_name or name)
        oid = self.add_tensor(
            dc_out_name,
            dc_out_attr,
            DTYPE_UINT8,
            QTYPE_ASYMM,
            (w_out, h_out, oc, n),
            scales=[out_qp.scale],
            zps=[out_qp.zp],
        )
        self.ops.append(
            {
                "op_type": OP_DECONV2D,
                "in_ids": [in_id, wid, bid],
                "out_ids": [oid],
                "params": [oc, kw, kh, stride, stride, pad, pad, pad, pad, out_pad, out_pad, group],
            }
        )
        if has_relu:
            rid = self.add_tensor(
                out_name or f"{name}_relu",
                out_attr,
                DTYPE_UINT8,
                QTYPE_ASYMM,
                (w_out, h_out, oc, n),
                scales=[out_qp.scale],
                zps=[out_qp.zp],
            )
            self.ops.append({"op_type": OP_RELU, "in_ids": [oid], "out_ids": [rid], "params": []})
            return rid, out_shape
        return oid, out_shape

    def add_maxpool2d(
        self,
        name: str,
        in_id: int,
        qp: QParams,
        in_shape_nchw: tuple[int, int, int, int],
        *,
        k: int = 2,
        stride: int = 2,
        pad: int = 0,
        out_attr: int = ATTR_TRANSIENT,
    ) -> tuple[int, tuple[int, int, int, int]]:
        n, c, h_in, w_in = in_shape_nchw
        h_out = (h_in + 2 * pad - k) // stride + 1
        w_out = (w_in + 2 * pad - k) // stride + 1
        oid = self.add_tensor(name, out_attr, DTYPE_UINT8, QTYPE_ASYMM, (w_out, h_out, c, n), scales=[qp.scale], zps=[qp.zp])
        self.ops.append(
            {
                "op_type": OP_MAXPOOL2D,
                "in_ids": [in_id],
                "out_ids": [oid],
                "params": [k, k, stride, stride, pad, pad, pad, pad, 0],
            }
        )
        return oid, (n, c, h_out, w_out)

    def add_avgpool2d(
        self,
        name: str,
        in_id: int,
        out_qp: QParams,
        in_shape_nchw: tuple[int, int, int, int],
        *,
        k: int = 4,
        stride: int = 4,
        pad: int = 0,
        out_attr: int = ATTR_TRANSIENT,
    ) -> tuple[int, tuple[int, int, int, int]]:
        n, c, h_in, w_in = in_shape_nchw
        h_out = (h_in + 2 * pad - k) // stride + 1
        w_out = (w_in + 2 * pad - k) // stride + 1
        oid = self.add_tensor(
            name, out_attr, DTYPE_UINT8, QTYPE_ASYMM, (w_out, h_out, c, n), scales=[out_qp.scale], zps=[out_qp.zp]
        )
        self.ops.append(
            {
                "op_type": OP_AVGPOOL2D,
                "in_ids": [in_id],
                "out_ids": [oid],
                "params": [k, k, stride, stride, pad, pad, pad, pad, 0],
            }
        )
        return oid, (n, c, h_out, w_out)

    def add_concat(
        self,
        name: str,
        in_ids: list[int],
        out_qp: QParams,
        in_shapes_nchw: list[tuple[int, int, int, int]],
        *,
        out_attr: int = ATTR_TRANSIENT,
    ) -> tuple[int, tuple[int, int, int, int]]:
        n, _, h, w = in_shapes_nchw[0]
        c_sum = sum(s[1] for s in in_shapes_nchw)
        oid = self.add_tensor(name, out_attr, DTYPE_UINT8, QTYPE_ASYMM, (w, h, c_sum, n), scales=[out_qp.scale], zps=[out_qp.zp])
        self.ops.append({"op_type": OP_CONCAT, "in_ids": in_ids, "out_ids": [oid], "params": [2]})
        return oid, (n, c_sum, h, w)

    def add_reshape(
        self,
        name: str,
        in_id: int,
        out_qp: QParams,
        dims_whcn: tuple[int, ...],
        *,
        out_attr: int = ATTR_TRANSIENT,
    ) -> int:
        oid = self.add_tensor(name, out_attr, DTYPE_UINT8, QTYPE_ASYMM, dims_whcn, scales=[out_qp.scale], zps=[out_qp.zp])
        self.ops.append({"op_type": OP_RESHAPE, "in_ids": [in_id], "out_ids": [oid], "params": [int(d) for d in dims_whcn]})
        return oid

    def add_sigmoid(
        self,
        name: str,
        in_id: int,
        out_qp: QParams,
        dims_whcn: tuple[int, ...],
        *,
        out_attr: int = ATTR_TRANSIENT,
    ) -> int:
        oid = self.add_tensor(name, out_attr, DTYPE_UINT8, QTYPE_ASYMM, dims_whcn, scales=[out_qp.scale], zps=[out_qp.zp])
        self.ops.append({"op_type": OP_SIGMOID, "in_ids": [in_id], "out_ids": [oid], "params": []})
        return oid

    def add_softmax(
        self,
        name: str,
        in_id: int,
        out_qp: QParams,
        dims_whcn: tuple[int, ...],
        *,
        beta: float = 1.0,
        axis: int = 0,
        out_attr: int = ATTR_TRANSIENT,
    ) -> int:
        oid = self.add_tensor(name, out_attr, DTYPE_UINT8, QTYPE_ASYMM, dims_whcn, scales=[out_qp.scale], zps=[out_qp.zp])
        self.ops.append(
            {"op_type": OP_SOFTMAX, "in_ids": [in_id], "out_ids": [oid], "params": [float32_to_i32_bits(beta), int(axis)]}
        )
        return oid

    def add_transpose(
        self,
        name: str,
        in_id: int,
        out_qp: QParams,
        out_dims_whcn: tuple[int, ...],
        perm_whcn: tuple[int, ...],
        *,
        out_attr: int = ATTR_TRANSIENT,
    ) -> int:
        oid = self.add_tensor(name, out_attr, DTYPE_UINT8, QTYPE_ASYMM, out_dims_whcn, scales=[out_qp.scale], zps=[out_qp.zp])
        self.ops.append({"op_type": OP_TRANSPOSE, "in_ids": [in_id], "out_ids": [oid], "params": [int(p) for p in perm_whcn]})
        return oid

    def add_add(
        self,
        name: str,
        in_id_a: int,
        in_id_b: int,
        out_qp: QParams,
        dims_whcn: tuple[int, ...],
        *,
        out_attr: int = ATTR_TRANSIENT,
    ) -> int:
        oid = self.add_tensor(name, out_attr, DTYPE_UINT8, QTYPE_ASYMM, dims_whcn, scales=[out_qp.scale], zps=[out_qp.zp])
        self.ops.append({"op_type": OP_ADD, "in_ids": [in_id_a, in_id_b], "out_ids": [oid], "params": []})
        return oid

    def serialize(self) -> bytes:
        buf = bytearray()
        buf.extend(b"TVX1")
        buf.extend(struct.pack("<I", 1))
        buf.extend(_pack_str64(self.network_name))
        buf.extend(struct.pack("<4I", len(self.tensors), len(self.ops), self.num_inputs, self.num_outputs))
        for t in self.tensors:
            dims6 = (t["dims"] + [0] * 6)[:6]
            buf.extend(struct.pack("<I", t["id"]))
            buf.extend(_pack_str64(t["name"]))
            buf.extend(struct.pack("<IIIiI", t["attr"], t["dtype"], t["qtype"], t["channel_dim"], len(t["dims"])))
            buf.extend(struct.pack("<6I", *dims6))
            ns = len(t["scales"])
            buf.extend(struct.pack("<I", ns))
            if ns:
                buf.extend(struct.pack(f"<{ns}f", *t["scales"]))
                buf.extend(struct.pack(f"<{ns}i", *t["zps"]))
            data: bytes = t["data"]
            buf.extend(struct.pack("<I", len(data)))
            if data:
                buf.extend(data)
        for op in self.ops:
            buf.extend(struct.pack("<II", op["op_type"], len(op["in_ids"])))
            if op["in_ids"]:
                buf.extend(struct.pack(f"<{len(op['in_ids'])}I", *op["in_ids"]))
            buf.extend(struct.pack("<I", len(op["out_ids"])))
            if op["out_ids"]:
                buf.extend(struct.pack(f"<{len(op['out_ids'])}I", *op["out_ids"]))
            buf.extend(struct.pack("<I", len(op["params"])))
            if op["params"]:
                buf.extend(struct.pack(f"<{len(op['params'])}i", *op["params"]))
        return bytes(buf)


def _dequant_tensor(arr: np.ndarray, t: dict[str, Any]) -> np.ndarray:
    if t["qtype"] == QTYPE_NONE or not t["scales"]:
        return arr.astype(np.float32)
    if t["qtype"] == QTYPE_ASYMM:
        return (arr.astype(np.float32) - np.float32(t["zps"][0])) * np.float32(t["scales"][0])
    if t["qtype"] == QTYPE_PER_CH:
        ndim = len(t["dims"])
        axis_py = (ndim - 1) - t["channel_dim"]
        bshape = [1] * arr.ndim
        bshape[axis_py] = len(t["scales"])
        sc = np.asarray(t["scales"], dtype=np.float32).reshape(bshape)
        zp = np.asarray(t["zps"], dtype=np.float32).reshape(bshape)
        return (arr.astype(np.float32) - zp) * sc
    raise ValueError(f"Unsupported qtype={t['qtype']}")


def _requant_tensor(x_f32: np.ndarray, t: dict[str, Any]) -> np.ndarray:
    sc = np.float32(t["scales"][0])
    zp = np.float32(t["zps"][0])
    rq = np.rint(x_f32.astype(np.float64) / float(sc)) + float(zp)
    if t["dtype"] == DTYPE_INT8:
        return np.clip(rq, -128, 127).astype(np.int8)
    return np.clip(rq, 0, 255).astype(np.uint8)


def load_tvx1_dag(source: Path | str | bytes | bytearray | memoryview) -> WildlifeDagBuilder:
    """Parse a serialized TVX1 binary DAG back into a `WildlifeDagBuilder` instance."""
    if isinstance(source, (str, Path)):
        raw = Path(source).read_bytes()
    else:
        raw = bytes(source)

    if len(raw) < 88:
        raise ValueError(f"TVX1 buffer too small: {len(raw)} bytes")
    off = 0
    magic = raw[off : off + 4]
    off += 4
    if magic != b"TVX1":
        raise ValueError(f"Invalid TVX1 magic: {magic!r}")
    (version,) = struct.unpack_from("<I", raw, off)
    off += 4
    if version != 1:
        raise ValueError(f"Unsupported TVX1 version: {version}")
    network_name = raw[off : off + 64].split(b"\x00", 1)[0].decode("ascii", errors="replace")
    off += 64
    num_tensors, num_ops, num_inputs, num_outputs = struct.unpack_from("<4I", raw, off)
    off += 16

    tensors: list[dict[str, Any]] = []
    seen_in = 0
    seen_out = 0
    for i in range(num_tensors):
        (tid,) = struct.unpack_from("<I", raw, off)
        off += 4
        if tid != i:
            raise ValueError(f"Expected tensor id {i}, got {tid}")
        name = raw[off : off + 64].split(b"\x00", 1)[0].decode("ascii", errors="replace")
        off += 64
        attr, dtype, qtype, channel_dim, ndim = struct.unpack_from("<IIIiI", raw, off)
        off += 20
        if ndim > 6:
            raise ValueError(f"Invalid ndim={ndim} for tensor {name}")
        dims6 = struct.unpack_from("<6I", raw, off)
        off += 24
        dims = list(dims6[:ndim])
        (ns,) = struct.unpack_from("<I", raw, off)
        off += 4
        if ns:
            scales = list(struct.unpack_from(f"<{ns}f", raw, off))
            off += 4 * ns
            zps = list(struct.unpack_from(f"<{ns}i", raw, off))
            off += 4 * ns
        else:
            scales = []
            zps = []
        (data_len,) = struct.unpack_from("<I", raw, off)
        off += 4
        data = raw[off : off + data_len]
        if len(data) != data_len:
            raise ValueError(f"Truncated tensor data for {name}")
        off += data_len
        if attr == ATTR_INPUT:
            seen_in += 1
        elif attr == ATTR_OUTPUT:
            seen_out += 1
        tensors.append(
            {
                "id": tid,
                "name": name,
                "attr": attr,
                "dtype": dtype,
                "qtype": qtype,
                "channel_dim": channel_dim,
                "dims": dims,
                "scales": scales,
                "zps": zps,
                "data": data,
            }
        )

    if seen_in != num_inputs or seen_out != num_outputs:
        raise ValueError(
            f"TVX1 I/O count mismatch: header=({num_inputs},{num_outputs}), parsed=({seen_in},{seen_out})"
        )

    ops: list[dict[str, Any]] = []
    for _ in range(num_ops):
        op_type, n_in = struct.unpack_from("<II", raw, off)
        off += 8
        in_ids = list(struct.unpack_from(f"<{n_in}I", raw, off)) if n_in else []
        off += 4 * n_in
        (n_out,) = struct.unpack_from("<I", raw, off)
        off += 4
        out_ids = list(struct.unpack_from(f"<{n_out}I", raw, off)) if n_out else []
        off += 4 * n_out
        (n_params,) = struct.unpack_from("<I", raw, off)
        off += 4
        params = list(struct.unpack_from(f"<{n_params}i", raw, off)) if n_params else []
        off += 4 * n_params
        ops.append({"op_type": op_type, "in_ids": in_ids, "out_ids": out_ids, "params": params})

    if off != len(raw):
        raise ValueError(f"Trailing bytes in TVX1 buffer: parsed={off} != total={len(raw)}")

    return WildlifeDagBuilder(
        network_name=network_name,
        tensors=tensors,
        ops=ops,
        num_inputs=num_inputs,
        num_outputs=num_outputs,
    )


def _fx24_params_np(mult: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute VIP9000NANODI 24-bit fixed-point (mantissa_i64, scale_pow_f64) matching `_vivante_requant_fx24`."""
    m = np.asarray(mult, dtype=np.float64)
    e = np.floor(np.log2(np.maximum(m, 1e-30)))
    shift = np.clip(23.0 - e, 0.0, 40.0)
    scale_pow = np.power(2.0, shift)
    mantissa = np.rint(m * scale_pow).astype(np.int64)
    return mantissa, scale_pow


def _vivante_requant_fx24(acc: np.ndarray, mult: np.ndarray, out_zp: float) -> np.ndarray:
    """Exact VIP9000NANODI 24-bit fixed-point multiplier requantization (0 LSB verified on 20-layer U-Net)."""
    mantissa, scale_pow = _fx24_params_np(mult)
    return np.rint((acc.astype(np.int64) * mantissa) / scale_pow) + np.float64(out_zp)


def _torch_dtype_for_tvx1(code: int) -> torch.dtype:
    if code == DTYPE_UINT8:
        return torch.uint8
    if code == DTYPE_INT8:
        return torch.int8
    if code == DTYPE_INT32:
        return torch.int32
    if code == DTYPE_FP32:
        return torch.float32
    raise ValueError(f"Unsupported TVX1 dtype code: {code}")


class CudaTvx1Runner:
    """Bit-exact batched PyTorch GPU/CPU executor for TVX1 DAGs (opcodes 1..13, QTYPE_ASYMM & QTYPE_PER_CH).

    Uses float64 integer-exact accumulation for Conv2d/DeConv2d and Vivante 24-bit fixed-point
    multiplier requantization (`_fx24_params_np`), matching `simulate_tvx1_wildlife_reference`
    at 0 LSB while executing hundreds of frames per second on CUDA GPUs.
    """

    def __init__(
        self,
        dag: WildlifeDagBuilder | Path | str | bytes | bytearray | memoryview,
        *,
        device: str | torch.device = "cuda:0",
    ):
        self.dag = dag if isinstance(dag, WildlifeDagBuilder) else load_tvx1_dag(dag)
        self.device = torch.device(device)
        self.tensors = self.dag.tensors
        self.input_ids: list[int] = [t["id"] for t in self.tensors if t["attr"] == ATTR_INPUT]
        self.output_ids: list[int] = [t["id"] for t in self.tensors if t["attr"] == ATTR_OUTPUT]
        self._consts: dict[int, torch.Tensor] = {}
        self._op_cache: list[dict[str, Any]] = []
        self._prepare()

    def _make_q_views(self, t: dict[str, Any], ndim: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if t["qtype"] == QTYPE_NONE or not t["scales"]:
            return None, None
        if t["qtype"] == QTYPE_ASYMM:
            sc = torch.tensor(float(np.float32(t["scales"][0])), dtype=torch.float32, device=self.device)
            zp = torch.tensor(float(np.float32(t["zps"][0])), dtype=torch.float32, device=self.device)
            return sc, zp
        if t["qtype"] == QTYPE_PER_CH:
            axis_py = (len(t["dims"]) - 1) - t["channel_dim"]
            bshape = [1] * ndim
            bshape[axis_py] = len(t["scales"])
            sc = torch.tensor(np.asarray(t["scales"], dtype=np.float32).reshape(bshape), device=self.device)
            zp = torch.tensor(np.asarray(t["zps"], dtype=np.float32).reshape(bshape), device=self.device)
            return sc, zp
        raise ValueError(f"Unsupported qtype={t['qtype']}")

    def _prepare(self) -> None:
        raw_consts_np: dict[int, np.ndarray] = {}
        for t in self.tensors:
            if t["attr"] != ATTR_CONSTANT:
                continue
            tid = t["id"]
            py_shape = tuple(reversed(t["dims"]))
            if t["dtype"] == DTYPE_UINT8:
                arr = np.frombuffer(t["data"], dtype=np.uint8).reshape(py_shape).copy()
            elif t["dtype"] == DTYPE_INT8:
                arr = np.frombuffer(t["data"], dtype=np.int8).reshape(py_shape).copy()
            elif t["dtype"] == DTYPE_INT32:
                arr = np.frombuffer(t["data"], dtype=np.int32).reshape(py_shape).copy()
            elif t["dtype"] == DTYPE_FP32:
                arr = np.frombuffer(t["data"], dtype=np.float32).reshape(py_shape).copy()
            else:
                raise ValueError(f"Unsupported constant dtype={t['dtype']} for {t['name']}")
            raw_consts_np[tid] = arr
            self._consts[tid] = torch.from_numpy(arr).to(device=self.device)

        for op in self.dag.ops:
            ot = op["op_type"]
            entry: dict[str, Any] = {"op_type": ot, "in_ids": op["in_ids"], "out_id": op["out_ids"][0]}
            out_t = self.tensors[entry["out_id"]]
            entry["out_dtype_code"] = out_t["dtype"]
            entry["out_sc_f64"] = float(np.float32(out_t["scales"][0])) if out_t["scales"] else 1.0
            entry["out_zp_f64"] = float(np.float32(out_t["zps"][0])) if out_t["zps"] else 0.0

            if ot == OP_CONV2D:
                in_id, w_id = op["in_ids"][0], op["in_ids"][1]
                b_id = op["in_ids"][2] if len(op["in_ids"]) > 2 else None
                _oc, kw, kh, sw, sh, pl, pr, pt, pb, dw, dh, _mult = op["params"]
                in_t, w_t = self.tensors[in_id], self.tensors[w_id]
                w_arr = raw_consts_np[w_id].astype(np.int32)
                if w_t["qtype"] == QTYPE_PER_CH:
                    w_zp = np.asarray(w_t["zps"], dtype=np.int32)[:, None, None, None]
                    w_scales = np.asarray(w_t["scales"], dtype=np.float64)
                else:
                    w_zp = np.int32(w_t["zps"][0])
                    w_scales = np.full((w_arr.shape[0],), float(w_t["scales"][0]), dtype=np.float64)
                w_centered = (w_arr - w_zp).astype(np.float64)
                b_arr = (
                    raw_consts_np[b_id].astype(np.float64)
                    if b_id is not None
                    else np.zeros((w_arr.shape[0],), dtype=np.float64)
                )
                mult = (np.float64(in_t["scales"][0]) * w_scales / np.float64(out_t["scales"][0]))[None, :, None]
                mant_i64, spow_f64 = _fx24_params_np(mult)
                entry.update(
                    {
                        "in_zp": int(in_t["zps"][0]),
                        "w_f64": torch.from_numpy(w_centered).to(device=self.device, dtype=torch.float64),
                        "b_f64": torch.from_numpy(b_arr).to(device=self.device, dtype=torch.float64),
                        "mant_i64": torch.from_numpy(mant_i64).to(device=self.device, dtype=torch.int64),
                        "spow_f64": torch.from_numpy(spow_f64).to(device=self.device, dtype=torch.float64),
                        "out_zp_raw": float(out_t["zps"][0]),
                        "stride": (int(sh), int(sw)),
                        "dilation": (int(dh), int(dw)),
                        "pad": (int(pl), int(pr), int(pt), int(pb)),
                    }
                )
            elif ot == OP_DECONV2D:
                in_id, w_id = op["in_ids"][0], op["in_ids"][1]
                b_id = op["in_ids"][2] if len(op["in_ids"]) > 2 else None
                oc, _kw, _kh, sw, sh, pl, pr, pt, pb, opw, oph, _grp = op["params"]
                in_t, w_t = self.tensors[in_id], self.tensors[w_id]
                w_arr = raw_consts_np[w_id].astype(np.int32)
                if w_t["qtype"] == QTYPE_PER_CH:
                    w_zp = np.asarray(w_t["zps"], dtype=np.int32)[None, :, None, None]
                    w_scales = np.asarray(w_t["scales"], dtype=np.float64)
                else:
                    w_zp = np.int32(w_t["zps"][0])
                    w_scales = np.full((oc,), float(w_t["scales"][0]), dtype=np.float64)
                w_centered = (w_arr - w_zp).astype(np.float64)
                b_arr = (
                    raw_consts_np[b_id].astype(np.float64)
                    if b_id is not None
                    else np.zeros((oc,), dtype=np.float64)
                )
                mult = (np.float64(in_t["scales"][0]) * w_scales / np.float64(out_t["scales"][0]))[None, :, None, None]
                mant_i64, spow_f64 = _fx24_params_np(mult)
                entry.update(
                    {
                        "in_zp": int(in_t["zps"][0]),
                        "w_f64": torch.from_numpy(w_centered).to(device=self.device, dtype=torch.float64),
                        "b_f64": torch.from_numpy(b_arr).to(device=self.device, dtype=torch.float64).view(1, oc, 1, 1),
                        "mant_i64": torch.from_numpy(mant_i64).to(device=self.device, dtype=torch.int64),
                        "spow_f64": torch.from_numpy(spow_f64).to(device=self.device, dtype=torch.float64),
                        "out_zp_raw": float(out_t["zps"][0]),
                        "stride": (int(sh), int(sw)),
                        "out_pad": (int(oph), int(opw)),
                        "crop": (int(pl), int(pr), int(pt), int(pb)),
                    }
                )
            elif ot in (OP_RELU, OP_RELU6, OP_SIGMOID):
                in_t = self.tensors[op["in_ids"][0]]
                sc, zp = self._make_q_views(in_t, len(in_t["dims"]))
                entry.update({"in_sc": sc, "in_zp": zp})
            elif ot == OP_MAXPOOL2D:
                kw, kh, sw, sh, pl, pr, pt, pb, _rt = op["params"]
                entry.update(
                    {
                        "ksize": (int(kh), int(kw)),
                        "stride": (int(sh), int(sw)),
                        "pad": (int(pl), int(pr), int(pt), int(pb)),
                    }
                )
            elif ot == OP_AVGPOOL2D:
                in_t = self.tensors[op["in_ids"][0]]
                sc, zp = self._make_q_views(in_t, len(in_t["dims"]))
                kw, kh, sw, sh, pl, pr, pt, pb, _rt = op["params"]
                entry.update(
                    {
                        "in_sc": sc,
                        "in_zp": zp,
                        "ksize": (int(kh), int(kw)),
                        "stride": (int(sh), int(sw)),
                        "pad": (int(pl), int(pr), int(pt), int(pb)),
                        "area": int(kh * kw),
                    }
                )
            elif ot == OP_CONCAT:
                axis_whcn = int(op["params"][0])
                axis_py = (len(out_t["dims"]) - 1) - axis_whcn
                in_q = [self._make_q_views(self.tensors[iid], len(self.tensors[iid]["dims"])) for iid in op["in_ids"]]
                entry.update({"axis_py": axis_py, "in_q": in_q})
            elif ot == OP_SOFTMAX:
                in_t = self.tensors[op["in_ids"][0]]
                sc, zp = self._make_q_views(in_t, len(in_t["dims"]))
                beta = float(i32_bits_to_float32(op["params"][0]))
                axis_whcn = int(op["params"][1])
                axis_py = (len(in_t["dims"]) - 1) - axis_whcn
                entry.update({"in_sc": sc, "in_zp": zp, "beta": beta, "axis_py": axis_py})
            elif ot == OP_RESHAPE:
                in_t = self.tensors[op["in_ids"][0]]
                sc, zp = self._make_q_views(in_t, len(in_t["dims"]))
                py_shape = tuple(reversed(op["params"]))
                same_q = (
                    in_t["scales"] == out_t["scales"]
                    and in_t["zps"] == out_t["zps"]
                    and in_t["dtype"] == out_t["dtype"]
                )
                entry.update({"in_sc": sc, "in_zp": zp, "py_shape": py_shape, "same_q": same_q})
            elif ot == OP_TRANSPOSE:
                in_t = self.tensors[op["in_ids"][0]]
                sc, zp = self._make_q_views(in_t, len(in_t["dims"]))
                perm_whcn = op["params"]
                ndim = len(perm_whcn)
                perm_py = tuple(ndim - 1 - perm_whcn[ndim - 1 - i] for i in range(ndim))
                same_q = (
                    in_t["scales"] == out_t["scales"]
                    and in_t["zps"] == out_t["zps"]
                    and in_t["dtype"] == out_t["dtype"]
                )
                entry.update({"in_sc": sc, "in_zp": zp, "perm_py": perm_py, "same_q": same_q})
            elif ot == OP_ADD:
                a_t, b_t = self.tensors[op["in_ids"][0]], self.tensors[op["in_ids"][1]]
                a_sc, a_zp = self._make_q_views(a_t, len(a_t["dims"]))
                b_sc, b_zp = self._make_q_views(b_t, len(b_t["dims"]))
                entry.update({"a_sc": a_sc, "a_zp": a_zp, "b_sc": b_sc, "b_zp": b_zp})
            elif ot == OP_FULLY_CONNECTED:
                in_id, w_id = op["in_ids"][0], op["in_ids"][1]
                b_id = op["in_ids"][2] if len(op["in_ids"]) > 2 else None
                in_t, w_t = self.tensors[in_id], self.tensors[w_id]
                sc, zp = self._make_q_views(in_t, len(in_t["dims"]))
                w_sc, w_zp = self._make_q_views(w_t, len(w_t["dims"]))
                w_f = self._dequant_torch(self._consts[w_id], w_sc, w_zp)
                b_f = None
                if b_id is not None:
                    b_t = self.tensors[b_id]
                    b_sc, b_zp = self._make_q_views(b_t, len(b_t["dims"]))
                    b_f = self._dequant_torch(self._consts[b_id], b_sc, b_zp).reshape(1, -1)
                axis_whcn = int(op["params"][0])
                axis_py = (len(in_t["dims"]) - 1) - axis_whcn
                out_py = tuple(reversed(out_t["dims"]))
                entry.update(
                    {
                        "in_sc": sc,
                        "in_zp": zp,
                        "w_t_f32": w_f.t().contiguous(),
                        "b_f32": b_f,
                        "axis_py": axis_py,
                        "out_py": out_py,
                    }
                )
            else:
                raise ValueError(f"Unsupported op_type in CudaTvx1Runner: {ot}")
            self._op_cache.append(entry)

    @staticmethod
    def _dequant_torch(x: torch.Tensor, sc: torch.Tensor | None, zp: torch.Tensor | None) -> torch.Tensor:
        xf = x.to(torch.float32)
        if sc is None or zp is None:
            return xf
        return (xf - zp) * sc

    @staticmethod
    def _requant_torch(x_f32: torch.Tensor, sc_f64: float, zp_f64: float, dtype_code: int) -> torch.Tensor:
        rq = torch.round(x_f32.to(torch.float64) / sc_f64) + zp_f64
        if dtype_code == DTYPE_INT8:
            return torch.clamp(rq, -128.0, 127.0).to(torch.int8)
        return torch.clamp(rq, 0.0, 255.0).to(torch.uint8)

    @staticmethod
    def _requant_fx24_torch(
        acc_i64: torch.Tensor,
        mant_i64: torch.Tensor,
        spow_f64: torch.Tensor,
        out_zp_raw: float,
        dtype_code: int,
    ) -> torch.Tensor:
        rq = torch.round((acc_i64 * mant_i64).to(torch.float64) / spow_f64) + out_zp_raw
        if dtype_code == DTYPE_INT8:
            return torch.clamp(rq, -128.0, 127.0).to(torch.int8)
        return torch.clamp(rq, 0.0, 255.0).to(torch.uint8)

    def _normalize_inputs(
        self, inputs: list[np.ndarray | torch.Tensor] | tuple[np.ndarray | torch.Tensor, ...] | np.ndarray | torch.Tensor
    ) -> list[torch.Tensor]:
        n_in = len(self.input_ids)
        if isinstance(inputs, (np.ndarray, torch.Tensor)):
            if n_in != 1:
                raise ValueError(f"DAG expects {n_in} inputs, got a single tensor")
            items: list[np.ndarray | torch.Tensor] = [inputs]
        else:
            seq = list(inputs)
            if n_in == 1 and len(seq) >= 1:
                spec_py = tuple(reversed(self.tensors[self.input_ids[0]]["dims"]))
                if all(isinstance(a, (np.ndarray, torch.Tensor)) for a in seq):
                    if all(a.ndim == len(spec_py) - 1 for a in seq):
                        stacked = (
                            torch.stack([a for a in seq], dim=0)
                            if isinstance(seq[0], torch.Tensor)
                            else np.stack([np.asarray(a) for a in seq], axis=0)
                        )
                        items = [stacked]
                    elif len(seq) > 1 and all(tuple(a.shape) == spec_py for a in seq):
                        stacked = (
                            torch.cat([a for a in seq], dim=0)
                            if isinstance(seq[0], torch.Tensor)
                            else np.concatenate([np.asarray(a) for a in seq], axis=0)
                        )
                        items = [stacked]
                    else:
                        items = seq
                else:
                    items = seq
            else:
                items = seq

        if len(items) != n_in:
            raise ValueError(f"DAG expects {n_in} inputs, got {len(items)}")

        out: list[torch.Tensor] = []
        batch_size: int | None = None
        for tid, arr in zip(self.input_ids, items):
            t = self.tensors[tid]
            spec_py = tuple(reversed(t["dims"]))
            target_dt = _torch_dtype_for_tvx1(t["dtype"])
            if isinstance(arr, torch.Tensor):
                ten = arr.to(dtype=target_dt)
            else:
                ten = torch.from_numpy(np.ascontiguousarray(arr)).to(dtype=target_dt)
            if ten.ndim == len(spec_py) - 1:
                ten = ten.unsqueeze(0)
            if tuple(ten.shape[1:]) != spec_py[1:]:
                raise ValueError(
                    f"Input tensor {t['name']} spatial shape mismatch: got {tuple(ten.shape)}, expected (B, {spec_py[1:]})"
                )
            cur_b = int(ten.shape[0])
            if batch_size is None:
                batch_size = cur_b
            elif batch_size != cur_b:
                raise ValueError(f"Mismatched batch sizes across inputs: {batch_size} vs {cur_b}")
            out.append(ten)
        return out

    def _run_chunk(self, chunk_inputs: list[torch.Tensor]) -> list[torch.Tensor]:
        t_data: dict[int, torch.Tensor] = dict(self._consts)
        batch_n = int(chunk_inputs[0].shape[0])
        for tid, ten in zip(self.input_ids, chunk_inputs):
            t_data[tid] = ten.to(device=self.device, non_blocking=False)

        for e in self._op_cache:
            ot = e["op_type"]
            out_id = e["out_id"]
            if ot == OP_CONV2D:
                x = (t_data[e["in_ids"][0]].to(torch.int32) - e["in_zp"]).to(torch.float64)
                pl, pr, pt, pb = e["pad"]
                if pl or pr or pt or pb:
                    x = F.pad(x, (pl, pr, pt, pb), mode="constant", value=0.0)
                acc_f = F.conv2d(x, e["w_f64"], e["b_f64"], stride=e["stride"], padding=0, dilation=e["dilation"])
                acc_i64 = torch.round(acc_f).to(torch.int64)
                n, oc, ho, wo = acc_i64.shape
                acc_flat = acc_i64.reshape(n, oc, ho * wo)
                q = self._requant_fx24_torch(acc_flat, e["mant_i64"], e["spow_f64"], e["out_zp_raw"], e["out_dtype_code"])
                t_data[out_id] = q.reshape(n, oc, ho, wo)
            elif ot == OP_DECONV2D:
                x = (t_data[e["in_ids"][0]].to(torch.int32) - e["in_zp"]).to(torch.float64)
                acc_f = F.conv_transpose2d(
                    x, e["w_f64"], bias=None, stride=e["stride"], padding=0, output_padding=e["out_pad"]
                )
                pl, pr, pt, pb = e["crop"]
                if pt or pb or pl or pr:
                    _, _, ho_f, wo_f = acc_f.shape
                    acc_f = acc_f[:, :, pt : ho_f - pb, pl : wo_f - pr]
                acc_i64 = torch.round(acc_f + e["b_f64"]).to(torch.int64)
                t_data[out_id] = self._requant_fx24_torch(
                    acc_i64, e["mant_i64"], e["spow_f64"], e["out_zp_raw"], e["out_dtype_code"]
                )
            elif ot == OP_RELU:
                x_f = self._dequant_torch(t_data[e["in_ids"][0]], e["in_sc"], e["in_zp"])
                t_data[out_id] = self._requant_torch(torch.clamp(x_f, min=0.0), e["out_sc_f64"], e["out_zp_f64"], e["out_dtype_code"])
            elif ot == OP_RELU6:
                x_f = self._dequant_torch(t_data[e["in_ids"][0]], e["in_sc"], e["in_zp"])
                t_data[out_id] = self._requant_torch(torch.clamp(x_f, min=0.0, max=6.0), e["out_sc_f64"], e["out_zp_f64"], e["out_dtype_code"])
            elif ot == OP_MAXPOOL2D:
                x = t_data[e["in_ids"][0]]
                pad_val = -128.0 if x.dtype == torch.int8 else 0.0
                xp = x.to(torch.float32)
                pl, pr, pt, pb = e["pad"]
                if pl or pr or pt or pb:
                    xp = F.pad(xp, (pl, pr, pt, pb), mode="constant", value=pad_val)
                y = F.max_pool2d(xp, kernel_size=e["ksize"], stride=e["stride"])
                t_data[out_id] = y.to(x.dtype)
            elif ot == OP_AVGPOOL2D:
                x_f = self._dequant_torch(t_data[e["in_ids"][0]], e["in_sc"], e["in_zp"])
                pl, pr, pt, pb = e["pad"]
                if pl or pr or pt or pb:
                    x_f = F.pad(x_f, (pl, pr, pt, pb), mode="constant", value=0.0)
                y_f = F.avg_pool2d(x_f, kernel_size=e["ksize"], stride=e["stride"], divisor_override=e["area"])
                t_data[out_id] = self._requant_torch(y_f, e["out_sc_f64"], e["out_zp_f64"], e["out_dtype_code"])
            elif ot == OP_CONCAT:
                parts = [
                    self._dequant_torch(t_data[iid], sc, zp)
                    for iid, (sc, zp) in zip(e["in_ids"], e["in_q"])
                ]
                cat_f = torch.cat(parts, dim=e["axis_py"])
                t_data[out_id] = self._requant_torch(cat_f, e["out_sc_f64"], e["out_zp_f64"], e["out_dtype_code"])
            elif ot == OP_SIGMOID:
                x_f = self._dequant_torch(t_data[e["in_ids"][0]], e["in_sc"], e["in_zp"]).to(torch.float64)
                sig = (1.0 / (1.0 + torch.exp(-torch.clamp(x_f, -60.0, 60.0)))).to(torch.float32)
                t_data[out_id] = self._requant_torch(sig, e["out_sc_f64"], e["out_zp_f64"], e["out_dtype_code"])
            elif ot == OP_SOFTMAX:
                x_f = self._dequant_torch(t_data[e["in_ids"][0]], e["in_sc"], e["in_zp"]).to(torch.float64)
                x_max = torch.amax(x_f, dim=e["axis_py"], keepdim=True)
                ex = torch.exp(e["beta"] * (x_f - x_max))
                sm = (ex / torch.sum(ex, dim=e["axis_py"], keepdim=True)).to(torch.float32)
                t_data[out_id] = self._requant_torch(sm, e["out_sc_f64"], e["out_zp_f64"], e["out_dtype_code"])
            elif ot == OP_RESHAPE:
                x = t_data[e["in_ids"][0]]
                tgt = (batch_n, *e["py_shape"][1:])
                if e["same_q"]:
                    t_data[out_id] = x.contiguous().reshape(tgt)
                else:
                    x_f = self._dequant_torch(x, e["in_sc"], e["in_zp"]).contiguous().reshape(tgt)
                    t_data[out_id] = self._requant_torch(x_f, e["out_sc_f64"], e["out_zp_f64"], e["out_dtype_code"])
            elif ot == OP_TRANSPOSE:
                x = t_data[e["in_ids"][0]]
                tr = x.permute(e["perm_py"]).contiguous()
                if e["same_q"]:
                    t_data[out_id] = tr
                else:
                    x_f = self._dequant_torch(tr, e["in_sc"], e["in_zp"])
                    t_data[out_id] = self._requant_torch(x_f, e["out_sc_f64"], e["out_zp_f64"], e["out_dtype_code"])
            elif ot == OP_ADD:
                a_f = self._dequant_torch(t_data[e["in_ids"][0]], e["a_sc"], e["a_zp"])
                b_f = self._dequant_torch(t_data[e["in_ids"][1]], e["b_sc"], e["b_zp"])
                t_data[out_id] = self._requant_torch(a_f + b_f, e["out_sc_f64"], e["out_zp_f64"], e["out_dtype_code"])
            elif ot == OP_FULLY_CONNECTED:
                x_f = self._dequant_torch(t_data[e["in_ids"][0]], e["in_sc"], e["in_zp"])
                axis_py = e["axis_py"]
                inner = int(math.prod(x_f.shape[axis_py:]))
                x_2d = x_f.reshape(-1, inner)
                y_2d = x_2d @ e["w_t_f32"]
                if e["b_f32"] is not None:
                    y_2d = y_2d + e["b_f32"]
                out_py = (batch_n, *e["out_py"][1:]) if e["out_py"][0] == 1 else e["out_py"]
                t_data[out_id] = self._requant_torch(y_2d.reshape(out_py), e["out_sc_f64"], e["out_zp_f64"], e["out_dtype_code"])
            else:
                raise ValueError(f"Unsupported op_type in CudaTvx1Runner: {ot}")

        return [t_data[oid] for oid in self.output_ids]

    def run(
        self,
        inputs: list[np.ndarray | torch.Tensor] | tuple[np.ndarray | torch.Tensor, ...] | np.ndarray | torch.Tensor,
        *,
        batch_size: int = 64,
        return_torch: bool = False,
    ) -> list[np.ndarray] | list[torch.Tensor]:
        """Execute DAG across arbitrary batch size in chunks of `batch_size`."""
        norm_in = self._normalize_inputs(inputs)
        total_b = int(norm_in[0].shape[0])
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        out_chunks: list[list[torch.Tensor]] = [[] for _ in self.output_ids]
        with torch.inference_mode():
            for start in range(0, total_b, batch_size):
                end = min(start + batch_size, total_b)
                chunk = [t[start:end] for t in norm_in]
                res = self._run_chunk(chunk)
                for k, r in enumerate(res):
                    out_chunks[k].append(r if return_torch else r.cpu())

        merged = [torch.cat(cs, dim=0) for cs in out_chunks]
        if return_torch:
            return merged
        return [m.numpy() for m in merged]


def simulate_tvx1_wildlife_cuda(
    dag: WildlifeDagBuilder | Path | str | bytes | bytearray | memoryview,
    inputs: list[np.ndarray | torch.Tensor] | tuple[np.ndarray | torch.Tensor, ...] | np.ndarray | torch.Tensor,
    *,
    device: str | torch.device = "cuda:0",
    batch_size: int = 64,
    return_torch: bool = False,
) -> list[np.ndarray] | list[torch.Tensor]:
    """Convenience wrapper running `CudaTvx1Runner` once on `device`."""
    runner = CudaTvx1Runner(dag, device=device)
    return runner.run(inputs, batch_size=batch_size, return_torch=return_torch)


def simulate_tvx1_wildlife_reference(
    dag: WildlifeDagBuilder,
    inputs: list[np.ndarray],
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 64,
) -> list[np.ndarray]:
    """Reference executor for TVX1 opcodes 1..13 (QTYPE_ASYMM & QTYPE_PER_CH).

    Defaults to `device="cpu"` (pure-NumPy, 100% backward-compatible). Pass `device="cuda"` or
    `"cuda:0"` to delegate to `CudaTvx1Runner` for bit-exact batched GPU simulation.
    """
    if str(device) != "cpu":
        return simulate_tvx1_wildlife_cuda(dag, inputs, device=device, batch_size=batch_size, return_torch=False)  # type: ignore[return-value]
    tensors = dag.tensors
    t_data: dict[int, np.ndarray] = {}
    in_idx = 0

    for t in tensors:
        tid = t["id"]
        py_shape = tuple(reversed(t["dims"]))
        if t["attr"] == ATTR_INPUT:
            dt = np.int8 if t["dtype"] == DTYPE_INT8 else np.uint8
            t_data[tid] = np.ascontiguousarray(inputs[in_idx]).reshape(py_shape).astype(dt)
            in_idx += 1
        elif t["attr"] == ATTR_CONSTANT:
            if t["dtype"] == DTYPE_UINT8:
                arr = np.frombuffer(t["data"], dtype=np.uint8).reshape(py_shape)
            elif t["dtype"] == DTYPE_INT8:
                arr = np.frombuffer(t["data"], dtype=np.int8).reshape(py_shape)
            elif t["dtype"] == DTYPE_INT32:
                arr = np.frombuffer(t["data"], dtype=np.int32).reshape(py_shape)
            elif t["dtype"] == DTYPE_FP32:
                arr = np.frombuffer(t["data"], dtype=np.float32).reshape(py_shape)
            else:
                raise ValueError(f"Unsupported constant dtype={t['dtype']} for {t['name']}")
            t_data[tid] = arr

    for op in dag.ops:
        ot = op["op_type"]
        if ot == OP_CONV2D:
            in_id, w_id, b_id = op["in_ids"][0], op["in_ids"][1], (op["in_ids"][2] if len(op["in_ids"]) > 2 else None)
            out_id = op["out_ids"][0]
            _oc, kw, kh, sw, sh, pl, pr, pt, pb, dw, dh, _mult = op["params"]
            in_t, w_t, out_t = tensors[in_id], tensors[w_id], tensors[out_id]
            in_zp = np.int32(in_t["zps"][0])
            w_arr = t_data[w_id].astype(np.int32)
            if w_t["qtype"] == QTYPE_PER_CH:
                w_zp = np.asarray(w_t["zps"], dtype=np.int32)[:, None, None, None]
                w_scales = np.asarray(w_t["scales"], dtype=np.float64)
            else:
                w_zp = np.int32(w_t["zps"][0])
                w_scales = np.full((w_arr.shape[0],), float(w_t["scales"][0]), dtype=np.float64)
            x = t_data[in_id].astype(np.int32) - in_zp
            w = w_arr - w_zp
            b = t_data[b_id].astype(np.int32) if b_id is not None else np.zeros((w.shape[0],), dtype=np.int32)

            xp = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)), mode="constant", constant_values=0)
            n, ic, hp, wp = xp.shape
            oc = w.shape[0]
            kh_eff = (kh - 1) * dh + 1
            kw_eff = (kw - 1) * dw + 1
            ho = (hp - kh_eff) // sh + 1
            wo = (wp - kw_eff) // sw + 1
            cols = np.empty((n, ic * kh * kw, ho * wo), dtype=np.int32)
            col_i = 0
            for c_i in range(ic):
                for ky in range(kh):
                    for kx in range(kw):
                        ys = ky * dh
                        xs = kx * dw
                        cols[:, col_i, :] = xp[:, c_i, ys : ys + ho * sh : sh, xs : xs + wo * sw : sw].reshape(n, ho * wo)
                        col_i += 1
            wm = w.reshape(oc, ic * kh * kw)
            acc = np.matmul(wm[None, :, :], cols) + b[None, :, None]
            mult = (np.float64(in_t["scales"][0]) * w_scales / np.float64(out_t["scales"][0]))[None, :, None]
            rq = _vivante_requant_fx24(acc, mult, float(out_t["zps"][0]))
            if out_t["dtype"] == DTYPE_INT8:
                t_data[out_id] = np.clip(rq, -128, 127).astype(np.int8).reshape(n, oc, ho, wo)
            else:
                t_data[out_id] = np.clip(rq, 0, 255).astype(np.uint8).reshape(n, oc, ho, wo)
        elif ot == OP_RELU:
            in_id, out_id = op["in_ids"][0], op["out_ids"][0]
            in_f = _dequant_tensor(t_data[in_id], tensors[in_id])
            t_data[out_id] = _requant_tensor(np.maximum(in_f, 0.0), tensors[out_id])
        elif ot == OP_RELU6:
            in_id, out_id = op["in_ids"][0], op["out_ids"][0]
            in_f = _dequant_tensor(t_data[in_id], tensors[in_id])
            t_data[out_id] = _requant_tensor(np.clip(in_f, 0.0, 6.0), tensors[out_id])
        elif ot == OP_MAXPOOL2D:
            in_id, out_id = op["in_ids"][0], op["out_ids"][0]
            kw, kh, sw, sh, pl, pr, pt, pb, _rt = op["params"]
            x = t_data[in_id]
            pad_val = -128 if x.dtype == np.int8 else 0
            xp = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)), mode="constant", constant_values=pad_val)
            n, c, hp, wp = xp.shape
            ho = (hp - kh) // sh + 1
            wo = (wp - kw) // sw + 1
            out = np.full((n, c, ho, wo), pad_val, dtype=x.dtype)
            for ky in range(kh):
                for kx in range(kw):
                    out = np.maximum(out, xp[:, :, ky : ky + ho * sh : sh, kx : kx + wo * sw : sw])
            t_data[out_id] = out
        elif ot == OP_AVGPOOL2D:
            in_id, out_id = op["in_ids"][0], op["out_ids"][0]
            kw, kh, sw, sh, pl, pr, pt, pb, _rt = op["params"]
            x_f = _dequant_tensor(t_data[in_id], tensors[in_id])
            xp = np.pad(x_f, ((0, 0), (0, 0), (pt, pb), (pl, pr)), mode="constant", constant_values=0.0)
            n, c, hp, wp = xp.shape
            ho = (hp - kh) // sh + 1
            wo = (wp - kw) // sw + 1
            acc = np.zeros((n, c, ho, wo), dtype=np.float32)
            for ky in range(kh):
                for kx in range(kw):
                    acc += xp[:, :, ky : ky + ho * sh : sh, kx : kx + wo * sw : sw]
            t_data[out_id] = _requant_tensor(acc / float(kh * kw), tensors[out_id])
        elif ot == OP_CONCAT:
            out_id = op["out_ids"][0]
            out_t = tensors[out_id]
            axis_whcn = op["params"][0]
            axis_py = (len(out_t["dims"]) - 1) - axis_whcn
            parts = [_dequant_tensor(t_data[iid], tensors[iid]) for iid in op["in_ids"]]
            t_data[out_id] = _requant_tensor(np.concatenate(parts, axis=axis_py), out_t)
        elif ot == OP_DECONV2D:
            in_id, w_id, b_id = op["in_ids"][0], op["in_ids"][1], (op["in_ids"][2] if len(op["in_ids"]) > 2 else None)
            out_id = op["out_ids"][0]
            oc, kw, kh, sw, sh, pl, pr, pt, pb, opw, oph, _grp = op["params"]
            in_t, w_t, out_t = tensors[in_id], tensors[w_id], tensors[out_id]
            w_arr = t_data[w_id].astype(np.int32)
            if w_t["qtype"] == QTYPE_PER_CH:
                w_zp = np.asarray(w_t["zps"], dtype=np.int32)[None, :, None, None]
                w_scales = np.asarray(w_t["scales"], dtype=np.float64)
            else:
                w_zp = np.int32(w_t["zps"][0])
                w_scales = np.full((oc,), float(w_t["scales"][0]), dtype=np.float64)
            x = t_data[in_id].astype(np.int32) - np.int32(in_t["zps"][0])
            w = w_arr - w_zp
            b = t_data[b_id].astype(np.int32) if b_id is not None else np.zeros((oc,), dtype=np.int32)
            n, _ic, hi, wi = x.shape
            ho_full = (hi - 1) * sh + kh + oph
            wo_full = (wi - 1) * sw + kw + opw
            acc = np.zeros((n, oc, ho_full, wo_full), dtype=np.int32)
            for ky in range(kh):
                for kx in range(kw):
                    wk = w[:, :, ky, kx]  # (ic, oc)
                    contrib = np.einsum("io,nihw->nohw", wk, x, optimize=True)
                    acc[:, :, ky : ky + hi * sh : sh, kx : kx + wi * sw : sw] += contrib
            if pt or pb or pl or pr:
                acc = acc[:, :, pt : ho_full - pb, pl : wo_full - pr]
            acc = acc + b[None, :, None, None]
            mult = (np.float64(in_t["scales"][0]) * w_scales / np.float64(out_t["scales"][0]))[None, :, None, None]
            rq = _vivante_requant_fx24(acc, mult, float(out_t["zps"][0]))
            if out_t["dtype"] == DTYPE_INT8:
                t_data[out_id] = np.clip(rq, -128, 127).astype(np.int8)
            else:
                t_data[out_id] = np.clip(rq, 0, 255).astype(np.uint8)
        elif ot == OP_SIGMOID:
            in_id, out_id = op["in_ids"][0], op["out_ids"][0]
            x_f = _dequant_tensor(t_data[in_id], tensors[in_id]).astype(np.float64)
            sig = 1.0 / (1.0 + np.exp(-np.clip(x_f, -60.0, 60.0)))
            t_data[out_id] = _requant_tensor(sig.astype(np.float32), tensors[out_id])
        elif ot == OP_SOFTMAX:
            in_id, out_id = op["in_ids"][0], op["out_ids"][0]
            beta = i32_bits_to_float32(op["params"][0])
            axis_whcn = int(op["params"][1])
            ndim = len(tensors[in_id]["dims"])
            axis_py = (ndim - 1) - axis_whcn
            x_f = _dequant_tensor(t_data[in_id], tensors[in_id]).astype(np.float64)
            x_max = np.max(x_f, axis=axis_py, keepdims=True)
            ex = np.exp(beta * (x_f - x_max))
            sm = ex / np.sum(ex, axis=axis_py, keepdims=True)
            t_data[out_id] = _requant_tensor(sm.astype(np.float32), tensors[out_id])
        elif ot == OP_RESHAPE:
            in_id, out_id = op["in_ids"][0], op["out_ids"][0]
            out_t = tensors[out_id]
            py_shape = tuple(reversed(op["params"]))
            in_t = tensors[in_id]
            if in_t["scales"] == out_t["scales"] and in_t["zps"] == out_t["zps"] and in_t["dtype"] == out_t["dtype"]:
                t_data[out_id] = np.ascontiguousarray(t_data[in_id]).reshape(py_shape)
            else:
                t_data[out_id] = _requant_tensor(
                    _dequant_tensor(t_data[in_id], in_t).reshape(py_shape),
                    out_t,
                )
        elif ot == OP_TRANSPOSE:
            in_id, out_id = op["in_ids"][0], op["out_ids"][0]
            perm_whcn = op["params"]
            ndim = len(perm_whcn)
            perm_py = tuple(ndim - 1 - perm_whcn[ndim - 1 - i] for i in range(ndim))
            in_t, out_t = tensors[in_id], tensors[out_id]
            tr = np.ascontiguousarray(np.transpose(t_data[in_id], perm_py))
            if in_t["scales"] == out_t["scales"] and in_t["zps"] == out_t["zps"] and in_t["dtype"] == out_t["dtype"]:
                t_data[out_id] = tr
            else:
                t_data[out_id] = _requant_tensor(_dequant_tensor(tr, in_t), out_t)
        elif ot == OP_ADD:
            a_id, b_id = op["in_ids"][0], op["in_ids"][1]
            out_id = op["out_ids"][0]
            a_f = _dequant_tensor(t_data[a_id], tensors[a_id])
            b_f = _dequant_tensor(t_data[b_id], tensors[b_id])
            t_data[out_id] = _requant_tensor(a_f + b_f, tensors[out_id])
        elif ot == OP_FULLY_CONNECTED:
            in_id, w_id = op["in_ids"][0], op["in_ids"][1]
            b_id = op["in_ids"][2] if len(op["in_ids"]) > 2 else None
            out_id = op["out_ids"][0]
            axis_whcn, _weights = op["params"]
            in_t, w_t, out_t = tensors[in_id], tensors[w_id], tensors[out_id]
            x_f = _dequant_tensor(t_data[in_id], in_t)
            w_f = _dequant_tensor(t_data[w_id], w_t)
            ndim = len(in_t["dims"])
            axis_py = (ndim - 1) - axis_whcn
            x_2d = x_f.reshape(-1, int(np.prod(x_f.shape[axis_py:])))
            y_2d = x_2d @ w_f.T
            if b_id is not None:
                b_f = _dequant_tensor(t_data[b_id], tensors[b_id])
                y_2d = y_2d + b_f.reshape(1, -1)
            out_py = tuple(reversed(out_t["dims"]))
            t_data[out_id] = _requant_tensor(y_2d.reshape(out_py), out_t)
        else:
            raise ValueError(f"Unsupported op_type in wildlife reference simulator: {ot}")

    return [t_data[t["id"]] for t in tensors if t["attr"] == ATTR_OUTPUT]


def _calibrate_aed_activations(
    model: FurNetWildAEDv5,
    calib_batches: list[torch.Tensor],
    *,
    use_mse: bool = True,
) -> tuple[dict[str, QParams], dict[str, dict[str, float]]]:
    """Collect activations for every exported tensor in FurNetWildAEDv5 and compute QParams."""
    model.eval()
    bufs: dict[str, list[np.ndarray]] = {}

    def rec(key: str, t: torch.Tensor) -> None:
        bufs.setdefault(key, []).append(t.detach().cpu().float().numpy())

    with torch.no_grad():
        for x in calib_batches:
            x_dev = x.to(device=next(model.parameters()).device)
            e1_1 = model.enc1_1(x_dev); rec("enc1_1", e1_1)
            e1_2 = model.enc1_2(e1_1); rec("enc1_2", e1_2)
            p1 = model.pool1(e1_2)

            e2_1 = model.enc2_1(p1); rec("enc2_1", e2_1)
            e2_2 = model.enc2_2(e2_1); rec("enc2_2", e2_2)
            p2 = model.pool2(e2_2)

            e3_1 = model.enc3_1(p2); rec("enc3_1", e3_1)
            e3_2 = model.enc3_2(e3_1); rec("enc3_2", e3_2)
            p3 = model.pool3(e3_2)

            e4_1 = model.enc4_1(p3); rec("enc4_1", e4_1)
            e4_2 = model.enc4_2(e4_1); rec("enc4_2", e4_2)
            p4 = model.pool4(e4_2)

            e5_1 = model.enc5_1(p4); rec("enc5_1", e5_1)
            p5 = model.pool5(e5_1)

            bot = model.bot(p5); rec("bot", bot)

            u5 = model.up5(bot); rec("up5", u5)
            c5 = torch.cat([u5, e5_1], dim=1); rec("cat5", c5)
            d5 = model.dec5(c5); rec("dec5", d5)

            u4 = model.up4(d5); rec("up4", u4)
            c4 = torch.cat([u4, e4_2], dim=1); rec("cat4", c4)
            d4 = model.dec4(c4); rec("dec4", d4)

            u3 = model.up3(d4); rec("up3", u3)
            c3 = torch.cat([u3, e3_2], dim=1); rec("cat3", c3)
            d3 = model.dec3(c3); rec("dec3", d3)

            # OUT[0] cls branch
            cls_gap = model.cls_pool(bot); rec("cls_pool", cls_gap)
            cls_f1 = model.cls_fc1(cls_gap); rec("cls_fc1", cls_f1)
            cls_f2 = model.cls_fc2(cls_f1); rec("cls_fc2", cls_f2)

            # OUT[1] hm branch
            hm_r = model.hm_refine(d3); rec("hm_refine", hm_r)

            # OUT[3] vis branch
            vp1 = model.vis_pool1(d3)
            vc1 = model.vis_conv1(vp1); rec("vis_conv1", vc1)
            vp2 = model.vis_pool2(vc1)
            vc2 = model.vis_conv2(vp2); rec("vis_conv2", vc2)
            vgap = model.vis_gap(vc2); rec("vis_gap", vgap)
            vf1 = model.vis_fc1(vgap); rec("vis_fc1", vf1)
            vf2 = model.vis_fc2(vf1); rec("vis_fc2", vf2)

    signed_keys = {"cls_fc2", "vis_fc2"}
    qps: dict[str, QParams] = {}
    stats: dict[str, dict[str, float]] = {}
    for k, arrs in bufs.items():
        merged = np.concatenate(arrs, axis=0)
        force_nonneg = k not in signed_keys
        if use_mse:
            qp, st = calc_u8_qparams_mse(merged, force_nonneg=force_nonneg)
        else:
            mn = 0.0 if force_nonneg else min(float(merged.min()), 0.0)
            mx = max(float(merged.max()), 0.0)
            qp = calc_u8_qparams(mn, mx, force_nonneg=force_nonneg)
            st = {"naive_mse": 0.0, "best_mse": 0.0, "naive_min": mn, "naive_max": mx, "best_min": mn, "best_max": mx}
        qps[k] = qp
        stats[k] = st
    return qps, stats


def build_aed_dag(
    model: FurNetWildAEDv5,
    calib_batches: list[torch.Tensor],
    *,
    slot_spec: SlotContract = SLOT07_SPEC,
    weight_qtype: str = "per_channel",
    deconv_weight_qtype: str = "auto_per_channel",
    per_ch_bias_qtype: int = QTYPE_PER_CH,
    use_mse_calib: bool = True,
) -> tuple[WildlifeDagBuilder, dict[str, dict[str, float]]]:
    """Fold QARepDBB/BN, strip training-only heads, calibrate activations, and emit Slot #07 TVX1 DAG.

    Guarantees terminal `ATTR_OUTPUT` tensors and ops are emitted in exact order `OUT[0], OUT[1], OUT[2], OUT[3]`.
    """
    model.eval()
    qps, calib_stats = _calibrate_aed_activations(model, calib_batches, use_mse=use_mse_calib)

    in_qp = QParams(scale=slot_spec.in_scale, zp=slot_spec.in_zp)
    out0_spec, out1_spec, out2_spec, out3_spec = slot_spec.out_tensors
    out0_qp = QParams(scale=out0_spec.scale, zp=out0_spec.zp)
    out1_qp = QParams(scale=out1_spec.scale, zp=out1_spec.zp)
    out2_qp = QParams(scale=out2_spec.scale, zp=out2_spec.zp)
    out3_qp = QParams(scale=out3_spec.scale, zp=out3_spec.zp)

    dag = WildlifeDagBuilder(
        network_name=slot_spec.network_name,
        default_weight_qtype=weight_qtype,
        deconv_weight_qtype=deconv_weight_qtype,
        per_ch_bias_qtype=per_ch_bias_qtype,
    )
    in_id = dag.add_tensor(
        slot_spec.in_name,
        ATTR_INPUT,
        DTYPE_UINT8,
        QTYPE_ASYMM,
        (slot_spec.in_w, slot_spec.in_h, 3, 1),
        scales=[in_qp.scale],
        zps=[in_qp.zp],
    )
    in_shape = (1, 3, slot_spec.in_h, slot_spec.in_w)

    def _conv(name: str, x_id: int, x_qp: QParams, x_sh: tuple[int, int, int, int], mod: nn.Module, *, pad: int = 1, has_relu: bool = True, out_qp_override: QParams | None = None):
        w, b = fold_conv_like(mod)
        o_qp = out_qp_override if out_qp_override is not None else qps[name]
        o_id, o_sh = dag.add_conv2d(name, x_id, x_qp, x_sh, w, b, o_qp, stride=1, pad=pad, has_relu=has_relu)
        return o_id, o_qp, o_sh

    # Encoder
    e1_1, e1_1_q, e1_1_s = _conv("enc1_1", in_id, in_qp, in_shape, model.enc1_1)
    e1_2, e1_2_q, e1_2_s = _conv("enc1_2", e1_1, e1_1_q, e1_1_s, model.enc1_2)
    p1, p1_s = dag.add_maxpool2d("pool1", e1_2, e1_2_q, e1_2_s, k=2, stride=2, pad=0)

    e2_1, e2_1_q, e2_1_s = _conv("enc2_1", p1, e1_2_q, p1_s, model.enc2_1)
    e2_2, e2_2_q, e2_2_s = _conv("enc2_2", e2_1, e2_1_q, e2_1_s, model.enc2_2)
    p2, p2_s = dag.add_maxpool2d("pool2", e2_2, e2_2_q, e2_2_s, k=2, stride=2, pad=0)

    e3_1, e3_1_q, e3_1_s = _conv("enc3_1", p2, e2_2_q, p2_s, model.enc3_1)
    e3_2, e3_2_q, e3_2_s = _conv("enc3_2", e3_1, e3_1_q, e3_1_s, model.enc3_2)
    p3, p3_s = dag.add_maxpool2d("pool3", e3_2, e3_2_q, e3_2_s, k=2, stride=2, pad=0)

    e4_1, e4_1_q, e4_1_s = _conv("enc4_1", p3, e3_2_q, p3_s, model.enc4_1)
    e4_2, e4_2_q, e4_2_s = _conv("enc4_2", e4_1, e4_1_q, e4_1_s, model.enc4_2)
    p4, p4_s = dag.add_maxpool2d("pool4", e4_2, e4_2_q, e4_2_s, k=2, stride=2, pad=0)

    e5_1, e5_1_q, e5_1_s = _conv("enc5_1", p4, e4_2_q, p4_s, model.enc5_1)
    p5, p5_s = dag.add_maxpool2d("pool5", e5_1, e5_1_q, e5_1_s, k=2, stride=2, pad=0)

    bot, bot_q, bot_s = _conv("bot", p5, e5_1_q, p5_s, model.bot)

    # 3-Deconv U-Net Decoder
    w_u5, b_u5 = model.up5.get_equivalent_kernel_bias()
    u5_q = qps["up5"]
    u5, u5_s = dag.add_deconv2d("up5", bot, bot_q, bot_s, w_u5, b_u5, u5_q, stride=2, pad=0, has_relu=model.up5.has_relu)
    c5_q = qps["cat5"]
    c5, c5_s = dag.add_concat("cat5", [u5, e5_1], c5_q, [u5_s, e5_1_s])
    d5, d5_q, d5_s = _conv("dec5", c5, c5_q, c5_s, model.dec5)

    w_u4, b_u4 = model.up4.get_equivalent_kernel_bias()
    u4_q = qps["up4"]
    u4, u4_s = dag.add_deconv2d("up4", d5, d5_q, d5_s, w_u4, b_u4, u4_q, stride=2, pad=0, has_relu=model.up4.has_relu)
    c4_q = qps["cat4"]
    c4, c4_s = dag.add_concat("cat4", [u4, e4_2], c4_q, [u4_s, e4_2_s])
    d4, d4_q, d4_s = _conv("dec4", c4, c4_q, c4_s, model.dec4)

    w_u3, b_u3 = model.up3.get_equivalent_kernel_bias()
    u3_q = qps["up3"]
    u3, u3_s = dag.add_deconv2d("up3", d4, d4_q, d4_s, w_u3, b_u3, u3_q, stride=2, pad=0, has_relu=model.up3.has_relu)
    c3_q = qps["cat3"]
    c3, c3_s = dag.add_concat("cat3", [u3, e3_2], c3_q, [u3_s, e3_2_s])
    d3, d3_q, d3_s = _conv("dec3", c3, c3_q, c3_s, model.dec3)

    # Pre-terminal body ops for all 4 heads (training-only dino_proj and fg_aux intentionally omitted!)
    cls_gap, cls_gap_s = dag.add_avgpool2d("cls_pool", bot, qps["cls_pool"], bot_s, k=4, stride=4, pad=0)
    cls_f1, cls_f1_q, cls_f1_s = _conv("cls_fc1", cls_gap, qps["cls_pool"], cls_gap_s, model.cls_fc1, pad=0, has_relu=True)
    cls_f2, cls_f2_q, _ = _conv("cls_fc2", cls_f1, cls_f1_q, cls_f1_s, model.cls_fc2, pad=0, has_relu=False)
    cls_r = dag.add_reshape("cls_reshape", cls_f2, cls_f2_q, out0_spec.dims_whcn)

    hm_r, hm_r_q, hm_r_s = _conv("hm_refine", d3, d3_q, d3_s, model.hm_refine, pad=1, has_relu=True)

    vp1, vp1_s = dag.add_maxpool2d("vis_pool1", d3, d3_q, d3_s, k=2, stride=2, pad=0)
    vc1, vc1_q, vc1_s = _conv("vis_conv1", vp1, d3_q, vp1_s, model.vis_conv1, pad=1, has_relu=True)
    vp2, vp2_s = dag.add_maxpool2d("vis_pool2", vc1, vc1_q, vc1_s, k=2, stride=2, pad=0)
    vc2, vc2_q, vc2_s = _conv("vis_conv2", vp2, vc1_q, vp2_s, model.vis_conv2, pad=1, has_relu=True)
    vgap, vgap_s = dag.add_avgpool2d("vis_gap", vc2, qps["vis_gap"], vc2_s, k=8, stride=8, pad=0)
    vf1, vf1_q, vf1_s = _conv("vis_fc1", vgap, qps["vis_gap"], vgap_s, model.vis_fc1, pad=0, has_relu=True)
    vf2, vf2_q, _ = _conv("vis_fc2", vf1, vf1_q, vf1_s, model.vis_fc2, pad=0, has_relu=False)
    vis_r = dag.add_reshape("vis_reshape", vf2, vf2_q, out3_spec.dims_whcn)

    # Emit the 4 terminal ATTR_OUTPUT tensors & ops in EXACT order: OUT[0], OUT[1], OUT[2], OUT[3]
    # OUT[0]: uid_95_out_0 ([3, 1], Softmax)
    dag.add_softmax(out0_spec.name, cls_r, out0_qp, out0_spec.dims_whcn, beta=1.0, axis=0, out_attr=ATTR_OUTPUT)

    # OUT[1]: uid_93_out_0 ([32, 32, 3, 1], 1x1 Conv + ReLU)
    w_hm, b_hm = fold_conv_like(model.hm_head)
    dag.add_conv2d(
        "hm_head",
        hm_r,
        hm_r_q,
        hm_r_s,
        w_hm,
        b_hm,
        out1_qp,
        stride=1,
        pad=0,
        has_relu=model.hm_head.has_relu,
        out_attr=ATTR_OUTPUT,
        out_name=out1_spec.name,
    )

    # OUT[2]: output[2] ([3, 1], zero stub 1x1 Conv w=0,b=0 -> Reshape)
    w_zero = np.zeros((3, model.c_bot, 1, 1), dtype=np.float32)
    b_zero = np.zeros((3,), dtype=np.float32)
    z_id, _ = dag.add_conv2d(
        "zero_stub",
        cls_gap,
        qps["cls_pool"],
        cls_gap_s,
        w_zero,
        b_zero,
        out2_qp,
        stride=1,
        pad=0,
        has_relu=False,
        weight_qtype="asymmetric",
    )
    dag.add_reshape(out2_spec.name, z_id, out2_qp, out2_spec.dims_whcn, out_attr=ATTR_OUTPUT)

    # OUT[3]: uid_94_out_0 ([3, 1], Sigmoid on signed linear logits)
    dag.add_sigmoid(out3_spec.name, vis_r, out3_qp, out3_spec.dims_whcn, out_attr=ATTR_OUTPUT)

    return dag, calib_stats


def export_aed_to_nbg(
    model: FurNetWildAEDv5,
    out_nb: Path | str,
    calib_batches: list[torch.Tensor],
    *,
    slot_spec: SlotContract = SLOT07_SPEC,
    save_dag: Path | str | None = None,
    weight_qtype: str = "per_channel",
    deconv_weight_qtype: str = "auto_per_channel",
    per_ch_bias_qtype: int = QTYPE_PER_CH,
    use_mse_calib: bool = True,
    validate: bool = True,
) -> tuple[WildlifeDagBuilder, dict[str, dict[str, float]], str]:
    dag, calib_stats = build_aed_dag(
        model,
        calib_batches,
        slot_spec=slot_spec,
        weight_qtype=weight_qtype,
        deconv_weight_qtype=deconv_weight_qtype,
        per_ch_bias_qtype=per_ch_bias_qtype,
        use_mse_calib=use_mse_calib,
    )
    dag_bytes = dag.serialize()
    out_nb = Path(out_nb).resolve()
    out_nb.parent.mkdir(parents=True, exist_ok=True)
    if save_dag is not None:
        dp = Path(save_dag).resolve()
        dp.parent.mkdir(parents=True, exist_ok=True)
        dp.write_bytes(dag_bytes)
        log = compile_dag(dp, out_nb, validate=validate)
    else:
        with tempfile.TemporaryDirectory() as td:
            dp = Path(td) / f"slot_{slot_spec.slot_id:02d}.tvx1"
            dp.write_bytes(dag_bytes)
            log = compile_dag(dp, out_nb, validate=validate)
    return dag, calib_stats, log
