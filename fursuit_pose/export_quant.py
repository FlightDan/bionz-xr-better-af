# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Static PTQ calibration, Conv+BN folding, TVX1 DAG serialization, and TIM-VX NBG export."""
from __future__ import annotations

import argparse
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from fursuit_pose.model import ConvBNReLU, DeconvBNReLU, FursuitPoseNet, RepBlock
from fursuit_pose.schema import SLOT_SPECS, SlotSpec
from fursuit_pose.timvx_bridge import compile_dag

# TVX1 tensor attribute / dtype / quant codes (must match native/pose_nbg_compiler.cpp)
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


@dataclass
class QParams:
    scale: float
    zp: int

    def quantize_u8(self, x: np.ndarray) -> np.ndarray:
        return np.clip(np.rint(x / np.float32(self.scale) + np.float32(self.zp)), 0, 255).astype(np.uint8)

    def dequantize(self, q: np.ndarray) -> np.ndarray:
        return (q.astype(np.float32) - np.float32(self.zp)) * np.float32(self.scale)


def calc_u8_qparams(min_val: float, max_val: float, *, force_nonneg: bool = False) -> QParams:
    if force_nonneg:
        min_val = 0.0
    else:
        min_val = min(float(min_val), 0.0)
    max_val = max(float(max_val), 0.0)
    if max_val - min_val < 1e-6:
        max_val = min_val + 1e-4
    scale = float(np.float32((max_val - min_val) / 255.0))
    zp = int(np.clip(round(-min_val / scale), 0, 255))
    return QParams(scale=scale, zp=zp)


def fold_conv_bn(block: ConvBNReLU) -> tuple[np.ndarray, np.ndarray]:
    """Fold Conv2d + BatchNorm2d weights and biases into float32 numpy arrays (OIHW, O)."""
    conv = block.conv
    w = conv.weight.detach().cpu().float().numpy()
    b = (
        conv.bias.detach().cpu().float().numpy()
        if conv.bias is not None
        else np.zeros((conv.out_channels,), dtype=np.float32)
    )
    if isinstance(block.bn, nn.BatchNorm2d):
        bn = block.bn
        gamma = bn.weight.detach().cpu().float().numpy()
        beta = bn.bias.detach().cpu().float().numpy()
        mean = bn.running_mean.detach().cpu().float().numpy()
        var = bn.running_var.detach().cpu().float().numpy()
        inv_std = gamma / np.sqrt(var + bn.eps).astype(np.float32)
        w = w * inv_std[:, None, None, None]
        b = (b - mean) * inv_std + beta
    return w.astype(np.float32), b.astype(np.float32)


def fold_conv_or_rep(block: nn.Module) -> tuple[np.ndarray, np.ndarray]:
    """Fold either a ConvBNReLU or a multi-branch RepBlock into (OIHW, O) float32 arrays."""
    if isinstance(block, ConvBNReLU):
        return fold_conv_bn(block)
    if isinstance(block, RepBlock):
        return block.get_equivalent_kernel_bias()
    raise TypeError(f"Expected ConvBNReLU or RepBlock, got {type(block)}")


def fold_deconv_bn(block: DeconvBNReLU) -> tuple[np.ndarray, np.ndarray]:
    """Fold ConvTranspose2d + BatchNorm2d into native (Ic, Oc, kH, kW) float32 arrays.

    TIM-VX / OpenVX VSI_NN_OP_DECONVOLUTION ignores kernel_layout_ and always consumes
    weights in {kW, kH, Oc, Ic} WHCN order, which equals C-contiguous (Ic, Oc, kH, kW).
    """
    deconv = block.deconv
    # PyTorch ConvTranspose2d weight layout is (Ic, Oc, kH, kW)
    w = deconv.weight.detach().cpu().float().numpy()
    b = (
        deconv.bias.detach().cpu().float().numpy()
        if deconv.bias is not None
        else np.zeros((deconv.out_channels,), dtype=np.float32)
    )
    if isinstance(block.bn, nn.BatchNorm2d):
        bn = block.bn
        gamma = bn.weight.detach().cpu().float().numpy()
        beta = bn.bias.detach().cpu().float().numpy()
        mean = bn.running_mean.detach().cpu().float().numpy()
        var = bn.running_var.detach().cpu().float().numpy()
        inv_std = gamma / np.sqrt(var + bn.eps).astype(np.float32)
        w = w * inv_std[None, :, None, None]
        b = (b - mean) * inv_std + beta
    return np.ascontiguousarray(w, dtype=np.float32), b.astype(np.float32)


def _pack_str64(s: str) -> bytes:
    raw = s.encode("ascii", errors="replace")[:63]
    return raw + b"\x00" * (64 - len(raw))


@dataclass
class DagBuilder:
    network_name: str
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
                "channel_dim": channel_dim,
                "dims": list(dims_whcn),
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
    ) -> tuple[int, tuple[int, int, int, int]]:
        oc, ic, kh, kw = w_f32.shape
        if pad is None:
            pad = kw // 2
        n, _, h_in, w_in = in_shape_nchw
        h_out = (h_in + 2 * pad - kh) // stride + 1
        w_out = (w_in + 2 * pad - kw) // stride + 1
        out_shape = (n, oc, h_out, w_out)

        w_qp = calc_u8_qparams(float(w_f32.min()), float(w_f32.max()), force_nonneg=False)
        w_q = w_qp.quantize_u8(w_f32)
        b_scale = float(np.float32(in_qp.scale) * np.float32(w_qp.scale))
        b_q = np.rint(b_f32 / max(b_scale, 1e-12)).astype(np.int32)

        # PyTorch OIHW contiguous memory order equals TIM-VX WHIcOc {Kw, Kh, Ic, Oc}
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
        oid = self.add_tensor(
            name,
            out_attr,
            DTYPE_UINT8,
            QTYPE_ASYMM,
            (w_out, h_out, c, n),
            scales=[qp.scale],
            zps=[qp.zp],
        )
        self.ops.append(
            {
                "op_type": OP_MAXPOOL2D,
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
        oid = self.add_tensor(
            name,
            out_attr,
            DTYPE_UINT8,
            QTYPE_ASYMM,
            (w, h, c_sum, n),
            scales=[out_qp.scale],
            zps=[out_qp.zp],
        )
        # Channel axis in WHCN is axis=2
        self.ops.append({"op_type": OP_CONCAT, "in_ids": in_ids, "out_ids": [oid], "params": [2]})
        return oid, (n, c_sum, h, w)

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
    ) -> tuple[int, tuple[int, int, int, int]]:
        """Add transposed conv2d op; w_f32 is native PyTorch (Ic, Oc, kH, kW) contiguous."""
        ic, oc, kh, kw = w_f32.shape
        n, _, h_in, w_in = in_shape_nchw
        h_out = (h_in - 1) * stride - 2 * pad + kh + out_pad
        w_out = (w_in - 1) * stride - 2 * pad + kw + out_pad
        out_shape = (n, oc, h_out, w_out)

        w_qp = calc_u8_qparams(float(w_f32.min()), float(w_f32.max()), force_nonneg=False)
        w_q = w_qp.quantize_u8(w_f32)
        b_scale = float(np.float32(in_qp.scale) * np.float32(w_qp.scale))
        b_q = np.rint(b_f32 / max(b_scale, 1e-12)).astype(np.int32)

        # OpenVX VSI_NN_OP_DECONVOLUTION uses {kW, kH, Oc, Ic} WHCN order == C-contiguous (Ic, Oc, kH, kW)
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


def simulate_tvx1_reference(dag: DagBuilder, inputs: list[np.ndarray]) -> list[np.ndarray]:
    """Pure-NumPy integer reference executing a TVX1 DAG using exact UINT8/INT32 affine math."""
    tensors = dag.tensors
    t_data: dict[int, np.ndarray] = {}
    in_idx = 0
    for t in tensors:
        tid = t["id"]
        if t["attr"] == ATTR_INPUT:
            shape_whcn = t["dims"]
            w, h, c, n = shape_whcn
            t_data[tid] = np.ascontiguousarray(inputs[in_idx]).reshape(n, c, h, w).astype(np.uint8)
            in_idx += 1
        elif t["attr"] == ATTR_CONSTANT:
            if t["dtype"] == DTYPE_UINT8:
                arr = np.frombuffer(t["data"], dtype=np.uint8)
                if len(t["dims"]) == 4:
                    d0, d1, d2, d3 = t["dims"]
                    arr = arr.reshape(d3, d2, d1, d0)
                t_data[tid] = arr
            elif t["dtype"] == DTYPE_INT32:
                t_data[tid] = np.frombuffer(t["data"], dtype=np.int32)

    for op in dag.ops:
        ot = op["op_type"]
        if ot == OP_CONV2D:
            in_id, w_id, b_id = op["in_ids"]
            out_id = op["out_ids"][0]
            _oc, kw, kh, sw, sh, pl, pr, pt, pb, _dw, _dh, _mult = op["params"]
            x = t_data[in_id].astype(np.int32) - np.int32(tensors[in_id]["zps"][0])
            w = t_data[w_id].astype(np.int32) - np.int32(tensors[w_id]["zps"][0])
            b = t_data[b_id].astype(np.int32)
            xp = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)), mode="constant", constant_values=0)
            n, ic, hp, wp = xp.shape
            oc = w.shape[0]
            ho = (hp - kh) // sh + 1
            wo = (wp - kw) // sw + 1
            cols = np.empty((n, ic * kh * kw, ho * wo), dtype=np.int32)
            col_i = 0
            for c_i in range(ic):
                for ky in range(kh):
                    for kx in range(kw):
                        cols[:, col_i, :] = xp[:, c_i, ky : ky + ho * sh : sh, kx : kx + wo * sw : sw].reshape(n, ho * wo)
                        col_i += 1
            wm = w.reshape(oc, ic * kh * kw)
            acc = np.matmul(wm[None, :, :], cols) + b[None, :, None]
            mult = np.float64(tensors[in_id]["scales"][0]) * np.float64(tensors[w_id]["scales"][0]) / np.float64(tensors[out_id]["scales"][0])
            rq = np.rint(acc.astype(np.float64) * mult) + np.float64(tensors[out_id]["zps"][0])
            t_data[out_id] = np.clip(rq, 0, 255).astype(np.uint8).reshape(n, oc, ho, wo)
        elif ot == OP_RELU:
            in_id = op["in_ids"][0]
            out_id = op["out_ids"][0]
            in_t, out_t = tensors[in_id], tensors[out_id]
            in_f = (t_data[in_id].astype(np.float32) - in_t["zps"][0]) * in_t["scales"][0]
            out_f = np.maximum(in_f, 0.0)
            t_data[out_id] = np.clip(np.rint(out_f / out_t["scales"][0] + out_t["zps"][0]), 0, 255).astype(np.uint8)
        elif ot == OP_MAXPOOL2D:
            in_id = op["in_ids"][0]
            out_id = op["out_ids"][0]
            kw, kh, sw, sh, pl, pr, pt, pb, _rt = op["params"]
            x = t_data[in_id]
            xp = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)), mode="constant", constant_values=0)
            n, c, hp, wp = xp.shape
            ho = (hp - kh) // sh + 1
            wo = (wp - kw) // sw + 1
            out = np.full((n, c, ho, wo), 0, dtype=np.uint8)
            for ky in range(kh):
                for kx in range(kw):
                    out = np.maximum(out, xp[:, :, ky : ky + ho * sh : sh, kx : kx + wo * sw : sw])
            t_data[out_id] = out
        elif ot == OP_CONCAT:
            out_id = op["out_ids"][0]
            out_t = tensors[out_id]
            parts = []
            for iid in op["in_ids"]:
                it = tensors[iid]
                f = (t_data[iid].astype(np.float32) - it["zps"][0]) * it["scales"][0]
                parts.append(f)
            cat_f = np.concatenate(parts, axis=1)
            t_data[out_id] = np.clip(np.rint(cat_f / out_t["scales"][0] + out_t["zps"][0]), 0, 255).astype(np.uint8)
        elif ot == OP_DECONV2D:
            in_id, w_id, b_id = op["in_ids"]
            out_id = op["out_ids"][0]
            oc, kw, kh, sw, sh, pl, pr, pt, pb, opw, oph, _grp = op["params"]
            x = t_data[in_id].astype(np.int32) - np.int32(tensors[in_id]["zps"][0])
            w = t_data[w_id].astype(np.int32) - np.int32(tensors[w_id]["zps"][0])
            b = t_data[b_id].astype(np.int32)
            n, ic, hi, wi = x.shape
            ho_full = (hi - 1) * sh + kh + oph
            wo_full = (wi - 1) * sw + kw + opw
            acc = np.zeros((n, oc, ho_full, wo_full), dtype=np.int32)
            # No spatial flip; OpenVX {kW, kH, Oc, Ic} in WHCN equals C-contiguous (Ic, Oc, kH, kW)
            for ky in range(kh):
                for kx in range(kw):
                    wk = w[:, :, ky, kx]  # (ic, oc)
                    contrib = np.einsum("io,nihw->nohw", wk, x, optimize=True)
                    acc[:, :, ky : ky + hi * sh : sh, kx : kx + wi * sw : sw] += contrib
            if pt or pb or pl or pr:
                acc = acc[:, :, pt : ho_full - pb, pl : wo_full - pr]
            acc = acc + b[None, :, None, None]
            mult = np.float64(tensors[in_id]["scales"][0]) * np.float64(tensors[w_id]["scales"][0]) / np.float64(tensors[out_id]["scales"][0])
            rq = np.rint(acc.astype(np.float64) * mult) + np.float64(tensors[out_id]["zps"][0])
            t_data[out_id] = np.clip(rq, 0, 255).astype(np.uint8)
        else:
            raise ValueError(f"Unsupported op_type in reference simulator: {ot}")

    outs = []
    for t in tensors:
        if t["attr"] == ATTR_OUTPUT:
            outs.append(t_data[t["id"]])
    return outs


def _calibrate_ranges(model: FursuitPoseNet, calib_batches: list[torch.Tensor]) -> dict[str, tuple[float, float]]:
    """Collect (min, max) activation ranges for every module output after folding BN."""
    model.eval()
    ranges: dict[str, tuple[float, float]] = {}

    def record(key: str, tensor: torch.Tensor) -> None:
        mn = float(tensor.min().item())
        mx = float(tensor.max().item())
        if key not in ranges:
            ranges[key] = (mn, mx)
        else:
            old_mn, old_mx = ranges[key]
            ranges[key] = (min(old_mn, mn), max(old_mx, mx))

    with torch.no_grad():
        for x in calib_batches:
            cur = x
            for i, m in enumerate(model.backbone):
                cur = m(cur)
                record(f"backbone.{i}", cur)
            feat = cur
            if model.use_fpn:
                assert model.fpn_pool is not None and model.fpn_down1 is not None
                assert model.fpn_down2 is not None and model.fpn_up is not None and model.fpn_fuse is not None
                p4 = model.fpn_pool(feat)
                record("fpn.pool", p4)
                p4 = model.fpn_down1(p4)
                record("fpn.down1", p4)
                p4 = model.fpn_down2(p4)
                record("fpn.down2", p4)
                if model.use_p5:
                    assert model.p5_pool is not None and model.p5_down1 is not None
                    assert model.p5_down2 is not None and model.p5_up is not None and model.p4_fuse is not None
                    if (p4.shape[2] % 2 == 0) and (p4.shape[3] % 2 == 0):
                        p5 = model.p5_pool(p4)
                        record("fpn.p5_pool", p5)
                        p5 = model.p5_down1(p5)
                        record("fpn.p5_down1", p5)
                        p5 = model.p5_down2(p5)
                        record("fpn.p5_down2", p5)
                        p5_up = model.p5_up(p5)
                        record("fpn.p5_up", p5_up)
                        p4_cat = torch.cat([p4, p5_up], dim=1)
                        record("fpn.p4_concat", p4_cat)
                        p4 = model.p4_fuse(p4_cat)
                        record("fpn.p4_fuse", p4)
                    else:
                        zeros_p5 = torch.zeros(
                            (p4.shape[0], model.p5_up_ch, p4.shape[2], p4.shape[3]),
                            dtype=p4.dtype,
                            device=p4.device,
                        )
                        p4 = model.p4_fuse(torch.cat([p4, zeros_p5], dim=1))
                        record("fpn.p4_fuse", p4)
                p4_up = model.fpn_up(p4)
                record("fpn.up", p4_up)
                fcat = torch.cat([feat, p4_up], dim=1)
                record("fpn.concat", fcat)
                feat = model.fpn_fuse(fcat)
                record("fpn.fuse", feat)
            prev_paf = prev_hm = None
            for s, stage in enumerate(model.stages):
                if s == 0:
                    inp = feat
                else:
                    assert prev_paf is not None and prev_hm is not None
                    inp = torch.cat([feat, prev_paf, prev_hm], dim=1)
                    record(f"stage.{s}.concat", inp)
                for bname, branch in (("paf", stage.paf_branch), ("hm", stage.hm_branch)):
                    bc = inp
                    for j, layer in enumerate(branch.net):
                        bc = layer(bc)
                        record(f"stage.{s}.{bname}.{j}", bc)
                    if bname == "paf":
                        prev_paf = bc
                    else:
                        prev_hm = bc
    return ranges


def build_pose_dag(
    model: FursuitPoseNet,
    slot_spec: SlotSpec,
    calib_batches: list[torch.Tensor],
) -> tuple[DagBuilder, tuple[int, int, int, int]]:
    """Fold BN/RepVGG, calibrate activations, and build a TVX1 DAG matching `slot_spec` exactly."""
    model.eval()
    ranges = _calibrate_ranges(model, calib_batches)

    in_h, in_w = slot_spec.in_h, slot_spec.in_w
    in_shape = (1, 3, in_h, in_w)
    in_qp = QParams(scale=slot_spec.in_scale, zp=slot_spec.in_zp)
    out_paf_qp = QParams(scale=slot_spec.paf_scale, zp=slot_spec.paf_zp)
    out_hm_qp = QParams(scale=slot_spec.hm_scale, zp=slot_spec.hm_zp)

    dag = DagBuilder(network_name=slot_spec.network_name)
    cur_id = dag.add_tensor(
        slot_spec.in_name,
        ATTR_INPUT,
        DTYPE_UINT8,
        QTYPE_ASYMM,
        (in_w, in_h, 3, 1),
        scales=[in_qp.scale],
        zps=[in_qp.zp],
    )
    cur_qp = in_qp
    cur_shape = in_shape

    for i, m in enumerate(model.backbone):
        key = f"backbone.{i}"
        if isinstance(m, (ConvBNReLU, RepBlock)):
            w_f, b_f = fold_conv_or_rep(m)
            mn, mx = ranges[key]
            o_qp = calc_u8_qparams(mn, mx, force_nonneg=m.has_relu)
            pad = m.conv.padding[0] if isinstance(m, ConvBNReLU) else 1
            cur_id, cur_shape = dag.add_conv2d(
                key, cur_id, cur_qp, cur_shape, w_f, b_f, o_qp,
                stride=1, pad=pad, has_relu=m.has_relu,
            )
            cur_qp = o_qp
        elif isinstance(m, nn.MaxPool2d):
            cur_id, cur_shape = dag.add_maxpool2d(key, cur_id, cur_qp, cur_shape, k=2, stride=2, pad=0)
        else:
            raise TypeError(f"Unsupported backbone module: {type(m)}")

    feat_id, feat_qp, feat_shape = cur_id, cur_qp, cur_shape

    if model.use_fpn:
        assert model.fpn_down1 is not None and model.fpn_down2 is not None
        assert model.fpn_up is not None and model.fpn_fuse is not None
        p4_id, p4_shape = dag.add_maxpool2d("fpn.pool", feat_id, feat_qp, feat_shape, k=2, stride=2, pad=0)
        p4_qp = feat_qp

        for fname, fmod in (("fpn.down1", model.fpn_down1), ("fpn.down2", model.fpn_down2)):
            w_f, b_f = fold_conv_or_rep(fmod)
            mn, mx = ranges[fname]
            o_qp = calc_u8_qparams(mn, mx, force_nonneg=fmod.has_relu)
            p4_id, p4_shape = dag.add_conv2d(
                fname, p4_id, p4_qp, p4_shape, w_f, b_f, o_qp,
                stride=1, pad=1, has_relu=fmod.has_relu,
            )
            p4_qp = o_qp

        if model.use_p5:
            assert model.p5_down1 is not None and model.p5_down2 is not None
            assert model.p5_up is not None and model.p4_fuse is not None
            if (p4_shape[2] % 2 == 0) and (p4_shape[3] % 2 == 0):
                p5_id, p5_shape = dag.add_maxpool2d("fpn.p5_pool", p4_id, p4_qp, p4_shape, k=2, stride=2, pad=0)
                p5_qp = p4_qp
                for p5_name, p5_mod in (("fpn.p5_down1", model.p5_down1), ("fpn.p5_down2", model.p5_down2)):
                    w_f, b_f = fold_conv_or_rep(p5_mod)
                    mn, mx = ranges[p5_name]
                    o_qp = calc_u8_qparams(mn, mx, force_nonneg=p5_mod.has_relu)
                    p5_id, p5_shape = dag.add_conv2d(
                        p5_name, p5_id, p5_qp, p5_shape, w_f, b_f, o_qp,
                        stride=1, pad=1, has_relu=p5_mod.has_relu,
                    )
                    p5_qp = o_qp

                w_dc5, b_dc5 = fold_deconv_bn(model.p5_up)
                mn, mx = ranges["fpn.p5_up"]
                p5_up_qp = calc_u8_qparams(mn, mx, force_nonneg=model.p5_up.has_relu)
                p5_up_id, p5_up_shape = dag.add_deconv2d(
                    "fpn.p5_up", p5_id, p5_qp, p5_shape, w_dc5, b_dc5, p5_up_qp,
                    stride=2, pad=0, out_pad=0, group=1, has_relu=model.p5_up.has_relu,
                )

                mn, mx = ranges["fpn.p4_concat"]
                p4_cat_qp = calc_u8_qparams(mn, mx, force_nonneg=True)
                p4_cat_id, p4_cat_shape = dag.add_concat(
                    "fpn.p4_concat", [p4_id, p5_up_id], p4_cat_qp, [p4_shape, p5_up_shape]
                )

                w_f4, b_f4 = fold_conv_or_rep(model.p4_fuse)
                mn, mx = ranges["fpn.p4_fuse"]
                o4_qp = calc_u8_qparams(mn, mx, force_nonneg=model.p4_fuse.has_relu)
                p4_id, p4_shape = dag.add_conv2d(
                    "fpn.p4_fuse", p4_cat_id, p4_cat_qp, p4_cat_shape, w_f4, b_f4, o4_qp,
                    stride=1, pad=1, has_relu=model.p4_fuse.has_relu,
                )
                p4_qp = o4_qp
            else:
                # Auto-skip p5 when stride-16 spatial dims are odd (e.g. slot #1 512x336 -> 32x21)
                w_f4, b_f4 = fold_conv_or_rep(model.p4_fuse)
                w_f4_sliced = np.ascontiguousarray(w_f4[:, : model.fpn_ch, :, :], dtype=np.float32)
                mn, mx = ranges["fpn.p4_fuse"]
                o4_qp = calc_u8_qparams(mn, mx, force_nonneg=model.p4_fuse.has_relu)
                p4_id, p4_shape = dag.add_conv2d(
                    "fpn.p4_fuse", p4_id, p4_qp, p4_shape, w_f4_sliced, b_f4, o4_qp,
                    stride=1, pad=1, has_relu=model.p4_fuse.has_relu,
                )
                p4_qp = o4_qp

        w_dc, b_dc = fold_deconv_bn(model.fpn_up)
        mn, mx = ranges["fpn.up"]
        up_qp = calc_u8_qparams(mn, mx, force_nonneg=model.fpn_up.has_relu)
        up_id, up_shape = dag.add_deconv2d(
            "fpn.up", p4_id, p4_qp, p4_shape, w_dc, b_dc, up_qp,
            stride=2, pad=0, out_pad=0, group=1, has_relu=model.fpn_up.has_relu,
        )

        mn, mx = ranges["fpn.concat"]
        cat_qp = calc_u8_qparams(mn, mx, force_nonneg=True)
        cat_id, cat_shape = dag.add_concat(
            "fpn.concat", [feat_id, up_id], cat_qp, [feat_shape, up_shape]
        )

        w_fu, b_fu = fold_conv_or_rep(model.fpn_fuse)
        mn, mx = ranges["fpn.fuse"]
        feat_qp = calc_u8_qparams(mn, mx, force_nonneg=model.fpn_fuse.has_relu)
        feat_id, feat_shape = dag.add_conv2d(
            "fpn.fuse", cat_id, cat_qp, cat_shape, w_fu, b_fu, feat_qp,
            stride=1, pad=1, has_relu=model.fpn_fuse.has_relu,
        )

    prev_paf_id = prev_hm_id = None
    prev_paf_qp = prev_hm_qp = None
    prev_paf_shape = prev_hm_shape = None
    num_stages = len(model.stages)

    for s, stage in enumerate(model.stages):
        is_last = s == num_stages - 1
        if s == 0:
            inp_id, inp_qp, inp_shape = feat_id, feat_qp, feat_shape
        else:
            assert prev_paf_id is not None and prev_hm_id is not None
            assert prev_paf_qp is not None and prev_hm_qp is not None
            assert prev_paf_shape is not None and prev_hm_shape is not None
            mn, mx = ranges[f"stage.{s}.concat"]
            inp_qp = calc_u8_qparams(mn, mx, force_nonneg=False)
            inp_id, inp_shape = dag.add_concat(
                f"stage.{s}.concat",
                [feat_id, prev_paf_id, prev_hm_id],
                inp_qp,
                [feat_shape, prev_paf_shape, prev_hm_shape],
            )

        for bname, branch in (("paf", stage.paf_branch), ("hm", stage.hm_branch)):
            bid, bqp, bshape = inp_id, inp_qp, inp_shape
            layers = list(branch.net)
            for j, layer in enumerate(layers):
                assert isinstance(layer, (ConvBNReLU, RepBlock))
                key = f"stage.{s}.{bname}.{j}"
                is_head = j == len(layers) - 1
                w_f, b_f = fold_conv_or_rep(layer)
                if is_last and is_head:
                    o_qp = out_paf_qp if bname == "paf" else out_hm_qp
                    o_attr = ATTR_OUTPUT
                    o_name = slot_spec.paf_name if bname == "paf" else slot_spec.hm_name
                else:
                    mn, mx = ranges[key]
                    o_qp = calc_u8_qparams(mn, mx, force_nonneg=layer.has_relu)
                    o_attr = ATTR_TRANSIENT
                    o_name = key
                pad = layer.conv.padding[0] if isinstance(layer, ConvBNReLU) else 1
                bid, bshape = dag.add_conv2d(
                    key, bid, bqp, bshape, w_f, b_f, o_qp,
                    stride=1, pad=pad,
                    has_relu=layer.has_relu, out_attr=o_attr, out_name=o_name,
                )
                bqp = o_qp
            if bname == "paf":
                prev_paf_id, prev_paf_qp, prev_paf_shape = bid, bqp, bshape
            else:
                prev_hm_id, prev_hm_qp, prev_hm_shape = bid, bqp, bshape

    return dag, in_shape


def export_model_to_nbg(
    model: FursuitPoseNet,
    slot_id: int,
    out_nb: Path | str,
    calib_batches: list[torch.Tensor] | None = None,
    *,
    save_dag: Path | str | None = None,
) -> tuple[DagBuilder, str]:
    spec = SLOT_SPECS[slot_id]
    if not calib_batches:
        g = torch.Generator().manual_seed(0)
        calib_batches = [
            torch.rand(1, 3, spec.in_h, spec.in_w, generator=g) for _ in range(4)
        ]
    dag, _ = build_pose_dag(model, spec, calib_batches)
    dag_bytes = dag.serialize()
    out_nb = Path(out_nb).resolve()
    out_nb.parent.mkdir(parents=True, exist_ok=True)
    if save_dag is not None:
        dag_path = Path(save_dag).resolve()
        dag_path.parent.mkdir(parents=True, exist_ok=True)
        dag_path.write_bytes(dag_bytes)
        log = compile_dag(dag_path, out_nb, validate=True)
    else:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            dp = Path(td) / f"slot_{slot_id:02d}.tvx1"
            dp.write_bytes(dag_bytes)
            log = compile_dag(dp, out_nb, validate=True)
    return dag, log


def is_v5_pose_checkpoint(ckpt: dict[str, Any]) -> bool:
    """Return True if a loaded `.pt` checkpoint belongs to `FurNetPoseV5`."""
    cfg = ckpt.get("config") or {}
    sd = ckpt.get("state_dict") or {}
    if "qat_mode" in cfg or "qat_out_qp" in cfg or "use_dino_distill" in cfg:
        return True
    return any(("rbr_1x3" in k or "post_bn" in k or "act_min" in k or "range_initialized" in k) for k in sd.keys())


def load_checkpoint(ckpt_path: Path) -> FursuitPoseNet:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if is_v5_pose_checkpoint(ckpt):
        raise TypeError(
            f"{ckpt_path} is a FurNet v5.0 checkpoint (`FurNetPoseV5`); "
            "use `fursuit_pose.model_v5.load_v5_checkpoint` or `python -m fursuit_pose.export_v5`."
        )
    cfg = ckpt["config"]
    model = FursuitPoseNet(**cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def _load_calib_images(calib_dir: Path | None, spec: SlotSpec, limit: int = 16) -> list[torch.Tensor]:
    if calib_dir is None:
        return []
    from PIL import Image
    batches: list[torch.Tensor] = []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = sorted(p for p in calib_dir.iterdir() if p.suffix.lower() in exts)[:limit]
    for p in files:
        img = Image.open(p).convert("RGB").resize((spec.in_w, spec.in_h), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) * spec.in_scale
        if spec.color_order == "BGR":
            arr = arr[:, :, ::-1].copy()
        t = torch.from_numpy(np.transpose(arr, (2, 0, 1))[None, ...])
        batches.append(t)
    return batches


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, help="PyTorch checkpoint from train.py (v3/v4) or train_v5.py (v5.0)")
    ap.add_argument("--slots", default="12,13,1", help="Comma-separated slot IDs to export")
    ap.add_argument("--calib-dir", help="Optional calibration image directory")
    ap.add_argument("--calib-count", type=int, default=16)
    ap.add_argument("--out-dir", required=True, help="Output directory for slot_XX.nb files")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    calib_dir = Path(args.calib_dir) if args.calib_dir else None

    if is_v5_pose_checkpoint(raw_ckpt):
        from fursuit_pose.export_v5 import _load_calib_images as _load_v5_calib
        from fursuit_pose.export_v5 import export_pose_v5_to_nbg
        from fursuit_pose.model_v5 import load_v5_checkpoint

        print(f"[export] Detected FurNet v5.0 checkpoint ({ckpt_path.name}); dispatching to per-channel+MSE export_v5 pipeline.")
        v5_model, _ = load_v5_checkpoint(ckpt_path, map_location="cpu")
        for s_str in args.slots.split(","):
            sid = int(s_str.strip())
            spec = SLOT_SPECS[sid]
            calib = _load_v5_calib(calib_dir, spec, limit=args.calib_count)
            out_nb = out_dir / f"slot_{sid:02d}.nb"
            print(f"[export_v5] Compiling slot #{sid} ({spec.in_w}x{spec.in_h}, {spec.color_order}) -> {out_nb}")
            _dag, _stats, log = export_pose_v5_to_nbg(v5_model, sid, out_nb, calib, validate=True)
            print(log.strip())
        return 0

    model = load_checkpoint(ckpt_path)
    for s_str in args.slots.split(","):
        sid = int(s_str.strip())
        spec = SLOT_SPECS[sid]
        calib = _load_calib_images(calib_dir, spec, limit=args.calib_count)
        out_nb = out_dir / f"slot_{sid:02d}.nb"
        print(f"[export] Compiling slot #{sid} ({spec.in_w}x{spec.in_h}, {spec.color_order}) -> {out_nb}")
        _dag, log = export_model_to_nbg(model, sid, out_nb, calib)
        print(log.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
