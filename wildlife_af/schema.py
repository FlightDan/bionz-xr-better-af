# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Verified Sony α7CR (Ver. 2.01) wildlife slot contracts (#07 AED & #08 Detector).

All tensor names, WHCN dimensions, data formats, quantization formats, IEEE-754 scales,
and zero points are extracted verbatim from stock `default.nab` (`work/slots/manifest.json`)
and verified empirically via Phase 1 (`work/phase1/PHASE1_VERIFIED_SUMMARY.md`).

Strict redline isolation: human slots #12/#13 (`AAAAAAY.rsc`, cat=1) are NEVER referenced here.
Wildlife slots #07/#08 serve `AAAAABY.rsc` (cat=2), `AAAAABI.rsc` (cat=3), `AAAAABQ.rsc` (cat=4).
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TensorContract:
    name: str
    dims_whcn: tuple[int, ...]
    scale: float
    zp: int
    data_format: str = "UINT8"
    quan_format: str = "AFFINE_ASYMM"
    semantic: str = ""

    @property
    def dim_count(self) -> int:
        return len(self.dims_whcn)

    @property
    def num_bytes(self) -> int:
        elem_bytes = 1 if self.data_format in ("UINT8", "INT8", "CHAR") else 4
        return math.prod(self.dims_whcn) * elem_bytes

    @property
    def numpy_shape_nchw(self) -> tuple[int, ...]:
        """Contiguous NCHW/row-major shape matching TIM-VX WHCN memory order."""
        return tuple(reversed(self.dims_whcn))


@dataclass(frozen=True)
class SlotContract:
    slot_id: int
    network_name: str
    vpmn_version: str
    in_tensor: TensorContract
    out_tensors: tuple[TensorContract, ...]
    color_order: str
    stock_vpmn_size: int
    stock_in_bytes: int
    stock_out_bytes: int

    @property
    def in_w(self) -> int:
        return self.in_tensor.dims_whcn[0]

    @property
    def in_h(self) -> int:
        return self.in_tensor.dims_whcn[1]

    @property
    def in_c(self) -> int:
        return self.in_tensor.dims_whcn[2]

    @property
    def in_scale(self) -> float:
        return self.in_tensor.scale

    @property
    def in_zp(self) -> int:
        return self.in_tensor.zp

    @property
    def in_name(self) -> str:
        return self.in_tensor.name

    @property
    def output_shapes_nchw(self) -> list[tuple[int, ...]]:
        return [t.numpy_shape_nchw for t in self.out_tensors]


# ---------------------------------------------------------------------------
# Slot #07: Animal/Bird Eye Refiner AED (128x128 NCHW RGB -> 4 outputs)
# Stock SHA-256: 42f735d7b31471fe811e6cfbf2e49104be59d1e0a3f17879175cab4dfd619ea4
# Hardware: VPMN v1.15, hw_target=0xd4, core=1, pool_size=0x0, axi=0xfff00, vip=0x200000
# ---------------------------------------------------------------------------

SLOT07_STRIDE = 4
SLOT07_HM_SIZE = 32
SLOT07_HM_OFFSET = 2.5
SLOT07_CLS_NAMES: tuple[str, ...] = ("bg", "mammal", "bird")
SLOT07_HM_CHANNELS: tuple[str, ...] = ("viewer_left_eye", "viewer_right_eye", "nose_beak")
# Horizontal flip swaps ch0 (viewer_left_eye / anat_right) <-> ch1 (viewer_right_eye / anat_left)
SLOT07_FLIP_PAIRS: tuple[tuple[int, int], ...] = ((0, 1),)


def grid_to_image_s07(ix: float, iy: float) -> tuple[float, float]:
    """Map Slot #07 32x32 heatmap grid coords to 128x128 input pixel coords."""
    return (ix * SLOT07_STRIDE + SLOT07_HM_OFFSET, iy * SLOT07_STRIDE + SLOT07_HM_OFFSET)


def image_to_grid_s07(x: float, y: float) -> tuple[float, float]:
    """Map 128x128 input pixel coords to Slot #07 32x32 heatmap grid coords."""
    return ((x - SLOT07_HM_OFFSET) / SLOT07_STRIDE, (y - SLOT07_HM_OFFSET) / SLOT07_STRIDE)


SLOT07_SPEC = SlotContract(
    slot_id=7,
    network_name="aed_03_00_05_rc2_NHWC",
    vpmn_version="1.15",
    color_order="RGB",
    stock_vpmn_size=1808960,
    stock_in_bytes=49152,
    stock_out_bytes=3264,
    in_tensor=TensorContract(
        name="input[0]",
        dims_whcn=(128, 128, 3, 1),
        scale=0.007843137718737125,  # ~1/127.5 -> x_hw = (u8 - 127) * in_scale in [-0.996, +1.004]
        zp=127,
        semantic="128x128 NCHW planar RGB head crop",
    ),
    out_tensors=(
        TensorContract(
            name="uid_95_out_0",
            dims_whcn=(3, 1),
            scale=0.00390625,  # 1/256
            zp=0,
            semantic="Softmax class probs [bg, mammal, bird]",
        ),
        TensorContract(
            name="uid_93_out_0",
            dims_whcn=(32, 32, 3, 1),
            scale=0.003971159923821688,
            zp=0,
            semantic="Stride-4 CHW heatmap [viewer_left_eye, viewer_right_eye, nose_beak]",
        ),
        TensorContract(
            name="output[2]",
            dims_whcn=(3, 1),
            scale=0.00390625,  # 1/256
            zp=0,
            semantic="Unconnected/zero stub [0, 0, 0]",
        ),
        TensorContract(
            name="uid_94_out_0",
            dims_whcn=(3, 1),
            scale=0.00390625,  # 1/256
            zp=0,
            semantic="Sigmoid visibility [vis_ch0, vis_ch1, vis_ch2]",
        ),
    ),
)


# ---------------------------------------------------------------------------
# Slot #08: Multi-Scale Animal/Bird Detector (320x320 NCHW -> 21 outputs)
# Stock SHA-256: 28782d52ac73d7a537a2576bd8f9e4e6b5f7ccd23a420093e1a1a14b556d06f9
# Hardware: VPMN v1.15, hw_target=0xd4, core=1, pool_size=0x0, axi=0xfff00, vip=0x200000
# Note: Color order ("RGB") is preliminary pending full Phase 4 anchor/bbox decode.
# ---------------------------------------------------------------------------

SLOT08_SCALES: tuple[int, ...] = (40, 20, 10, 5, 3, 1)

SLOT08_SPEC = SlotContract(
    slot_id=8,
    network_name="dummy_network_name",
    vpmn_version="1.15",
    color_order="RGB",
    stock_vpmn_size=3978368,
    stock_in_bytes=307200,
    stock_out_bytes=128768,
    in_tensor=TensorContract(
        name="input[0]",
        dims_whcn=(320, 320, 3, 1),
        scale=0.007843137718737125,  # ~1/127.5 -> x_hw = (u8 - 128) * in_scale in [-1.004, +0.996]
        zp=128,
        semantic="320x320 NCHW full frame (color order pending Phase 4 lock)",
    ),
    out_tensors=(
        # Branch A: Class logits (30 ch = 6 anchors * 5 classes), OUT[0] unconnected dummy
        TensorContract(name="output[0]", dims_whcn=(1, 1, 6, 1), scale=0.00390625, zp=0, semantic="dummy zero stub"),
        TensorContract(name="uid_122_out_0", dims_whcn=(40, 40, 30, 1), scale=0.046875, zp=128, semantic="cls S=40"),
        TensorContract(name="uid_123_out_0", dims_whcn=(20, 20, 30, 1), scale=0.046875, zp=128, semantic="cls S=20"),
        TensorContract(name="uid_124_out_0", dims_whcn=(10, 10, 30, 1), scale=0.046875, zp=128, semantic="cls S=10"),
        TensorContract(name="uid_125_out_0", dims_whcn=(5, 5, 30, 1), scale=0.046875, zp=128, semantic="cls S=5"),
        TensorContract(name="uid_126_out_0", dims_whcn=(3, 3, 30, 1), scale=0.046875, zp=128, semantic="cls S=3"),
        TensorContract(name="uid_127_out_0", dims_whcn=(1, 1, 30, 1), scale=0.046875, zp=128, semantic="cls S=1"),
        # Branch B: Box deltas (24 ch = 6 anchors * 4), OUT[7] unconnected dummy
        TensorContract(name="output[7]", dims_whcn=(1, 1, 6, 1), scale=0.00390625, zp=0, semantic="dummy zero stub"),
        TensorContract(name="uid_128_out_0", dims_whcn=(40, 40, 24, 1), scale=0.08275999873876572, zp=129, semantic="box S=40"),
        TensorContract(name="uid_129_out_0", dims_whcn=(20, 20, 24, 1), scale=0.12763899564743042, zp=147, semantic="box S=20"),
        TensorContract(name="uid_130_out_0", dims_whcn=(10, 10, 24, 1), scale=0.12942799925804138, zp=141, semantic="box S=10"),
        TensorContract(name="uid_131_out_0", dims_whcn=(5, 5, 24, 1), scale=0.18838800489902496, zp=145, semantic="box S=5"),
        TensorContract(name="uid_132_out_0", dims_whcn=(3, 3, 24, 1), scale=0.20114700496196747, zp=126, semantic="box S=3"),
        TensorContract(name="uid_133_out_0", dims_whcn=(1, 1, 24, 1), scale=0.05602499842643738, zp=195, semantic="box S=1"),
        # Branch C: Objectness/prior sigmoid probs (6 ch), OUT[14] dummy; OUT[15..19] transposed [6,S,S,1]
        TensorContract(name="output[14]", dims_whcn=(1, 1, 6, 1), scale=0.00390625, zp=0, semantic="dummy zero stub"),
        TensorContract(name="uid_116_out_0", dims_whcn=(6, 40, 40, 1), scale=0.00390625, zp=0, semantic="obj S=40 NHWC"),
        TensorContract(name="uid_117_out_0", dims_whcn=(6, 20, 20, 1), scale=0.00390625, zp=0, semantic="obj S=20 NHWC"),
        TensorContract(name="uid_118_out_0", dims_whcn=(6, 10, 10, 1), scale=0.00390625, zp=0, semantic="obj S=10 NHWC"),
        TensorContract(name="uid_119_out_0", dims_whcn=(6, 5, 5, 1), scale=0.00390625, zp=0, semantic="obj S=5 NHWC"),
        TensorContract(name="uid_120_out_0", dims_whcn=(6, 3, 3, 1), scale=0.00390625, zp=0, semantic="obj S=3 NHWC"),
        TensorContract(name="uid_121_out_0", dims_whcn=(1, 1, 6, 1), scale=0.00390625, zp=0, semantic="obj S=1"),
    ),
)

WILDLIFE_SLOT_SPECS: dict[int, SlotContract] = {
    7: SLOT07_SPEC,
    8: SLOT08_SPEC,
}
