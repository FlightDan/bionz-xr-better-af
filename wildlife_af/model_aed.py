# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""FurNet-Wild-AED v5 architecture for Sony α7CR Slot #07 (`128x128` RGB -> 4 outputs).

Topology mirrors stock `aed_03_00_05_rc2_NHWC`'s proven 3-Deconv U-Net (`pool_size == 0x0`):
  Encoder: 128 -> 64 -> 32 -> 16 -> 8 -> 4
  Decoder: 4 -> Deconv(8) + skip(enc5) -> Deconv(16) + skip(enc4) -> Deconv(32) + skip(enc3)
  4 Exported Contract Heads (exact order `OUT[0..3]`):
    - `OUT[0]` (`uid_95_out_0`, [3,1]): bottleneck 4x4 -> AvgPool(4) -> 1x1(cls_ch)+ReLU -> 1x1(3) -> Reshape -> Softmax
    - `OUT[1]` (`uid_93_out_0`, [32,32,3,1]): fused 32x32 -> QARepDBB -> 1x1(3, ReLU)
    - `OUT[2]` (`output[2]`, [3,1]): zero-stub 1x1(3, w=0, b=0) on 1x1 bottleneck -> Reshape
    - `OUT[3]` (`uid_94_out_0`, [3,1]): branches from fused 32x32 -> MP(16) -> QARepDBB -> MP(8)
                -> QARepDBB -> AvgPool(8) -> 1x1(vis_ch)+ReLU -> 1x1(3, signed linear!) -> Reshape -> Sigmoid
  Training-Only Strippable Heads (100% omitted at TVX1 export -> 0 NPU ops, 0 SRAM):
    - `dino_proj`: 1x1 -> ReLU -> 1x1(dino_dim=1024) for Phase 3 DINOv2-Large distillation
    - `fg_aux`:    3x3 ConvBNReLU -> 1x1(1) for foreground eye/nose mask & twig suppression
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from wildlife_af.blocks import (
    ConvBNReLU,
    DeconvBNReLU,
    QARepDBBBlock,
    fold_imagenet_stem_norm,
)
from wildlife_af.schema import SLOT07_SPEC


class FurNetWildAEDv5(nn.Module):
    """QARepVGG+DBB 3-Deconv U-Net for Slot #07 (`128x128` RGB wildlife/bird eye refinement)."""

    def __init__(
        self,
        *,
        c1: int = 32,
        c2: int = 64,
        c3: int = 96,
        c4: int = 128,
        c5: int = 128,
        c_bot: int = 160,
        dec5_ch: int = 96,
        dec4_ch: int = 96,
        dec3_ch: int = 64,
        hm_ch: int = 64,
        cls_ch: int = 96,
        vis_ch: int = 64,
        use_dino_proj: bool = True,
        dino_dim: int = 1024,
        dino_mid: int = 256,
        dino_tap: str = "dec4",
        use_fg_aux: bool = True,
    ):
        super().__init__()
        if dino_tap not in ("dec3", "dec4"):
            raise ValueError(f"dino_tap must be 'dec3' or 'dec4', got {dino_tap}")

        self.c1 = int(c1)
        self.c2 = int(c2)
        self.c3 = int(c3)
        self.c4 = int(c4)
        self.c5 = int(c5)
        self.c_bot = int(c_bot)
        self.dec5_ch = int(dec5_ch)
        self.dec4_ch = int(dec4_ch)
        self.dec3_ch = int(dec3_ch)
        self.hm_ch = int(hm_ch)
        self.cls_ch = int(cls_ch)
        self.vis_ch = int(vis_ch)
        self.use_dino_proj = bool(use_dino_proj)
        self.dino_dim = int(dino_dim)
        self.dino_mid = int(dino_mid)
        self.dino_tap = dino_tap
        self.use_fg_aux = bool(use_fg_aux)

        # Encoder (128 -> 64 -> 32 -> 16 -> 8 -> 4)
        self.enc1_1 = QARepDBBBlock(3, self.c1, k=3, relu=True)
        self.enc1_2 = QARepDBBBlock(self.c1, self.c1, k=3, relu=True)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 64x64

        self.enc2_1 = QARepDBBBlock(self.c1, self.c2, k=3, relu=True)
        self.enc2_2 = QARepDBBBlock(self.c2, self.c2, k=3, relu=True)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 32x32

        self.enc3_1 = QARepDBBBlock(self.c2, self.c3, k=3, relu=True)
        self.enc3_2 = QARepDBBBlock(self.c3, self.c3, k=3, relu=True)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)  # 16x16

        self.enc4_1 = QARepDBBBlock(self.c3, self.c4, k=3, relu=True)
        self.enc4_2 = QARepDBBBlock(self.c4, self.c4, k=3, relu=True)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)  # 8x8

        self.enc5_1 = QARepDBBBlock(self.c4, self.c5, k=3, relu=True)
        self.pool5 = nn.MaxPool2d(kernel_size=2, stride=2)  # 4x4

        self.bot = QARepDBBBlock(self.c5, self.c_bot, k=3, relu=True)

        # 3-Deconv U-Net decoder (4 -> 8 -> 16 -> 32)
        self.up5 = DeconvBNReLU(self.c_bot, self.dec5_ch, k=2, stride=2, relu=True, bn=True)
        self.dec5 = QARepDBBBlock(self.dec5_ch + self.c5, self.dec5_ch, k=3, relu=True)

        self.up4 = DeconvBNReLU(self.dec5_ch, self.dec4_ch, k=2, stride=2, relu=True, bn=True)
        self.dec4 = QARepDBBBlock(self.dec4_ch + self.c4, self.dec4_ch, k=3, relu=True)

        self.up3 = DeconvBNReLU(self.dec4_ch, self.dec3_ch, k=2, stride=2, relu=True, bn=True)
        self.dec3 = QARepDBBBlock(self.dec3_ch + self.c3, self.dec3_ch, k=3, relu=True)

        # OUT[0]: Classification Softmax [bg, mammal, bird] on 4x4 bottleneck
        self.cls_pool = nn.AvgPool2d(kernel_size=4, stride=4)
        self.cls_fc1 = ConvBNReLU(self.c_bot, self.cls_ch, k=1, relu=True, bn=True)
        self.cls_fc2 = ConvBNReLU(self.cls_ch, 3, k=1, relu=False, bn=False)

        # OUT[1]: Stride-4 32x32 heatmap [viewer_left_eye, viewer_right_eye, nose_beak]
        self.hm_refine = QARepDBBBlock(self.dec3_ch, self.hm_ch, k=3, relu=True)
        self.hm_head = ConvBNReLU(self.hm_ch, 3, k=1, relu=True, bn=False)

        # OUT[2]: Unconnected/zero stub [0, 0, 0]
        self.zero_stub = nn.Conv2d(self.c_bot, 3, kernel_size=1, stride=1, padding=0, bias=True)
        with torch.no_grad():
            self.zero_stub.weight.zero_()
            assert self.zero_stub.bias is not None
            self.zero_stub.bias.zero_()
        self.zero_stub.weight.requires_grad_(False)
        self.zero_stub.bias.requires_grad_(False)

        # OUT[3]: Visibility Sigmoid [vis_ch0, vis_ch1, vis_ch2] branching from fused 32x32 decoder
        self.vis_pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 16x16
        self.vis_conv1 = QARepDBBBlock(self.dec3_ch, self.vis_ch, k=3, relu=True)
        self.vis_pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 8x8
        self.vis_conv2 = QARepDBBBlock(self.vis_ch, self.vis_ch, k=3, relu=True)
        self.vis_gap = nn.AvgPool2d(kernel_size=8, stride=8)    # 1x1
        self.vis_fc1 = ConvBNReLU(self.vis_ch, self.vis_ch, k=1, relu=True, bn=True)
        # Signed linear logits (NO ReLU) so occluded/twig visibility can smoothly drop below 0.5 -> 0
        self.vis_fc2 = ConvBNReLU(self.vis_ch, 3, k=1, relu=False, bn=False)

        # Training-only strippable heads (omitted in export_quant.py)
        if self.use_dino_proj:
            tap_ch = self.dec4_ch if self.dino_tap == "dec4" else self.dec3_ch
            self.dino_proj: nn.Module | None = nn.Sequential(
                nn.Conv2d(tap_ch, self.dino_mid, kernel_size=1, bias=True),
                nn.ReLU(inplace=False),
                nn.Conv2d(self.dino_mid, self.dino_dim, kernel_size=1, bias=True),
            )
        else:
            self.dino_proj = None

        if self.use_fg_aux:
            aux_mid = max(16, self.dec3_ch // 2)
            self.fg_aux: nn.Module | None = nn.Sequential(
                ConvBNReLU(self.dec3_ch, aux_mid, k=3, relu=True, bn=True),
                nn.Conv2d(aux_mid, 1, kernel_size=1, bias=True),
            )
            with torch.no_grad():
                # Focal prior bias for ~10% foreground
                nn.init.constant_(self.fg_aux[-1].bias, -2.1972246)
        else:
            self.fg_aux = None

    def strip_training_heads(self) -> None:
        """Drop training-only distillation/aux heads in-place (optional; exporter ignores them either way)."""
        self.dino_proj = None
        self.fg_aux = None
        self.use_dino_proj = False
        self.use_fg_aux = False

    def _forward_trunk(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e1 = self.enc1_2(self.enc1_1(x))
        e2 = self.enc2_2(self.enc2_1(self.pool1(e1)))
        e3 = self.enc3_2(self.enc3_1(self.pool2(e2)))
        e4 = self.enc4_2(self.enc4_1(self.pool3(e3)))
        e5 = self.enc5_1(self.pool4(e4))
        bot = self.bot(self.pool5(e5))

        d5 = self.dec5(torch.cat([self.up5(bot), e5], dim=1))
        d4 = self.dec4(torch.cat([self.up4(d5), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        return bot, d4, d3

    def forward_train(self, x: torch.Tensor) -> dict[str, torch.Tensor | None]:
        """Forward pass returning contract outputs, raw logits, and training-only aux heads."""
        bot, d4, d3 = self._forward_trunk(x)

        gap = self.cls_pool(bot)
        cls_logits = self.cls_fc2(self.cls_fc1(gap)).flatten(1)
        cls_prob = F.softmax(cls_logits, dim=1)

        hm = self.hm_head(self.hm_refine(d3))

        zero = self.zero_stub(gap).flatten(1)

        v = self.vis_conv1(self.vis_pool1(d3))
        v = self.vis_conv2(self.vis_pool2(v))
        v = self.vis_gap(v)
        vis_logits = self.vis_fc2(self.vis_fc1(v)).flatten(1)
        vis_prob = torch.sigmoid(vis_logits)

        dino_feat = None
        if self.dino_proj is not None:
            tap = d4 if self.dino_tap == "dec4" else d3
            dino_feat = self.dino_proj(tap)

        fg_logits = self.fg_aux(d3) if self.fg_aux is not None else None

        return {
            "cls_logits": cls_logits,
            "cls_prob": cls_prob,
            "hm": hm,
            "zero": zero,
            "vis_logits": vis_logits,
            "vis_prob": vis_prob,
            "dino_feat": dino_feat,
            "fg_logits": fg_logits,
        }

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Contract forward returning `(OUT[0]_cls, OUT[1]_hm, OUT[2]_zero, OUT[3]_vis)`."""
        out = self.forward_train(x)
        return out["cls_prob"], out["hm"], out["zero"], out["vis_prob"]  # type: ignore[return-value]

    def fold_imagenet_stem(self) -> None:
        """Fold ImageNet normalization for Slot #07 `x_hw = (u8 - 127) * in_scale` into `enc1_1`."""
        fold_imagenet_stem_norm(
            self.enc1_1,
            in_zp=SLOT07_SPEC.in_zp,
            in_scale=SLOT07_SPEC.in_scale,
        )

    def config_dict(self) -> dict[str, Any]:
        return {
            "c1": self.c1,
            "c2": self.c2,
            "c3": self.c3,
            "c4": self.c4,
            "c5": self.c5,
            "c_bot": self.c_bot,
            "dec5_ch": self.dec5_ch,
            "dec4_ch": self.dec4_ch,
            "dec3_ch": self.dec3_ch,
            "hm_ch": self.hm_ch,
            "cls_ch": self.cls_ch,
            "vis_ch": self.vis_ch,
            "use_dino_proj": self.use_dino_proj,
            "dino_dim": self.dino_dim,
            "dino_mid": self.dino_mid,
            "dino_tap": self.dino_tap,
            "use_fg_aux": self.use_fg_aux,
        }


def build_smoke_aed_v5(**overrides: Any) -> FurNetWildAEDv5:
    """Default Slot #07 FurNet-Wild-AED v5 configuration targeting pool=0x0 and size < 1.81 MB."""
    cfg: dict[str, Any] = {
        "c1": 32,
        "c2": 64,
        "c3": 96,
        "c4": 128,
        "c5": 128,
        "c_bot": 160,
        "dec5_ch": 96,
        "dec4_ch": 96,
        "dec3_ch": 64,
        "hm_ch": 64,
        "cls_ch": 96,
        "vis_ch": 64,
        "use_dino_proj": True,
        "dino_dim": 1024,
        "dino_tap": "dec4",
        "use_fg_aux": True,
    }
    cfg.update(overrides)
    return FurNetWildAEDv5(**cfg)
