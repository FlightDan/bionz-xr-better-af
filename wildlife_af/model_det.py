# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""FurNet-Wild-Det v5 architecture for Sony a7CR Slot #08 (`320x320` RGB -> 21 outputs).

Zero-pool SRAM design (`pool_size == 0x0`, `vip_sram_size <= 2 MiB`, `nb <= 3,978,368 B`):
  - Never allocates a `320x320xC` (`C>=24`) tensor (>2 MiB VIP SRAM)!
  - Stem: `ConvBNReLU(3 -> 32, k=3, stride=2, pad=1)` -> `160x160x32` (800 KiB uint8),
    folding ImageNet `[-1, 1]` normalization for `in_zp=128, in_scale=1/127.5`.
  - Stage 2 (`160x160`): `QARepDBBBlock(32 -> 48)` (`160x160x48` = 1.17 MiB << 2 MiB)
  - Stage 3 (`80x80`):   `MaxPool2d(2)` + `QARepDBBBlock(48 -> 80)` (+ optional extra block)
  - Stage 4 (`40x40`, S=40): `MaxPool2d(2)` + `QARepDBBBlock(80 -> 112)`
  - Stage 5 (`20x20`, S=20): `MaxPool2d(2)` + `QARepDBBBlock(112 -> 144)`
  - Stage 6 (`10x10`, S=10): `MaxPool2d(2)` + `QARepDBBBlock(144 -> 160)`
  - Stage 7 (`5x5`, S=5):    `MaxPool2d(2)` + `QARepDBBBlock(160 -> 160)`
  - `RepBiFPN` bidirectional neck across `(40x40, 20x20, 10x10, 5x5)` (`neck_ch=112`):
      * Lateral 1x1 projections `lat4..lat7` -> `neck_ch`
      * Top-down `DeconvBNReLU(k=2, s=2)` + `Concat` + `QARepDBBBlock` (`td6 -> td5 -> td4`)
      * Bottom-up `MaxPool2d(2)` + `Concat` + `QARepDBBBlock` (`bu5 -> bu6 -> bu7`)
  - Stage 8 (`3x3`, S=3):    `QARepDBBBlock(neck_ch -> c8, k=3, stride=2)` on `bu7`
  - Stage 9 (`1x1`, S=1):    `AvgPool2d(3, stride=1)` -> `1x1xc9`
  - 21 Contract Heads matching `SLOT08_SPEC` verbatim:
      * `OUT[0, 7, 14]`: `[1,1,6,1]` zero stubs
      * `OUT[1..6]`:     `[S,S,30,1]` anchor-major `(6,5)` 5-class Softmax logits
      * `OUT[8..13]`:    `[S,S,24,1]` anchor-major `(6,4)` SSD `(tx, ty, tw, th)` deltas
      * `OUT[15..19]`:   `[6,S,S,1]` (`Sigmoid -> Transpose([2,0,1,3])`) fg objectness
      * `OUT[20]`:       `[1,1,6,1]` (`Sigmoid`) fg objectness
  - Strippable Training-Only Heads (100% omitted at TVX1 export -> 0 NPU ops, 0 SRAM):
      * `dino_proj`: `1x1 -> ReLU -> 1x1(1024)` on `20x20` neck (`bu5`, aligns 1:1 with `280x280` DINOv2-Large patch-14!)
      * `fg_aux`:    `3x3 ConvBNReLU -> 1x1(1)` on `40x40` neck (`td4`)
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from wildlife_af.blocks import (
    ConvBNReLU,
    DeconvBNReLU,
    QARepDBBBlock,
    fold_imagenet_stem_norm,
)
from wildlife_af.schema import SLOT08_SCALES, SLOT08_SPEC


def _make_stage_extra(ch: int, extra_blocks: int) -> nn.Sequential:
    return nn.Sequential(*[QARepDBBBlock(ch, ch, k=3, stride=1, relu=True) for _ in range(int(extra_blocks))])


class FurNetWildDetv5(nn.Module):
    """Zero-pool QARepVGG+DBB + RepBiFPN detector for Sony a7CR Slot #08 (`320x320` RGB)."""

    scales: tuple[int, ...] = SLOT08_SCALES  # (40, 20, 10, 5, 3, 1)

    def __init__(
        self,
        *,
        c1: int = 32,
        c2: int = 48,
        c3: int = 80,
        c4: int = 112,
        c5: int = 144,
        c6: int = 160,
        c7: int = 160,
        c8: int = 160,
        neck_ch: int = 112,
        s3_extra: int = 1,
        s4_extra: int = 0,
        s5_extra: int = 0,
        s6_extra: int = 0,
        head_k: int = 3,
        use_dino_proj: bool = True,
        dino_dim: int = 1024,
        dino_mid: int = 256,
        use_fg_aux: bool = True,
        cls_prior_logit: float = 2.2,
        obj_prior_logit: float = -2.2,
    ):
        super().__init__()
        self.c1 = int(c1)
        self.c2 = int(c2)
        self.c3 = int(c3)
        self.c4 = int(c4)
        self.c5 = int(c5)
        self.c6 = int(c6)
        self.c7 = int(c7)
        self.c8 = int(c8)
        self.c9 = int(c8)  # AvgPool2d(3) preserves channel count
        self.neck_ch = int(neck_ch)
        self.s3_extra = int(s3_extra)
        self.s4_extra = int(s4_extra)
        self.s5_extra = int(s5_extra)
        self.s6_extra = int(s6_extra)
        self.head_k = int(head_k)
        self.use_dino_proj = bool(use_dino_proj)
        self.dino_dim = int(dino_dim)
        self.dino_mid = int(dino_mid)
        self.use_fg_aux = bool(use_fg_aux)
        self.cls_prior_logit = float(cls_prior_logit)
        self.obj_prior_logit = float(obj_prior_logit)

        # Zero-pool stem: 320 -> 160 directly (800 KiB + 1.17 MiB <= 2 MiB VIP SRAM)
        self.stem = ConvBNReLU(3, self.c1, k=3, stride=2, pad=1, relu=True, bn=True)
        self.s2 = QARepDBBBlock(self.c1, self.c2, k=3, stride=1, relu=True)

        # Backbone stages: 160 -> 80 -> 40 -> 20 -> 10 -> 5
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 80x80
        self.s3 = QARepDBBBlock(self.c2, self.c3, k=3, stride=1, relu=True)
        self.s3_ext = _make_stage_extra(self.c3, self.s3_extra)

        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)  # 40x40
        self.s4 = QARepDBBBlock(self.c3, self.c4, k=3, stride=1, relu=True)
        self.s4_ext = _make_stage_extra(self.c4, self.s4_extra)

        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)  # 20x20
        self.s5 = QARepDBBBlock(self.c4, self.c5, k=3, stride=1, relu=True)
        self.s5_ext = _make_stage_extra(self.c5, self.s5_extra)

        self.pool5 = nn.MaxPool2d(kernel_size=2, stride=2)  # 10x10
        self.s6 = QARepDBBBlock(self.c5, self.c6, k=3, stride=1, relu=True)
        self.s6_ext = _make_stage_extra(self.c6, self.s6_extra)

        self.pool6 = nn.MaxPool2d(kernel_size=2, stride=2)  # 5x5
        self.s7 = QARepDBBBlock(self.c6, self.c7, k=3, stride=1, relu=True)

        # RepBiFPN Bidirectional Neck across (40x40, 20x20, 10x10, 5x5)
        nc = self.neck_ch
        self.lat4 = ConvBNReLU(self.c4, nc, k=1, stride=1, pad=0, relu=True, bn=True)
        self.lat5 = ConvBNReLU(self.c5, nc, k=1, stride=1, pad=0, relu=True, bn=True)
        self.lat6 = ConvBNReLU(self.c6, nc, k=1, stride=1, pad=0, relu=True, bn=True)
        self.lat7 = ConvBNReLU(self.c7, nc, k=1, stride=1, pad=0, relu=True, bn=True)

        # Top-down pathway (5 -> 10 -> 20 -> 40). ic == oc == nc is safe for TIM-VX per-channel INT8 Deconv!
        self.up7 = DeconvBNReLU(nc, nc, k=2, stride=2, pad=0, relu=True, bn=True)
        self.td6 = QARepDBBBlock(nc * 2, nc, k=3, stride=1, relu=True)

        self.up6 = DeconvBNReLU(nc, nc, k=2, stride=2, pad=0, relu=True, bn=True)
        self.td5 = QARepDBBBlock(nc * 2, nc, k=3, stride=1, relu=True)

        self.up5 = DeconvBNReLU(nc, nc, k=2, stride=2, pad=0, relu=True, bn=True)
        self.td4 = QARepDBBBlock(nc * 2, nc, k=3, stride=1, relu=True)

        # Bottom-up pathway (40 -> 20 -> 10 -> 5)
        self.bu_pool4 = nn.MaxPool2d(kernel_size=2, stride=2)  # 20x20
        self.bu5 = QARepDBBBlock(nc * 2, nc, k=3, stride=1, relu=True)

        self.bu_pool5 = nn.MaxPool2d(kernel_size=2, stride=2)  # 10x10
        self.bu6 = QARepDBBBlock(nc * 2, nc, k=3, stride=1, relu=True)

        self.bu_pool6 = nn.MaxPool2d(kernel_size=2, stride=2)  # 5x5
        self.bu7 = QARepDBBBlock(nc * 2, nc, k=3, stride=1, relu=True)

        # Extra coarse SSD stages: 5x5 -> 3x3 -> 1x1 directly off BiFPN p7
        self.s8 = QARepDBBBlock(nc, self.c8, k=3, stride=2, relu=True)
        self.s9_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=0)

        # 21 Contract Heads (S = 40, 20, 10, 5, 3, 1)
        feat_chs = (nc, nc, nc, nc, self.c8, self.c9)
        self.cls_heads = nn.ModuleList()
        self.box_heads = nn.ModuleList()
        self.obj_heads = nn.ModuleList()
        for S, ch in zip(self.scales, feat_chs):
            hk = self.head_k if S >= 3 else 1
            hp = hk // 2
            cls_h = ConvBNReLU(ch, 30, k=hk, stride=1, pad=hp, relu=False, bn=False)
            box_h = ConvBNReLU(ch, 24, k=hk, stride=1, pad=hp, relu=False, bn=False)
            obj_h = ConvBNReLU(ch, 6, k=1, stride=1, pad=0, relu=False, bn=False)
            with torch.no_grad():
                assert cls_h.conv.bias is not None
                cls_h.conv.bias.fill_(-self.cls_prior_logit)
                cls_h.conv.bias[0::5].fill_(self.cls_prior_logit)
                assert box_h.conv.bias is not None
                box_h.conv.bias.zero_()
                assert obj_h.conv.bias is not None
                obj_h.conv.bias.fill_(self.obj_prior_logit)
            self.cls_heads.append(cls_h)
            self.box_heads.append(box_h)
            self.obj_heads.append(obj_h)

        # Shared frozen zero stub for OUT[0], OUT[7], OUT[14] ([1, 1, 6, 1])
        self.zero_stub = nn.Conv2d(self.c9, 6, kernel_size=1, stride=1, padding=0, bias=True)
        with torch.no_grad():
            self.zero_stub.weight.zero_()
            assert self.zero_stub.bias is not None
            self.zero_stub.bias.zero_()
        self.zero_stub.weight.requires_grad_(False)
        self.zero_stub.bias.requires_grad_(False)

        # Training-only strippable heads (100% omitted at TVX1 export)
        if self.use_dino_proj:
            self.dino_proj: nn.Module | None = nn.Sequential(
                nn.Conv2d(nc, self.dino_mid, kernel_size=1, bias=True),
                nn.ReLU(inplace=False),
                nn.Conv2d(self.dino_mid, self.dino_dim, kernel_size=1, bias=True),
            )
        else:
            self.dino_proj = None

        if self.use_fg_aux:
            aux_mid = max(24, nc // 2)
            self.fg_aux: nn.Module | None = nn.Sequential(
                ConvBNReLU(nc, aux_mid, k=3, relu=True, bn=True),
                nn.Conv2d(aux_mid, 1, kernel_size=1, bias=True),
            )
            with torch.no_grad():
                nn.init.constant_(self.fg_aux[-1].bias, -2.1972246)
        else:
            self.fg_aux = None

    def strip_training_heads(self) -> None:
        """Drop training-only distillation/aux heads in-place."""
        self.dino_proj = None
        self.fg_aux = None
        self.use_dino_proj = False
        self.use_fg_aux = False

    def _forward_pyramid(self, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        h = self.s2(self.stem(x))
        h = self.s3_ext(self.s3(self.pool2(h)))
        c4 = self.s4_ext(self.s4(self.pool3(h)))
        c5 = self.s5_ext(self.s5(self.pool4(c4)))
        c6 = self.s6_ext(self.s6(self.pool5(c5)))
        c7 = self.s7(self.pool6(c6))

        l4 = self.lat4(c4)
        l5 = self.lat5(c5)
        l6 = self.lat6(c6)
        l7 = self.lat7(c7)

        td6 = self.td6(torch.cat([self.up7(l7), l6], dim=1))
        td5 = self.td5(torch.cat([self.up6(td6), l5], dim=1))
        td4 = self.td4(torch.cat([self.up5(td5), l4], dim=1))

        bu5 = self.bu5(torch.cat([self.bu_pool4(td4), td5], dim=1))
        bu6 = self.bu6(torch.cat([self.bu_pool5(bu5), td6], dim=1))
        bu7 = self.bu7(torch.cat([self.bu_pool6(bu6), l7], dim=1))

        s8 = self.s8(bu7)
        s9 = self.s9_pool(s8)
        return [td4, bu5, bu6, bu7, s8, s9], td4, bu5

    def forward_train(self, x: torch.Tensor) -> dict[str, Any]:
        """Forward returning per-scale contract heads (logits + probs) and training-only aux heads."""
        feats, p4, p5 = self._forward_pyramid(x)
        cls_logits = [head(f) for head, f in zip(self.cls_heads, feats)]
        box_deltas = [head(f) for head, f in zip(self.box_heads, feats)]
        obj_logits = [head(f) for head, f in zip(self.obj_heads, feats)]
        obj_probs = [torch.sigmoid(ol) for ol in obj_logits]
        zero = self.zero_stub(feats[5])  # [B, 6, 1, 1]

        dino_feat = self.dino_proj(p5) if self.dino_proj is not None else None
        fg_logits = self.fg_aux(p4) if self.fg_aux is not None else None

        return {
            "cls_logits": cls_logits,
            "box_deltas": box_deltas,
            "obj_logits": obj_logits,
            "obj_probs": obj_probs,
            "zero": zero,
            "dino_feat": dino_feat,
            "fg_logits": fg_logits,
        }

    def forward(
        self, x: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """Return `(cls_logits[0..5], box_deltas[0..5], obj_probs[0..5])` matching `Slot08AnchorCodec`."""
        out = self.forward_train(x)
        return out["cls_logits"], out["box_deltas"], out["obj_probs"]

    def forward_contract21(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return all 21 tensors in exact `SLOT08_SPEC` memory layout (WHCN reversed -> NCHW/NHWC)."""
        out = self.forward_train(x)
        zero = out["zero"]
        cls_l = out["cls_logits"]
        box_l = out["box_deltas"]
        obj_p = out["obj_probs"]
        # OUT[15..19] are WHCN [6, S, S, 1] == row-major (B, S, S, 6); OUT[20] is (B, 6, 1, 1)
        obj_nhwc = [p.permute(0, 2, 3, 1).contiguous() for p in obj_p[:5]] + [obj_p[5]]
        return (zero, *cls_l, zero, *box_l, zero, *obj_nhwc)

    def fold_imagenet_stem(self) -> None:
        """Fold ImageNet normalization for Slot #08 `x_hw = (u8 - 128) * in_scale` into `stem`."""
        fold_imagenet_stem_norm(
            self.stem,
            in_zp=SLOT08_SPEC.in_zp,
            in_scale=SLOT08_SPEC.in_scale,
        )

    def count_deploy_params(self) -> int:
        """Count parameters after algebraic QARepDBB/BN folding and stripping training heads."""
        total = 0
        for name, mod in self.named_modules():
            if name.startswith(("dino_proj", "fg_aux")):
                continue
            if isinstance(mod, QARepDBBBlock):
                total += mod.out_ch * mod.in_ch * 9 + mod.out_ch
            elif isinstance(mod, ConvBNReLU):
                total += mod.conv.out_channels * mod.conv.in_channels * mod.conv.kernel_size[0] * mod.conv.kernel_size[1] + mod.conv.out_channels
            elif isinstance(mod, DeconvBNReLU):
                total += mod.deconv.out_channels * mod.deconv.in_channels * mod.deconv.kernel_size[0] * mod.deconv.kernel_size[1] + mod.deconv.out_channels
            elif name == "zero_stub":
                total += mod.out_channels * mod.in_channels + mod.out_channels
        return total

    def config_dict(self) -> dict[str, Any]:
        return {
            "c1": self.c1,
            "c2": self.c2,
            "c3": self.c3,
            "c4": self.c4,
            "c5": self.c5,
            "c6": self.c6,
            "c7": self.c7,
            "c8": self.c8,
            "neck_ch": self.neck_ch,
            "s3_extra": self.s3_extra,
            "s4_extra": self.s4_extra,
            "s5_extra": self.s5_extra,
            "s6_extra": self.s6_extra,
            "head_k": self.head_k,
            "use_dino_proj": self.use_dino_proj,
            "dino_dim": self.dino_dim,
            "dino_mid": self.dino_mid,
            "use_fg_aux": self.use_fg_aux,
            "cls_prior_logit": self.cls_prior_logit,
            "obj_prior_logit": self.obj_prior_logit,
        }


def build_det_v5(**overrides: Any) -> FurNetWildDetv5:
    """Default Slot #08 FurNet-Wild-Det v5 configuration (`pool=0x0`, `nb <= 3,978,368 B`)."""
    cfg: dict[str, Any] = {
        "c1": 32,
        "c2": 48,
        "c3": 80,
        "c4": 112,
        "c5": 144,
        "c6": 160,
        "c7": 160,
        "c8": 160,
        "neck_ch": 112,
        "s3_extra": 1,
        "s4_extra": 0,
        "s5_extra": 0,
        "s6_extra": 0,
        "head_k": 3,
        "use_dino_proj": True,
        "dino_dim": 1024,
        "dino_mid": 256,
        "use_fg_aux": True,
    }
    cfg.update(overrides)
    return FurNetWildDetv5(**cfg)


build_smoke_det_v5 = build_det_v5
