# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""FurNet v5.1 (`#12 / #13`) pose architecture: QARepVGG+DBB + widened deep semantics + Net2WiderNet grafts + Folded-Graph QAT.

Shallow SRAM-critical channels are locked at `c1=32, c2=64` so the folded NPU graph stays at
`L=47, O=120, pool_size=0x0` on both slot #12 (416x288) and slot #13 (288x416), while deep semantic
channels widen to `backbone_channels=(32, 64, 112, 128), stage_ch=80, fpn_ch=128, p5_ch=96`.
Training-only heads (`fg_aux_*`, `dino_mask_token`, `dino_proj`) are never invoked in `forward()`
and are stripped during export / QAT conversion.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fursuit_pose.model import FursuitPoseNet, RepBlock
from wildlife_af.blocks import (
    ConvBNReLU,
    DeconvBNReLU,
    FusedQATConv2d,
    QARepDBBBlock,
    _fuse_conv_bn_fp64,
    _ste_round,
    convert_model_to_folded_qat,
    ste_fake_quant_per_ch_i8,
)

FG_PRIOR_BIAS = -2.1972246  # -log((1 - 0.1) / 0.1)

# Locked shallow SRAM-critical widths + widened deep semantic defaults (v5.1)
LOCKED_SHALLOW_CHANNELS: tuple[int, int] = (32, 64)
DEFAULT_BACKBONE_CHANNELS: tuple[int, int, int, int] = (32, 64, 112, 128)
DEFAULT_STAGE_CH: int = 80
DEFAULT_FPN_CH: int = 128
DEFAULT_P5_CH: int = 96

# Named width presets for zero-edit A/B checks and capacity rollback (#5)
WIDTH_PRESETS: dict[str, dict[str, Any]] = {
    "wide": {
        "backbone_channels": (32, 64, 112, 128),
        "stage_ch": 80,
        "fpn_ch": 128,
        "p5_ch": 96,
    },
    "narrow": {
        "backbone_channels": (32, 64, 96, 128),
        "stage_ch": 64,
        "fpn_ch": 96,
        "p5_ch": 64,
    },
    "v50": {
        "backbone_channels": (32, 64, 96, 96),
        "stage_ch": 64,
        "fpn_ch": 96,
        "p5_ch": 64,
    },
}


def resolve_width_preset(preset: str | None) -> dict[str, Any]:
    key = (preset or "wide").strip().lower()
    if key not in WIDTH_PRESETS:
        raise ValueError(f"Unknown width_preset {preset!r}; expected one of {sorted(WIDTH_PRESETS)}")
    cfg = WIDTH_PRESETS[key]
    return {
        "backbone_channels": tuple(int(v) for v in cfg["backbone_channels"]),
        "stage_ch": int(cfg["stage_ch"]),
        "fpn_ch": int(cfg["fpn_ch"]),
        "p5_ch": int(cfg["p5_ch"]),
    }


def ste_fake_quant_fixed_u8(x: torch.Tensor, scale: float, zp: int) -> torch.Tensor:
    """STE fake quantization onto Sony's exact fixed UINT8 contract grid."""
    xf = x.float()
    sc = float(scale)
    z = float(zp)
    q = _ste_round(xf / sc + z).clamp(0.0, 255.0)
    return ((q - z) * sc).to(dtype=x.dtype)


class FusedQATLinearHead(nn.Module):
    """Final linear 1x1 head with per-channel INT8 weight STE + fixed-contract UINT8 output STE."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        *,
        out_scale: float,
        out_zp: int,
        weight_qtype: str = "per_channel",
    ):
        super().__init__()
        if weight_qtype not in ("per_channel", "asymmetric"):
            raise ValueError(f"Unsupported weight_qtype: {weight_qtype}")
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.k = 1
        self.stride = 1
        self.pad = 0
        self.has_relu = False
        self.has_bn = False
        self.weight_qtype = weight_qtype
        self.qat_out_qp: tuple[float, int] = (float(out_scale), int(out_zp))
        self.conv = nn.Conv2d(self.in_ch, self.out_ch, kernel_size=1, stride=1, padding=0, bias=True)

    @classmethod
    def from_folded_weights(
        cls,
        w_eq: np.ndarray,
        b_eq: np.ndarray,
        *,
        out_scale: float,
        out_zp: int,
        weight_qtype: str = "per_channel",
        device: torch.device | None = None,
    ) -> "FusedQATLinearHead":
        oc, ic, kh, kw = w_eq.shape
        if kh != 1 or kw != 1:
            raise ValueError(f"Expected 1x1 linear head kernel, got {(kh, kw)}")
        mod = cls(
            ic,
            oc,
            out_scale=out_scale,
            out_zp=out_zp,
            weight_qtype=weight_qtype,
        )
        with torch.no_grad():
            mod.conv.weight.copy_(torch.from_numpy(w_eq))
            assert mod.conv.bias is not None
            mod.conv.bias.copy_(torch.from_numpy(b_eq))
        if device is not None:
            mod.to(device)
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight_qtype == "per_channel":
            wq = ste_fake_quant_per_ch_i8(self.conv.weight)
        else:
            from wildlife_af.blocks import ste_fake_quant_asym_u8

            w_min = self.conv.weight.detach().float().amin()
            w_max = self.conv.weight.detach().float().amax()
            wq = ste_fake_quant_asym_u8(self.conv.weight, w_min, w_max)
        y = F.conv2d(x, wq, self.conv.bias, stride=1, padding=0)
        return ste_fake_quant_fixed_u8(y, self.qat_out_qp[0], self.qat_out_qp[1])

    def get_equivalent_kernel_bias(self) -> tuple[np.ndarray, np.ndarray]:
        w = self.conv.weight.detach().cpu().float().numpy()
        assert self.conv.bias is not None
        b = self.conv.bias.detach().cpu().float().numpy()
        return np.ascontiguousarray(w), np.ascontiguousarray(b)


class PoseBranchV5(nn.Module):
    """QARepDBB 3x3 stack + 1x1 ConvBNReLU + linear 1x1 head."""

    def __init__(self, in_ch: int, mid_ch: int, out_ch: int, depth: int = 2):
        super().__init__()
        layers: list[nn.Module] = []
        ch = in_ch
        for _ in range(depth):
            layers.append(QARepDBBBlock(ch, mid_ch, k=3, relu=True))
            ch = mid_ch
        layers.append(ConvBNReLU(ch, mid_ch, k=1, relu=True, bn=True))
        layers.append(ConvBNReLU(mid_ch, out_ch, k=1, relu=False, bn=False))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def forward_with_penult(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        penult = self.net[:-1](x)
        return self.net[-1](penult), penult


class PoseStageV5(nn.Module):
    def __init__(self, in_ch: int, stage_ch: int, num_paf: int, num_hm: int, depth: int = 2):
        super().__init__()
        self.paf_branch = PoseBranchV5(in_ch, stage_ch, num_paf, depth=depth)
        self.hm_branch = PoseBranchV5(in_ch, stage_ch, num_hm, depth=depth)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.paf_branch(x), self.hm_branch(x)


class FurNetPoseV5(nn.Module):
    """FurNet v5.0/v5.1 pose network (`L=47, O=120, pool_size=0x0`) with locked shallow channels `(32, 64)`."""

    def __init__(
        self,
        num_paf: int = 40,
        num_hm: int = 19,
        backbone_channels: tuple[int, int, int, int] | list[int] | None = None,
        stage_ch: int | None = None,
        num_stages: int = 3,
        stage_depth: int = 2,
        fpn_ch: int | None = None,
        p5_ch: int | None = None,
        use_fg_aux: bool = True,
        use_dino_distill: bool = True,
        dino_dim: int = 1024,
        width_preset: str | None = None,
    ):
        super().__init__()
        preset_cfg = resolve_width_preset(width_preset)
        if backbone_channels is None:
            backbone_channels = preset_cfg["backbone_channels"]
        if stage_ch is None:
            stage_ch = preset_cfg["stage_ch"]
        if fpn_ch is None:
            fpn_ch = preset_cfg["fpn_ch"]
        if p5_ch is None:
            p5_ch = preset_cfg["p5_ch"]
        if len(backbone_channels) != 4:
            raise ValueError("backbone_channels must have length 4: (c1, c2, c3, c4)")
        if num_stages < 1:
            raise ValueError("num_stages must be >= 1")

        c1, c2, c3, c4 = (int(v) for v in backbone_channels)
        self.num_paf = int(num_paf)
        self.num_hm = int(num_hm)
        self.backbone_channels: tuple[int, int, int, int] = (c1, c2, c3, c4)
        self.stage_ch = int(stage_ch)
        self.num_stages = int(num_stages)
        self.stage_depth = int(stage_depth)
        self.fpn_ch = int(fpn_ch)
        self.p5_ch = int(p5_ch)
        self.p5_up_ch = max(16, self.p5_ch // 2)
        self.feat_ch = c3
        self.use_fg_aux = bool(use_fg_aux)
        self.use_dino_distill = bool(use_dino_distill)
        self.dino_dim = int(dino_dim)
        self.qat_mode = False
        self.qat_out_qp: dict[str, dict[str, float | int]] | None = None

        # Stride 1 -> 8 backbone using QARepDBBBlock (folds to identical Conv3x3+ReLU ops as v4.1)
        self.backbone = nn.Sequential(
            QARepDBBBlock(3, c1, k=3, relu=True),
            QARepDBBBlock(c1, c1, k=3, relu=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            QARepDBBBlock(c1, c2, k=3, relu=True),
            QARepDBBBlock(c2, c2, k=3, relu=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            QARepDBBBlock(c2, c3, k=3, relu=True),
            QARepDBBBlock(c3, c3, k=3, relu=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            QARepDBBBlock(c3, c4, k=3, relu=True),
            QARepDBBBlock(c4, c4, k=3, relu=True),
            QARepDBBBlock(c4, c3, k=3, relu=True),
        )

        # Stride 16 -> 32 -> 16 -> 8 FPN matching v4.1 topology
        up_ch = max(16, c3 // 2)
        self.fpn_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fpn_down1 = QARepDBBBlock(c3, self.fpn_ch, k=3, relu=True)
        self.fpn_down2 = QARepDBBBlock(self.fpn_ch, self.fpn_ch, k=3, relu=True)
        self.p5_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.p5_down1 = QARepDBBBlock(self.fpn_ch, self.p5_ch, k=3, relu=True)
        self.p5_down2 = QARepDBBBlock(self.p5_ch, self.p5_ch, k=3, relu=True)
        self.p5_up = DeconvBNReLU(self.p5_ch, self.p5_up_ch, k=2, stride=2, relu=True, bn=True)
        self.p4_fuse = QARepDBBBlock(self.fpn_ch + self.p5_up_ch, self.fpn_ch, k=3, relu=True)
        self.fpn_up = DeconvBNReLU(self.fpn_ch, up_ch, k=2, stride=2, relu=True, bn=True)
        self.fpn_fuse = QARepDBBBlock(c3 + up_ch, c3, k=3, relu=True)

        stages = [PoseStageV5(c3, self.stage_ch, self.num_paf, self.num_hm, depth=self.stage_depth)]
        for _ in range(1, self.num_stages):
            stages.append(
                PoseStageV5(
                    c3 + self.num_paf + self.num_hm,
                    self.stage_ch,
                    self.num_paf,
                    self.num_hm,
                    depth=self.stage_depth,
                )
            )
        self.stages = nn.ModuleList(stages)

        # Training-only export-strippable heads
        if self.use_fg_aux:
            aux_mid = max(16, c3 // 2)
            self.fg_aux_backbone: nn.Sequential | None = nn.Sequential(
                ConvBNReLU(c3, aux_mid, k=3, relu=True, bn=True),
                nn.Conv2d(aux_mid, 1, kernel_size=1, bias=True),
            )
            self.fg_aux_stage: nn.Conv2d | None = nn.Conv2d(self.stage_ch * 2, 1, kernel_size=1, bias=True)
            with torch.no_grad():
                nn.init.constant_(self.fg_aux_backbone[-1].bias, FG_PRIOR_BIAS)
                nn.init.constant_(self.fg_aux_stage.bias, FG_PRIOR_BIAS)
        else:
            self.fg_aux_backbone = None
            self.fg_aux_stage = None

        if self.use_dino_distill:
            self.dino_mask_token: nn.Parameter | None = nn.Parameter(torch.zeros(1, c3, 1, 1))
            nn.init.normal_(self.dino_mask_token, mean=0.0, std=0.02)
            self.dino_proj: nn.Sequential | None = nn.Sequential(
                nn.Conv2d(c3, 256, kernel_size=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=False),
                nn.Conv2d(256, self.dino_dim, kernel_size=1, bias=True),
            )
        else:
            self.dino_mask_token = None
            self.dino_proj = None

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        feat_s8 = self.backbone(x)
        p4 = self.fpn_pool(feat_s8)
        p4 = self.fpn_down1(p4)
        p4 = self.fpn_down2(p4)
        if (p4.shape[2] % 2 == 0) and (p4.shape[3] % 2 == 0):
            p5 = self.p5_pool(p4)
            p5 = self.p5_down1(p5)
            p5 = self.p5_down2(p5)
            p5_up = self.p5_up(p5)
            p4 = self.p4_fuse(torch.cat([p4, p5_up], dim=1))
        else:
            zeros_p5 = torch.zeros(
                (p4.shape[0], self.p5_up_ch, p4.shape[2], p4.shape[3]),
                dtype=p4.dtype,
                device=p4.device,
            )
            p4 = self.p4_fuse(torch.cat([p4, zeros_p5], dim=1))
        p4_up = self.fpn_up(p4)
        return self.fpn_fuse(torch.cat([feat_s8, p4_up], dim=1))

    def forward_all_stages(self, x: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        feat = self.extract_features(x)
        outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        paf, hm = self.stages[0](feat)
        outputs.append((paf, hm))
        for stage in self.stages[1:]:
            fused = torch.cat([feat, paf, hm], dim=1)
            paf, hm = stage(fused)
            outputs.append((paf, hm))
        return outputs

    def forward_train(
        self,
        x: torch.Tensor,
        *,
        mask_prob: float = 0.35,
        run_dino: bool = True,
        dino_pos_mask: torch.Tensor | None = None,
        return_feat: bool = False,
    ) -> (
        tuple[list[tuple[torch.Tensor, torch.Tensor]], list[torch.Tensor], torch.Tensor | None, torch.Tensor | None]
        | tuple[list[tuple[torch.Tensor, torch.Tensor]], list[torch.Tensor], torch.Tensor | None, torch.Tensor | None, torch.Tensor]
    ):
        """Training forward returning stage outputs, fg_aux logits, MGD dino features, keep_mask (and optional stride-8 feat)."""
        feat = self.extract_features(x)
        outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        fg_logits: list[torch.Tensor] = []

        if self.use_fg_aux and self.fg_aux_backbone is not None:
            fg_logits.append(self.fg_aux_backbone(feat))

        dino_feat: torch.Tensor | None = None
        keep_mask: torch.Tensor | None = None
        if run_dino and self.use_dino_distill and self.dino_proj is not None and self.dino_mask_token is not None:
            if dino_pos_mask is not None:
                pos_idx = torch.where(dino_pos_mask.bool())[0]
            else:
                pos_idx = None
            if pos_idx is None or pos_idx.numel() > 0:
                feat_sub = feat if pos_idx is None else feat[pos_idx]
                if self.training and mask_prob > 0.0:
                    keep_mask = (
                        torch.rand((feat_sub.shape[0], 1, feat_sub.shape[2], feat_sub.shape[3]), device=feat_sub.device)
                        >= float(mask_prob)
                    ).to(dtype=feat_sub.dtype)
                    tok = self.dino_mask_token.to(dtype=feat_sub.dtype)
                    feat_masked = feat_sub * keep_mask + tok * (1.0 - keep_mask)
                else:
                    feat_masked = feat_sub
                dino_feat = self.dino_proj(feat_masked)

        last_idx = len(self.stages) - 1
        paf = hm = None
        for idx, stage in enumerate(self.stages):
            inp = feat if idx == 0 else torch.cat([feat, paf, hm], dim=1)
            if idx == last_idx and self.use_fg_aux and self.fg_aux_stage is not None:
                paf, pen_paf = stage.paf_branch.forward_with_penult(inp)
                hm, pen_hm = stage.hm_branch.forward_with_penult(inp)
                fg_logits.append(self.fg_aux_stage(torch.cat([pen_paf, pen_hm], dim=1)))
            else:
                paf, hm = stage(inp)
            outputs.append((paf, hm))
        if return_feat:
            return outputs, fg_logits, dino_feat, keep_mask, feat
        return outputs, fg_logits, dino_feat, keep_mask

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Clean inference forward emitting `(paf, hm)` only — zero training-only ops."""
        return self.forward_all_stages(x)[-1]

    def config_dict(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "num_paf": self.num_paf,
            "num_hm": self.num_hm,
            "backbone_channels": list(self.backbone_channels),
            "stage_ch": self.stage_ch,
            "num_stages": self.num_stages,
            "stage_depth": self.stage_depth,
            "fpn_ch": self.fpn_ch,
            "p5_ch": self.p5_ch,
            "use_fg_aux": self.use_fg_aux,
            "use_dino_distill": self.use_dino_distill,
            "dino_dim": self.dino_dim,
        }
        if self.qat_mode:
            cfg["qat_mode"] = True
            if self.qat_out_qp is not None:
                cfg["qat_out_qp"] = copy.deepcopy(self.qat_out_qp)
        return cfg


def _concat_in_map(src_blocks: Sequence[int], dst_blocks: Sequence[int], *, label: str = "concat") -> list[int]:
    """Build destination input-channel indices for concatenated blocks (preserving block offsets)."""
    if len(src_blocks) != len(dst_blocks):
        raise ValueError(f"{label}: block count mismatch {len(src_blocks)} vs {len(dst_blocks)}")
    idx: list[int] = []
    dst_off = 0
    for sb, db in zip(src_blocks, dst_blocks):
        sb_i, db_i = int(sb), int(db)
        if sb_i > db_i:
            raise ValueError(f"{label}: source block {sb_i} wider than destination block {db_i}")
        idx.extend(range(dst_off, dst_off + sb_i))
        dst_off += db_i
    return idx


def _init_bn_identity(
    bn: nn.BatchNorm2d,
    *,
    weight_val: float = 1.0,
    mask_indices: torch.Tensor | None = None,
) -> None:
    with torch.no_grad():
        eps = float(bn.eps)
        if mask_indices is None:
            bn.weight.fill_(weight_val)
            bn.bias.zero_()
            bn.running_mean.zero_()
            bn.running_var.fill_(1.0 - eps)
            bn.num_batches_tracked.zero_()
        else:
            bn.weight[mask_indices] = weight_val
            bn.bias[mask_indices] = 0.0
            bn.running_mean[mask_indices] = 0.0
            bn.running_var[mask_indices] = 1.0 - eps


def _complement_idx(n_total: int, used: list[int], device: torch.device) -> torch.Tensor:
    used_set = set(used)
    return torch.tensor([i for i in range(n_total) if i not in used_set], dtype=torch.long, device=device)


def _graft_conv_weight_block(
    dst_w: torch.Tensor,
    src_w: torch.Tensor,
    in_idx: list[int],
    out_idx: list[int],
    *,
    new_out_std: float | None = None,
    new_in_std: float = 0.0,
) -> None:
    """Copy `src_w (O_s, I_s, kH, kW)` into `dst_w (O_d, I_d, kH, kW)` at `(out_idx, in_idx)`.

    Zeroes `(old_out, new_in)` so uninitialized upstream channels cannot perturb grafted outputs.
    Leaves `new_out` rows either Kaiming-initialized (`new_out_std=None`) or zeroed (`0.0`).
    """
    dev = dst_w.device
    dt = dst_w.dtype
    oi = torch.tensor(out_idx, dtype=torch.long, device=dev)
    ii = torch.tensor(in_idx, dtype=torch.long, device=dev)
    with torch.no_grad():
        if new_out_std is not None:
            if new_out_std == 0.0:
                dst_w.zero_()
            else:
                nn.init.normal_(dst_w, mean=0.0, std=new_out_std)
        dst_w[oi] = 0.0
        if new_in_std > 0.0:
            new_ii = _complement_idx(dst_w.shape[1], in_idx, dev)
            if new_ii.numel() > 0:
                dst_w[oi[:, None], new_ii[None, :]] = (
                    torch.randn((oi.numel(), new_ii.numel(), dst_w.shape[2], dst_w.shape[3]), device=dev, dtype=dt)
                    * float(new_in_std)
                )
        dst_w[oi[:, None], ii[None, :]] = src_w.to(device=dev, dtype=dt)


def _graft_bn_block(
    dst_bn: nn.BatchNorm2d,
    src_bn: nn.BatchNorm2d,
    out_idx: list[int],
    *,
    new_weight_val: float = 1e-3,
) -> None:
    dev = dst_bn.weight.device
    dt = dst_bn.weight.dtype
    oi = torch.tensor(out_idx, dtype=torch.long, device=dev)
    new_oi = _complement_idx(dst_bn.num_features, out_idx, dev)
    with torch.no_grad():
        dst_bn.eps = float(src_bn.eps)
        dst_bn.weight[oi] = src_bn.weight.detach().to(device=dev, dtype=dt)
        dst_bn.bias[oi] = src_bn.bias.detach().to(device=dev, dtype=dt)
        dst_bn.running_mean[oi] = src_bn.running_mean.detach().to(device=dev, dtype=dt)
        dst_bn.running_var[oi] = src_bn.running_var.detach().to(device=dev, dtype=dt)
        dst_bn.num_batches_tracked.copy_(src_bn.num_batches_tracked.detach().to(device=dev))
        if new_oi.numel() > 0:
            _init_bn_identity(dst_bn, weight_val=new_weight_val, mask_indices=new_oi)


def _graft_conv_bn_relu_wider(
    dst: ConvBNReLU,
    src: ConvBNReLU,
    in_idx: list[int],
    out_idx: list[int],
    *,
    new_weight_val: float = 1e-3,
    linear_new_in_std: float = 0.0,
) -> None:
    if dst.has_bn != src.has_bn:
        raise ValueError(f"ConvBNReLU has_bn mismatch: dst={dst.has_bn} vs src={src.has_bn}")
    if dst.has_bn:
        assert isinstance(dst.bn, nn.BatchNorm2d) and isinstance(src.bn, nn.BatchNorm2d)
        _graft_conv_weight_block(dst.conv.weight, src.conv.weight, in_idx, out_idx, new_out_std=None)
        _graft_bn_block(dst.bn, src.bn, out_idx, new_weight_val=new_weight_val)
    else:
        _graft_conv_weight_block(
            dst.conv.weight,
            src.conv.weight,
            in_idx,
            out_idx,
            new_out_std=None,
            new_in_std=linear_new_in_std,
        )
        assert dst.conv.bias is not None and src.conv.bias is not None
        oi = torch.tensor(out_idx, dtype=torch.long, device=dst.conv.bias.device)
        new_oi = _complement_idx(dst.conv.out_channels, out_idx, dst.conv.bias.device)
        with torch.no_grad():
            dst.conv.bias[oi] = src.conv.bias.detach().to(device=dst.conv.bias.device, dtype=dst.conv.bias.dtype)
            if new_oi.numel() > 0:
                dst.conv.bias[new_oi] = 0.0


def _graft_deconv_bn_relu_wider(
    dst: DeconvBNReLU,
    src: DeconvBNReLU,
    in_idx: list[int],
    out_idx: list[int],
    *,
    new_weight_val: float = 1e-3,
) -> None:
    """Net2WiderNet graft for DeconvBNReLU using PyTorch ConvTranspose2d layout `(Ic, Oc, kH, kW)`."""
    if dst.has_bn != src.has_bn:
        raise ValueError(f"DeconvBNReLU has_bn mismatch: dst={dst.has_bn} vs src={src.has_bn}")
    dev = dst.deconv.weight.device
    dt = dst.deconv.weight.dtype
    ii = torch.tensor(in_idx, dtype=torch.long, device=dev)
    oi = torch.tensor(out_idx, dtype=torch.long, device=dev)
    with torch.no_grad():
        # Zero (new_in, old_out) and (old_in, old_out) before copying exact source slice;
        # leave new_out channels Kaiming-initialized (gated by tiny BN weight `1e-3`).
        dst.deconv.weight[:, oi] = 0.0
        dst.deconv.weight[ii[:, None], oi[None, :]] = src.deconv.weight.detach().to(device=dev, dtype=dt)
        if dst.has_bn:
            assert isinstance(dst.bn, nn.BatchNorm2d) and isinstance(src.bn, nn.BatchNorm2d)
            _graft_bn_block(dst.bn, src.bn, out_idx, new_weight_val=new_weight_val)
        else:
            assert dst.deconv.bias is not None and src.deconv.bias is not None
            new_oi = _complement_idx(dst.deconv.out_channels, out_idx, dev)
            dst.deconv.bias[oi] = src.deconv.bias.detach().to(device=dev, dtype=dt)
            if new_oi.numel() > 0:
                dst.deconv.bias[new_oi] = 0.0


def _graft_rep_to_qarepdbb(
    dst: QARepDBBBlock,
    src: nn.Module,
    in_idx: list[int] | None = None,
    out_idx: list[int] | None = None,
) -> None:
    if isinstance(src, RepBlock):
        w_np, b_np = src.get_equivalent_kernel_bias()
        w_eq = torch.from_numpy(w_np)
        b_eq = torch.from_numpy(b_np)
    else:
        raise TypeError(f"Expected RepBlock source for QARepDBB graft, got {type(src)}")

    in_i = list(range(src.in_ch)) if in_idx is None else list(in_idx)
    out_i = list(range(src.out_ch)) if out_idx is None else list(out_idx)
    if len(in_i) != src.in_ch or len(out_i) != src.out_ch:
        raise ValueError(f"Rep->QARepDBB index len mismatch: in={len(in_i)}/{src.in_ch}, out={len(out_i)}/{src.out_ch}")

    dev = dst.rbr_3x3[0].weight.device
    oi = torch.tensor(out_i, dtype=torch.long, device=dev)
    new_oi = _complement_idx(dst.out_ch, out_i, dev)

    with torch.no_grad():
        # Primary 3x3 branch carries exact folded RepBlock weights on (out_idx, in_idx);
        # new_out rows stay Kaiming-initialized behind a tiny BN gate (1e-3) for gradient symmetry breaking.
        _graft_conv_weight_block(dst.rbr_3x3[0].weight, w_eq, in_i, out_i, new_out_std=None)
        bn3 = dst.rbr_3x3[1]
        _init_bn_identity(bn3, weight_val=1.0, mask_indices=oi)
        bn3.bias[oi] = b_eq.to(device=dev, dtype=bn3.bias.dtype)
        bn3.num_batches_tracked.zero_()
        if new_oi.numel() > 0:
            _init_bn_identity(bn3, weight_val=1e-3, mask_indices=new_oi)

        pbn = dst.post_bn
        _init_bn_identity(pbn, weight_val=1.0)

        # Keep Kaiming init on rbr_1x1/rbr_1x3/rbr_3x1 with tiny BN weights (1e-3).
        # Zero (old_out, new_in) only isn't strictly required because of 1e-3 gate,
        # but keeps Step-0 parity ultra tight across widened deep layers.
        ii = torch.tensor(in_i, dtype=torch.long, device=dev)
        new_ii = _complement_idx(dst.in_ch, in_i, dev)
        for bname in ("rbr_1x1", "rbr_1x3", "rbr_3x1"):
            conv_b = getattr(dst, bname)[0]
            if new_ii.numel() > 0:
                conv_b.weight[oi[:, None], new_ii[None, :]] = 0.0
            bn_b = getattr(dst, bname)[1]
            _init_bn_identity(bn_b, weight_val=1e-3)

        if dst.rbr_id is not None:
            _init_bn_identity(dst.rbr_id, weight_val=1e-3)


def _graft_qarepdbb_wider(
    dst: QARepDBBBlock,
    src: QARepDBBBlock,
    in_idx: list[int],
    out_idx: list[int],
    *,
    new_weight_val: float = 1e-3,
) -> None:
    """Block-offset-aware Net2WiderNet graft from a trained QARepDBBBlock into a wider QARepDBBBlock.

    Handles the case where `src.rbr_id is not None` while `dst.rbr_id is None` (e.g. `backbone[9]`
    and `backbone[11]` when widening `(32, 64, 96, 96) -> (32, 64, 112, 128)`) by algebraically
    folding `src.rbr_id` into `dst.rbr_3x3` while keeping `1x1/1x3/3x1` and `post_bn` verbatim.
    """
    if len(in_idx) != src.in_ch or len(out_idx) != src.out_ch:
        raise ValueError(f"QARepDBB->QARepDBB index len mismatch: in={len(in_idx)}/{src.in_ch}, out={len(out_idx)}/{src.out_ch}")
    dev = dst.rbr_3x3[0].weight.device
    oi = torch.tensor(out_idx, dtype=torch.long, device=dev)
    ii = torch.tensor(in_idx, dtype=torch.long, device=dev)
    new_oi = _complement_idx(dst.out_ch, out_idx, dev)
    new_ii = _complement_idx(dst.in_ch, in_idx, dev)

    with torch.no_grad():
        if src.rbr_id is not None and dst.rbr_id is None:
            # Algebraically fold src.rbr_3x3 + src.rbr_id -> dst.rbr_3x3 (preserving 1x1/1x3/3x1/post_bn verbatim)
            w3_f, b3_f = _fuse_conv_bn_fp64(src.rbr_3x3[0], src.rbr_3x3[1])
            bn_id = src.rbr_id
            g_id = bn_id.weight.detach().to(dtype=torch.float64)
            bt_id = bn_id.bias.detach().to(dtype=torch.float64)
            rm_id = bn_id.running_mean.detach().to(dtype=torch.float64)
            rv_id = bn_id.running_var.detach().to(dtype=torch.float64)
            inv_std_id = g_id / torch.sqrt(rv_id + float(bn_id.eps))
            diag_idx = torch.arange(src.in_ch, device=w3_f.device)
            w3_f = w3_f.clone()
            w3_f[diag_idx, diag_idx, 1, 1] = w3_f[diag_idx, diag_idx, 1, 1] + inv_std_id
            b3_f = b3_f + (bt_id - rm_id * inv_std_id)

            _graft_conv_weight_block(dst.rbr_3x3[0].weight, w3_f.float(), in_idx, out_idx, new_out_std=None)
            bn3 = dst.rbr_3x3[1]
            _init_bn_identity(bn3, weight_val=1.0, mask_indices=oi)
            bn3.bias[oi] = b3_f.float().to(device=dev, dtype=bn3.bias.dtype)
            bn3.num_batches_tracked.copy_(src.rbr_3x3[1].num_batches_tracked.detach().to(device=dev))
            if new_oi.numel() > 0:
                _init_bn_identity(bn3, weight_val=new_weight_val, mask_indices=new_oi)
        else:
            _graft_conv_weight_block(dst.rbr_3x3[0].weight, src.rbr_3x3[0].weight, in_idx, out_idx, new_out_std=None)
            _graft_bn_block(dst.rbr_3x3[1], src.rbr_3x3[1], out_idx, new_weight_val=new_weight_val)

            if dst.rbr_id is not None:
                if src.rbr_id is not None:
                    _graft_bn_block(dst.rbr_id, src.rbr_id, out_idx, new_weight_val=new_weight_val)
                else:
                    _init_bn_identity(dst.rbr_id, weight_val=new_weight_val)

        for bname in ("rbr_1x1", "rbr_1x3", "rbr_3x1"):
            dst_seq = getattr(dst, bname)
            src_seq = getattr(src, bname)
            _graft_conv_weight_block(dst_seq[0].weight, src_seq[0].weight, in_idx, out_idx, new_out_std=None)
            if new_ii.numel() > 0:
                dst_seq[0].weight[oi[:, None], new_ii[None, :]] = 0.0
            _graft_bn_block(dst_seq[1], src_seq[1], out_idx, new_weight_val=new_weight_val)

        _graft_bn_block(dst.post_bn, src.post_bn, out_idx, new_weight_val=1.0)


def graft_v4_1_into_v5(v5_model: FurNetPoseV5, v4_ckpt_path: str | Path) -> dict[str, Any]:
    """Surgically graft a trained `v4.1` `FursuitPoseNet` checkpoint into `FurNetPoseV5` (same or wider channels).

    Performs Block-Offset-Aware Net2WiderNet channel mapping across `p4_fuse`, `fpn_fuse`,
    `stages[1..]`, `fg_aux_stage`, and `DeconvBNReLU` `(Ic, Oc, kH, kW)` layout so step-0
    forward difference vs `v4.1` is `< 5e-3` while keeping DBB side branches and newly added
    channels live for fine-tuning.
    """
    ckpt = torch.load(Path(v4_ckpt_path), map_location="cpu", weights_only=False)
    v4_model = FursuitPoseNet(**ckpt["config"])
    v4_model.load_state_dict(ckpt["state_dict"], strict=True)
    v4_model.eval()

    if not v4_model.use_repvgg or not v4_model.use_fpn or not v4_model.use_p5:
        raise ValueError("graft_v4_1_into_v5 expects a v4/v4.1 checkpoint (use_repvgg=use_fpn=use_p5=True)")
    if v5_model.num_paf != v4_model.num_paf or v5_model.num_hm != v4_model.num_hm:
        raise ValueError("PAF/HM output channel count mismatch between v4.1 and v5")
    if v5_model.num_stages != v4_model.num_stages:
        raise ValueError(f"num_stages mismatch: dst={v5_model.num_stages} vs src={v4_model.num_stages}")

    if v4_model.backbone_channels is not None:
        sc1, sc2, sc3, sc4 = (int(v) for v in v4_model.backbone_channels)
    else:
        sc1, sc2, sc3, sc4 = v4_model.base_ch, v4_model.base_ch * 2, v4_model.base_ch * 3, v4_model.base_ch * 3
    dc1, dc2, dc3, dc4 = v5_model.backbone_channels
    s_fpn, d_fpn = int(v4_model.fpn_ch), int(v5_model.fpn_ch)
    s_p5, d_p5 = int(v4_model.p5_ch), int(v5_model.p5_ch)
    s_p5_up, d_p5_up = int(v4_model.p5_up_ch), int(v5_model.p5_up_ch)
    s_up, d_up = max(16, sc3 // 2), max(16, dc3 // 2)
    s_st, d_st = int(v4_model.stage_ch), int(v5_model.stage_ch)

    for lbl, sv, dv in (
        ("c1", sc1, dc1), ("c2", sc2, dc2), ("c3", sc3, dc3), ("c4", sc4, dc4),
        ("fpn_ch", s_fpn, d_fpn), ("p5_ch", s_p5, d_p5), ("p5_up_ch", s_p5_up, d_p5_up),
        ("up_ch", s_up, d_up), ("stage_ch", s_st, d_st),
    ):
        if sv > dv:
            raise ValueError(f"graft_v4_1_into_v5: source {lbl}={sv} > dest {lbl}={dv}")

    grafted_blocks = 0
    copied_modules = 0
    widened_layers: list[str] = []
    offset_mapped_layers: list[str] = []

    bb_ch_spec: dict[int, tuple[int, int, int, int]] = {
        0: (3, 3, sc1, dc1),
        1: (sc1, dc1, sc1, dc1),
        3: (sc1, dc1, sc2, dc2),
        4: (sc2, dc2, sc2, dc2),
        6: (sc2, dc2, sc3, dc3),
        7: (sc3, dc3, sc3, dc3),
        9: (sc3, dc3, sc4, dc4),
        10: (sc4, dc4, sc4, dc4),
        11: (sc4, dc4, sc3, dc3),
    }
    for i, (dst_m, src_m) in enumerate(zip(v5_model.backbone, v4_model.backbone)):
        if isinstance(dst_m, QARepDBBBlock):
            si, di, so, do = bb_ch_spec[i]
            _graft_rep_to_qarepdbb(dst_m, src_m, list(range(si)), list(range(so)))
            grafted_blocks += 1
            if si != di or so != do:
                widened_layers.append(f"backbone.{i}")
        elif not isinstance(dst_m, nn.MaxPool2d):
            raise TypeError(f"Unexpected backbone[{i}] module: {type(dst_m)}")

    fpn_specs: list[tuple[str, list[int], list[int], bool, bool]] = [
        ("fpn_down1", list(range(sc3)), list(range(s_fpn)), sc3 != dc3 or s_fpn != d_fpn, False),
        ("fpn_down2", list(range(s_fpn)), list(range(s_fpn)), s_fpn != d_fpn, False),
        ("p5_down1", list(range(s_fpn)), list(range(s_p5)), s_fpn != d_fpn or s_p5 != d_p5, False),
        ("p5_down2", list(range(s_p5)), list(range(s_p5)), s_p5 != d_p5, False),
        (
            "p4_fuse",
            _concat_in_map((s_fpn, s_p5_up), (d_fpn, d_p5_up), label="p4_fuse"),
            list(range(s_fpn)),
            s_fpn != d_fpn or s_p5_up != d_p5_up,
            s_fpn != d_fpn,
        ),
        (
            "fpn_fuse",
            _concat_in_map((sc3, s_up), (dc3, d_up), label="fpn_fuse"),
            list(range(sc3)),
            sc3 != dc3 or s_up != d_up,
            sc3 != dc3,
        ),
    ]
    for attr, in_i, out_i, is_wide, is_off in fpn_specs:
        _graft_rep_to_qarepdbb(getattr(v5_model, attr), getattr(v4_model, attr), in_i, out_i)
        grafted_blocks += 1
        if is_wide:
            widened_layers.append(attr)
        if is_off:
            offset_mapped_layers.append(attr)

    for attr, si, di, so, do in (
        ("p5_up", s_p5, d_p5, s_p5_up, d_p5_up),
        ("fpn_up", s_fpn, d_fpn, s_up, d_up),
    ):
        _graft_deconv_bn_relu_wider(getattr(v5_model, attr), getattr(v4_model, attr), list(range(si)), list(range(so)))
        copied_modules += 1
        if si != di or so != do:
            widened_layers.append(attr)

    for s_idx, (dst_st, src_st) in enumerate(zip(v5_model.stages, v4_model.stages)):
        if s_idx == 0:
            st0_in = list(range(sc3))
            st_off = False
            st_in_wide = sc3 != dc3
        else:
            st0_in = _concat_in_map(
                (sc3, v4_model.num_paf, v4_model.num_hm),
                (dc3, v5_model.num_paf, v5_model.num_hm),
                label=f"stages.{s_idx}",
            )
            st_off = sc3 != dc3
            st_in_wide = sc3 != dc3
        for bname in ("paf_branch", "hm_branch"):
            dst_net = getattr(dst_st, bname).net
            src_net = getattr(src_st, bname).net
            if len(dst_net) != len(src_net):
                raise ValueError(f"Stage {s_idx}.{bname} length mismatch: {len(dst_net)} vs {len(src_net)}")
            for l_idx, (dst_l, src_l) in enumerate(zip(dst_net, src_net)):
                l_in = st0_in if l_idx == 0 else list(range(s_st))
                if isinstance(dst_l, QARepDBBBlock):
                    _graft_rep_to_qarepdbb(dst_l, src_l, l_in, list(range(s_st)))
                    grafted_blocks += 1
                    if st_in_wide or s_st != d_st:
                        widened_layers.append(f"stages.{s_idx}.{bname}.net.{l_idx}")
                    if l_idx == 0 and st_off:
                        offset_mapped_layers.append(f"stages.{s_idx}.{bname}.net.{l_idx}")
                elif isinstance(dst_l, ConvBNReLU):
                    out_ch_s = s_st if dst_l.has_bn else int(src_l.conv.out_channels)
                    _graft_conv_bn_relu_wider(
                        dst_l,
                        src_l,
                        list(range(s_st)),
                        list(range(out_ch_s)),
                        linear_new_in_std=1e-4 if (not dst_l.has_bn and s_st != d_st) else 0.0,
                    )
                    copied_modules += 1
                    if s_st != d_st:
                        widened_layers.append(f"stages.{s_idx}.{bname}.net.{l_idx}")
                else:
                    raise TypeError(f"Unexpected stage module: {type(dst_l)}")

    if v5_model.use_fg_aux and v4_model.use_fg_aux:
        assert v5_model.fg_aux_backbone is not None and v4_model.fg_aux_backbone is not None
        assert v5_model.fg_aux_stage is not None and v4_model.fg_aux_stage is not None
        s_aux_mid = max(16, sc3 // 2)
        d_aux_mid = max(16, dc3 // 2)
        _graft_conv_bn_relu_wider(
            v5_model.fg_aux_backbone[0],
            v4_model.fg_aux_backbone[0],
            list(range(sc3)),
            list(range(s_aux_mid)),
        )
        _graft_conv_weight_block(
            v5_model.fg_aux_backbone[1].weight,
            v4_model.fg_aux_backbone[1].weight,
            list(range(s_aux_mid)),
            [0],
            new_out_std=0.0,
        )
        assert v5_model.fg_aux_backbone[1].bias is not None and v4_model.fg_aux_backbone[1].bias is not None
        with torch.no_grad():
            v5_model.fg_aux_backbone[1].bias.copy_(
                v4_model.fg_aux_backbone[1].bias.detach().to(
                    device=v5_model.fg_aux_backbone[1].bias.device,
                    dtype=v5_model.fg_aux_backbone[1].bias.dtype,
                )
            )
        fg_st_in = _concat_in_map((s_st, s_st), (d_st, d_st), label="fg_aux_stage")
        _graft_conv_weight_block(
            v5_model.fg_aux_stage.weight,
            v4_model.fg_aux_stage.weight,
            fg_st_in,
            [0],
            new_out_std=0.0,
        )
        assert v5_model.fg_aux_stage.bias is not None and v4_model.fg_aux_stage.bias is not None
        with torch.no_grad():
            v5_model.fg_aux_stage.bias.copy_(
                v4_model.fg_aux_stage.bias.detach().to(
                    device=v5_model.fg_aux_stage.bias.device,
                    dtype=v5_model.fg_aux_stage.bias.dtype,
                )
            )
        copied_modules += 2
        if sc3 != dc3 or s_aux_mid != d_aux_mid:
            widened_layers.append("fg_aux_backbone")
        if s_st != d_st:
            widened_layers.append("fg_aux_stage")
            offset_mapped_layers.append("fg_aux_stage")

    return {
        "source_ckpt": str(v4_ckpt_path),
        "src_backbone_channels": [sc1, sc2, sc3, sc4],
        "dst_backbone_channels": list(v5_model.backbone_channels),
        "src_dims": {"stage_ch": s_st, "fpn_ch": s_fpn, "p5_ch": s_p5, "p5_up_ch": s_p5_up, "up_ch": s_up},
        "dst_dims": {"stage_ch": d_st, "fpn_ch": d_fpn, "p5_ch": d_p5, "p5_up_ch": d_p5_up, "up_ch": d_up},
        "grafted_qarepdbb_blocks": grafted_blocks,
        "copied_modules": copied_modules,
        "widened_layers": widened_layers,
        "offset_mapped_layers": offset_mapped_layers,
    }


def graft_v5_into_wider_v5(dst_v5_model: FurNetPoseV5, src_v5: str | Path | FurNetPoseV5) -> dict[str, Any]:
    """Block-Offset-Aware Net2WiderNet surgical graft from a pre-QAT `FurNetPoseV5` into a same/wider `FurNetPoseV5`.

    Handles Concat channel-offset mapping across `p4_fuse`, `fpn_fuse`, `stages[1..]`, `fg_aux_stage`,
    `DeconvBNReLU` `(Ic, Oc, kH, kW)` layout, and `rbr_id` folding when `src` has identity BN and
    `dst` changes `in_ch != out_ch` (`backbone[9]`, `backbone[11]`).
    """
    src_label = str(src_v5) if isinstance(src_v5, (str, Path)) else "<in-memory FurNetPoseV5>"
    if isinstance(src_v5, (str, Path)):
        src_model, _ckpt = load_v5_checkpoint(src_v5)
    else:
        src_model = src_v5
    if src_model.qat_mode:
        raise ValueError("graft_v5_into_wider_v5 expects a pre-QAT FurNetPoseV5 source (QARepDBBBlock layers)")
    if dst_v5_model.qat_mode:
        raise ValueError("graft_v5_into_wider_v5 expects a pre-QAT FurNetPoseV5 destination")
    if dst_v5_model.num_paf != src_model.num_paf or dst_v5_model.num_hm != src_model.num_hm:
        raise ValueError("PAF/HM output channel count mismatch between source and destination v5")
    if dst_v5_model.num_stages != src_model.num_stages:
        raise ValueError(f"num_stages mismatch: dst={dst_v5_model.num_stages} vs src={src_model.num_stages}")

    sc1, sc2, sc3, sc4 = src_model.backbone_channels
    dc1, dc2, dc3, dc4 = dst_v5_model.backbone_channels
    s_fpn, d_fpn = int(src_model.fpn_ch), int(dst_v5_model.fpn_ch)
    s_p5, d_p5 = int(src_model.p5_ch), int(dst_v5_model.p5_ch)
    s_p5_up, d_p5_up = int(src_model.p5_up_ch), int(dst_v5_model.p5_up_ch)
    s_up, d_up = max(16, sc3 // 2), max(16, dc3 // 2)
    s_st, d_st = int(src_model.stage_ch), int(dst_v5_model.stage_ch)

    for lbl, sv, dv in (
        ("c1", sc1, dc1), ("c2", sc2, dc2), ("c3", sc3, dc3), ("c4", sc4, dc4),
        ("fpn_ch", s_fpn, d_fpn), ("p5_ch", s_p5, d_p5), ("p5_up_ch", s_p5_up, d_p5_up),
        ("up_ch", s_up, d_up), ("stage_ch", s_st, d_st),
    ):
        if sv > dv:
            raise ValueError(f"graft_v5_into_wider_v5: source {lbl}={sv} > dest {lbl}={dv}")

    grafted_blocks = 0
    copied_modules = 0
    widened_layers: list[str] = []
    offset_mapped_layers: list[str] = []
    folded_id_layers: list[str] = []

    bb_ch_spec: dict[int, tuple[int, int, int, int]] = {
        0: (3, 3, sc1, dc1),
        1: (sc1, dc1, sc1, dc1),
        3: (sc1, dc1, sc2, dc2),
        4: (sc2, dc2, sc2, dc2),
        6: (sc2, dc2, sc3, dc3),
        7: (sc3, dc3, sc3, dc3),
        9: (sc3, dc3, sc4, dc4),
        10: (sc4, dc4, sc4, dc4),
        11: (sc4, dc4, sc3, dc3),
    }
    for i, (dst_m, src_m) in enumerate(zip(dst_v5_model.backbone, src_model.backbone)):
        if isinstance(dst_m, QARepDBBBlock):
            assert isinstance(src_m, QARepDBBBlock)
            si, di, so, do = bb_ch_spec[i]
            if src_m.rbr_id is not None and dst_m.rbr_id is None:
                folded_id_layers.append(f"backbone.{i}")
            _graft_qarepdbb_wider(dst_m, src_m, list(range(si)), list(range(so)))
            grafted_blocks += 1
            if si != di or so != do:
                widened_layers.append(f"backbone.{i}")
        elif not isinstance(dst_m, nn.MaxPool2d):
            raise TypeError(f"Unexpected backbone[{i}] module: {type(dst_m)}")

    fpn_specs: list[tuple[str, list[int], list[int], bool, bool]] = [
        ("fpn_down1", list(range(sc3)), list(range(s_fpn)), sc3 != dc3 or s_fpn != d_fpn, False),
        ("fpn_down2", list(range(s_fpn)), list(range(s_fpn)), s_fpn != d_fpn, False),
        ("p5_down1", list(range(s_fpn)), list(range(s_p5)), s_fpn != d_fpn or s_p5 != d_p5, False),
        ("p5_down2", list(range(s_p5)), list(range(s_p5)), s_p5 != d_p5, False),
        (
            "p4_fuse",
            _concat_in_map((s_fpn, s_p5_up), (d_fpn, d_p5_up), label="p4_fuse"),
            list(range(s_fpn)),
            s_fpn != d_fpn or s_p5_up != d_p5_up,
            s_fpn != d_fpn,
        ),
        (
            "fpn_fuse",
            _concat_in_map((sc3, s_up), (dc3, d_up), label="fpn_fuse"),
            list(range(sc3)),
            sc3 != dc3 or s_up != d_up,
            sc3 != dc3,
        ),
    ]
    for attr, in_i, out_i, is_wide, is_off in fpn_specs:
        _graft_qarepdbb_wider(getattr(dst_v5_model, attr), getattr(src_model, attr), in_i, out_i)
        grafted_blocks += 1
        if is_wide:
            widened_layers.append(attr)
        if is_off:
            offset_mapped_layers.append(attr)

    for attr, si, di, so, do in (
        ("p5_up", s_p5, d_p5, s_p5_up, d_p5_up),
        ("fpn_up", s_fpn, d_fpn, s_up, d_up),
    ):
        _graft_deconv_bn_relu_wider(getattr(dst_v5_model, attr), getattr(src_model, attr), list(range(si)), list(range(so)))
        copied_modules += 1
        if si != di or so != do:
            widened_layers.append(attr)

    for s_idx, (dst_st, src_st) in enumerate(zip(dst_v5_model.stages, src_model.stages)):
        if s_idx == 0:
            st0_in = list(range(sc3))
            st_off = False
            st_in_wide = sc3 != dc3
        else:
            st0_in = _concat_in_map(
                (sc3, src_model.num_paf, src_model.num_hm),
                (dc3, dst_v5_model.num_paf, dst_v5_model.num_hm),
                label=f"stages.{s_idx}",
            )
            st_off = sc3 != dc3
            st_in_wide = sc3 != dc3
        for bname in ("paf_branch", "hm_branch"):
            dst_net = getattr(dst_st, bname).net
            src_net = getattr(src_st, bname).net
            if len(dst_net) != len(src_net):
                raise ValueError(f"Stage {s_idx}.{bname} length mismatch: {len(dst_net)} vs {len(src_net)}")
            for l_idx, (dst_l, src_l) in enumerate(zip(dst_net, src_net)):
                l_in = st0_in if l_idx == 0 else list(range(s_st))
                if isinstance(dst_l, QARepDBBBlock):
                    assert isinstance(src_l, QARepDBBBlock)
                    _graft_qarepdbb_wider(dst_l, src_l, l_in, list(range(s_st)))
                    grafted_blocks += 1
                    if st_in_wide or s_st != d_st:
                        widened_layers.append(f"stages.{s_idx}.{bname}.net.{l_idx}")
                    if l_idx == 0 and st_off:
                        offset_mapped_layers.append(f"stages.{s_idx}.{bname}.net.{l_idx}")
                elif isinstance(dst_l, ConvBNReLU):
                    assert isinstance(src_l, ConvBNReLU)
                    out_ch_s = s_st if dst_l.has_bn else int(src_l.conv.out_channels)
                    _graft_conv_bn_relu_wider(
                        dst_l,
                        src_l,
                        list(range(s_st)),
                        list(range(out_ch_s)),
                        linear_new_in_std=1e-4 if (not dst_l.has_bn and s_st != d_st) else 0.0,
                    )
                    copied_modules += 1
                    if s_st != d_st:
                        widened_layers.append(f"stages.{s_idx}.{bname}.net.{l_idx}")
                else:
                    raise TypeError(f"Unexpected stage module: {type(dst_l)}")

    if dst_v5_model.use_fg_aux and src_model.use_fg_aux:
        assert dst_v5_model.fg_aux_backbone is not None and src_model.fg_aux_backbone is not None
        assert dst_v5_model.fg_aux_stage is not None and src_model.fg_aux_stage is not None
        s_aux_mid = max(16, sc3 // 2)
        d_aux_mid = max(16, dc3 // 2)
        _graft_conv_bn_relu_wider(
            dst_v5_model.fg_aux_backbone[0],
            src_model.fg_aux_backbone[0],
            list(range(sc3)),
            list(range(s_aux_mid)),
        )
        _graft_conv_weight_block(
            dst_v5_model.fg_aux_backbone[1].weight,
            src_model.fg_aux_backbone[1].weight,
            list(range(s_aux_mid)),
            [0],
            new_out_std=0.0,
        )
        assert dst_v5_model.fg_aux_backbone[1].bias is not None and src_model.fg_aux_backbone[1].bias is not None
        with torch.no_grad():
            dst_v5_model.fg_aux_backbone[1].bias.copy_(
                src_model.fg_aux_backbone[1].bias.detach().to(
                    device=dst_v5_model.fg_aux_backbone[1].bias.device,
                    dtype=dst_v5_model.fg_aux_backbone[1].bias.dtype,
                )
            )
        fg_st_in = _concat_in_map((s_st, s_st), (d_st, d_st), label="fg_aux_stage")
        _graft_conv_weight_block(
            dst_v5_model.fg_aux_stage.weight,
            src_model.fg_aux_stage.weight,
            fg_st_in,
            [0],
            new_out_std=0.0,
        )
        assert dst_v5_model.fg_aux_stage.bias is not None and src_model.fg_aux_stage.bias is not None
        with torch.no_grad():
            dst_v5_model.fg_aux_stage.bias.copy_(
                src_model.fg_aux_stage.bias.detach().to(
                    device=dst_v5_model.fg_aux_stage.bias.device,
                    dtype=dst_v5_model.fg_aux_stage.bias.dtype,
                )
            )
        copied_modules += 2
        if sc3 != dc3 or s_aux_mid != d_aux_mid:
            widened_layers.append("fg_aux_backbone")
        if s_st != d_st:
            widened_layers.append("fg_aux_stage")
            offset_mapped_layers.append("fg_aux_stage")

    if (
        dst_v5_model.use_dino_distill
        and src_model.use_dino_distill
        and dst_v5_model.dino_dim == src_model.dino_dim
        and dst_v5_model.dino_mask_token is not None
        and src_model.dino_mask_token is not None
        and dst_v5_model.dino_proj is not None
        and src_model.dino_proj is not None
    ):
        with torch.no_grad():
            dst_v5_model.dino_mask_token[:, :sc3].copy_(
                src_model.dino_mask_token.detach().to(
                    device=dst_v5_model.dino_mask_token.device,
                    dtype=dst_v5_model.dino_mask_token.dtype,
                )
            )
            _graft_conv_weight_block(
                dst_v5_model.dino_proj[0].weight,
                src_model.dino_proj[0].weight,
                list(range(sc3)),
                list(range(dst_v5_model.dino_proj[0].out_channels)),
                new_out_std=0.0,
            )
            dst_v5_model.dino_proj[1].load_state_dict(src_model.dino_proj[1].state_dict(), strict=True)
            dst_v5_model.dino_proj[3].load_state_dict(src_model.dino_proj[3].state_dict(), strict=True)
        copied_modules += 1

    return {
        "source_ckpt": src_label,
        "src_backbone_channels": [sc1, sc2, sc3, sc4],
        "dst_backbone_channels": [dc1, dc2, dc3, dc4],
        "src_dims": {"stage_ch": s_st, "fpn_ch": s_fpn, "p5_ch": s_p5, "p5_up_ch": s_p5_up, "up_ch": s_up},
        "dst_dims": {"stage_ch": d_st, "fpn_ch": d_fpn, "p5_ch": d_p5, "p5_up_ch": d_p5_up, "up_ch": d_up},
        "grafted_qarepdbb_blocks": grafted_blocks,
        "copied_modules": copied_modules,
        "widened_layers": widened_layers,
        "offset_mapped_layers": offset_mapped_layers,
        "folded_id_layers": folded_id_layers,
    }


def convert_pose_v5_to_folded_qat(
    v5_model: FurNetPoseV5,
    paf_scale: float,
    paf_zp: int,
    hm_scale: float,
    hm_zp: int,
    *,
    ema_decay: float = 0.99,
) -> list[str]:
    """Strip DINOv2 distillation head, fold all QARepDBB/ConvBNReLU into FusedQATConv2d(per_channel),
    and attach contract-exact STE UINT8 output fake-quant on terminal PAF and Heatmap 1x1 heads.
    """
    was_training = v5_model.training
    v5_model.eval()

    # Strip training-only DINOv2 projection & mask token
    v5_model.use_dino_distill = False
    v5_model.dino_proj = None
    v5_model.dino_mask_token = None

    replaced = convert_model_to_folded_qat(
        v5_model,
        weight_qtype="per_channel",
        ema_decay=ema_decay,
        fold_conv_bn_blocks=True,
    )

    last_idx = len(v5_model.stages) - 1
    for s_idx, stage in enumerate(v5_model.stages):
        is_last = s_idx == last_idx
        for bname, out_sc, out_z in (("paf", paf_scale, paf_zp), ("hm", hm_scale, hm_zp)):
            branch = getattr(stage, f"{bname}_branch")
            head = branch.net[-1]
            if isinstance(head, ConvBNReLU) and not head.has_bn:
                w_eq, b_eq = head.get_equivalent_kernel_bias()
                dev = head.conv.weight.device
                if is_last:
                    new_head: nn.Module = FusedQATLinearHead.from_folded_weights(
                        w_eq,
                        b_eq,
                        out_scale=out_sc,
                        out_zp=out_z,
                        weight_qtype="per_channel",
                        device=dev,
                    )
                else:
                    new_head = FusedQATConv2d.from_folded_weights(
                        w_eq,
                        b_eq,
                        stride=1,
                        pad=0,
                        relu=False,
                        weight_qtype="per_channel",
                        ema_decay=ema_decay,
                        device=dev,
                    )
                branch.net[-1] = new_head
                replaced.append(f"stages.{s_idx}.{bname}_branch.net.{len(branch.net) - 1}")
            elif isinstance(head, FusedQATLinearHead) and is_last:
                head.qat_out_qp = (float(out_sc), int(out_z))

    v5_model.qat_mode = True
    v5_model.qat_out_qp = {
        "paf": {"scale": float(paf_scale), "zp": int(paf_zp)},
        "hm": {"scale": float(hm_scale), "zp": int(hm_zp)},
    }
    if was_training:
        v5_model.train()
    return replaced


def build_v5_from_config(cfg: dict[str, Any]) -> FurNetPoseV5:
    """Instantiate FurNetPoseV5 from a checkpoint `config` dict (handling pre-QAT and QAT checkpoints)."""
    cfg_clean = dict(cfg)
    qat_mode = bool(cfg_clean.pop("qat_mode", False))
    qat_out_qp = cfg_clean.pop("qat_out_qp", None)
    model = FurNetPoseV5(**cfg_clean)
    if qat_mode:
        if qat_out_qp is None:
            raise ValueError("QAT checkpoint config missing qat_out_qp")
        convert_pose_v5_to_folded_qat(
            model,
            paf_scale=float(qat_out_qp["paf"]["scale"]),
            paf_zp=int(qat_out_qp["paf"]["zp"]),
            hm_scale=float(qat_out_qp["hm"]["scale"]),
            hm_zp=int(qat_out_qp["hm"]["zp"]),
        )
    return model


def load_v5_checkpoint(ckpt_path: str | Path, *, map_location: str = "cpu") -> tuple[FurNetPoseV5, dict[str, Any]]:
    ckpt = torch.load(Path(ckpt_path), map_location=map_location, weights_only=False)
    model = build_v5_from_config(ckpt["config"])
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model, ckpt


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
