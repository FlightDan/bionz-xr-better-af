# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Pure Conv2d+BN+ReLU / MaxPool2d / Concat / Deconv2d pose network compatible with Vivante VIP9000NANODI.

Architecture mirrors the stock Sony α7CR OpenPose-style dual-branch multi-stage design:
  - Stride-8 backbone producing dense feature map `F`
  - Optional v4 upgrades (100% backward-compatible with v3 checkpoints):
      * RepVGG structural re-parameterization (`use_repvgg=True`): trains with parallel
        3x3 + 1x1 + Identity BN branches and algebraically folds to a single 3x3 Conv+ReLU
        at export time (0 extra NPU ops, 0 extra SRAM).
      * Lightweight stride-16 -> stride-8 FPN receptive-field branch (`use_fpn=True`):
        uses `DeConvolutionLayer` (`ConvTranspose2d(k=2, stride=2)`) verified in stock
        α7CR 2.01 `default.nab` (`slot_07.nb`) to expand receptive field for large/realistic
        fursuit heads and long snouts.
  - Stage 1..S dual heads outputting:
      * PAF map: [N, 40, H/8, W/8] (20 x 2 vector fields, signed)
      * Heatmap: [N, 19, H/8, W/8] (COCO-17 + neck + mid_hip)
  - Refinement stages concatenate `[F, prev_paf, prev_hm]` along channel dim (`axis=2` in WHCN)

Only operators verified on TIM-VX v1.1.34 (Conv2d, ReLU, MaxPool2d, Concat, DeConv2d) are used.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, *, relu: bool = True, bn: bool = True):
        super().__init__()
        pad = k // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=1, padding=pad, bias=not bn)
        self.bn = nn.BatchNorm2d(out_ch) if bn else nn.Identity()
        self.relu = nn.ReLU(inplace=False) if relu else nn.Identity()
        self.has_relu = relu
        self.has_bn = bn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


def _fuse_conv_bn_weights(
    conv: nn.Conv2d,
    bn: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    w = conv.weight.detach().float()
    b = (
        conv.bias.detach().float()
        if conv.bias is not None
        else torch.zeros((conv.out_channels,), dtype=torch.float32, device=w.device)
    )
    if isinstance(bn, nn.BatchNorm2d):
        gamma = bn.weight.detach().float()
        beta = bn.bias.detach().float()
        mean = bn.running_mean.detach().float()
        var = bn.running_var.detach().float()
        inv_std = gamma / torch.sqrt(var + bn.eps)
        w = w * inv_std.view(-1, 1, 1, 1)
        b = (b - mean) * inv_std + beta
    return w, b


class RepBlock(nn.Module):
    """RepVGG-style multi-branch 3x3 block that folds losslessly into one Conv3x3 + ReLU."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 3, *, relu: bool = True, bn: bool = True):
        super().__init__()
        if k != 3:
            raise ValueError(f"RepBlock expects k=3, got {k}")
        if not bn:
            raise ValueError("RepBlock requires bn=True")
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.k = k
        self.has_relu = relu
        self.has_bn = bn

        self.rbr_3x3 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.rbr_1x1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.rbr_id: nn.BatchNorm2d | None = nn.BatchNorm2d(in_ch) if in_ch == out_ch else None
        self.relu = nn.ReLU(inplace=False) if relu else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rbr_3x3(x) + self.rbr_1x1(x)
        if self.rbr_id is not None:
            out = out + self.rbr_id(x)
        return self.relu(out)

    def get_equivalent_kernel_bias(self) -> tuple[np.ndarray, np.ndarray]:
        """Algebraically fuse 3x3 + 1x1 + Identity BN into a single (OIHW, O) float32 kernel & bias."""
        w3, b3 = _fuse_conv_bn_weights(self.rbr_3x3[0], self.rbr_3x3[1])
        w1, b1 = _fuse_conv_bn_weights(self.rbr_1x1[0], self.rbr_1x1[1])
        w1_pad = torch.zeros_like(w3)
        w1_pad[:, :, 1:2, 1:2] = w1

        w_eq = w3 + w1_pad
        b_eq = b3 + b1

        if self.rbr_id is not None:
            bn = self.rbr_id
            gamma = bn.weight.detach().float()
            beta = bn.bias.detach().float()
            mean = bn.running_mean.detach().float()
            var = bn.running_var.detach().float()
            inv_std = gamma / torch.sqrt(var + bn.eps)
            wid = torch.zeros_like(w3)
            idx = torch.arange(self.in_ch, device=w3.device)
            wid[idx, idx, 1, 1] = inv_std
            bid = beta - mean * inv_std
            w_eq = w_eq + wid
            b_eq = b_eq + bid

        return w_eq.cpu().numpy().astype(np.float32), b_eq.cpu().numpy().astype(np.float32)

    def fold_to_conv3x3(self) -> ConvBNReLU:
        """Return an equivalent single ConvBNReLU (bn=False, bias=True) for testing or export."""
        w_eq, b_eq = self.get_equivalent_kernel_bias()
        out = ConvBNReLU(self.in_ch, self.out_ch, k=3, relu=self.has_relu, bn=False)
        with torch.no_grad():
            out.conv.weight.copy_(torch.from_numpy(w_eq))
            assert out.conv.bias is not None
            out.conv.bias.copy_(torch.from_numpy(b_eq))
        return out


class DeconvBNReLU(nn.Module):
    """2x upsampling transposed convolution + BN + ReLU (`DeConvolutionLayer` on VIP9000)."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 2, stride: int = 2, *, relu: bool = True, bn: bool = True):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(
            in_ch, out_ch, kernel_size=k, stride=stride, padding=0, output_padding=0, bias=not bn
        )
        self.bn = nn.BatchNorm2d(out_ch) if bn else nn.Identity()
        self.relu = nn.ReLU(inplace=False) if relu else nn.Identity()
        self.has_relu = relu
        self.has_bn = bn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.deconv(x)))


def _make_conv_block(
    in_ch: int,
    out_ch: int,
    k: int = 3,
    *,
    relu: bool = True,
    bn: bool = True,
    use_repvgg: bool = False,
) -> nn.Module:
    if use_repvgg and k == 3 and bn:
        return RepBlock(in_ch, out_ch, k=3, relu=relu, bn=True)
    return ConvBNReLU(in_ch, out_ch, k=k, relu=relu, bn=bn)


class PoseBranch(nn.Module):
    def __init__(
        self,
        in_ch: int,
        mid_ch: int,
        out_ch: int,
        depth: int = 2,
        *,
        bn: bool = True,
        use_repvgg: bool = False,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        ch = in_ch
        for _ in range(depth):
            layers.append(_make_conv_block(ch, mid_ch, k=3, relu=True, bn=bn, use_repvgg=use_repvgg))
            ch = mid_ch
        layers.append(ConvBNReLU(ch, mid_ch, k=1, relu=True, bn=bn))
        # Linear head (no ReLU) so signed PAF vectors and slightly negative heatmap logits pass through
        layers.append(ConvBNReLU(mid_ch, out_ch, k=1, relu=False, bn=False))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def forward_with_penult(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        penult = self.net[:-1](x)
        return self.net[-1](penult), penult


class PoseStage(nn.Module):
    def __init__(
        self,
        in_ch: int,
        stage_ch: int,
        num_paf: int,
        num_hm: int,
        depth: int = 2,
        *,
        bn: bool = True,
        use_repvgg: bool = False,
    ):
        super().__init__()
        self.paf_branch = PoseBranch(in_ch, stage_ch, num_paf, depth=depth, bn=bn, use_repvgg=use_repvgg)
        self.hm_branch = PoseBranch(in_ch, stage_ch, num_hm, depth=depth, bn=bn, use_repvgg=use_repvgg)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.paf_branch(x), self.hm_branch(x)


class FursuitPoseNet(nn.Module):
    """Multi-stage Lightweight OpenPose-style network for Sony α7CR Plan A slots #1, #12, #13."""

    def __init__(
        self,
        num_paf: int = 40,
        num_hm: int = 19,
        base_ch: int = 32,
        stage_ch: int = 64,
        num_stages: int = 3,
        stage_depth: int = 2,
        *,
        use_bn: bool = True,
        backbone_channels: tuple[int, int, int, int] | list[int] | None = None,
        use_repvgg: bool = False,
        use_fpn: bool = False,
        fpn_ch: int = 96,
        use_fg_aux: bool = False,
        use_p5: bool = False,
        p5_ch: int = 64,
    ):
        super().__init__()
        if num_stages < 1:
            raise ValueError("num_stages must be >= 1")
        if use_repvgg and not use_bn:
            raise ValueError("use_repvgg=True requires use_bn=True")
        if use_p5 and not use_fpn:
            raise ValueError("use_p5=True requires use_fpn=True")
        self.num_paf = num_paf
        self.num_hm = num_hm
        self.base_ch = base_ch
        self.stage_ch = stage_ch
        self.num_stages = num_stages
        self.stage_depth = stage_depth
        self.use_bn = use_bn
        self.use_repvgg = use_repvgg
        self.use_fpn = use_fpn
        self.fpn_ch = int(fpn_ch)
        self.use_fg_aux = bool(use_fg_aux)
        self.use_p5 = bool(use_p5)
        self.p5_ch = int(p5_ch)
        self.p5_up_ch = max(16, self.p5_ch // 2)

        if backbone_channels is not None:
            if len(backbone_channels) != 4:
                raise ValueError("backbone_channels must have length 4: (c1, c2, c3, c4)")
            c1, c2, c3, c4 = (int(v) for v in backbone_channels)
            self.backbone_channels: tuple[int, int, int, int] | None = (c1, c2, c3, c4)
        else:
            c1 = base_ch
            c2 = base_ch * 2
            c3 = base_ch * 3
            c4 = base_ch * 3
            self.backbone_channels = None

        blk = lambda ic, oc: _make_conv_block(ic, oc, k=3, relu=True, bn=use_bn, use_repvgg=use_repvgg)
        self.backbone = nn.Sequential(
            # Stride 1 -> 2
            blk(3, c1),
            blk(c1, c1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Stride 2 -> 4
            blk(c1, c2),
            blk(c2, c2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Stride 4 -> 8
            blk(c2, c3),
            blk(c3, c3),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Stride 8 context
            blk(c3, c4),
            blk(c4, c4),
            blk(c4, c3),
        )
        self.feat_ch = c3

        if use_fpn:
            up_ch = max(16, c3 // 2)
            self.fpn_pool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.fpn_down1 = blk(c3, self.fpn_ch)
            self.fpn_down2 = blk(self.fpn_ch, self.fpn_ch)
            if self.use_p5:
                self.p5_pool: nn.MaxPool2d | None = nn.MaxPool2d(kernel_size=2, stride=2)
                self.p5_down1: nn.Module | None = blk(self.fpn_ch, self.p5_ch)
                self.p5_down2: nn.Module | None = blk(self.p5_ch, self.p5_ch)
                self.p5_up: DeconvBNReLU | None = DeconvBNReLU(
                    self.p5_ch, self.p5_up_ch, k=2, stride=2, relu=True, bn=use_bn
                )
                self.p4_fuse: nn.Module | None = blk(self.fpn_ch + self.p5_up_ch, self.fpn_ch)
            else:
                self.p5_pool = None
                self.p5_down1 = None
                self.p5_down2 = None
                self.p5_up = None
                self.p4_fuse = None
            self.fpn_up = DeconvBNReLU(self.fpn_ch, up_ch, k=2, stride=2, relu=True, bn=use_bn)
            self.fpn_fuse = blk(c3 + up_ch, c3)
        else:
            self.fpn_pool = None
            self.fpn_down1 = None
            self.fpn_down2 = None
            self.p5_pool = None
            self.p5_down1 = None
            self.p5_down2 = None
            self.p5_up = None
            self.p4_fuse = None
            self.fpn_up = None
            self.fpn_fuse = None

        stages = [
            PoseStage(c3, stage_ch, num_paf, num_hm, depth=stage_depth, bn=use_bn, use_repvgg=use_repvgg)
        ]
        for _ in range(1, num_stages):
            stages.append(
                PoseStage(
                    c3 + num_paf + num_hm,
                    stage_ch,
                    num_paf,
                    num_hm,
                    depth=stage_depth,
                    bn=use_bn,
                    use_repvgg=use_repvgg,
                )
            )
        self.stages = nn.ModuleList(stages)

        if self.use_fg_aux:
            aux_mid = max(16, c3 // 2)
            self.fg_aux_backbone: nn.Sequential | None = nn.Sequential(
                ConvBNReLU(c3, aux_mid, k=3, relu=True, bn=use_bn),
                nn.Conv2d(aux_mid, 1, kernel_size=1, bias=True),
            )
            self.fg_aux_stage: nn.Conv2d | None = nn.Conv2d(stage_ch * 2, 1, kernel_size=1, bias=True)
            # Focal-Loss prior bias -log((1 - 0.1) / 0.1) = -2.1972246 for ~10% foreground prior
            with torch.no_grad():
                nn.init.constant_(self.fg_aux_backbone[-1].bias, -2.1972246)
                nn.init.constant_(self.fg_aux_stage.bias, -2.1972246)
        else:
            self.fg_aux_backbone = None
            self.fg_aux_stage = None

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        feat_s8 = self.backbone(x)
        if not self.use_fpn:
            return feat_s8
        assert self.fpn_pool is not None and self.fpn_down1 is not None
        assert self.fpn_down2 is not None and self.fpn_up is not None and self.fpn_fuse is not None
        p4 = self.fpn_pool(feat_s8)
        p4 = self.fpn_down1(p4)
        p4 = self.fpn_down2(p4)
        if self.use_p5:
            assert self.p5_pool is not None and self.p5_down1 is not None
            assert self.p5_down2 is not None and self.p5_up is not None and self.p4_fuse is not None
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
        self, x: torch.Tensor
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[torch.Tensor]]:
        feat = self.extract_features(x)
        outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        fg_logits: list[torch.Tensor] = []
        if self.use_fg_aux and self.fg_aux_backbone is not None:
            fg_logits.append(self.fg_aux_backbone(feat))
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
        return outputs, fg_logits

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_all_stages(x)[-1]

    def config_dict(self) -> dict:
        cfg = {
            "num_paf": self.num_paf,
            "num_hm": self.num_hm,
            "base_ch": self.base_ch,
            "stage_ch": self.stage_ch,
            "num_stages": self.num_stages,
            "stage_depth": self.stage_depth,
            "use_bn": self.use_bn,
        }
        if self.backbone_channels is not None:
            cfg["backbone_channels"] = list(self.backbone_channels)
        if self.use_repvgg:
            cfg["use_repvgg"] = True
        if self.use_fpn:
            cfg["use_fpn"] = True
            cfg["fpn_ch"] = self.fpn_ch
        if self.use_fg_aux:
            cfg["use_fg_aux"] = True
        if self.use_p5:
            cfg["use_p5"] = True
            cfg["p5_ch"] = self.p5_ch
        return cfg


def load_imagenet_vgg13_bn_stem(model: FursuitPoseNet) -> list[int]:
    """Initialize FursuitPoseNet backbone[0, 1, 3, 4, 6, 7] from ImageNet VGG13_BN.

    Supports both v3 `ConvBNReLU` and v4 `RepBlock` stems. Algebraically folds ImageNet
    input normalization (mean/std) and VGG conv biases into Conv+BN running_mean so raw
    [0, 1] RGB inputs match torchvision VGG13_BN features with zero extra NPU operators.
    For `RepBlock`, initializes `rbr_3x3` with VGG13_BN and scales `rbr_1x1`/`rbr_id` BN
    weights to 0.05 so step-0 starts near ImageNet features while all branches train.
    """
    import torchvision.models as tv_models

    if not model.use_bn:
        raise ValueError("load_imagenet_vgg13_bn_stem requires use_bn=True")

    vgg = tv_models.vgg13_bn(weights=tv_models.VGG13_BN_Weights.IMAGENET1K_V1)
    vgg.eval()
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)

    mapping = [
        (0, 0, 1),   # stride 1: 3 -> 64
        (1, 3, 4),   # stride 1: 64 -> 64
        (3, 7, 8),   # stride 2: 64 -> 128
        (4, 10, 11), # stride 2: 128 -> 128
        (6, 14, 15), # stride 4: 128 -> 256
        (7, 17, 18), # stride 4: 256 -> 256
    ]
    prev_idx: torch.Tensor | None = None
    loaded_indices: list[int] = []
    with torch.no_grad():
        for dst_i, conv_i, bn_i in mapping:
            dst_block = model.backbone[dst_i]
            if isinstance(dst_block, ConvBNReLU):
                dst_conv = dst_block.conv
                dst_bn = dst_block.bn
            elif isinstance(dst_block, RepBlock):
                dst_conv = dst_block.rbr_3x3[0]
                dst_bn = dst_block.rbr_3x3[1]
            else:
                raise TypeError(f"Unsupported stem block at backbone[{dst_i}]: {type(dst_block)}")

            src_conv = vgg.features[conv_i]
            src_bn = vgg.features[bn_i]
            assert isinstance(src_conv, nn.Conv2d) and isinstance(src_bn, nn.BatchNorm2d)

            w = src_conv.weight.detach().clone()
            b = src_conv.bias.detach().clone() if src_conv.bias is not None else torch.zeros(w.shape[0])
            if prev_idx is not None:
                w = w[:, prev_idx, :, :]

            out_ch = dst_conv.out_channels
            if out_ch < w.shape[0]:
                scores = w.abs().sum(dim=(1, 2, 3))
                keep_idx = torch.sort(torch.topk(scores, out_ch).indices).values
            elif out_ch == w.shape[0]:
                keep_idx = torch.arange(out_ch)
            else:
                raise ValueError(
                    f"backbone[{dst_i}] out_channels={out_ch} exceeds VGG13_BN {w.shape[0]}"
                )

            w = w[keep_idx]
            b = b[keep_idx]
            rm = src_bn.running_mean.detach()[keep_idx].clone()
            rv = src_bn.running_var.detach()[keep_idx].clone()
            gw = src_bn.weight.detach()[keep_idx].clone()
            gb = src_bn.bias.detach()[keep_idx].clone()

            if dst_i == 0:
                w = w / std.view(1, 3, 1, 1)
                shift = (src_conv.weight.detach()[keep_idx] * (mean / std).view(1, 3, 1, 1)).sum(dim=(1, 2, 3))
                delta = b - shift
                rm = rm - delta
            else:
                rm = rm - b

            dst_conv.weight.copy_(w)
            assert isinstance(dst_bn, nn.BatchNorm2d)
            dst_bn.running_mean.copy_(rm)
            dst_bn.running_var.copy_(rv)
            dst_bn.weight.copy_(gw)
            dst_bn.bias.copy_(gb)
            dst_bn.eps = src_bn.eps

            if isinstance(dst_block, RepBlock):
                nn.init.constant_(dst_block.rbr_1x1[1].weight, 0.05)
                nn.init.zeros_(dst_block.rbr_1x1[1].bias)
                if dst_block.rbr_id is not None:
                    nn.init.constant_(dst_block.rbr_id.weight, 0.05)
                    nn.init.zeros_(dst_block.rbr_id.bias)

            prev_idx = keep_idx
            loaded_indices.append(dst_i)
    return loaded_indices


def build_tiny_pose_net() -> FursuitPoseNet:
    """Compact v3 model (~63K params) for fast smoke tests and compiler verification."""
    return FursuitPoseNet(
        num_paf=40,
        num_hm=19,
        base_ch=8,
        stage_ch=16,
        num_stages=2,
        stage_depth=1,
        use_bn=True,
    )


def build_tiny_v4_pose_net() -> FursuitPoseNet:
    """Compact v4 model (RepVGG + stride-16/32 FPN Deconv + training-only FG aux) for parity & compiler verification."""
    return FursuitPoseNet(
        num_paf=40,
        num_hm=19,
        base_ch=8,
        stage_ch=16,
        num_stages=2,
        stage_depth=1,
        use_bn=True,
        use_repvgg=True,
        use_fpn=True,
        fpn_ch=24,
        use_fg_aux=True,
        use_p5=True,
        p5_ch=16,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
