# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""FurNet-Wild v5 building blocks: QARepVGG+DBB, Folded-Graph QAT, and [-1, 1] Stem Norm Folding.

Upgrades over v4.1 `RepBlock`:
  1. Adds asymmetric 1x3 (horizontal) and 3x1 (vertical) bar conv branches (`DBB`) to sharpen
     directional discrimination against twigs, reeds, branches, beaks, and ear edges.
  2. Adds a Post-Sum `BatchNorm2d` (`QARepVGG`) before ReLU to equalize channel variance and
     suppress the ~10x center-tap dynamic-range spike created by Identity BN folding.
  3. Folds algebraically (in FP64 -> FP32) to a single 3x3 `Conv2d(bias=True)` (+ optional ReLU),
     meaning 0 extra NPU ops and 0 extra SRAM on `VIP9000NANODI_PID0XD4`.
  4. Provides `FusedQATConv2d` and `convert_model_to_folded_qat` for tail-epoch Folded-Graph QAT
     with straight-through-estimator (STE) fake quantization matching VPMN INT8 per-channel and
     UINT8 asymmetric arithmetic.
  5. Provides `fold_imagenet_stem_norm` for `x_hw = (u8 - in_zp) * in_scale` (~[-1, 1] inputs).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def _fuse_conv_bn_fp64(conv: nn.Conv2d, bn: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse Conv2d + optional BatchNorm2d in FP64 for numerical stability."""
    w = conv.weight.detach().to(dtype=torch.float64)
    b = (
        conv.bias.detach().to(dtype=torch.float64)
        if conv.bias is not None
        else torch.zeros((conv.out_channels,), dtype=torch.float64, device=w.device)
    )
    if isinstance(bn, nn.BatchNorm2d):
        gamma = bn.weight.detach().to(dtype=torch.float64)
        beta = bn.bias.detach().to(dtype=torch.float64)
        mean = bn.running_mean.detach().to(dtype=torch.float64)
        var = bn.running_var.detach().to(dtype=torch.float64)
        inv_std = gamma / torch.sqrt(var + float(bn.eps))
        w = w * inv_std.view(-1, 1, 1, 1)
        b = (b - mean) * inv_std + beta
    return w, b


class ConvBNReLU(nn.Module):
    """Standard Conv2d + optional BatchNorm2d + optional ReLU block."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: int = 3,
        *,
        stride: int = 1,
        pad: int | None = None,
        relu: bool = True,
        bn: bool = True,
    ):
        super().__init__()
        if pad is None:
            pad = k // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=stride, padding=pad, bias=not bn)
        self.bn: nn.Module = nn.BatchNorm2d(out_ch) if bn else nn.Identity()
        self.relu: nn.Module = nn.ReLU(inplace=False) if relu else nn.Identity()
        self.has_relu = bool(relu)
        self.has_bn = bool(bn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))

    def get_equivalent_kernel_bias(self) -> tuple[np.ndarray, np.ndarray]:
        w, b = _fuse_conv_bn_fp64(self.conv, self.bn)
        return w.float().cpu().numpy(), b.float().cpu().numpy()


class DeconvBNReLU(nn.Module):
    """2x upsampling ConvTranspose2d + optional BatchNorm2d + optional ReLU."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: int = 2,
        stride: int = 2,
        *,
        pad: int = 0,
        out_pad: int = 0,
        relu: bool = True,
        bn: bool = True,
    ):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(
            in_ch,
            out_ch,
            kernel_size=k,
            stride=stride,
            padding=pad,
            output_padding=out_pad,
            bias=not bn,
        )
        self.bn: nn.Module = nn.BatchNorm2d(out_ch) if bn else nn.Identity()
        self.relu: nn.Module = nn.ReLU(inplace=False) if relu else nn.Identity()
        self.has_relu = bool(relu)
        self.has_bn = bool(bn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.deconv(x)))

    def get_equivalent_kernel_bias(self) -> tuple[np.ndarray, np.ndarray]:
        """Fold into native PyTorch (Ic, Oc, kH, kW) == OpenVX WHCN {kW, kH, Oc, Ic}."""
        w = self.deconv.weight.detach().to(dtype=torch.float64)
        b = (
            self.deconv.bias.detach().to(dtype=torch.float64)
            if self.deconv.bias is not None
            else torch.zeros((self.deconv.out_channels,), dtype=torch.float64, device=w.device)
        )
        if isinstance(self.bn, nn.BatchNorm2d):
            gamma = self.bn.weight.detach().to(dtype=torch.float64)
            beta = self.bn.bias.detach().to(dtype=torch.float64)
            mean = self.bn.running_mean.detach().to(dtype=torch.float64)
            var = self.bn.running_var.detach().to(dtype=torch.float64)
            inv_std = gamma / torch.sqrt(var + float(self.bn.eps))
            w = w * inv_std.view(1, -1, 1, 1)
            b = (b - mean) * inv_std + beta
        return np.ascontiguousarray(w.float().cpu().numpy()), b.float().cpu().numpy()


class QARepDBBBlock(nn.Module):
    """QARepVGG + DBB 5-branch re-parameterizable 3x3 block.

    Branches summed before `post_bn` -> optional `ReLU`:
      - `rbr_3x3`: 3x3 Conv + BN
      - `rbr_1x1`: 1x1 Conv + BN
      - `rbr_1x3`: 1x3 horizontal anti-twig bar Conv + BN
      - `rbr_3x1`: 3x1 vertical anti-twig bar Conv + BN
      - `rbr_id`:  Identity BN (only when `in_ch == out_ch and stride == 1`)
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: int = 3,
        *,
        stride: int = 1,
        relu: bool = True,
    ):
        super().__init__()
        if k != 3:
            raise ValueError(f"QARepDBBBlock expects k=3, got {k}")
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.k = int(k)
        self.stride = int(stride)
        self.has_relu = bool(relu)
        self.has_bn = True

        self.rbr_3x3 = nn.Sequential(
            nn.Conv2d(self.in_ch, self.out_ch, kernel_size=3, stride=self.stride, padding=1, bias=False),
            nn.BatchNorm2d(self.out_ch),
        )
        self.rbr_1x1 = nn.Sequential(
            nn.Conv2d(self.in_ch, self.out_ch, kernel_size=1, stride=self.stride, padding=0, bias=False),
            nn.BatchNorm2d(self.out_ch),
        )
        self.rbr_1x3 = nn.Sequential(
            nn.Conv2d(self.in_ch, self.out_ch, kernel_size=(1, 3), stride=self.stride, padding=(0, 1), bias=False),
            nn.BatchNorm2d(self.out_ch),
        )
        self.rbr_3x1 = nn.Sequential(
            nn.Conv2d(self.in_ch, self.out_ch, kernel_size=(3, 1), stride=self.stride, padding=(1, 0), bias=False),
            nn.BatchNorm2d(self.out_ch),
        )
        self.rbr_id: nn.BatchNorm2d | None = (
            nn.BatchNorm2d(self.in_ch) if (self.in_ch == self.out_ch and self.stride == 1) else None
        )
        self.post_bn = nn.BatchNorm2d(self.out_ch)
        self.relu: nn.Module = nn.ReLU(inplace=False) if self.has_relu else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rbr_3x3(x) + self.rbr_1x1(x) + self.rbr_1x3(x) + self.rbr_3x1(x)
        if self.rbr_id is not None:
            out = out + self.rbr_id(x)
        return self.relu(self.post_bn(out))

    def get_equivalent_kernel_bias(self) -> tuple[np.ndarray, np.ndarray]:
        """Algebraically fuse all branches + Post-Sum BN into a single (OIHW, O) FP32 kernel/bias."""
        w3, b3 = _fuse_conv_bn_fp64(self.rbr_3x3[0], self.rbr_3x3[1])
        w1, b1 = _fuse_conv_bn_fp64(self.rbr_1x1[0], self.rbr_1x1[1])
        w13, b13 = _fuse_conv_bn_fp64(self.rbr_1x3[0], self.rbr_1x3[1])
        w31, b31 = _fuse_conv_bn_fp64(self.rbr_3x1[0], self.rbr_3x1[1])

        w_sum = w3.clone()
        w_sum[:, :, 1:2, 1:2] = w_sum[:, :, 1:2, 1:2] + w1
        w_sum[:, :, 1:2, :] = w_sum[:, :, 1:2, :] + w13
        w_sum[:, :, :, 1:2] = w_sum[:, :, :, 1:2] + w31
        b_sum = b3 + b1 + b13 + b31

        if self.rbr_id is not None:
            bn = self.rbr_id
            gamma = bn.weight.detach().to(dtype=torch.float64)
            beta = bn.bias.detach().to(dtype=torch.float64)
            mean = bn.running_mean.detach().to(dtype=torch.float64)
            var = bn.running_var.detach().to(dtype=torch.float64)
            inv_std = gamma / torch.sqrt(var + float(bn.eps))
            idx = torch.arange(self.in_ch, device=w_sum.device)
            w_sum[idx, idx, 1, 1] = w_sum[idx, idx, 1, 1] + inv_std
            b_sum = b_sum + (beta - mean * inv_std)

        # Fuse Post-Sum BatchNorm2d (QARepVGG)
        pbn = self.post_bn
        p_gamma = pbn.weight.detach().to(dtype=torch.float64)
        p_beta = pbn.bias.detach().to(dtype=torch.float64)
        p_mean = pbn.running_mean.detach().to(dtype=torch.float64)
        p_var = pbn.running_var.detach().to(dtype=torch.float64)
        p_inv_std = p_gamma / torch.sqrt(p_var + float(pbn.eps))

        w_eq = w_sum * p_inv_std.view(-1, 1, 1, 1)
        b_eq = (b_sum - p_mean) * p_inv_std + p_beta
        return (
            np.ascontiguousarray(w_eq.float().cpu().numpy()),
            np.ascontiguousarray(b_eq.float().cpu().numpy()),
        )

    def fold_to_conv3x3(self) -> ConvBNReLU:
        """Return an equivalent single 3x3 ConvBNReLU(bn=False, bias=True) + optional ReLU."""
        w_eq, b_eq = self.get_equivalent_kernel_bias()
        out = ConvBNReLU(
            self.in_ch,
            self.out_ch,
            k=3,
            stride=self.stride,
            pad=1,
            relu=self.has_relu,
            bn=False,
        )
        with torch.no_grad():
            out.conv.weight.copy_(torch.from_numpy(w_eq).to(device=self.post_bn.weight.device))
            assert out.conv.bias is not None
            out.conv.bias.copy_(torch.from_numpy(b_eq).to(device=self.post_bn.weight.device))
        return out


# ---------------------------------------------------------------------------
# Folded-Graph QAT (STE FakeQuantize matching VPMN INT8 per-ch / UINT8 asym)
# ---------------------------------------------------------------------------


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def ste_fake_quant_per_ch_i8(w: torch.Tensor, *, qmax: int = 127) -> torch.Tensor:
    """STE symmetric per-output-channel INT8 fake quantization for Conv2d weights (O,I,kH,kW)."""
    wf = w.float()
    max_abs = wf.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
    scale = max_abs / float(qmax)
    q = _ste_round(wf / scale).clamp(-float(qmax), float(qmax))
    return (q * scale).to(dtype=w.dtype)


def ste_fake_quant_asym_u8(
    x: torch.Tensor,
    min_val: torch.Tensor | float,
    max_val: torch.Tensor | float,
) -> torch.Tensor:
    """STE asymmetric UINT8 fake quantization matching VPMN round + [0, 255] clamp."""
    xf = x.float()
    mn = torch.as_tensor(min_val, dtype=torch.float32, device=x.device).clamp(max=0.0)
    mx = torch.as_tensor(max_val, dtype=torch.float32, device=x.device).clamp(min=0.0)
    scale = ((mx - mn) / 255.0).clamp(min=1e-6)
    zp = torch.round(-mn / scale).clamp(0.0, 255.0)
    q = _ste_round(xf / scale + zp).clamp(0.0, 255.0)
    return ((q - zp) * scale).to(dtype=x.dtype)


class FusedQATConv2d(nn.Module):
    """Single-branch folded Conv2d with STE fake quantization on weights and outputs."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: int = 3,
        *,
        stride: int = 1,
        pad: int = 1,
        relu: bool = True,
        weight_qtype: str = "per_channel",
        ema_decay: float = 0.99,
        quantize_output: bool = True,
    ):
        super().__init__()
        if weight_qtype not in ("per_channel", "asymmetric"):
            raise ValueError(f"Unsupported weight_qtype: {weight_qtype}")
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.k = int(k)
        self.stride = int(stride)
        self.pad = int(pad)
        self.has_relu = bool(relu)
        self.has_bn = False
        self.weight_qtype = weight_qtype
        self.ema_decay = float(ema_decay)
        self.quantize_output = bool(quantize_output)

        self.conv = nn.Conv2d(self.in_ch, self.out_ch, kernel_size=self.k, stride=self.stride, padding=self.pad, bias=True)
        self.relu: nn.Module = nn.ReLU(inplace=False) if self.has_relu else nn.Identity()

        self.register_buffer("act_min", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("act_max", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("range_initialized", torch.tensor(False, dtype=torch.bool))

    @classmethod
    def from_folded_weights(
        cls,
        w_eq: np.ndarray,
        b_eq: np.ndarray,
        *,
        stride: int = 1,
        pad: int = 1,
        relu: bool = True,
        weight_qtype: str = "per_channel",
        ema_decay: float = 0.99,
        device: torch.device | None = None,
    ) -> "FusedQATConv2d":
        oc, ic, kh, kw = w_eq.shape
        if kh != kw:
            raise ValueError(f"Expected square kernel, got {(kh, kw)}")
        mod = cls(
            ic,
            oc,
            k=kh,
            stride=stride,
            pad=pad,
            relu=relu,
            weight_qtype=weight_qtype,
            ema_decay=ema_decay,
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
            w_min = self.conv.weight.detach().float().amin()
            w_max = self.conv.weight.detach().float().amax()
            wq = ste_fake_quant_asym_u8(self.conv.weight, w_min, w_max)

        y = F.conv2d(x, wq, self.conv.bias, stride=self.stride, padding=self.pad)
        y = self.relu(y)

        if self.quantize_output:
            if self.training:
                with torch.no_grad():
                    cur_min = torch.tensor(0.0, device=y.device) if self.has_relu else y.detach().float().amin()
                    cur_max = y.detach().float().amax().clamp(min=1e-4)
                    if not bool(self.range_initialized.item()):
                        self.act_min.copy_(cur_min)
                        self.act_max.copy_(cur_max)
                        self.range_initialized.fill_(True)
                    else:
                        d = self.ema_decay
                        self.act_min.mul_(d).add_(cur_min * (1.0 - d))
                        self.act_max.mul_(d).add_(cur_max * (1.0 - d))
            if bool(self.range_initialized.item()):
                y = ste_fake_quant_asym_u8(y, self.act_min, self.act_max)
        return y

    def get_equivalent_kernel_bias(self) -> tuple[np.ndarray, np.ndarray]:
        w = self.conv.weight.detach().cpu().float().numpy()
        assert self.conv.bias is not None
        b = self.conv.bias.detach().cpu().float().numpy()
        return np.ascontiguousarray(w), np.ascontiguousarray(b)


def convert_model_to_folded_qat(
    model: nn.Module,
    *,
    weight_qtype: str = "per_channel",
    ema_decay: float = 0.99,
    fold_conv_bn_blocks: bool = False,
) -> list[str]:
    """Replace all QARepDBBBlock (and optionally ConvBNReLU) modules in-place with FusedQATConv2d.

    Must be called when BN running stats are finalized (automatically runs under `model.eval()`).
    Returns the list of replaced module dotted names.
    """
    was_training = model.training
    model.eval()
    replaced: list[str] = []

    def _recurse(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, QARepDBBBlock):
                dev = child.post_bn.weight.device
                w_eq, b_eq = child.get_equivalent_kernel_bias()
                qat_mod = FusedQATConv2d.from_folded_weights(
                    w_eq,
                    b_eq,
                    stride=child.stride,
                    pad=1,
                    relu=child.has_relu,
                    weight_qtype=weight_qtype,
                    ema_decay=ema_decay,
                    device=dev,
                )
                setattr(parent, child_name, qat_mod)
                replaced.append(full_name)
            elif fold_conv_bn_blocks and isinstance(child, ConvBNReLU) and child.has_bn:
                dev = child.conv.weight.device
                w_eq, b_eq = child.get_equivalent_kernel_bias()
                qat_mod = FusedQATConv2d.from_folded_weights(
                    w_eq,
                    b_eq,
                    stride=child.conv.stride[0],
                    pad=child.conv.padding[0],
                    relu=child.has_relu,
                    weight_qtype=weight_qtype,
                    ema_decay=ema_decay,
                    device=dev,
                )
                setattr(parent, child_name, qat_mod)
                replaced.append(full_name)
            else:
                _recurse(child, full_name)

    _recurse(model)
    if was_training:
        model.train()
    return replaced


# ---------------------------------------------------------------------------
# ImageNet [-1, 1] Stem Normalization Folding (0 extra NPU ops)
# ---------------------------------------------------------------------------


def _fold_norm_into_conv_pair(
    conv: nn.Conv2d,
    bn: nn.Module | None,
    *,
    alpha: float,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    zp_over_255: float,
) -> None:
    """Fold x_norm = (alpha * x_hw + zp_over_255 - mean) / std into Conv2d (+ optional BN)."""
    if conv.in_channels != 3:
        raise ValueError(f"Expected 3-channel RGB stem conv, got in_channels={conv.in_channels}")
    dev = conv.weight.device
    mean_v = mean_t.to(device=dev, dtype=torch.float64)
    std_v = std_t.to(device=dev, dtype=torch.float64)
    scale_in = float(alpha) / std_v
    offset_in = (float(zp_over_255) - mean_v) / std_v

    w = conv.weight.detach().to(dtype=torch.float64)
    shift = (w * offset_in.view(1, 3, 1, 1)).sum(dim=(1, 2, 3))
    w_new = w * scale_in.view(1, 3, 1, 1)

    with torch.no_grad():
        conv.weight.copy_(w_new.to(dtype=conv.weight.dtype))
        if isinstance(bn, nn.BatchNorm2d):
            bn.running_mean.copy_((bn.running_mean.detach().to(dtype=torch.float64) - shift).to(dtype=bn.running_mean.dtype))
        elif conv.bias is not None:
            conv.bias.copy_((conv.bias.detach().to(dtype=torch.float64) + shift).to(dtype=conv.bias.dtype))
        else:
            raise ValueError("Stem Conv2d without BatchNorm2d must have bias=True to absorb ImageNet mean shift")


def fold_imagenet_stem_norm(
    stem_module: nn.Module,
    *,
    in_zp: int = 127,
    in_scale: float = 0.007843137718737125,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    bn: nn.Module | None = None,
) -> None:
    """Fold ImageNet normalization into a 3-channel stem for hardware input `x_hw = (u8 - in_zp) * in_scale`.

    Derivation:
      x_01 = u8 / 255.0 = alpha * x_hw + (in_zp / 255.0), where alpha = 1 / (255 * in_scale) ≈ 0.5
      (x_01 - mean) / std = (alpha / std) * x_hw + (in_zp / 255.0 - mean) / std

    Supports `nn.Conv2d` (with optional `bn`), `ConvBNReLU`, `FusedQATConv2d`, and `QARepDBBBlock`.
    """
    alpha = 1.0 / (255.0 * float(in_scale))
    zp_over_255 = float(in_zp) / 255.0
    mean_t = torch.tensor(mean, dtype=torch.float64)
    std_t = torch.tensor(std, dtype=torch.float64)

    if isinstance(stem_module, QARepDBBBlock):
        if stem_module.rbr_id is not None:
            raise ValueError("Cannot fold ImageNet norm into QARepDBBBlock with active identity branch")
        for branch_name in ("rbr_3x3", "rbr_1x1", "rbr_1x3", "rbr_3x1"):
            seq = getattr(stem_module, branch_name)
            _fold_norm_into_conv_pair(
                seq[0],
                seq[1],
                alpha=alpha,
                mean_t=mean_t,
                std_t=std_t,
                zp_over_255=zp_over_255,
            )
    elif isinstance(stem_module, ConvBNReLU):
        branch_bn = stem_module.bn if isinstance(stem_module.bn, nn.BatchNorm2d) else None
        _fold_norm_into_conv_pair(
            stem_module.conv,
            branch_bn,
            alpha=alpha,
            mean_t=mean_t,
            std_t=std_t,
            zp_over_255=zp_over_255,
        )
    elif isinstance(stem_module, FusedQATConv2d):
        _fold_norm_into_conv_pair(
            stem_module.conv,
            None,
            alpha=alpha,
            mean_t=mean_t,
            std_t=std_t,
            zp_over_255=zp_over_255,
        )
    elif isinstance(stem_module, nn.Conv2d):
        _fold_norm_into_conv_pair(
            stem_module,
            bn,
            alpha=alpha,
            mean_t=mean_t,
            std_t=std_t,
            zp_over_255=zp_over_255,
        )
    else:
        raise TypeError(f"Unsupported stem module for ImageNet norm folding: {type(stem_module)}")
