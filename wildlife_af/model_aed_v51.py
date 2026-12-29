# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""FurNet-Wild-AED v5.1 architecture for Sony α7CR Slot #07 (`128x128` RGB -> 4 outputs).

Upgrades over `FurNetWildAEDv5` (`wildlife_af/model_aed.py`) while keeping the EXACT
3-Deconv U-Net topology, SRAM-safe shallow stem (`c1=32, c2=64`), and 4-output Slot #07
contract (`VIP9000NANODI_PID0XD4`, `pool_size == 0x0`):
  - Widened deep semantic channels (`c3, c4, c5, c_bot, dec5_ch, dec4_ch, dec3_ch, hm_ch,
    cls_ch, vis_ch`) for exotic/tropical wildlife, tight macro close-ups, and hard-twig
    rejection capacity without increasing `128x128`/`64x64` activation SRAM.
  - Training-only export-strippable `geom_aux` head (`32x32x4` head geometry:
    mammals `[viewerL_ear, viewerR_ear, nape/neck, throat/chin]`, birds midline
    `[crown, forehead, nape, throat]`) completely omitted from both TVX1/NBG
    compilation and stripped ONNX export (exact 4 outputs).
  - Block-Offset-Aware Net2WiderNet surgical graft `graft_v50_into_v51` preserving exact
    Step-0 functional equivalence (`max_abs_diff << 3e-3`) across `QARepDBBBlock` 5-branch
    + `post_bn`, `DeconvBNReLU` `(Ic, Oc, kH, kW)` layout, and U-Net Concat skip offsets.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from wildlife_af.blocks import ConvBNReLU, DeconvBNReLU, QARepDBBBlock
from wildlife_af.model_aed import FurNetWildAEDv5
from wildlife_af.schema import SLOT07_SPEC

# Ordered largest -> smallest fallback configurations (c1=32, c2=64 ALWAYS locked for SRAM).
# Also exposes `"narrow"` (exact v5.0 baseline channels) and `"wide"` alias for zero-edit A/B rollback.
V51_CANDIDATE_CONFIGS: dict[str, dict[str, int]] = {
    "A": {
        "c1": 32,
        "c2": 64,
        "c3": 108,
        "c4": 156,
        "c5": 176,
        "c_bot": 208,
        "dec5_ch": 128,
        "dec4_ch": 112,
        "dec3_ch": 76,
        "hm_ch": 76,
        "cls_ch": 128,
        "vis_ch": 76,
    },
    "B": {
        "c1": 32,
        "c2": 64,
        "c3": 104,
        "c4": 152,
        "c5": 168,
        "c_bot": 200,
        "dec5_ch": 128,
        "dec4_ch": 112,
        "dec3_ch": 72,
        "hm_ch": 72,
        "cls_ch": 128,
        "vis_ch": 72,
    },
    "C": {
        "c1": 32,
        "c2": 64,
        "c3": 100,
        "c4": 144,
        "c5": 160,
        "c_bot": 192,
        "dec5_ch": 120,
        "dec4_ch": 104,
        "dec3_ch": 68,
        "hm_ch": 68,
        "cls_ch": 112,
        "vis_ch": 68,
    },
    "D": {
        "c1": 32,
        "c2": 64,
        "c3": 96,
        "c4": 136,
        "c5": 144,
        "c_bot": 176,
        "dec5_ch": 112,
        "dec4_ch": 104,
        "dec3_ch": 64,
        "hm_ch": 64,
        "cls_ch": 112,
        "vis_ch": 64,
    },
    "narrow": {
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
    },
}

# Updated after live VPMN v1.15 compile-check + latency check vs narrow (<= +22% overhead).
SELECTED_V51_PRESET: str = "A"
V51_CANDIDATE_CONFIGS["wide"] = dict(V51_CANDIDATE_CONFIGS[SELECTED_V51_PRESET])
DEFAULT_V51_CHANNELS: dict[str, int] = dict(V51_CANDIDATE_CONFIGS[SELECTED_V51_PRESET])

SLOT07_V51_MAX_NB_BYTES: int = 1_950_000


class FurNetWildAEDv5_1(FurNetWildAEDv5):
    """Widened Slot #07 FurNet-Wild-AED v5.1 with export-strippable `geom_aux` (32x32x4)."""

    def __init__(
        self,
        *,
        c1: int = 32,
        c2: int = 64,
        c3: int = 108,
        c4: int = 156,
        c5: int = 176,
        c_bot: int = 208,
        dec5_ch: int = 128,
        dec4_ch: int = 112,
        dec3_ch: int = 76,
        hm_ch: int = 76,
        cls_ch: int = 128,
        vis_ch: int = 76,
        use_dino_proj: bool = True,
        dino_dim: int = 1024,
        dino_mid: int = 256,
        dino_tap: str = "dec4",
        use_fg_aux: bool = True,
        use_geom_aux: bool = True,
        geom_channels: int = 4,
    ):
        if int(c1) != 32 or int(c2) != 64:
            raise ValueError(
                f"Shallow SRAM-critical channels must stay locked at c1=32, c2=64; got c1={c1}, c2={c2}"
            )
        super().__init__(
            c1=c1,
            c2=c2,
            c3=c3,
            c4=c4,
            c5=c5,
            c_bot=c_bot,
            dec5_ch=dec5_ch,
            dec4_ch=dec4_ch,
            dec3_ch=dec3_ch,
            hm_ch=hm_ch,
            cls_ch=cls_ch,
            vis_ch=vis_ch,
            use_dino_proj=use_dino_proj,
            dino_dim=dino_dim,
            dino_mid=dino_mid,
            dino_tap=dino_tap,
            use_fg_aux=use_fg_aux,
        )
        self.use_geom_aux = bool(use_geom_aux)
        self.geom_channels = int(geom_channels)
        if self.use_geom_aux:
            geom_mid = max(24, self.dec3_ch // 2)
            self.geom_aux: nn.Module | None = nn.Sequential(
                ConvBNReLU(self.dec3_ch, geom_mid, k=3, relu=True, bn=True),
                nn.Conv2d(geom_mid, self.geom_channels, kernel_size=1, bias=True),
            )
            with torch.no_grad():
                # Mild negative bias matching sparse Gaussian target maps
                nn.init.constant_(self.geom_aux[-1].bias, 0.0)
        else:
            self.geom_aux = None

    def strip_training_heads(self) -> None:
        """Drop all training-only heads (`dino_proj`, `fg_aux`, `geom_aux`) in-place."""
        super().strip_training_heads()
        self.geom_aux = None
        self.use_geom_aux = False

    def forward_with_feats(
        self,
        x: torch.Tensor,
        *,
        apply_dino: bool = True,
        mgd_mask_ratio: float = 0.0,
    ) -> tuple[dict[str, torch.Tensor | None], torch.Tensor | None, dict[str, torch.Tensor]]:
        """Forward returning `(outputs_dict, mgd_keep_mask, trunk_feats)` for MGD & Self-EMA."""
        bot, d4, d3 = self._forward_trunk(x)

        gap = self.cls_pool(bot)
        cls_logits = self.cls_fc2(self.cls_fc1(gap)).flatten(1)
        cls_prob = F.softmax(cls_logits.float(), dim=1).to(cls_logits.dtype)

        hm = self.hm_head(self.hm_refine(d3))
        zero = self.zero_stub(gap).flatten(1)

        v = self.vis_conv1(self.vis_pool1(d3))
        v = self.vis_conv2(self.vis_pool2(v))
        v = self.vis_gap(v)
        vis_logits = self.vis_fc2(self.vis_fc1(v)).flatten(1)
        vis_prob = torch.sigmoid(vis_logits.float()).to(vis_logits.dtype)

        dino_feat = None
        keep_mask = None
        if apply_dino and self.dino_proj is not None:
            tap = d4 if self.dino_tap == "dec4" else d3
            if mgd_mask_ratio > 0.0 and self.training:
                keep_mask = (
                    torch.rand((tap.shape[0], 1, tap.shape[2], tap.shape[3]), device=tap.device) >= mgd_mask_ratio
                ).to(dtype=tap.dtype)
                tap_in = tap * keep_mask
            else:
                tap_in = tap
            dino_feat = self.dino_proj(tap_in)

        fg_logits = self.fg_aux(d3) if self.fg_aux is not None else None
        geom_hm = F.relu(self.geom_aux(d3)) if self.geom_aux is not None else None

        out: dict[str, torch.Tensor | None] = {
            "cls_logits": cls_logits,
            "cls_prob": cls_prob,
            "hm": hm,
            "zero": zero,
            "vis_logits": vis_logits,
            "vis_prob": vis_prob,
            "dino_feat": dino_feat,
            "fg_logits": fg_logits,
            "geom_hm": geom_hm,
        }
        feats = {"bot": bot, "d4": d4, "d3": d3}
        return out, keep_mask, feats

    def forward_train(self, x: torch.Tensor) -> dict[str, torch.Tensor | None]:
        out, _, _ = self.forward_with_feats(x, apply_dino=True, mgd_mask_ratio=0.0)
        return out

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact Slot #07 contract forward returning `(OUT[0]_cls, OUT[1]_hm, OUT[2]_zero, OUT[3]_vis)`."""
        out, _, _ = self.forward_with_feats(x, apply_dino=False, mgd_mask_ratio=0.0)
        return out["cls_prob"], out["hm"], out["zero"], out["vis_prob"]  # type: ignore[return-value]

    def config_dict(self) -> dict[str, Any]:
        cfg = super().config_dict()
        cfg.update(
            {
                "arch": "FurNetWildAEDv5_1",
                "use_geom_aux": self.use_geom_aux,
                "geom_channels": self.geom_channels,
            }
        )
        return cfg


def build_aed_v51(
    preset: str | None = None,
    *,
    use_dino_proj: bool = True,
    dino_dim: int = 1024,
    dino_mid: int = 256,
    dino_tap: str = "dec4",
    use_fg_aux: bool = True,
    use_geom_aux: bool = True,
    geom_channels: int = 4,
    **overrides: Any,
) -> FurNetWildAEDv5_1:
    """Build `FurNetWildAEDv5_1` from a named preset (default `SELECTED_V51_PRESET`) or overrides."""
    base = V51_CANDIDATE_CONFIGS[preset or SELECTED_V51_PRESET]
    cfg: dict[str, Any] = dict(base)
    cfg.update(
        {
            "use_dino_proj": use_dino_proj,
            "dino_dim": dino_dim,
            "dino_mid": dino_mid,
            "dino_tap": dino_tap,
            "use_fg_aux": use_fg_aux,
            "use_geom_aux": use_geom_aux,
            "geom_channels": geom_channels,
        }
    )
    cfg.update(overrides)
    return FurNetWildAEDv5_1(**cfg)


def count_model_params(model: FurNetWildAEDv5_1) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    dino = sum(p.numel() for p in model.dino_proj.parameters()) if model.dino_proj is not None else 0
    fg = sum(p.numel() for p in model.fg_aux.parameters()) if model.fg_aux is not None else 0
    geom = sum(p.numel() for p in model.geom_aux.parameters()) if model.geom_aux is not None else 0
    return {
        "total": total,
        "npu_active": total - dino - fg - geom,
        "dino_proj": dino,
        "fg_aux": fg,
        "geom_aux": geom,
    }


def _fold_aed_conv_block(mod: nn.Module) -> nn.Module:
    """Fold ConvBNReLU / QARepDBBBlock / FusedQATConv2d into plain Conv2d (+ ReLU)."""
    w_f, b_f = mod.get_equivalent_kernel_bias()
    oc, ic, kh, kw = w_f.shape
    st = int(getattr(mod, "stride", 1))
    if hasattr(mod, "pad"):
        pd = int(mod.pad)
    elif hasattr(mod, "conv") and hasattr(mod.conv, "padding"):
        pd = int(mod.conv.padding[0])
    else:
        pd = kh // 2
    conv = nn.Conv2d(ic, oc, kernel_size=(kh, kw), stride=st, padding=pd, bias=True)
    with torch.no_grad():
        conv.weight.copy_(torch.from_numpy(w_f))
        assert conv.bias is not None
        conv.bias.copy_(torch.from_numpy(b_f))
    return nn.Sequential(conv, nn.ReLU(inplace=False)) if bool(getattr(mod, "has_relu", False)) else conv


def _fold_aed_deconv_block(mod: nn.Module) -> nn.Module:
    """Fold DeconvBNReLU into plain ConvTranspose2d (+ ReLU)."""
    w_f, b_f = mod.get_equivalent_kernel_bias()
    ic, oc, kh, kw = w_f.shape
    deconv = nn.ConvTranspose2d(
        ic,
        oc,
        kernel_size=(kh, kw),
        stride=mod.deconv.stride,
        padding=mod.deconv.padding,
        output_padding=mod.deconv.output_padding,
        bias=True,
    )
    with torch.no_grad():
        deconv.weight.copy_(torch.from_numpy(w_f))
        assert deconv.bias is not None
        deconv.bias.copy_(torch.from_numpy(b_f))
    return nn.Sequential(deconv, nn.ReLU(inplace=False)) if bool(getattr(mod, "has_relu", False)) else deconv


class FoldedWildAEDv5(nn.Module):
    """Inference-only folded Slot #07 AED (zero BN, zero multi-branch QARepDBB, zero STE fake-quant, zero aux heads)."""

    def __init__(self, src: FurNetWildAEDv5):
        super().__init__()
        self.enc1_1 = _fold_aed_conv_block(src.enc1_1)
        self.enc1_2 = _fold_aed_conv_block(src.enc1_2)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc2_1 = _fold_aed_conv_block(src.enc2_1)
        self.enc2_2 = _fold_aed_conv_block(src.enc2_2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc3_1 = _fold_aed_conv_block(src.enc3_1)
        self.enc3_2 = _fold_aed_conv_block(src.enc3_2)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc4_1 = _fold_aed_conv_block(src.enc4_1)
        self.enc4_2 = _fold_aed_conv_block(src.enc4_2)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc5_1 = _fold_aed_conv_block(src.enc5_1)
        self.pool5 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bot = _fold_aed_conv_block(src.bot)

        self.up5 = _fold_aed_deconv_block(src.up5)
        self.dec5 = _fold_aed_conv_block(src.dec5)

        self.up4 = _fold_aed_deconv_block(src.up4)
        self.dec4 = _fold_aed_conv_block(src.dec4)

        self.up3 = _fold_aed_deconv_block(src.up3)
        self.dec3 = _fold_aed_conv_block(src.dec3)

        self.cls_pool = nn.AvgPool2d(kernel_size=4, stride=4)
        self.cls_fc1 = _fold_aed_conv_block(src.cls_fc1)
        self.cls_fc2 = _fold_aed_conv_block(src.cls_fc2)

        self.hm_refine = _fold_aed_conv_block(src.hm_refine)
        self.hm_head = _fold_aed_conv_block(src.hm_head)

        self.zero_stub = copy.deepcopy(src.zero_stub)

        self.vis_pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.vis_conv1 = _fold_aed_conv_block(src.vis_conv1)
        self.vis_pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.vis_conv2 = _fold_aed_conv_block(src.vis_conv2)
        self.vis_gap = nn.AvgPool2d(kernel_size=8, stride=8)
        self.vis_fc1 = _fold_aed_conv_block(src.vis_fc1)
        self.vis_fc2 = _fold_aed_conv_block(src.vis_fc2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        e1 = self.enc1_2(self.enc1_1(x))
        e2 = self.enc2_2(self.enc2_1(self.pool1(e1)))
        e3 = self.enc3_2(self.enc3_1(self.pool2(e2)))
        e4 = self.enc4_2(self.enc4_1(self.pool3(e3)))
        e5 = self.enc5_1(self.pool4(e4))
        bot = self.bot(self.pool5(e5))

        d5 = self.dec5(torch.cat([self.up5(bot), e5], dim=1))
        d4 = self.dec4(torch.cat([self.up4(d5), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))

        gap = self.cls_pool(bot)
        cls_prob = F.softmax(self.cls_fc2(self.cls_fc1(gap)).flatten(1), dim=1)
        hm = self.hm_head(self.hm_refine(d3))
        zero = self.zero_stub(gap).flatten(1)

        v = self.vis_conv1(self.vis_pool1(d3))
        v = self.vis_conv2(self.vis_pool2(v))
        v = self.vis_gap(v)
        vis_prob = torch.sigmoid(self.vis_fc2(self.vis_fc1(v)).flatten(1))
        return cls_prob, hm, zero, vis_prob


def export_stripped_onnx(
    model: FurNetWildAEDv5,
    out_onnx: str | Path,
    *,
    opset: int = 13,
) -> Path:
    """Export folded, stripped Slot #07 FP32 ONNX graph with EXACTLY 4 outputs (`OUT[0..3]`)."""
    import inspect

    out_p = Path(out_onnx).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    m_src = copy.deepcopy(model).cpu().eval()
    folded = FoldedWildAEDv5(m_src).eval()
    dummy = torch.zeros(1, 3, SLOT07_SPEC.in_h, SLOT07_SPEC.in_w, dtype=torch.float32)
    out_names = [t.name for t in SLOT07_SPEC.out_tensors]
    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": opset,
        "do_constant_folding": True,
        "input_names": [SLOT07_SPEC.in_name],
        "output_names": out_names,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(folded, (dummy,), str(out_p), **export_kwargs)
    return out_p


# ---------------------------------------------------------------------------
# Block-Offset-Aware Net2WiderNet Surgical Graft (`v5.0` -> wider `v5.1`)
# ---------------------------------------------------------------------------


def _copy_bn_wider(src_bn: nn.BatchNorm2d, dst_bn: nn.BatchNorm2d) -> None:
    """Copy first `old_c` BN params/buffers verbatim; keep newly added channels identity-neutral."""
    old_c = src_bn.num_features
    if dst_bn.num_features < old_c:
        raise ValueError(f"Cannot shrink BN from {old_c} to {dst_bn.num_features}")
    with torch.no_grad():
        dst_bn.weight.fill_(1.0)
        dst_bn.bias.zero_()
        dst_bn.running_mean.zero_()
        dst_bn.running_var.fill_(1.0)
        dst_bn.weight[:old_c].copy_(src_bn.weight.to(dst_bn.weight.dtype))
        dst_bn.bias[:old_c].copy_(src_bn.bias.to(dst_bn.bias.dtype))
        dst_bn.running_mean[:old_c].copy_(src_bn.running_mean.to(dst_bn.running_mean.dtype))
        dst_bn.running_var[:old_c].copy_(src_bn.running_var.to(dst_bn.running_var.dtype))
        dst_bn.num_batches_tracked.copy_(src_bn.num_batches_tracked)


def _copy_conv_wider(
    src_conv: nn.Conv2d,
    dst_conv: nn.Conv2d,
    *,
    in_slices: list[tuple[int, int, int]] | None = None,
    gen: torch.Generator | None = None,
    new_out_scale: float = 0.5,
) -> None:
    """Widen `Conv2d` `(O, I, kH, kW)` with explicit Concat channel-offset mapping.

    Guarantees EXACT zero output perturbation on existing output channels `o < old_out`:
      - Every `(src_start, length, dst_start)` slice copies `src[:, src_start:src_start+length]`
        into `dst[:old_out, dst_start:dst_start+length]`.
      - All remaining input positions for `o < old_out` are set to EXACT `0.0`.
    Newly added output channels `o >= old_out` receive seeded non-zero weights (scaled to
    `new_out_scale * std(src_w)`) so backprop immediately activates them on Step 1.
    """
    old_o, old_i, kh, kw = src_conv.weight.shape
    new_o, new_i, nkh, nkw = dst_conv.weight.shape
    if (kh, kw) != (nkh, nkw):
        raise ValueError(f"Kernel size mismatch: {(kh, kw)} vs {(nkh, nkw)}")
    if new_o < old_o or new_i < old_i:
        raise ValueError(f"Cannot shrink Conv2d ({old_o},{old_i}) -> ({new_o},{new_i})")

    slices = in_slices if in_slices is not None else [(0, old_i, 0)]
    with torch.no_grad():
        w_src = src_conv.weight.detach().to(device=dst_conv.weight.device, dtype=dst_conv.weight.dtype)
        w_dst = torch.zeros_like(dst_conv.weight)
        for s0, length, d0 in slices:
            w_dst[:old_o, d0 : d0 + length].copy_(w_src[:, s0 : s0 + length])
        if new_o > old_o:
            w_std = float(w_src.float().std().item())
            std = max(1e-3, w_std * new_out_scale)
            noise = torch.randn(
                (new_o - old_o, new_i, kh, kw),
                generator=gen,
                device="cpu",
                dtype=torch.float32,
            ).to(device=dst_conv.weight.device, dtype=dst_conv.weight.dtype)
            w_dst[old_o:].copy_(noise * std)
        dst_conv.weight.copy_(w_dst)

        if src_conv.bias is not None and dst_conv.bias is not None:
            dst_conv.bias.zero_()
            dst_conv.bias[:old_o].copy_(src_conv.bias.detach().to(device=dst_conv.bias.device, dtype=dst_conv.bias.dtype))
        elif dst_conv.bias is not None:
            dst_conv.bias.zero_()


def _copy_conv_bn_relu_wider(
    src: ConvBNReLU,
    dst: ConvBNReLU,
    *,
    in_slices: list[tuple[int, int, int]] | None = None,
    gen: torch.Generator | None = None,
) -> None:
    _copy_conv_wider(src.conv, dst.conv, in_slices=in_slices, gen=gen)
    if isinstance(src.bn, nn.BatchNorm2d) and isinstance(dst.bn, nn.BatchNorm2d):
        _copy_bn_wider(src.bn, dst.bn)


def _copy_deconv_bn_relu_wider(
    src: DeconvBNReLU,
    dst: DeconvBNReLU,
    *,
    gen: torch.Generator | None = None,
    new_out_scale: float = 0.5,
) -> None:
    """Widen `DeconvBNReLU` respecting PyTorch `ConvTranspose2d` `(Ic, Oc, kH, kW)` layout."""
    old_i, old_o, kh, kw = src.deconv.weight.shape
    new_i, new_o, nkh, nkw = dst.deconv.weight.shape
    if (kh, kw) != (nkh, nkw):
        raise ValueError(f"Deconv kernel mismatch: {(kh, kw)} vs {(nkh, nkw)}")
    if new_i < old_i or new_o < old_o:
        raise ValueError(f"Cannot shrink Deconv ({old_i},{old_o}) -> ({new_i},{new_o})")

    with torch.no_grad():
        w_src = src.deconv.weight.detach().to(device=dst.deconv.weight.device, dtype=dst.deconv.weight.dtype)
        w_dst = torch.zeros_like(dst.deconv.weight)
        # Preserve exact outputs on o < old_o; new input channels i >= old_i remain EXACT 0.0 for o < old_o.
        w_dst[:old_i, :old_o].copy_(w_src)
        if new_o > old_o:
            w_std = float(w_src.float().std().item())
            std = max(1e-3, w_std * new_out_scale)
            noise = torch.randn(
                (new_i, new_o - old_o, kh, kw),
                generator=gen,
                device="cpu",
                dtype=torch.float32,
            ).to(device=dst.deconv.weight.device, dtype=dst.deconv.weight.dtype)
            w_dst[:, old_o:].copy_(noise * std)
        dst.deconv.weight.copy_(w_dst)
        if src.deconv.bias is not None and dst.deconv.bias is not None:
            dst.deconv.bias.zero_()
            dst.deconv.bias[:old_o].copy_(
                src.deconv.bias.detach().to(device=dst.deconv.bias.device, dtype=dst.deconv.bias.dtype)
            )
    if isinstance(src.bn, nn.BatchNorm2d) and isinstance(dst.bn, nn.BatchNorm2d):
        _copy_bn_wider(src.bn, dst.bn)


def _copy_qarepdbb_wider(
    src: QARepDBBBlock,
    dst: QARepDBBBlock,
    *,
    in_slices: list[tuple[int, int, int]] | None = None,
    gen: torch.Generator | None = None,
    new_out_scale: float = 0.5,
) -> None:
    """Block-Offset-Aware Net2WiderNet copy for 5-branch `QARepDBBBlock` + `post_bn`.

    If `src` has an active identity BN (`in_ch == out_ch`) while `dst` does not
    (e.g., `enc5_1`: `128->128` widened asymmetrically to `156->176`), `src.rbr_id`
    is algebraically folded into `dst.rbr_1x1` in FP64 so Step-0 eval parity holds
    to FP32 precision (`~1e-6`).
    """
    fold_id_into_1x1 = (src.rbr_id is not None) and (dst.rbr_id is None)

    for br_name in ("rbr_3x3", "rbr_1x1", "rbr_1x3", "rbr_3x1"):
        s_seq = getattr(src, br_name)
        d_seq = getattr(dst, br_name)
        if br_name == "rbr_1x1" and fold_id_into_1x1:
            assert src.rbr_id is not None
            s_conv: nn.Conv2d = s_seq[0]
            s_bn: nn.BatchNorm2d = s_seq[1]
            d_conv: nn.Conv2d = d_seq[0]
            d_bn: nn.BatchNorm2d = d_seq[1]
            old_o, old_i, kh, kw = s_conv.weight.shape
            new_o, new_i, _, _ = d_conv.weight.shape
            slices = in_slices if in_slices is not None else [(0, old_i, 0)]
            if len(slices) != 1:
                raise ValueError("Cannot fold rbr_id across multi-slice concat input")
            s0, length, d0 = slices[0]
            with torch.no_grad():
                # Fuse src.rbr_1x1 conv+bn in FP64
                w1 = s_conv.weight.detach().to(dtype=torch.float64)
                inv_s1 = s_bn.weight.detach().to(dtype=torch.float64) / torch.sqrt(
                    s_bn.running_var.detach().to(dtype=torch.float64) + float(s_bn.eps)
                )
                w1_eq = w1 * inv_s1.view(-1, 1, 1, 1)
                b1_eq = -s_bn.running_mean.detach().to(dtype=torch.float64) * inv_s1 + s_bn.bias.detach().to(dtype=torch.float64)

                # Fuse src.rbr_id diagonal BN in FP64 and add to w1_eq / b1_eq
                id_bn = src.rbr_id
                inv_sid = id_bn.weight.detach().to(dtype=torch.float64) / torch.sqrt(
                    id_bn.running_var.detach().to(dtype=torch.float64) + float(id_bn.eps)
                )
                idx = torch.arange(old_i, device=w1_eq.device)
                w1_eq[idx, idx, 0, 0] = w1_eq[idx, idx, 0, 0] + inv_sid
                b_comb = b1_eq + (
                    id_bn.bias.detach().to(dtype=torch.float64)
                    - id_bn.running_mean.detach().to(dtype=torch.float64) * inv_sid
                )

                w_dst = torch.zeros_like(d_conv.weight)
                w_dst[:old_o, d0 : d0 + length].copy_(
                    w1_eq[:, s0 : s0 + length].to(device=d_conv.weight.device, dtype=d_conv.weight.dtype)
                )
                if new_o > old_o:
                    w_std = float(w1_eq.float().std().item())
                    std = max(1e-3, w_std * new_out_scale)
                    noise = torch.randn(
                        (new_o - old_o, new_i, kh, kw),
                        generator=gen,
                        device="cpu",
                        dtype=torch.float32,
                    ).to(device=d_conv.weight.device, dtype=d_conv.weight.dtype)
                    w_dst[old_o:].copy_(noise * std)
                d_conv.weight.copy_(w_dst)

                # Make dst.rbr_1x1[1] identity-scaled on [:old_o] with combined bias b_comb
                d_bn.weight.fill_(1.0)
                d_bn.bias.zero_()
                d_bn.running_mean.zero_()
                d_bn.running_var.fill_(1.0)
                d_bn.running_var[:old_o].fill_(max(1e-6, 1.0 - float(d_bn.eps)))
                d_bn.bias[:old_o].copy_(b_comb.to(device=d_bn.bias.device, dtype=d_bn.bias.dtype))
                d_bn.num_batches_tracked.copy_(s_bn.num_batches_tracked)
        else:
            _copy_conv_wider(s_seq[0], d_seq[0], in_slices=in_slices, gen=gen, new_out_scale=new_out_scale)
            _copy_bn_wider(s_seq[1], d_seq[1])
    if src.rbr_id is not None and dst.rbr_id is not None:
        _copy_bn_wider(src.rbr_id, dst.rbr_id)
    _copy_bn_wider(src.post_bn, dst.post_bn)


def load_v50_multibranch_ckpt(
    ckpt_path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> FurNetWildAEDv5:
    """Load pre-QAT multi-branch `FurNetWildAEDv5` checkpoint (verifies `stem_folded=False`)."""
    ck = torch.load(str(ckpt_path), map_location=map_location, weights_only=False)
    if bool(ck.get("stem_folded", False)):
        raise ValueError(
            f"Expected pre-QAT multi-branch checkpoint (stem_folded=False), got stem_folded=True in {ckpt_path}"
        )
    mcfg = dict(ck["model_cfg"])
    src = FurNetWildAEDv5(**mcfg)
    src.load_state_dict(ck["state_dict"], strict=True)
    src.eval()
    return src


def graft_v50_into_v51(
    src_v50: FurNetWildAEDv5 | str | Path,
    dst_v51: FurNetWildAEDv5_1,
    *,
    seed: int = 2026,
) -> dict[str, Any]:
    """Surgically graft pre-QAT `FurNetWildAEDv5` into wider `FurNetWildAEDv5_1`.

    Handles:
      - Exact Concat skip-channel offset remapping across `cat5`, `cat4`, `cat3`.
      - `DeconvBNReLU` `(Ic, Oc, kH, kW)` weight layout for `up5`, `up4`, `up3`.
      - 5-branch `QARepDBBBlock` (`3x3, 1x1, 1x3, 3x1, id`) + `post_bn`.
      - Optional training-only `dino_proj` and `fg_aux` heads; leaves `geom_aux` fresh.
      - Guarantees Step-0 output equivalence (`OUT[0..3]` max abs diff `<< 3e-3`).
    """
    if isinstance(src_v50, (str, Path)):
        src = load_v50_multibranch_ckpt(src_v50, map_location="cpu")
    else:
        src = src_v50

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    src_was_train = src.training
    dst_was_train = dst_v51.training
    src.eval()
    dst_v51.eval()

    # Encoder blocks (sequential, no concat offset shift)
    for name in (
        "enc1_1", "enc1_2",
        "enc2_1", "enc2_2",
        "enc3_1", "enc3_2",
        "enc4_1", "enc4_2",
        "enc5_1",
        "bot",
    ):
        _copy_qarepdbb_wider(getattr(src, name), getattr(dst_v51, name), gen=gen)

    # Decoder Deconvs (Ic, Oc, kH, kW)
    for name in ("up5", "up4", "up3"):
        _copy_deconv_bn_relu_wider(getattr(src, name), getattr(dst_v51, name), gen=gen)

    # Decoder Concat-fusion QARepDBBBlocks: explicit offset shift for skip branch!
    cat_specs = (
        ("dec5", src.dec5_ch, src.c5, dst_v51.dec5_ch),
        ("dec4", src.dec4_ch, src.c4, dst_v51.dec4_ch),
        ("dec3", src.dec3_ch, src.c3, dst_v51.dec3_ch),
    )
    offset_report: dict[str, list[tuple[int, int, int]]] = {}
    for name, s_dec, s_skip, d_dec in cat_specs:
        slices = [(0, s_dec, 0), (s_dec, s_skip, d_dec)]
        _copy_qarepdbb_wider(getattr(src, name), getattr(dst_v51, name), in_slices=slices, gen=gen)
        offset_report[name] = slices

    # OUT[0]: cls head
    _copy_conv_bn_relu_wider(src.cls_fc1, dst_v51.cls_fc1, gen=gen)
    _copy_conv_bn_relu_wider(src.cls_fc2, dst_v51.cls_fc2, gen=gen)

    # OUT[1]: hm head
    _copy_qarepdbb_wider(src.hm_refine, dst_v51.hm_refine, gen=gen)
    _copy_conv_bn_relu_wider(src.hm_head, dst_v51.hm_head, gen=gen)

    # OUT[2]: zero_stub stays strictly zero and frozen
    with torch.no_grad():
        dst_v51.zero_stub.weight.zero_()
        assert dst_v51.zero_stub.bias is not None
        dst_v51.zero_stub.bias.zero_()
    dst_v51.zero_stub.weight.requires_grad_(False)
    dst_v51.zero_stub.bias.requires_grad_(False)

    # OUT[3]: vis head
    _copy_qarepdbb_wider(src.vis_conv1, dst_v51.vis_conv1, gen=gen)
    _copy_qarepdbb_wider(src.vis_conv2, dst_v51.vis_conv2, gen=gen)
    _copy_conv_bn_relu_wider(src.vis_fc1, dst_v51.vis_fc1, gen=gen)
    _copy_conv_bn_relu_wider(src.vis_fc2, dst_v51.vis_fc2, gen=gen)

    # Optional training-only heads
    grafted_dino = False
    if src.dino_proj is not None and dst_v51.dino_proj is not None and src.dino_tap == dst_v51.dino_tap:
        if src.dino_dim == dst_v51.dino_dim and dst_v51.dino_mid >= src.dino_mid:
            _copy_conv_wider(src.dino_proj[0], dst_v51.dino_proj[0], gen=gen)
            _copy_conv_wider(src.dino_proj[2], dst_v51.dino_proj[2], gen=gen)
            grafted_dino = True

    grafted_fg = False
    if src.fg_aux is not None and dst_v51.fg_aux is not None:
        _copy_conv_bn_relu_wider(src.fg_aux[0], dst_v51.fg_aux[0], gen=gen)
        _copy_conv_wider(src.fg_aux[1], dst_v51.fg_aux[1], gen=gen)
        grafted_fg = True

    if src_was_train:
        src.train()
    if dst_was_train:
        dst_v51.train()

    return {
        "src_cfg": {k: getattr(src, k) for k in ("c1", "c2", "c3", "c4", "c5", "c_bot", "dec5_ch", "dec4_ch", "dec3_ch", "hm_ch", "cls_ch", "vis_ch")},
        "dst_cfg": {k: getattr(dst_v51, k) for k in ("c1", "c2", "c3", "c4", "c5", "c_bot", "dec5_ch", "dec4_ch", "dec3_ch", "hm_ch", "cls_ch", "vis_ch")},
        "concat_slices": offset_report,
        "grafted_dino_proj": grafted_dino,
        "grafted_fg_aux": grafted_fg,
        "geom_aux_fresh": dst_v51.geom_aux is not None,
    }


def verify_graft_parity(
    src_v50: FurNetWildAEDv5,
    dst_v51: FurNetWildAEDv5_1,
    *,
    batch_size: int = 4,
    tol: float = 3e-3,
    seed: int = 123,
) -> dict[str, float]:
    """Run eval-mode FP32 Step-0 parity check comparing `src_v50` vs grafted `dst_v51`."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    dev = next(dst_v51.parameters()).device
    x = torch.randn((batch_size, 3, 128, 128), generator=g, dtype=torch.float32).to(dev)
    src_dev = next(src_v50.parameters()).device
    src_v50.eval()
    dst_v51.eval()
    with torch.no_grad():
        y0 = src_v50(x.to(src_dev))
        y1 = dst_v51(x)
        diffs: dict[str, float] = {}
        max_all = 0.0
        for i, (a, b) in enumerate(zip(y0, y1)):
            d = float((a.cpu().float() - b.cpu().float()).abs().max().item())
            diffs[f"out{i}_max_abs_diff"] = d
            max_all = max(max_all, d)
        diffs["max_abs_diff"] = max_all
    if max_all >= tol:
        raise AssertionError(f"Graft Step-0 parity failed: max_abs_diff={max_all:.3e} >= {tol:.3e} ({diffs})")
    return diffs
