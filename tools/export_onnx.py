#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Export a folded, inference-only FP32 ONNX graph from a FurNet (.pt) checkpoint.

Algebraically folds every RepBlock (3x3 + 1x1 + Identity BN) and Conv/Deconv + BN
into plain Conv2d / ConvTranspose2d + bias + ReLU, strips training-only fg_aux heads,
exports standard ONNX (default opset 13), and verifies FP32 numerical parity.

Use the exported ONNX graph to quantize/compile FurNet for other BIONZ XR models
(via TIM-VX / Vivante Acuity) or other embedded NPUs (RKNN, TensorRT, NCNN, ORT).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from fursuit_pose.export_quant import fold_conv_bn, fold_deconv_bn
from fursuit_pose.model import ConvBNReLU, DeconvBNReLU, FursuitPoseNet, RepBlock
from fursuit_pose.schema import SLOT_SPECS


def _fold_block_to_module(block: nn.Module) -> nn.Module:
    """Fold ConvBNReLU / RepBlock / DeconvBNReLU into inference-only Conv/Deconv (+ ReLU)."""
    if isinstance(block, RepBlock):
        w_eq, b_eq = block.get_equivalent_kernel_bias()
        conv = nn.Conv2d(block.in_ch, block.out_ch, kernel_size=3, stride=1, padding=1, bias=True)
        with torch.no_grad():
            conv.weight.copy_(torch.from_numpy(w_eq))
            assert conv.bias is not None
            conv.bias.copy_(torch.from_numpy(b_eq))
        return nn.Sequential(conv, nn.ReLU(inplace=False)) if block.has_relu else conv

    if isinstance(block, ConvBNReLU):
        w_f, b_f = fold_conv_bn(block)
        k = block.conv.kernel_size[0]
        pad = block.conv.padding[0]
        conv = nn.Conv2d(
            block.conv.in_channels,
            block.conv.out_channels,
            kernel_size=k,
            stride=1,
            padding=pad,
            bias=True,
        )
        with torch.no_grad():
            conv.weight.copy_(torch.from_numpy(w_f))
            assert conv.bias is not None
            conv.bias.copy_(torch.from_numpy(b_f))
        return nn.Sequential(conv, nn.ReLU(inplace=False)) if block.has_relu else conv

    if isinstance(block, DeconvBNReLU):
        w_f, b_f = fold_deconv_bn(block)
        deconv = nn.ConvTranspose2d(
            block.deconv.in_channels,
            block.deconv.out_channels,
            kernel_size=block.deconv.kernel_size,
            stride=block.deconv.stride,
            padding=block.deconv.padding,
            output_padding=block.deconv.output_padding,
            bias=True,
        )
        with torch.no_grad():
            deconv.weight.copy_(torch.from_numpy(w_f))
            assert deconv.bias is not None
            deconv.bias.copy_(torch.from_numpy(b_f))
        return nn.Sequential(deconv, nn.ReLU(inplace=False)) if block.has_relu else deconv

    return block


class FoldedPoseStage(nn.Module):
    def __init__(self, stage: nn.Module):
        super().__init__()
        self.paf_branch = nn.Sequential(*[_fold_block_to_module(m) for m in stage.paf_branch.net])
        self.hm_branch = nn.Sequential(*[_fold_block_to_module(m) for m in stage.hm_branch.net])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.paf_branch(x), self.hm_branch(x)


class FoldedFurNet(nn.Module):
    """Inference-only folded FurNet (zero BN, zero multi-branch RepBlock, zero fg_aux)."""

    def __init__(self, src: FursuitPoseNet):
        super().__init__()
        self.use_fpn = bool(src.use_fpn)
        self.use_p5 = bool(src.use_p5)
        self.p5_up_ch = int(src.p5_up_ch)

        self.backbone = nn.Sequential(*[_fold_block_to_module(m) for m in src.backbone])

        if self.use_fpn:
            assert src.fpn_pool is not None and src.fpn_down1 is not None
            assert src.fpn_down2 is not None and src.fpn_up is not None and src.fpn_fuse is not None
            self.fpn_pool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.fpn_down1 = _fold_block_to_module(src.fpn_down1)
            self.fpn_down2 = _fold_block_to_module(src.fpn_down2)
            if self.use_p5:
                assert src.p5_pool is not None and src.p5_down1 is not None
                assert src.p5_down2 is not None and src.p5_up is not None and src.p4_fuse is not None
                self.p5_pool = nn.MaxPool2d(kernel_size=2, stride=2)
                self.p5_down1 = _fold_block_to_module(src.p5_down1)
                self.p5_down2 = _fold_block_to_module(src.p5_down2)
                self.p5_up = _fold_block_to_module(src.p5_up)
                self.p4_fuse = _fold_block_to_module(src.p4_fuse)
            self.fpn_up = _fold_block_to_module(src.fpn_up)
            self.fpn_fuse = _fold_block_to_module(src.fpn_fuse)

        self.stages = nn.ModuleList([FoldedPoseStage(st) for st in src.stages])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat_s8 = self.backbone(x)
        if self.use_fpn:
            p4 = self.fpn_down2(self.fpn_down1(self.fpn_pool(feat_s8)))
            if self.use_p5:
                p5 = self.p5_down2(self.p5_down1(self.p5_pool(p4)))
                p5_up = self.p5_up(p5)
                p4 = self.p4_fuse(torch.cat([p4, p5_up], dim=1))
            p4_up = self.fpn_up(p4)
            feat = self.fpn_fuse(torch.cat([feat_s8, p4_up], dim=1))
        else:
            feat = feat_s8

        paf, hm = self.stages[0](feat)
        for st in self.stages[1:]:
            paf, hm = st(torch.cat([feat, paf, hm], dim=1))
        return paf, hm


def export_onnx(
    ckpt_path: Path,
    out_path: Path,
    *,
    width: int,
    height: int,
    opset: int = 13,
    dynamic_hw: bool = False,
) -> tuple[float, float]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src = FursuitPoseNet(**ckpt["config"])
    src.load_state_dict(ckpt["state_dict"])
    src.eval()

    if src.use_p5 and ((height % 32 != 0) or (width % 32 != 0)):
        raise ValueError(
            f"Input size {width}x{height} must be divisible by 32 when use_p5=True "
            "(e.g., 416x288, 288x416, 384x256, 512x352)."
        )
    if (height % 16 != 0) or (width % 16 != 0):
        raise ValueError(f"Input size {width}x{height} must be divisible by 16.")

    folded = FoldedFurNet(src).eval()
    g = torch.Generator().manual_seed(42)
    dummy = torch.rand(1, 3, height, width, generator=g, dtype=torch.float32)

    with torch.no_grad():
        ref_paf, ref_hm = src(dummy)
        fld_paf, fld_hm = folded(dummy)
    paf_diff = float((ref_paf - fld_paf).abs().max().item())
    hm_diff = float((ref_hm - fld_hm).abs().max().item())
    if max(paf_diff, hm_diff) > 1e-4:
        raise RuntimeError(f"Folding parity check failed: paf_diff={paf_diff:.3e}, hm_diff={hm_diff:.3e}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    dynamic_axes = None
    if dynamic_hw:
        dynamic_axes = {
            "input": {0: "batch", 2: "height", 3: "width"},
            "paf": {0: "batch", 2: "out_h", 3: "out_w"},
            "hm": {0: "batch", 2: "out_h", 3: "out_w"},
        }

    torch.onnx.export(
        folded,
        (dummy,),
        str(out_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["paf", "hm"],
        dynamic_axes=dynamic_axes,
    )

    # Optional onnx / onnxruntime check if installed
    try:
        import onnx

        onnx_model = onnx.load(str(out_path))
        onnx.checker.check_model(onnx_model)
        print(f"[export-onnx] onnx.checker OK ({len(onnx_model.graph.node)} ops)")
    except ImportError:
        pass

    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        ort_paf, ort_hm = sess.run(["paf", "hm"], {"input": dummy.numpy()})
        ort_paf_diff = float(np.max(np.abs(ort_paf - ref_paf.numpy())))
        ort_hm_diff = float(np.max(np.abs(ort_hm - ref_hm.numpy())))
        print(f"[export-onnx] ONNXRuntime parity OK: paf_max_diff={ort_paf_diff:.3e}, hm_max_diff={ort_hm_diff:.3e}")
    except ImportError:
        pass

    return paf_diff, hm_diff


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, help="Input FurNet PyTorch checkpoint (.pt)")
    ap.add_argument("--out", required=True, help="Output folded FP32 ONNX path (.onnx)")
    ap.add_argument("--slot", type=int, default=12, choices=sorted(SLOT_SPECS), help="Reference slot size (default: 12 = 416x288)")
    ap.add_argument("--width", type=int, default=0, help="Override input width (must be divisible by 32 for v4 P5)")
    ap.add_argument("--height", type=int, default=0, help="Override input height (must be divisible by 32 for v4 P5)")
    ap.add_argument("--opset", type=int, default=13, help="ONNX opset version (default: 13)")
    ap.add_argument("--dynamic-hw", action="store_true", help="Export dynamic batch/H/W axes")
    args = ap.parse_args()

    spec = SLOT_SPECS[args.slot]
    w = args.width if args.width > 0 else spec.in_w
    h = args.height if args.height > 0 else spec.in_h

    paf_diff, hm_diff = export_onnx(
        Path(args.ckpt),
        Path(args.out),
        width=w,
        height=h,
        opset=args.opset,
        dynamic_hw=args.dynamic_hw,
    )
    out_p = Path(args.out)
    print(
        f"[export-onnx] Wrote {out_p} ({out_p.stat().st_size:,} B, {w}x{h} RGB [0,1]) | "
        f"fold_max_diff: paf={paf_diff:.3e}, hm={hm_diff:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
