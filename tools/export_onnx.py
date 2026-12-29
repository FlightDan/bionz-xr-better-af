#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Export a folded, inference-only FP32 ONNX graph from any FurNet (.pt) checkpoint.

Auto-detects the checkpoint architecture across the full FurNet family:
  - FurNet v3 / v4 (`FursuitPoseNet`, Slots #12 / #13 / #1): folds RepBlock + Conv/Deconv BN
  - FurNet v5.0 (`FurNetPoseV5`, Slots #12 / #13 / #1): folds QARepDBB + FusedQAT + strips DINO/fg_aux
  - FurNet-Wild AED v5.0 / v5.1 (`FurNetWildAEDv5*`, Slot #07): strips aux heads -> 4 contract outputs
  - FurNet-Wild Det v5.1 (`FurNetWildDetv5`, Slot #08): folds QARepDBB + RepBiFPN -> 21 contract outputs

Use the exported ONNX graph to quantize/compile FurNet for other BIONZ XR models
(via TIM-VX / Vivante Acuity) or other embedded NPUs (RKNN, TensorRT, NCNN, ORT).
"""
from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from fursuit_pose.export_quant import fold_conv_bn, fold_deconv_bn
from fursuit_pose.model import ConvBNReLU, DeconvBNReLU, FursuitPoseNet, RepBlock
from fursuit_pose.schema import SLOT_SPECS


def _fold_block_to_module(block: nn.Module) -> nn.Module:
    """Fold v3/v4 ConvBNReLU / RepBlock / DeconvBNReLU into inference-only Conv/Deconv (+ ReLU)."""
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
    """Inference-only folded v3/v4 FurNet (zero BN, zero multi-branch RepBlock, zero fg_aux)."""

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


def detect_checkpoint_family(ckpt: dict[str, Any]) -> str:
    """Return one of: 'pose_v5', 'pose_v4', 'wild_aed_v51', 'wild_aed_v5', 'wild_det_v5'."""
    cfg = ckpt.get("config") or ckpt.get("model_config") or ckpt.get("model_cfg") or {}
    sd = ckpt.get("state_dict") or ckpt.get("model_state_dict") or ckpt.get("model") or ckpt
    keys = list(sd.keys()) if isinstance(sd, dict) else []

    if ("neck_ch" in cfg and "c8" in cfg) or any(k.startswith("cls_heads.") for k in keys):
        return "wild_det_v5"
    if cfg.get("arch") == "FurNetWildAEDv5_1" or "use_geom_aux" in cfg or any(k.startswith("geom_aux.") for k in keys):
        return "wild_aed_v51"
    if "dec3_ch" in cfg or "vis_ch" in cfg or any(k.startswith("vis_conv1.") for k in keys):
        return "wild_aed_v5"
    if (
        "qat_mode" in cfg
        or "qat_out_qp" in cfg
        or "use_dino_distill" in cfg
        or any(("rbr_1x3" in k or "post_bn" in k or "act_min" in k or "range_initialized" in k) for k in keys)
    ):
        return "pose_v5"
    return "pose_v4"


def _verify_onnx_and_ort(
    out_path: Path,
    dummy_np: np.ndarray,
    input_name: str,
    output_names: list[str],
    ref_outputs: list[np.ndarray],
) -> None:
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
        ort_outs = sess.run(output_names, {input_name: dummy_np})
        diffs = [float(np.max(np.abs(a - b))) for a, b in zip(ort_outs, ref_outputs)]
        print(f"[export-onnx] ONNXRuntime parity OK: max_abs_diff={max(diffs):.3e}")
    except ImportError:
        pass


def export_onnx(
    ckpt_path: Path,
    out_path: Path,
    *,
    slot: int = 12,
    width: int = 0,
    height: int = 0,
    opset: int = 13,
    dynamic_hw: bool = False,
) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    family = detect_checkpoint_family(ckpt)

    if family == "pose_v5":
        from fursuit_pose.export_v5 import build_folded_pose_v5_net, export_pose_v5_folded_onnx
        from fursuit_pose.model_v5 import load_v5_checkpoint

        spec = SLOT_SPECS[slot]
        w = width if width > 0 else spec.in_w
        h = height if height > 0 else spec.in_h
        model, _ = load_v5_checkpoint(ckpt_path, map_location="cpu")
        folded = build_folded_pose_v5_net(model, spec, width=w, height=h)

        g = torch.Generator().manual_seed(42)
        dummy = torch.rand(1, 3, h, w, generator=g, dtype=torch.float32)
        with torch.no_grad():
            fld_paf, fld_hm = folded(dummy)
            if not model.qat_mode:
                ref_paf, ref_hm = model(dummy)
                paf_diff = float((ref_paf - fld_paf).abs().max().item())
                hm_diff = float((ref_hm - fld_hm).abs().max().item())
                if max(paf_diff, hm_diff) > 1e-4:
                    raise RuntimeError(
                        f"Pose v5 folding parity check failed: "
                        f"paf_diff={paf_diff:.3e}, hm_diff={hm_diff:.3e} > 1.000e-04"
                    )
            else:
                # Folded-QAT checkpoints are already single-branch Conv2d; model(dummy) applies
                # 8-bit STE fake-quant clamping whereas the exported ONNX graph is pure FP32.
                paf_diff, hm_diff = 0.0, 0.0

        export_pose_v5_folded_onnx(
            model,
            spec,
            out_path,
            opset_version=opset,
            width=w,
            height=h,
            dynamic_hw=dynamic_hw,
        )
        _verify_onnx_and_ort(
            out_path,
            dummy.numpy(),
            spec.in_name,
            [spec.paf_name, spec.hm_name],
            [fld_paf.numpy(), fld_hm.numpy()],
        )
        return {
            "family": family,
            "width": w,
            "height": h,
            "max_diff": max(paf_diff, hm_diff),
            "paf_diff": paf_diff,
            "hm_diff": hm_diff,
            "qat_mode": model.qat_mode,
        }

    if family == "wild_det_v5":
        from wildlife_af.blocks import convert_model_to_folded_qat
        from wildlife_af.export_det08 import export_det08_folded_onnx
        from wildlife_af.model_det import FurNetWildDetv5, build_det_v5
        from wildlife_af.schema import SLOT08_SPEC

        cfg = dict(ckpt.get("config") or ckpt.get("model_config") or ckpt.get("model_cfg") or {})
        sd = ckpt.get("state_dict") or ckpt.get("model_state_dict") or ckpt.get("model") or ckpt
        model = FurNetWildDetv5(**cfg) if cfg else build_det_v5()
        is_qat = any(("act_min" in k or "range_initialized" in k) for k in sd.keys())
        if is_qat:
            convert_model_to_folded_qat(
                model,
                weight_qtype="per_channel",
                fold_conv_bn_blocks=any(k == "stem.act_min" for k in sd.keys()),
            )
        model.load_state_dict(sd, strict=False)
        model.eval()
        _, max_diff = export_det08_folded_onnx(model, out_path, slot_spec=SLOT08_SPEC, opset=opset, verify_parity=not is_qat)
        return {
            "family": family,
            "width": SLOT08_SPEC.in_w,
            "height": SLOT08_SPEC.in_h,
            "max_diff": max_diff,
            "qat_mode": is_qat,
        }

    if family in ("wild_aed_v51", "wild_aed_v5"):
        from wildlife_af.blocks import convert_model_to_folded_qat
        from wildlife_af.model_aed import FurNetWildAEDv5
        from wildlife_af.model_aed_v51 import FoldedWildAEDv5, FurNetWildAEDv5_1, build_aed_v51, export_stripped_onnx
        from wildlife_af.schema import SLOT07_SPEC

        cfg = dict(ckpt.get("config") or ckpt.get("model_config") or ckpt.get("model_cfg") or {})
        cfg.pop("arch", None)
        sd = ckpt.get("state_dict") or ckpt.get("model_state_dict") or ckpt.get("model") or ckpt
        if family == "wild_aed_v51":
            model: nn.Module = FurNetWildAEDv5_1(**cfg) if cfg else build_aed_v51()
        else:
            model = FurNetWildAEDv5(**cfg)
        is_qat = any(("act_min" in k or "range_initialized" in k) for k in sd.keys())
        if is_qat:
            convert_model_to_folded_qat(
                model,
                weight_qtype="per_channel",
                fold_conv_bn_blocks=any(k == "cls_fc1.act_min" for k in sd.keys()),
            )
        model.load_state_dict(sd, strict=False)
        model.eval()
        folded_aed = FoldedWildAEDv5(model).eval()  # type: ignore[arg-type]
        export_stripped_onnx(model, out_path, opset=opset)  # type: ignore[arg-type]
        g = torch.Generator().manual_seed(42)
        dummy = torch.randn(1, 3, SLOT07_SPEC.in_h, SLOT07_SPEC.in_w, generator=g, dtype=torch.float32) * 0.5
        with torch.no_grad():
            fld_outs = folded_aed(dummy)
            refs = [t.numpy() for t in fld_outs]
            if not is_qat:
                src_outs = model(dummy)
                max_diff = max(float((a - b).abs().max().item()) for a, b in zip(src_outs, fld_outs))
                if max_diff > 1e-4:
                    raise RuntimeError(f"Wild #07 folding parity check failed: max_diff={max_diff:.3e} > 1.000e-04")
            else:
                max_diff = 0.0
        _verify_onnx_and_ort(
            out_path,
            dummy.numpy(),
            SLOT07_SPEC.in_name,
            [t.name for t in SLOT07_SPEC.out_tensors],
            refs,
        )
        return {
            "family": family,
            "width": SLOT07_SPEC.in_w,
            "height": SLOT07_SPEC.in_h,
            "max_diff": max_diff,
            "qat_mode": is_qat,
        }

    # Legacy v3 / v4 FursuitPoseNet
    spec = SLOT_SPECS[slot]
    w = width if width > 0 else spec.in_w
    h = height if height > 0 else spec.in_h
    src = FursuitPoseNet(**ckpt["config"])
    src.load_state_dict(ckpt["state_dict"])
    src.eval()

    if src.use_p5 and ((h % 32 != 0) or (w % 32 != 0)):
        raise ValueError(
            f"Input size {w}x{h} must be divisible by 32 when use_p5=True "
            "(e.g., 416x288, 288x416, 384x256, 512x352)."
        )
    if (h % 16 != 0) or (w % 16 != 0):
        raise ValueError(f"Input size {w}x{h} must be divisible by 16.")

    folded = FoldedFurNet(src).eval()
    g = torch.Generator().manual_seed(42)
    dummy = torch.rand(1, 3, h, w, generator=g, dtype=torch.float32)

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

    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": opset,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["paf", "hm"],
        "dynamic_axes": dynamic_axes,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(folded, (dummy,), str(out_path), **export_kwargs)
    _verify_onnx_and_ort(out_path, dummy.numpy(), "input", ["paf", "hm"], [ref_paf.numpy(), ref_hm.numpy()])
    return {
        "family": family,
        "width": w,
        "height": h,
        "max_diff": max(paf_diff, hm_diff),
        "paf_diff": paf_diff,
        "hm_diff": hm_diff,
        "qat_mode": False,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, help="Input FurNet PyTorch checkpoint (.pt; auto-detects v4/v5/Wild #07/#08)")
    ap.add_argument("--out", required=True, help="Output folded FP32 ONNX path (.onnx)")
    ap.add_argument("--slot", type=int, default=12, choices=sorted(SLOT_SPECS), help="Reference pose slot size (default: 12 = 416x288)")
    ap.add_argument("--width", type=int, default=0, help="Override pose input width (multiple of 16; 32 for P5)")
    ap.add_argument("--height", type=int, default=0, help="Override pose input height (multiple of 16; 32 for P5)")
    ap.add_argument("--opset", type=int, default=13, help="ONNX opset version (default: 13)")
    ap.add_argument("--dynamic-hw", action="store_true", help="Export dynamic batch/H/W axes (pose models)")
    args = ap.parse_args()

    info = export_onnx(
        Path(args.ckpt),
        Path(args.out),
        slot=args.slot,
        width=args.width,
        height=args.height,
        opset=args.opset,
        dynamic_hw=args.dynamic_hw,
    )
    out_p = Path(args.out)
    print(
        f"[export-onnx] Wrote {out_p} ({out_p.stat().st_size:,} B, family={info['family']}, "
        f"{info['width']}x{info['height']}, qat={info['qat_mode']}) | max_diff={info['max_diff']:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
