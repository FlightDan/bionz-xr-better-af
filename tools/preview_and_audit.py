#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Standalone local visual preview (Windows/CPU/GPU) and post-compile NBG contract auditor.

Subcommands:
  preview   Render FP32 (and optional 8-bit TVX1 PTQ simulated) contact sheets on unannotated
            photos using pure PyTorch + NumPy + Pillow — NO TIM-VX / WSL2 required.
  audit-nb  Validate compiled slot_*.nb files against stock default.nab (VPMN/SRAM/pool/quant
            contract, SHA-256, and optional bin/nbg_runner vs FP32 parity check).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from fursuit_pose.export_quant import (
    _load_calib_images,
    build_pose_dag,
    is_v5_pose_checkpoint,
    load_checkpoint,
    simulate_tvx1_reference,
)
from fursuit_pose.schema import KEYPOINT_NAMES, PAF_LIMB_PAIRS, SLOT_SPECS
from tools.nab_tool import parse_nab, parse_vpmn_info, validate_replacement_contract
from wildlife_af.schema import WILDLIFE_SLOT_SPECS

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

KP_COLORS = {
    "nose": (255, 70, 70),
    "l_eye": (0, 255, 130),
    "r_eye": (0, 200, 255),
    "l_ear": (255, 225, 0),
    "r_ear": (255, 150, 0),
    "neck": (255, 0, 255),
}


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _list_images(image_dir: Path, limit: int) -> list[Path]:
    files = sorted(
        p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    return files[:limit] if limit > 0 else files


def _preprocess_pil(path: Path, in_w: int, in_h: int, color_order: str) -> tuple[Image.Image, np.ndarray]:
    """Return (resized RGB PIL image, CHW float32 array scaled to [0, 1])."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB").resize((in_w, in_h), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    if color_order == "BGR":
        arr = arr[:, :, ::-1].copy()
    chw = np.transpose(arr, (2, 0, 1))
    return im, chw


def _nms_peaks_3x3(hm: np.ndarray, in_w: int, in_h: int, thresh: float) -> tuple[np.ndarray, list[list[tuple[float, float, float]]]]:
    """Extract 3x3 local maxima per channel above `thresh`.

    Returns:
      primary: [19, 3] array of (x_px, y_px, conf) for the strongest peak per channel
      all_peaks: length-19 list of sorted (x_px, y_px, conf) tuples for multi-subject display
    """
    c_num, gh, gw = hm.shape
    sx, sy = in_w / gw, in_h / gh
    padded = np.pad(hm, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=-1e9)
    max_nb = np.full_like(hm, -1e9)
    for dy in range(3):
        for dx in range(3):
            max_nb = np.maximum(max_nb, padded[:, dy : dy + gh, dx : dx + gw])
    is_peak = (hm >= max_nb) & (hm >= thresh)

    primary = np.zeros((c_num, 3), dtype=np.float32)
    all_peaks: list[list[tuple[float, float, float]]] = []
    for c in range(c_num):
        ys, xs = np.nonzero(is_peak[c])
        pts = [
            ((float(ix) + 0.5) * sx, (float(iy) + 0.5) * sy, float(hm[c, iy, ix]))
            for iy, ix in zip(ys.tolist(), xs.tolist())
        ]
        pts.sort(key=lambda t: t[2], reverse=True)
        all_peaks.append(pts)
        if pts:
            primary[c, 0], primary[c, 1], primary[c, 2] = pts[0]
        else:
            iy, ix = np.unravel_index(int(np.argmax(hm[c])), (gh, gw))
            primary[c, 0] = (ix + 0.5) * sx
            primary[c, 1] = (iy + 0.5) * sy
            primary[c, 2] = float(hm[c, iy, ix])
    return primary, all_peaks


def _overlay_face_heatmap(base: Image.Image, hm: np.ndarray) -> Image.Image:
    """Blend max(hm[0..4]) (nose, eyes, ears) warm heatmap glow onto RGB image."""
    face_hm = np.clip(hm[0:5].max(axis=0), 0.0, 1.0)
    up = (
        np.asarray(
            Image.fromarray((face_hm * 255.0).astype(np.uint8)).resize(base.size, Image.BILINEAR),
            dtype=np.float32,
        )
        / 255.0
    )
    rgb = np.asarray(base, dtype=np.float32)
    alpha = np.clip((up - 0.05) * 0.72, 0.0, 0.58)[:, :, None]
    heat = np.zeros_like(rgb)
    heat[:, :, 0] = np.clip(up * 2.0, 0.0, 1.0) * 255.0
    heat[:, :, 1] = np.clip(up * 1.4 - 0.25, 0.0, 1.0) * 255.0
    heat[:, :, 2] = 20.0
    out = rgb * (1.0 - alpha) + heat * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _render_tile(
    base: Image.Image,
    hm: np.ndarray,
    primary: np.ndarray,
    all_peaks: list[list[tuple[float, float, float]]],
    *,
    peak_thresh: float,
    header: str,
    badge: str,
    badge_color: tuple[int, int, int] = (140, 245, 180),
) -> Image.Image:
    im = _overlay_face_heatmap(base, hm)
    d = ImageDraw.Draw(im)
    f_hdr = _load_font(12)
    f_bdg = _load_font(11)

    # Primary skeleton edges (only when both endpoints pass threshold)
    for a, b in PAF_LIMB_PAIRS:
        if primary[a, 2] >= peak_thresh and primary[b, 2] >= peak_thresh:
            lcol = (255, 240, 60) if (a < 5 or b < 5) else (100, 210, 255)
            d.line(
                [(float(primary[a, 0]), float(primary[a, 1])), (float(primary[b, 0]), float(primary[b, 1]))],
                fill=lcol,
                width=2,
            )

    # Secondary multi-subject NMS peaks (smaller outlined rings)
    for i, name in enumerate(KEYPOINT_NAMES):
        col = KP_COLORS.get(name, (235, 235, 235))
        for px, py, _cf in all_peaks[i][1:6]:
            r2 = 3 if name in KP_COLORS else 2
            d.ellipse([px - r2, py - r2, px + r2, py + r2], outline=col, width=2)

    # Primary peak markers
    for i, name in enumerate(KEYPOINT_NAMES):
        if primary[i, 2] < peak_thresh:
            continue
        x, y = float(primary[i, 0]), float(primary[i, 1])
        col = KP_COLORS.get(name, (235, 235, 235))
        rad = 4 if name in KP_COLORS else 3
        d.ellipse([x - rad, y - rad, x + rad, y + rad], fill=col, outline=(0, 0, 0), width=1)

    d.rectangle([0, 0, im.width, 19], fill=(15, 18, 24))
    d.text((6, 3), header[:56], fill=(245, 245, 245), font=f_hdr)
    d.rectangle([0, im.height - 19, im.width, im.height], fill=(15, 18, 24))
    d.text((6, im.height - 16), badge[:62], fill=badge_color, font=f_bdg)
    return im


def _make_contact_sheet(tiles: list[Image.Image], cols: int, pad: int = 6) -> Image.Image:
    cols = max(1, min(cols, len(tiles)))
    rows = (len(tiles) + cols - 1) // cols
    tw = max(t.width for t in tiles)
    th = max(t.height for t in tiles)
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad), (18, 20, 26))
    for idx, t in enumerate(tiles):
        r, c = divmod(idx, cols)
        sheet.paste(t, (pad + c * (tw + pad), pad + r * (th + pad)))
    return sheet


def _load_pose_model_any(ckpt_path: Path, device: str) -> tuple[Any, str]:
    """Load either a v5.0 (`FurNetPoseV5`) or legacy v3/v4 (`FursuitPoseNet`) checkpoint."""
    import torch

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if is_v5_pose_checkpoint(raw):
        from fursuit_pose.model_v5 import load_v5_checkpoint

        model, _ = load_v5_checkpoint(ckpt_path, map_location="cpu")
        return model.to(device).eval(), "v5"
    model = load_checkpoint(ckpt_path).to(device).eval()
    arch = "v4" if (model.use_repvgg or model.use_fpn) else "v3"
    return model, arch


def cmd_preview(args: argparse.Namespace) -> int:
    import torch

    spec = SLOT_SPECS[args.slot]
    ckpt_path = Path(args.ckpt).expanduser().resolve()
    image_dir = Path(args.image_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    files = _list_images(image_dir, args.max_images)
    if not files:
        raise SystemExit(f"No images found in {image_dir}")

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    model, arch_label = _load_pose_model_any(ckpt_path, device)

    dag = None
    is_v5 = arch_label == "v5"
    if args.ptq_sim:
        calib_dir = Path(args.calib_dir).expanduser().resolve() if args.calib_dir else image_dir
        calib_batches = _load_calib_images(calib_dir, spec, limit=args.calib_count)
        if not calib_batches:
            raise SystemExit(f"No calibration images found in {calib_dir} for --ptq-sim")
        model_cpu, _ = _load_pose_model_any(ckpt_path, "cpu")
        if is_v5:
            from fursuit_pose.export_v5 import build_pose_v5_dag

            dag, _ = build_pose_v5_dag(model_cpu, spec, calib_batches)
        else:
            dag, _ = build_pose_dag(model_cpu, spec, calib_batches)

    fp32_tiles: list[Image.Image] = []
    ptq_tiles: list[Image.Image] = []
    metrics_rows: list[dict[str, Any]] = []

    with torch.no_grad():
        for img_path in files:
            pil_im, chw = _preprocess_pil(img_path, spec.in_w, spec.in_h, spec.color_order)
            inp_t = torch.from_numpy(chw[None, ...]).to(device)
            paf_f, hm_f = model(inp_t)
            paf_np = paf_f[0].detach().cpu().numpy()
            hm_np = hm_f[0].detach().cpu().numpy()
            prim, all_pts = _nms_peaks_3x3(hm_np, spec.in_w, spec.in_h, args.peak_thresh)

            nose_c = float(hm_np[0].max())
            eye_c = float(max(hm_np[1].max(), hm_np[2].max()))
            ear_c = float(max(hm_np[3].max(), hm_np[4].max()))
            n_heads = len(all_pts[0])
            row: dict[str, Any] = {
                "file": img_path.name,
                "nose_max": round(nose_c, 4),
                "eye_max": round(eye_c, 4),
                "ear_max": round(ear_c, 4),
                "nose_peaks_ge_thresh": n_heads,
            }
            badge = f"N:{nose_c:.2f} E:{eye_c:.2f} Ear:{ear_c:.2f} h:{n_heads}"

            if dag is not None:
                inp_u8 = np.clip(np.rint(chw[None, ...] * 255.0), 0, 255).astype(np.uint8)
                if is_v5:
                    from wildlife_af.export_quant import simulate_tvx1_wildlife_reference

                    paf_q, hm_q = simulate_tvx1_wildlife_reference(dag, [inp_u8], device="cpu")
                else:
                    paf_q, hm_q = simulate_tvx1_reference(dag, [inp_u8])
                paf_dq = (paf_q[0].astype(np.float32) - spec.paf_zp) * spec.paf_scale
                hm_dq = (hm_q[0].astype(np.float32) - spec.hm_zp) * spec.hm_scale
                hm_mae = float(np.mean(np.abs(hm_np - hm_dq)))
                paf_mae = float(np.mean(np.abs(paf_np - paf_dq)))
                row["ptq_hm_mae"] = round(hm_mae, 5)
                row["ptq_paf_mae"] = round(paf_mae, 5)
                badge = f"N:{nose_c:.2f} E:{eye_c:.2f} PTQ:{hm_mae:.4f}"

                p_prim, p_all = _nms_peaks_3x3(hm_dq, spec.in_w, spec.in_h, args.peak_thresh)
                pn, pe = float(hm_dq[0].max()), float(max(hm_dq[1].max(), hm_dq[2].max()))
                ptq_tiles.append(
                    _render_tile(
                        pil_im, hm_dq, p_prim, p_all,
                        peak_thresh=args.peak_thresh,
                        header=f"[PTQ8] {img_path.name}",
                        badge=f"N:{pn:.2f} E:{pe:.2f} hmMAE:{hm_mae:.4f}",
                        badge_color=(255, 220, 120),
                    )
                )

            fp32_tiles.append(
                _render_tile(
                    pil_im, hm_np, prim, all_pts,
                    peak_thresh=args.peak_thresh,
                    header=f"[FP32] {img_path.name}",
                    badge=badge,
                )
            )
            metrics_rows.append(row)

    sheet_path = out_dir / "preview_sheet.png"
    _make_contact_sheet(fp32_tiles, args.cols).save(sheet_path)
    if ptq_tiles:
        ptq_sheet_path = out_dir / "preview_ptq_sheet.png"
        _make_contact_sheet(ptq_tiles, args.cols).save(ptq_sheet_path)
    else:
        ptq_sheet_path = None

    summary: dict[str, Any] = {
        "ckpt": str(ckpt_path),
        "arch": arch_label,
        "repvgg": bool(getattr(model, "use_repvgg", arch_label == "v5")),
        "fpn": bool(getattr(model, "use_fpn", arch_label == "v5")),
        "p5": bool(getattr(model, "use_p5", arch_label == "v5")),
        "qat_mode": bool(getattr(model, "qat_mode", False)),
        "slot": args.slot,
        "resolution": f"{spec.in_w}x{spec.in_h}",
        "peak_thresh": args.peak_thresh,
        "ptq_sim": bool(args.ptq_sim),
        "n_images": len(metrics_rows),
        "mean_nose_max": round(float(np.mean([r["nose_max"] for r in metrics_rows])), 4),
        "mean_eye_max": round(float(np.mean([r["eye_max"] for r in metrics_rows])), 4),
    }
    if args.ptq_sim:
        summary["mean_ptq_hm_mae"] = round(float(np.mean([r["ptq_hm_mae"] for r in metrics_rows])), 5)
        summary["mean_ptq_paf_mae"] = round(float(np.mean([r["ptq_paf_mae"] for r in metrics_rows])), 5)

    metrics_path = out_dir / "preview_metrics.json"
    metrics_path.write_text(json.dumps({"summary": summary, "images": metrics_rows}, indent=2), encoding="utf-8")

    print(
        f"[preview] arch={summary['arch']} slot=#{args.slot} ({spec.in_w}x{spec.in_h}) | "
        f"n={len(metrics_rows)} | mean nose={summary['mean_nose_max']:.3f} eye={summary['mean_eye_max']:.3f}"
        + (f" | PTQ hm_MAE={summary['mean_ptq_hm_mae']:.5f}" if args.ptq_sim else "")
    )
    print(f"[preview] Saved: {sheet_path}" + (f", {ptq_sheet_path}" if ptq_sheet_path else "") + f", {metrics_path}")
    return 0


def _parse_slot_arg(spec_str: str) -> tuple[int, Path]:
    if "=" not in spec_str:
        raise argparse.ArgumentTypeError(f"Expected ID=/path/to/slot_XX.nb, got {spec_str!r}")
    sid_s, path_s = spec_str.split("=", 1)
    try:
        sid = int(sid_s.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid slot ID in {spec_str!r}") from exc
    return sid, Path(path_s.strip()).expanduser().resolve()


def _fmt_io(t: dict[str, Any]) -> str:
    return f"{t['dims_whcn']} {t['data_format_name']} s={t['scale']:.6f} zp={t['zero_point']}"


STOCK_SLOT_BASELINES: dict[int, tuple[int, int]] = {
    1: (1254528, 0x58D80),
    7: (1808960, 0x0),
    8: (3978368, 0x0),
    12: (1302912, 0x3DF40),
    13: (1294336, 0x3DF40),
}

_DTYPE_TO_CODE = {"FP32": 0, "FP16": 1, "UINT8": 2, "INT8": 3}
_QFORMAT_TO_CODE = {"NONE": 0, "DFP": 1, "AFFINE_ASYMM": 2}


def _synthetic_stock_entry(sid: int) -> dict[str, Any]:
    if sid in WILDLIFE_SLOT_SPECS:
        wspec = WILDLIFE_SLOT_SPECS[sid]
        vpmn_size, pool_size = STOCK_SLOT_BASELINES[sid]

        def _tc_to_dict(tc: Any) -> dict[str, Any]:
            return {
                "name": tc.name,
                "dims_whcn": list(tc.dims_whcn),
                "data_format": _DTYPE_TO_CODE.get(tc.data_format, 2),
                "data_format_name": tc.data_format,
                "quan_format": _QFORMAT_TO_CODE.get(tc.quan_format, 2),
                "quan_format_name": tc.quan_format,
                "scale": tc.scale,
                "zero_point": tc.zp,
                "bytes": tc.num_bytes,
            }

        st_info = {
            "hw_target": 0xD4,
            "core_count": 1,
            "input_count": 1,
            "output_count": len(wspec.out_tensors),
            "pool_size": pool_size,
            "inputs": [_tc_to_dict(wspec.in_tensor)],
            "outputs": [_tc_to_dict(t) for t in wspec.out_tensors],
        }
        return {"model_id": sid, "vpmn_size": vpmn_size, "vpmn": st_info}

    spec = SLOT_SPECS[sid]
    vpmn_size, pool_size = STOCK_SLOT_BASELINES[sid]
    gh, gw = spec.in_h // 8, spec.in_w // 8
    st_info = {
        "hw_target": 0xD4,
        "core_count": 1,
        "input_count": 1,
        "output_count": 2,
        "pool_size": pool_size,
        "inputs": [
            {
                "name": spec.in_name,
                "dims_whcn": [spec.in_w, spec.in_h, 3, 1],
                "data_format": 2,
                "data_format_name": "UINT8",
                "quan_format": 2,
                "quan_format_name": "AFFINE_ASYMM",
                "scale": spec.in_scale,
                "zero_point": spec.in_zp,
                "bytes": spec.in_w * spec.in_h * 3,
            }
        ],
        "outputs": [
            {
                "name": spec.paf_name,
                "dims_whcn": [gw, gh, 40, 1],
                "data_format": 2,
                "data_format_name": "UINT8",
                "quan_format": 2,
                "quan_format_name": "AFFINE_ASYMM",
                "scale": spec.paf_scale,
                "zero_point": spec.paf_zp,
                "bytes": gw * gh * 40,
            },
            {
                "name": spec.hm_name,
                "dims_whcn": [gw, gh, 19, 1],
                "data_format": 2,
                "data_format_name": "UINT8",
                "quan_format": 2,
                "quan_format_name": "AFFINE_ASYMM",
                "scale": spec.hm_scale,
                "zero_point": spec.hm_zp,
                "bytes": gw * gh * 19,
            },
        ],
    }
    return {"model_id": sid, "vpmn_size": vpmn_size, "vpmn": st_info}


def cmd_audit_nb(args: argparse.Namespace) -> int:
    import os

    stock_nab_str = "schema.py::{SLOT_SPECS,WILDLIFE_SLOT_SPECS}"
    if args.stock_nab:
        stock_nab = Path(args.stock_nab).expanduser().resolve()
        stock_nab_str = str(stock_nab)
        parsed = parse_nab(stock_nab.read_bytes())
        stock_by_id = {e["model_id"]: e for e in parsed["entries"]}
    else:
        stock_by_id = {
            sid: _synthetic_stock_entry(sid)
            for sid in (*sorted(SLOT_SPECS), *sorted(WILDLIFE_SLOT_SPECS))
        }

    slot_items: list[tuple[int, Path]] = args.slot
    nbg_runner = REPO_ROOT / "bin" / "nbg_runner"
    run_parity = bool(args.image_dir and (nbg_runner.is_file() or os.name == "nt"))
    if args.image_dir and not run_parity:
        print("[audit-nb] NOTE: bin/nbg_runner not built; skipping emulator parity run.")

    model = None
    if args.ckpt and run_parity:
        model, _ = _load_pose_model_any(Path(args.ckpt).expanduser().resolve(), "cpu")

    parity_imgs = _list_images(Path(args.image_dir).expanduser().resolve(), args.parity_count) if run_parity else []

    print(
        f"{'Slot':>4} {'Status':<6} {'VPMN':<5} {'Size(B)':>9} {'dSize':>9} "
        f"{'hw':>4} {'c':>2} {'AXI':>8} {'VIP':>8} {'Pool':>10} {'StockPool':>10} {'L/O':>7} {'OCB':>4} {'SHA256[:12]':<12}"
    )
    print("-" * 121)

    audit_rows: list[dict[str, Any]] = []
    any_fail = False
    for sid, nb_path in slot_items:
        if sid not in stock_by_id:
            print(f"{sid:>4} {'FAIL':<6} unknown slot id in stock default.nab")
            any_fail = True
            audit_rows.append({"slot": sid, "path": str(nb_path), "status": "FAIL", "error": "Unknown slot id"})
            continue
        if not nb_path.is_file():
            print(f"{sid:>4} {'FAIL':<6} missing file: {nb_path}")
            any_fail = True
            audit_rows.append({"slot": sid, "path": str(nb_path), "status": "FAIL", "error": "Missing file"})
            continue

        raw = nb_path.read_bytes()
        sha = _sha256_file(nb_path)
        st_entry = stock_by_id[sid]
        st_info = st_entry["vpmn"]
        ca_info = parse_vpmn_info(raw)

        err_msg = ""
        try:
            validate_replacement_contract(sid, st_info, ca_info)
            status = "PASS"
        except Exception as exc:
            status = "FAIL"
            err_msg = str(exc)
            any_fail = True

        advisory = ""
        if ca_info["pool_size"] > st_info["pool_size"]:
            advisory = (
                f"pool_size {ca_info['pool_size']:#x} ({ca_info['pool_size']/1024/1024:.2f} MiB) > "
                f"stock {st_info['pool_size']:#x} ({st_info['pool_size']/1024:.1f} KiB)"
            )
            if sid == 1:
                advisory += "; retrain with --backbone-channels 32,40,96,96 for pool=0x0"

        dsize = len(raw) - st_entry["vpmn_size"]
        print(
            f"{sid:>4} {status:<6} {ca_info['version_str']:<5} {len(raw):>9} {dsize:>+9} "
            f"{ca_info['hw_target']:#4x} {ca_info['core_count']:>2} "
            f"{ca_info['axi_sram_size']:#8x} {ca_info['vip_sram_size']:#8x} "
            f"{ca_info['pool_size']:#10x} {st_info['pool_size']:#10x} "
            f"{ca_info['layer_count']}/{ca_info['op_count']:<4} {ca_info['ocb_remap_op_clobbers']:>4} {sha[:12]:<12}"
        )
        print(f"     IN : {_fmt_io(ca_info['inputs'][0])}")
        for oi, ot in enumerate(ca_info["outputs"]):
            print(f"     OUT[{oi}]: {_fmt_io(ot)}")
        if err_msg:
            print(f"     ERROR: {err_msg}")
        if advisory:
            print(f"     ADVISORY: {advisory}")

        row: dict[str, Any] = {
            "slot": sid,
            "path": str(nb_path),
            "status": status,
            "error": err_msg or None,
            "advisory": advisory or None,
            "size_bytes": len(raw),
            "stock_size_bytes": st_entry["vpmn_size"],
            "delta_bytes": dsize,
            "sha256": sha,
            "vpmn_version": ca_info["version_str"],
            "hw_target": hex(ca_info["hw_target"]),
            "core_count": ca_info["core_count"],
            "axi_sram_size": hex(ca_info["axi_sram_size"]),
            "vip_sram_size": hex(ca_info["vip_sram_size"]),
            "pool_size": hex(ca_info["pool_size"]),
            "stock_pool_size": hex(st_info["pool_size"]),
            "layer_count": ca_info["layer_count"],
            "op_count": ca_info["op_count"],
            "ocb_remap_op_clobbers": ca_info["ocb_remap_op_clobbers"],
            "inputs": ca_info["inputs"],
            "outputs": ca_info["outputs"],
        }

        if run_parity and sid in SLOT_SPECS and parity_imgs:
            import torch
            from fursuit_pose.timvx_bridge import run_nbg_raw

            spec = SLOT_SPECS[sid]
            gh, gw = spec.in_h // 8, spec.in_w // 8
            hm_maes, paf_maes = [], []
            try:
                for p_img in parity_imgs:
                    _im, chw = _preprocess_pil(p_img, spec.in_w, spec.in_h, spec.color_order)
                    inp_u8 = np.clip(np.rint(chw[None, ...] * 255.0), 0, 255).astype(np.uint8)
                    paf_u8, hm_u8 = run_nbg_raw(nb_path, [inp_u8], [(1, 40, gh, gw), (1, 19, gh, gw)])
                    if model is not None:
                        with torch.no_grad():
                            fp_paf, fp_hm = model(torch.from_numpy(chw[None, ...]))
                        dq_paf = (paf_u8[0].astype(np.float32) - spec.paf_zp) * spec.paf_scale
                        dq_hm = (hm_u8[0].astype(np.float32) - spec.hm_zp) * spec.hm_scale
                        paf_maes.append(float(np.mean(np.abs(fp_paf[0].numpy() - dq_paf))))
                        hm_maes.append(float(np.mean(np.abs(fp_hm[0].numpy() - dq_hm))))
            except FileNotFoundError as exc:
                print(f"     PARITY: skipped ({exc})")
                parity_imgs = []
            if hm_maes:
                row["parity_images"] = len(hm_maes)
                row["parity_fp32_hm_mae"] = round(float(np.mean(hm_maes)), 5)
                row["parity_fp32_paf_mae"] = round(float(np.mean(paf_maes)), 5)
                print(
                    f"     PARITY ({len(hm_maes)} imgs): "
                    f"nbg_runner vs FP32 hm_MAE={row['parity_fp32_hm_mae']:.5f} paf_MAE={row['parity_fp32_paf_mae']:.5f}"
                )
            else:
                row["parity_images"] = len(parity_imgs)
                print(f"     PARITY: executed {len(parity_imgs)} image(s) cleanly on nbg_runner")

        audit_rows.append(row)

    if args.out_json:
        out_j = Path(args.out_json).expanduser().resolve()
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps({"stock_nab": stock_nab_str, "slots": audit_rows}, indent=2), encoding="utf-8")
        print(f"[audit-nb] Wrote JSON report: {out_j}")

    if any_fail:
        print("[audit-nb] RESULT: FAIL (contract violation detected)")
        return 1
    print("[audit-nb] RESULT: ALL SLOTS PASSED STRICT CONTRACT")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prev = sub.add_parser("preview", help="Fast FP32 + optional 8-bit PTQ visual preview (no TIM-VX needed)")
    p_prev.add_argument("--ckpt", required=True, help="Trained v3, v4, or v5.0 .pt pose checkpoint")
    p_prev.add_argument("--image-dir", required=True, help="Directory of unannotated test images")
    p_prev.add_argument("--out-dir", required=True, help="Output directory for preview_sheet.png & JSON")
    p_prev.add_argument("--slot", type=int, default=12, choices=sorted(SLOT_SPECS))
    p_prev.add_argument("--max-images", type=int, default=16)
    p_prev.add_argument("--cols", type=int, default=4)
    p_prev.add_argument("--peak-thresh", type=float, default=0.15)
    p_prev.add_argument("--ptq-sim", action="store_true", help="Also simulate 8-bit TVX1 PTQ inference")
    p_prev.add_argument("--calib-dir", help="Calibration images for --ptq-sim (defaults to --image-dir)")
    p_prev.add_argument("--calib-count", type=int, default=16)
    p_prev.add_argument("--device", default="auto", help="auto, cuda, cuda:0, or cpu")
    p_prev.set_defaults(func=cmd_preview)

    p_aud = sub.add_parser("audit-nb", help="Strict VPMN/SRAM/pool/quant audit against stock default.nab")
    p_aud.add_argument("--stock-nab", required=False, help="Optional path to stock α7CR Ver. 2.01 default.nab (defaults to schema.py pose & wildlife contracts)")
    p_aud.add_argument("--slot", type=_parse_slot_arg, action="append", required=True, help="ID=/path/to/slot_XX.nb")
    p_aud.add_argument("--ckpt", help="Optional .pt checkpoint for FP32 vs nbg_runner parity")
    p_aud.add_argument("--image-dir", help="Optional test image dir for nbg_runner parity")
    p_aud.add_argument("--parity-count", type=int, default=4)
    p_aud.add_argument("--out-json", help="Optional JSON output report path")
    p_aud.set_defaults(func=cmd_audit_nb)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
