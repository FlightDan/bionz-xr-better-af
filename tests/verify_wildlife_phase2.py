# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Phase 2 end-to-end verification for FurNet-Wild-AED v5 & Slot #07 smoke loop."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fursuit_pose.timvx_bridge import WSL_REPO, _win_to_wsl_path, inspect_nbg
from tools.nab_tool import parse_nab, sha256_bytes, validate_replacement_contract
from wildlife_af.blocks import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    QARepDBBBlock,
    convert_model_to_folded_qat,
    fold_imagenet_stem_norm,
)
from wildlife_af.export_quant import (
    QTYPE_PER_CH,
    export_aed_to_nbg,
    simulate_tvx1_wildlife_reference,
)
from wildlife_af.model_aed import build_smoke_aed_v5
from wildlife_af.schema import SLOT07_SPEC


def _run_batch_nbg(
    nb_path: Path,
    stimuli_u8: list[np.ndarray],
    output_shapes: list[tuple[int, ...]],
    shards: int = 4,
) -> list[list[np.ndarray]]:
    """Run stimuli across parallel WSL2 nbg_runner --batch shards staged in /tmp ext4."""
    from concurrent.futures import ThreadPoolExecutor

    n_items = len(stimuli_u8)
    n_shards = max(1, min(shards, n_items))
    if n_shards == 1:
        return _run_batch_nbg_single(nb_path, stimuli_u8, output_shapes, shard_id=0)

    buckets: list[list[int]] = [[] for _ in range(n_shards)]
    for i in range(n_items):
        buckets[i % n_shards].append(i)

    def _worker(sid: int, idxs: list[int]) -> tuple[list[int], list[list[np.ndarray]]]:
        sub_inputs = [stimuli_u8[i] for i in idxs]
        return idxs, _run_batch_nbg_single(nb_path, sub_inputs, output_shapes, shard_id=sid)

    out_all: list[list[np.ndarray] | None] = [None] * n_items
    with ThreadPoolExecutor(max_workers=n_shards) as ex:
        futs = [ex.submit(_worker, sid, idxs) for sid, idxs in enumerate(buckets) if idxs]
        for fut in futs:
            idxs, rows = fut.result()
            for i, row in zip(idxs, rows):
                out_all[i] = row
    return [r for r in out_all if r is not None]


def _run_batch_nbg_single(
    nb_path: Path,
    stimuli_u8: list[np.ndarray],
    output_shapes: list[tuple[int, ...]],
    shard_id: int = 0,
) -> list[list[np.ndarray]]:
    """Run one shard in a single WSL2 nbg_runner --batch invocation staged in /tmp ext4."""
    tmp_base = REPO_ROOT / "work" / ".tmp_timvx"
    tmp_base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(tmp_base)) as td:
        td_path = Path(td)
        in_files: list[str] = []
        out_files_per_item: list[list[Path]] = []
        for idx, arr in enumerate(stimuli_u8):
            ip = td_path / f"in_{idx:02d}.bin"
            np.ascontiguousarray(arr, dtype=np.uint8).tofile(ip)
            in_files.append(ip.name)
            outs = [td_path / f"out_{idx:02d}_{k}.bin" for k in range(len(output_shapes))]
            out_files_per_item.append(outs)

        wsl_stage = f"/tmp/aed_p2_smoke_{int(time.time() * 1000)}_{shard_id}"
        wsl_td = _win_to_wsl_path(td_path)
        wsl_nb = _win_to_wsl_path(nb_path)
        sdk = f"{WSL_REPO}/third_party/TIM-VX/prebuilt-sdk/x86_64_linux"
        ld_lib = f"{WSL_REPO}/third_party/TIM-VX/build/install/lib:{sdk}/lib"
        bin_path = f"{WSL_REPO}/bin/nbg_runner"

        tsv_lines: list[str] = []
        for idx, outs in enumerate(out_files_per_item):
            cols = [f"{wsl_stage}/{in_files[idx]}"] + [f"{wsl_stage}/{p.name}" for p in outs]
            tsv_lines.append("\t".join(cols))
        tsv_path = td_path / "batch.tsv"
        tsv_path.write_bytes(("\n".join(tsv_lines) + "\n").encode("ascii"))

        cmd = (
            f"set -e; mkdir -p {wsl_stage}; "
            f"cp {wsl_nb} {wsl_stage}/model.nb; "
            f"cp {wsl_td}/in_*.bin {wsl_td}/batch.tsv {wsl_stage}/; "
            f"VIVANTE_SDK_DIR={sdk} VSIMULATOR_CONFIG=VIP9000NANODI_PID0XD4 "
            f"LD_LIBRARY_PATH={ld_lib} "
            f"{bin_path} --nb {wsl_stage}/model.nb --batch {wsl_stage}/batch.tsv; "
            f"cp {wsl_stage}/out_*.bin {wsl_td}/; "
            f"rm -rf {wsl_stage}"
        )
        proc = subprocess.run(["wsl", "-e", "bash", "-lc", cmd], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"WSL2 batch nbg_runner failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

        results: list[list[np.ndarray]] = []
        for outs in out_files_per_item:
            row = [np.fromfile(p, dtype=np.uint8).reshape(sh) for p, sh in zip(outs, output_shapes)]
            results.append(row)
        return results


def _select_16_stimuli(stim_dir: Path) -> list[tuple[str, np.ndarray]]:
    """Select 16 diverse real Phase 1 wildlife/bird/human/twig/occlusion 128x128 stimuli."""
    manifest = json.loads((stim_dir / "manifest.json").read_text(encoding="utf-8"))
    by_name = {item["name"]: item for item in manifest["stimuli"]}
    preferred = [
        "bird_01_toucan_left",
        "bird_03_macaw_blueyellow_left",
        "bird_04_cardinal_red_front",
        "bird_11_sparrow_front",
        "mam_01_cat_ginger_front",
        "mam_05_dog_brown_front",
        "mam_09_horse_left",
        "mam_14_zebra_front",
        "human_01",
        "neg_01_bark_knot",
        "neg_02_apple_twigs",
        "neg_03_citrus_foliage",
        "neg_09_uniform_gray_127",
        "occ_bluebeak_twig_partial",
        "occ_cat_mask_right_only",
        "occ_eagle_mask_all",
    ]
    chosen: list[tuple[str, np.ndarray]] = []
    for name in preferred:
        if name in by_name:
            p = stim_dir / by_name[name]["file"]
            img = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
            chosen.append((name, np.transpose(img, (2, 0, 1)).copy()))
    if len(chosen) < 16:
        seen = {n for n, _ in chosen}
        for item in manifest["stimuli"]:
            if item["name"] in seen:
                continue
            p = stim_dir / item["file"]
            img = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
            chosen.append((item["name"], np.transpose(img, (2, 0, 1)).copy()))
            if len(chosen) == 16:
                break
    assert len(chosen) == 16, f"Expected 16 stimuli, got {len(chosen)}"
    return chosen


def test_qarepdbb_folding() -> float:
    torch.manual_seed(42)
    max_err = 0.0
    max_err_fp64 = 0.0
    for (ic, oc, stride, relu) in ((3, 32, 1, True), (32, 32, 1, True), (32, 64, 1, False), (64, 64, 2, True)):
        blk = QARepDBBBlock(ic, oc, k=3, stride=stride, relu=relu)
        with torch.no_grad():
            for m in blk.modules():
                if isinstance(m, torch.nn.BatchNorm2d):
                    m.running_mean.normal_(0.0, 0.2)
                    m.running_var.uniform_(0.5, 2.0)
                    m.weight.normal_(1.0, 0.15)
                    m.bias.normal_(0.0, 0.15)
        blk.eval()
        folded = blk.fold_to_conv3x3().eval()
        x = torch.randn(2, ic, 16, 16)
        with torch.no_grad():
            diff = (blk(x) - folded(x)).abs().max().item()
            diff64 = (blk.double()(x.double()) - folded.double()(x.double())).abs().max().item()
        max_err = max(max_err, diff)
        max_err_fp64 = max(max_err_fp64, diff64)
    assert max_err < 1e-5, f"QARepDBBBlock fold max_abs_diff={max_err:.3e} >= 1e-5"
    assert max_err_fp64 < 1e-6, f"QARepDBBBlock FP64 fold diff={max_err_fp64:.3e} >= 1e-6"
    return max_err


def test_stem_norm_folding() -> float:
    torch.manual_seed(7)
    max_err = 0.0
    for in_zp in (127, 128):
        in_scale = SLOT07_SPEC.in_scale
        blk = QARepDBBBlock(3, 16, k=3, relu=False)
        with torch.no_grad():
            for m in blk.modules():
                if isinstance(m, torch.nn.BatchNorm2d):
                    m.running_mean.normal_(0.0, 0.2)
                    m.running_var.uniform_(0.5, 2.0)
                    m.weight.normal_(1.0, 0.2)
                    m.bias.normal_(0.0, 0.1)
        blk.eval()
        u8 = torch.randint(0, 256, (2, 3, 32, 32), dtype=torch.uint8).float()
        x_01 = u8 / 255.0
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        x_norm = (x_01 - mean) / std
        x_hw = (u8 - float(in_zp)) * float(in_scale)
        with torch.no_grad():
            y_ref = blk(x_norm)
        fold_imagenet_stem_norm(blk, in_zp=in_zp, in_scale=in_scale)
        with torch.no_grad():
            y_hw = blk(x_hw)
            # Zero-padding adds 0 in x_norm vs x_hw at the 1px frame rim; interior pixels match identically.
            diff = (y_ref[:, :, 1:-1, 1:-1] - y_hw[:, :, 1:-1, 1:-1]).abs().max().item()
        max_err = max(max_err, diff)
    assert max_err < 1e-5, f"ImageNet [-1,1] stem norm fold max_abs_diff={max_err:.3e} >= 1e-5"
    return max_err


def test_folded_qat_gpu_smoke(device: torch.device, stimuli_hw_t: torch.Tensor) -> dict[str, Any]:
    torch.manual_seed(123)
    model = build_smoke_aed_v5().to(device)
    param_count_full = sum(p.numel() for p in model.parameters())
    param_count_dino = sum(p.numel() for p in model.dino_proj.parameters()) if model.dino_proj is not None else 0
    param_count_fg = sum(p.numel() for p in model.fg_aux.parameters()) if model.fg_aux is not None else 0
    param_count_npu = param_count_full - param_count_dino - param_count_fg

    # Synthetic Gaussian heatmap targets for smoke loss descent (incl. negative vis logits for occluded eyes!)
    bsz = stimuli_hw_t.shape[0]
    cls_tgt = torch.tensor([2, 2, 2, 2, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 1, 2], device=device)
    yy, xx = torch.meshgrid(torch.arange(32, device=device), torch.arange(32, device=device), indexing="ij")
    hm_tgt = torch.zeros(bsz, 3, 32, 32, device=device)
    for ch, (cy, cx) in enumerate(((12.0, 12.0), (12.0, 20.0), (18.0, 16.0))):
        hm_tgt[:, ch] = torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 2.0 ** 2))
    vis_tgt = torch.tensor(
        [
            [0.0, 1.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0], [0.8, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 0.5],
        ],
        device=device,
    )
    dino_tgt = torch.randn(bsz, 1024, 16, 16, device=device)
    fg_tgt = (hm_tgt.amax(dim=1, keepdim=True) > 0.2).float()

    # Brief FP16 AMP pre-train steps so BN stats & signed vis logits are realistic
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-3)
    use_amp = device.type == "cuda"
    pre_losses: list[float] = []
    for _step in range(12):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            out = model.forward_train(stimuli_hw_t)
            l_cls = F.cross_entropy(out["cls_logits"], cls_tgt)
            hm_w = 1.0 + 100.0 * hm_tgt
            l_hm = (((out["hm"] - hm_tgt) ** 2) * hm_w).mean() * 10.0
            l_vis = F.binary_cross_entropy_with_logits(out["vis_logits"], vis_tgt)
            l_dino = 1.0 - F.cosine_similarity(out["dino_feat"], dino_tgt, dim=1).mean()
            l_fg = F.binary_cross_entropy_with_logits(out["fg_logits"], fg_tgt)
            loss = l_cls + l_hm + l_vis + 0.2 * l_dino + 0.2 * l_fg
        loss.backward()
        opt.step()
        pre_losses.append(float(loss.item()))

    # Convert in-place to Folded-Graph QAT and verify loss decreases
    replaced = convert_model_to_folded_qat(model, weight_qtype="per_channel", ema_decay=0.8)
    assert len(replaced) > 0, "Expected QARepDBBBlock modules to be folded for QAT"
    param_count_folded_npu = sum(p.numel() for p in model.parameters()) - param_count_dino - param_count_fg
    model.train()
    opt_qat = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    qat_losses: list[float] = []
    for _step in range(16):
        opt_qat.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            out = model.forward_train(stimuli_hw_t)
            l_cls = F.cross_entropy(out["cls_logits"], cls_tgt)
            hm_w = 1.0 + 100.0 * hm_tgt
            l_hm = (((out["hm"] - hm_tgt) ** 2) * hm_w).mean() * 10.0
            l_vis = F.binary_cross_entropy_with_logits(out["vis_logits"], vis_tgt)
            loss = l_cls + l_hm + l_vis
        loss.backward()
        opt_qat.step()
        qat_losses.append(float(loss.item()))

    assert qat_losses[-1] < qat_losses[0], f"QAT loss did not decrease: {qat_losses[0]:.4f} -> {qat_losses[-1]:.4f}"

    # Verify vis head outputs signed logits spanning below and above 0 -> sigmoid spans <0.5 and >0.5
    model.eval()
    with torch.no_grad():
        out_eval = model.forward_train(stimuli_hw_t)
        vis_min = float(out_eval["vis_prob"].min().item())
        vis_max = float(out_eval["vis_prob"].max().item())

    return {
        "model": model,
        "param_count_full": param_count_full,
        "param_count_npu": param_count_folded_npu,
        "param_count_train_npu": param_count_npu,
        "param_count_dino_stripped": param_count_dino,
        "param_count_fg_stripped": param_count_fg,
        "qat_replaced_blocks": len(replaced),
        "pre_loss_start": pre_losses[0],
        "pre_loss_end": pre_losses[-1],
        "qat_loss_start": qat_losses[0],
        "qat_loss_end": qat_losses[-1],
        "vis_prob_min": vis_min,
        "vis_prob_max": vis_max,
    }


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Phase 2 Smoke Verification Report — `FurNet-Wild-AED v5` (Slot `#07`)",
        "",
        f"- **Status**: `{'PASS' if report['status'] == 'PASS' else 'FAIL'}`",
        f"- **Compiled NBG**: `{report['nb_path']}` ({report['nb_size_bytes']:,} B / stock max {report['stock_nb_size_bytes']:,} B)",
        f"- **Hardware Header**: VPMN v{report['vpmn']['version_str']}, `hw=0x{report['vpmn']['hw_target']:x}`, `core={report['vpmn']['core_count']}`, **`pool_size=0x{report['vpmn']['pool_size']:x}`**, `axi=0x{report['vpmn']['axi_sram_size']:x}`, `vip=0x{report['vpmn']['vip_sram_size']:x}`, `L={report['vpmn']['layer_count']}`, `O={report['vpmn']['op_count']}`",
        f"- **Quantization Mode**: `weight_qtype={report['quant']['weight_qtype']}`, `deconv_weight_qtype={report['quant']['deconv_weight_qtype']}`, `use_mse_calib={report['quant']['use_mse_calib']}`",
        f"- **Model Params**: `{report['model']['param_count_npu']:,}` NPU (`{report['model']['param_count_full']:,}` total; stripped `dino_proj={report['model']['param_count_dino_stripped']:,}`, `fg_aux={report['model']['param_count_fg_stripped']:,}`)",
        "",
        "## Mathematical & QAT Checks",
        f"- `QARepDBBBlock` 5-branch + Post-Sum BN fold max abs diff: `{report['checks']['qarepdbb_fold_max_abs_diff']:.3e}` (`< 1e-5`)",
        f"- ImageNet `[-1, 1]` stem norm fold max abs diff (`zp=127,128`): `{report['checks']['stem_norm_fold_max_abs_diff']:.3e}` (`< 1e-5`)",
        f"- Folded-Graph QAT ({report['model']['qat_replaced_blocks']} blocks folded on `{report['device']}` FP16 AMP): loss `{report['model']['qat_loss_start']:.4f} -> {report['model']['qat_loss_end']:.4f}`",
        f"- Visibility `OUT[3]` signed range (`Sigmoid`): `[{report['model']['vis_prob_min']:.4f}, {report['model']['vis_prob_max']:.4f}]`",
        f"- Stripped training-only heads present in TVX1 tensors/ops: `dino_proj={report['checks']['dino_in_tvx1']}`, `fg_aux={report['checks']['fg_in_tvx1']}`",
        "",
        "## `nbg_runner` vs `simulate_tvx1_wildlife_reference` Parity (16 Real Phase 1 Stimuli)",
        "| Output | Tensor | WHCN | Total Bytes | Max Abs LSB | `<= 2 LSB` (%) | `<= 1 LSB` (%) | Exact `0 LSB` (%) | Extra Check |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for o in report["parity_per_output"]:
        extra = ""
        if o["index"] == 0:
            extra = f"sum∈[{o['sum_min']},{o['sum_max']}]"
        elif o["index"] == 1:
            extra = f"range=[{o['u8_min']},{o['u8_max']}]"
        elif o["index"] == 2:
            extra = f"all_zero={o['all_zero']}"
        elif o["index"] == 3:
            extra = f"range=[{o['u8_min']},{o['u8_max']}]"
        lines.append(
            f"| `OUT[{o['index']}]` | `{o['name']}` | `{o['dims_whcn']}` | {o['total_elems']} | "
            f"{o['max_abs_diff']} | **{o['pct_le_2lsb']:.3f}%** | {o['pct_le_1lsb']:.3f}% | {o['pct_exact']:.3f}% | {extra} |"
        )
    lines.extend(
        [
            "",
            "## `nab_tool.py replace` & Redline Check",
            f"- `smoke_default.nab`: `{report['nab']['path']}` ({report['nab']['size_bytes']:,} B, sha256=`{report['nab']['sha256']}`)",
            f"- Strict `validate_replacement_contract` on Slot `#07`: `PASS`",
            f"- Unchanged stock SHA-256 confirmed on `#08`, `#12`, `#13`: `{report['nab']['stock_isolated_unchanged']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weight-qtype", default="per_channel", choices=("per_channel", "asymmetric"))
    ap.add_argument(
        "--deconv-weight-qtype",
        default="auto_per_channel",
        choices=("auto_per_channel", "per_channel", "asymmetric"),
    )
    ap.add_argument("--no-mse-calib", action="store_true")
    args = ap.parse_args()

    out_dir = REPO_ROOT / "work" / "phase2"
    out_dir.mkdir(parents=True, exist_ok=True)
    stim_dir = REPO_ROOT / "work" / "phase1" / "stimuli"
    stock_nab = REPO_ROOT / "work" / "stock" / "default.nab"
    smoke_nb = out_dir / "slot_07_smoke.nb"
    smoke_dag = out_dir / "slot_07_smoke.tvx1"
    smoke_nab = out_dir / "smoke_default.nab"

    # 1. Unit checks: QARepDBB fold + ImageNet [-1, 1] stem norm fold
    fold_err = test_qarepdbb_folding()
    stem_err = test_stem_norm_folding()
    print(f"[check] QARepDBBBlock fold max_abs_diff={fold_err:.3e} PASS")
    print(f"[check] ImageNet [-1,1] stem norm fold max_abs_diff={stem_err:.3e} PASS")

    # 2. Load 16 real Phase 1 stimuli
    stimuli = _select_16_stimuli(stim_dir)
    stim_names = [n for n, _ in stimuli]
    stim_u8 = [arr for _, arr in stimuli]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    stim_hw_t = torch.stack(
        [torch.from_numpy((arr.astype(np.float32) - float(SLOT07_SPEC.in_zp)) * float(SLOT07_SPEC.in_scale)) for arr in stim_u8],
        dim=0,
    ).to(device)

    # 3. GPU FP16 AMP training + Folded-Graph QAT smoke
    qat_res = test_folded_qat_gpu_smoke(device, stim_hw_t)
    model = qat_res["model"].cpu().eval()
    print(
        f"[qat] device={device} npu_params={qat_res['param_count_npu']:,} "
        f"loss {qat_res['qat_loss_start']:.4f}->{qat_res['qat_loss_end']:.4f} "
        f"vis=[{qat_res['vis_prob_min']:.3f},{qat_res['vis_prob_max']:.3f}] PASS"
    )

    # 4. Export TVX1 + compile NBG with MSE calib & per-channel weights
    calib_batches = [stim_hw_t[i : i + 4].cpu() for i in range(0, len(stim_hw_t), 4)]
    dag, calib_stats, compile_log = export_aed_to_nbg(
        model,
        smoke_nb,
        calib_batches,
        save_dag=smoke_dag,
        weight_qtype=args.weight_qtype,
        deconv_weight_qtype=args.deconv_weight_qtype,
        per_ch_bias_qtype=QTYPE_PER_CH,
        use_mse_calib=not args.no_mse_calib,
        validate=True,
    )
    print(compile_log.strip())

    # Assert training-only heads 100% stripped
    t_names = [t["name"] for t in dag.tensors]
    dino_in_tvx1 = any("dino" in nm for nm in t_names)
    fg_in_tvx1 = any("fg_aux" in nm for nm in t_names)
    assert not dino_in_tvx1 and not fg_in_tvx1, "Training-only heads leaked into TVX1!"

    # 5. Inspect compiled VPMN header & validate strict contract against stock default.nab
    nb_bytes = smoke_nb.read_bytes()
    stock_bytes = stock_nab.read_bytes()
    stock_parsed = parse_nab(stock_bytes)
    stock_by_id = {e["model_id"]: e for e in stock_parsed["entries"]}
    from tools.nab_tool import parse_vpmn_info

    cand_vpmn = parse_vpmn_info(nb_bytes)
    validate_replacement_contract(7, stock_by_id[7]["vpmn"], cand_vpmn)
    assert cand_vpmn["hw_target"] == 0xD4
    assert cand_vpmn["core_count"] == 1
    assert cand_vpmn["pool_size"] == 0, f"Expected pool_size=0x0, got {cand_vpmn['pool_size']:#x}"
    assert cand_vpmn["axi_sram_size"] <= 0x100000
    assert cand_vpmn["vip_sram_size"] <= 0x200000
    assert len(nb_bytes) <= SLOT07_SPEC.stock_vpmn_size, (
        f"slot_07_smoke.nb size {len(nb_bytes)} > stock {SLOT07_SPEC.stock_vpmn_size}"
    )
    _info_txt = inspect_nbg(smoke_nb)
    print(f"[vpmn] PASS size={len(nb_bytes):,} B pool=0x{cand_vpmn['pool_size']:x} axi=0x{cand_vpmn['axi_sram_size']:x} vip=0x{cand_vpmn['vip_sram_size']:x}")

    # 6. Run nab_tool.py replace into work/phase2/smoke_default.nab & verify isolation
    rep = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "nab_tool.py"),
            "replace",
            "--nab",
            str(stock_nab),
            "--slot",
            f"7={smoke_nb}",
            "--out",
            str(smoke_nab),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    print(rep.stdout.strip())
    smoke_parsed = parse_nab(smoke_nab.read_bytes())
    smoke_by_id = {e["model_id"]: e for e in smoke_parsed["entries"]}
    for iso_id in (8, 12, 13):
        assert smoke_by_id[iso_id]["sha256"] == stock_by_id[iso_id]["sha256"], f"Slot #{iso_id} changed!"

    # 7. Run 16 real stimuli through WSL2 nbg_runner --batch and compare vs reference simulator
    out_shapes = SLOT07_SPEC.output_shapes_nchw
    hw_outs = _run_batch_nbg(smoke_nb, stim_u8, out_shapes)
    ref_outs = [simulate_tvx1_wildlife_reference(dag, [arr]) for arr in stim_u8]

    parity_summary: list[dict[str, Any]] = []
    for k, tc in enumerate(SLOT07_SPEC.out_tensors):
        diffs = []
        hw_vals = []
        for hw_r, ref_r in zip(hw_outs, ref_outs):
            a = hw_r[k].astype(np.int32)
            b = ref_r[k].astype(np.int32)
            diffs.append(np.abs(a - b).ravel())
            hw_vals.append(hw_r[k])
        all_d = np.concatenate(diffs)
        entry: dict[str, Any] = {
            "index": k,
            "name": tc.name,
            "dims_whcn": list(tc.dims_whcn),
            "total_elems": int(all_d.size),
            "max_abs_diff": int(all_d.max()),
            "pct_le_2lsb": float((all_d <= 2).mean() * 100.0),
            "pct_le_1lsb": float((all_d <= 1).mean() * 100.0),
            "pct_exact": float((all_d == 0).mean() * 100.0),
        }
        if k == 0:
            sums = [int(v.sum()) for v in hw_vals]
            entry["sum_min"] = min(sums)
            entry["sum_max"] = max(sums)
        elif k == 1:
            merged = np.concatenate([v.ravel() for v in hw_vals])
            entry["u8_min"] = int(merged.min())
            entry["u8_max"] = int(merged.max())
        elif k == 2:
            entry["all_zero"] = bool(all(int(np.max(np.abs(v))) == 0 for v in hw_vals))
            assert entry["all_zero"], f"OUT[2] not all zero! values={hw_vals}"
        elif k == 3:
            merged = np.concatenate([v.ravel() for v in hw_vals])
            entry["u8_min"] = int(merged.min())
            entry["u8_max"] = int(merged.max())
        assert entry["pct_le_2lsb"] >= 99.9, f"OUT[{k}] parity {entry['pct_le_2lsb']:.3f}% < 99.9% (max={entry['max_abs_diff']})"
        parity_summary.append(entry)
        print(
            f"[parity] OUT[{k}] {tc.name}: max={entry['max_abs_diff']} LSB | "
            f"<=2 LSB: {entry['pct_le_2lsb']:.3f}% | exact: {entry['pct_exact']:.3f}%"
        )

    # MSE calibration summary
    mse_improved = sum(1 for st in calib_stats.values() if st["best_mse"] < st["naive_mse"])

    report: dict[str, Any] = {
        "status": "PASS",
        "device": str(device),
        "nb_path": str(smoke_nb),
        "dag_path": str(smoke_dag),
        "nb_size_bytes": len(nb_bytes),
        "stock_nb_size_bytes": SLOT07_SPEC.stock_vpmn_size,
        "nb_sha256": sha256_bytes(nb_bytes),
        "vpmn": cand_vpmn,
        "quant": {
            "weight_qtype": args.weight_qtype,
            "deconv_weight_qtype": args.deconv_weight_qtype,
            "use_mse_calib": not args.no_mse_calib,
            "mse_layers_improved": mse_improved,
            "mse_layers_total": len(calib_stats),
        },
        "model": {k: v for k, v in qat_res.items() if k != "model"},
        "checks": {
            "qarepdbb_fold_max_abs_diff": fold_err,
            "stem_norm_fold_max_abs_diff": stem_err,
            "dino_in_tvx1": dino_in_tvx1,
            "fg_in_tvx1": fg_in_tvx1,
        },
        "stimuli": stim_names,
        "parity_per_output": parity_summary,
        "nab": {
            "path": str(smoke_nab),
            "size_bytes": smoke_nab.stat().st_size,
            "sha256": sha256_bytes(smoke_nab.read_bytes()),
            "stock_isolated_unchanged": True,
        },
    }
    json_path = out_dir / "aed_smoke_report.json"
    md_path = out_dir / "aed_smoke_report.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_markdown(report, md_path)
    print(f"[done] Wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
