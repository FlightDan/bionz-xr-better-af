#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Verify bit-exact parity (0 LSB) and GPU throughput for CudaTvx1Runner."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wildlife_af.export_quant import (
    CudaTvx1Runner,
    load_tvx1_dag,
    simulate_tvx1_wildlife_reference,
)


def _load_real_images(stim_dir: Path, size: int, count: int) -> np.ndarray:
    files = sorted(
        p for p in stim_dir.glob("*.png")
        if "contact_sheet" not in p.name
    )[:count]
    assert len(files) >= count, f"Expected >= {count} PNGs in {stim_dir}, got {len(files)}"
    imgs = []
    for p in files:
        im = Image.open(p).convert("RGB")
        if im.size != (size, size):
            im = im.resize((size, size), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.uint8)
        imgs.append(np.transpose(arr, (2, 0, 1)))
    return np.stack(imgs, axis=0)


def check_roundtrip(tvx1_path: Path) -> None:
    raw = tvx1_path.read_bytes()
    dag = load_tvx1_dag(raw)
    rebuilt = dag.serialize()
    assert rebuilt == raw, f"Round-trip mismatch on {tvx1_path}: {len(rebuilt)} vs {len(raw)}"
    print(f"[roundtrip] {tvx1_path.name}: {len(raw):,} B, tensors={len(dag.tensors)}, ops={len(dag.ops)}, in={dag.num_inputs}, out={dag.num_outputs} PASS")


def check_parity_and_bench(
    tvx1_path: Path,
    imgs_parity: np.ndarray,
    *,
    parity_bs: int,
    bench_n: int,
    bench_bs: int,
    device: str = "cuda:0",
    allow_1lsb_transcendental: bool = False,
) -> None:
    dag = load_tvx1_dag(tvx1_path)
    runner = CudaTvx1Runner(dag, device=device)

    # CPU 1-by-1 ground truth
    cpu_outs: list[list[np.ndarray]] = [[] for _ in runner.output_ids]
    t_cpu0 = time.perf_counter()
    for i in range(imgs_parity.shape[0]):
        one = simulate_tvx1_wildlife_reference(dag, [imgs_parity[i : i + 1]], device="cpu")
        for k, o in enumerate(one):
            cpu_outs[k].append(o)
    t_cpu = time.perf_counter() - t_cpu0
    cpu_merged = [np.concatenate(cs, axis=0) for cs in cpu_outs]

    # CUDA batched (plus via simulate_tvx1_wildlife_reference(..., device=device))
    gpu_outs = runner.run(imgs_parity, batch_size=parity_bs)
    assert len(gpu_outs) == len(cpu_merged)

    # Verify list-of-frames input path too on first 2 frames
    list_in = [imgs_parity[0:1], imgs_parity[1:2]]
    gpu_list = runner.run(list_in, batch_size=2)
    for k in range(len(gpu_outs)):
        assert np.array_equal(gpu_list[k], gpu_outs[k][:2]), f"List-input mismatch on out[{k}]"

    # Verify delegate through simulate_tvx1_wildlife_reference(..., device=device)
    ref_cuda = simulate_tvx1_wildlife_reference(dag, [imgs_parity[:2]], device=device, batch_size=2)
    for k in range(len(gpu_outs)):
        assert np.array_equal(ref_cuda[k], gpu_outs[k][:2]), f"Delegate mismatch on out[{k}]"

    worst_diff = 0
    total_elems = 0
    exact_elems = 0
    for k, (co, go) in enumerate(zip(cpu_merged, gpu_outs)):
        assert co.shape == go.shape and co.dtype == go.dtype, f"out[{k}] shape/dtype mismatch: {co.shape}/{co.dtype} vs {go.shape}/{go.dtype}"
        diff = np.abs(co.astype(np.int32) - go.astype(np.int32))
        mx = int(diff.max())
        worst_diff = max(worst_diff, mx)
        total_elems += diff.size
        exact_elems += int((diff == 0).sum())
    pct_exact = 100.0 * exact_elems / max(1, total_elems)
    print(
        f"[parity]    {tvx1_path.name} ({imgs_parity.shape[0]}x{imgs_parity.shape[2]}x{imgs_parity.shape[3]}): "
        f"max_abs={worst_diff} LSB, exact={pct_exact:.4f}% ({exact_elems}/{total_elems}), cpu_time={t_cpu:.2f}s"
    )
    limit = 1 if allow_1lsb_transcendental else 0
    assert worst_diff <= limit, f"Parity failed on {tvx1_path.name}: max_abs={worst_diff} > {limit}"

    # Throughput benchmark
    reps = (bench_n + imgs_parity.shape[0] - 1) // imgs_parity.shape[0]
    bench_imgs = np.concatenate([imgs_parity] * reps, axis=0)[:bench_n]
    _ = runner.run(bench_imgs[:bench_bs], batch_size=bench_bs)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    _ = runner.run(bench_imgs, batch_size=bench_bs)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    ips = bench_n / max(elapsed, 1e-9)
    print(
        f"[bench]     {tvx1_path.name}: {bench_n} imgs (bs={bench_bs}) in {elapsed:.3f}s ({ips:.1f} img/s) "
        f"vs CPU ref est {t_cpu / imgs_parity.shape[0] * bench_n:.1f}s"
    )


def main() -> int:
    assert torch.cuda.is_available(), "CUDA is required for test_tvx1_cuda_sim.py"
    stim_dir = REPO_ROOT / "work" / "phase1" / "stimuli"

    s07_tvx1 = REPO_ROOT / "work" / "phase3" / "slot_07_v5.tvx1"
    s08_tvx1 = REPO_ROOT / "work" / "phase5" / "smoke_s08.tvx1"

    check_roundtrip(s07_tvx1)
    check_roundtrip(s08_tvx1)

    imgs_128 = _load_real_images(stim_dir, 128, 16)
    imgs_320 = _load_real_images(stim_dir, 320, 4)

    check_parity_and_bench(
        s07_tvx1, imgs_128, parity_bs=8, bench_n=660, bench_bs=64, device="cuda:0"
    )
    check_parity_and_bench(
        s08_tvx1, imgs_320, parity_bs=4, bench_n=600, bench_bs=16, device="cuda:0"
    )
    print("\nALL CUDA TVX1 SIMULATOR TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
