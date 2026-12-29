# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Python bridge to TIM-VX v1.1.34 native runner & NBG compiler for Vivante BIONZ XR targets."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import shlex
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
TIMVX_ROOT = REPO_ROOT / "third_party" / "TIM-VX"
SDK_DIR = TIMVX_ROOT / "prebuilt-sdk" / "x86_64_linux"
SDK_LIB = SDK_DIR / "lib"
TIMVX_LIB = TIMVX_ROOT / "build" / "install" / "lib"
BIN_DIR = REPO_ROOT / "bin"

NBG_RUNNER = BIN_DIR / "nbg_runner"
POSE_NBG_COMPILER = BIN_DIR / "pose_nbg_compiler"
VSIMULATOR_CONFIG = os.environ.get("A7CR_VSIMULATOR_CONFIG", "VIP9000NANODI_PID0XD4")

# Optional explicit WSL repo root override (set `A7CR_WSL_TIMVX_ROOT` when built outside repo root).
WSL_REPO = os.environ.get("A7CR_WSL_TIMVX_ROOT", "")
_WSL_REPO_CACHE: str | None = None


def _use_wsl_bridge() -> bool:
    return os.name == "nt" and not POSE_NBG_COMPILER.with_suffix(".exe").is_file()


def _win_to_wsl_path(p: Path | str) -> str:
    rp = Path(p).resolve()
    drv = rp.drive.rstrip(":").lower()
    if not drv:
        return rp.as_posix()
    rel = rp.as_posix().split(":", 1)[1].lstrip("/")
    return f"/mnt/{drv}/{rel}"


def get_wsl_repo() -> str:
    """Resolve the Linux/WSL2 directory containing built `bin/` and `third_party/TIM-VX`.

    Resolution order:
      1. `A7CR_WSL_TIMVX_ROOT` environment variable (if set).
      2. `$HOME/a7cr-fursuit-af` inside WSL2 (if `bin/nbg_runner` or `bin/pose_nbg_compiler` exists there).
      3. Current repository root mapped via `/mnt/<drive>/...`.
    """
    global _WSL_REPO_CACHE
    env_root = os.environ.get("A7CR_WSL_TIMVX_ROOT", "").strip()
    if env_root:
        return env_root.rstrip("/")
    if _WSL_REPO_CACHE is not None:
        return _WSL_REPO_CACHE

    fallback = _win_to_wsl_path(REPO_ROOT)
    if os.name == "nt":
        probe = (
            'if [ -d "$HOME/a7cr-fursuit-af/bin" ]; then '
            'printf "%s" "$HOME/a7cr-fursuit-af"; '
            f'else printf "%s" {shlex.quote(fallback)}; fi'
        )
        try:
            proc = subprocess.run(["wsl", "-e", "bash", "-lc", probe], capture_output=True, text=True, timeout=30)
            if proc.returncode == 0 and proc.stdout.strip():
                _WSL_REPO_CACHE = proc.stdout.strip().rstrip("/")
                return _WSL_REPO_CACHE
        except OSError:
            pass
    _WSL_REPO_CACHE = fallback.rstrip("/")
    return _WSL_REPO_CACHE


def _wsl_exec(binary_name: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    wsl_repo = get_wsl_repo()
    sdk = f"{wsl_repo}/third_party/TIM-VX/prebuilt-sdk/x86_64_linux"
    ld_lib = f"{wsl_repo}/third_party/TIM-VX/build/install/lib:{sdk}/lib"
    bin_path = f"{wsl_repo}/bin/{binary_name}"
    quoted_args = " ".join(shlex.quote(a) for a in args)
    cmd_str = (
        f"test -x {shlex.quote(bin_path)} || {{ echo MISSING_WSL_BIN:{bin_path} >&2; exit 127; }}; "
        f"VIVANTE_SDK_DIR={shlex.quote(sdk)} "
        f"VSIMULATOR_CONFIG={shlex.quote(VSIMULATOR_CONFIG)} "
        f"LD_LIBRARY_PATH={shlex.quote(ld_lib)} "
        f"{shlex.quote(bin_path)} {quoted_args}"
    )
    return subprocess.run(["wsl", "-e", "bash", "-lc", cmd_str], capture_output=True, text=True)


def timvx_env() -> dict[str, str]:
    env = os.environ.copy()
    env["VIVANTE_SDK_DIR"] = str(SDK_DIR)
    env["VSIMULATOR_CONFIG"] = VSIMULATOR_CONFIG
    ld_parts = [str(TIMVX_LIB), str(SDK_LIB)]
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts)
    return env


def run_nbg_raw(
    nb_path: Path | str,
    inputs: list[np.ndarray],
    output_shapes: list[tuple[int, ...]],
    output_dtypes: list[np.dtype | type] | None = None,
) -> list[np.ndarray]:
    """Execute a compiled .nb file via TIM-VX emulator and return output tensors.

    Note: TIM-VX WHCN tensor memory order matches contiguous PyTorch/NumPy NCHW order.
    """
    use_wsl = _use_wsl_bridge()
    if not use_wsl and not NBG_RUNNER.is_file():
        raise FileNotFoundError(f"Missing native runner binary: {NBG_RUNNER}")
    if output_dtypes is None:
        output_dtypes = [np.uint8] * len(output_shapes)

    tmp_base = (REPO_ROOT / "work" / ".tmp_timvx") if use_wsl else None
    if tmp_base is not None:
        tmp_base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(tmp_base) if tmp_base else None) as td:
        td_path = Path(td)
        if use_wsl:
            args = ["--nb", _win_to_wsl_path(nb_path)]
            for i, arr in enumerate(inputs):
                ip = td_path / f"in_{i}.bin"
                np.ascontiguousarray(arr).tofile(ip)
                args.extend(["--in", _win_to_wsl_path(ip)])
            out_paths: list[Path] = []
            for i in range(len(output_shapes)):
                op = td_path / f"out_{i}.bin"
                out_paths.append(op)
                args.extend(["--out", _win_to_wsl_path(op)])
            proc = _wsl_exec("nbg_runner", args)
            if proc.returncode == 127 and "MISSING_WSL_BIN:" in proc.stderr:
                raise FileNotFoundError(proc.stderr.strip())
        else:
            cmd = [str(NBG_RUNNER), "--nb", str(Path(nb_path).resolve())]
            for i, arr in enumerate(inputs):
                ip = td_path / f"in_{i}.bin"
                np.ascontiguousarray(arr).tofile(ip)
                cmd.extend(["--in", str(ip)])
            out_paths = []
            for i in range(len(output_shapes)):
                op = td_path / f"out_{i}.bin"
                out_paths.append(op)
                cmd.extend(["--out", str(op)])
            proc = subprocess.run(cmd, env=timvx_env(), capture_output=True, text=True)

        if proc.returncode != 0:
            raise RuntimeError(
                f"nbg_runner failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        results: list[np.ndarray] = []
        for op, shape, dt in zip(out_paths, output_shapes, output_dtypes):
            raw = np.fromfile(op, dtype=dt)
            results.append(raw.reshape(shape))
        return results


def run_nbg_batch(
    nb_path: Path | str,
    stimuli_u8: list[np.ndarray],
    output_shapes: list[tuple[int, ...]],
    *,
    shards: int = 1,
    tag: str = "nbg_batch",
    max_shards: int | None = None,
    output_dtypes: list[np.dtype | type] | None = None,
    timeout_s: int | None = None,
) -> list[list[np.ndarray]]:
    """Execute a batch of single-input uint8 stimuli through `nbg_runner --batch`.

    Supports both native Linux (`bin/nbg_runner`) and Windows+WSL2 (staging inputs/outputs
    inside WSL2 ext4 `/tmp` to avoid slow 9p round-trips and cleaning up via `trap ... EXIT`).
    """
    n_items = len(stimuli_u8)
    if n_items == 0:
        return []
    use_wsl = _use_wsl_bridge()
    if not use_wsl and not NBG_RUNNER.is_file():
        raise FileNotFoundError(f"Missing native runner binary: {NBG_RUNNER}")
    if output_dtypes is None:
        output_dtypes = [np.uint8] * len(output_shapes)

    cap = int(shards) if max_shards is None else min(int(shards), int(max_shards))
    n_shards = max(1, min(cap, n_items))
    nb_resolved = Path(nb_path).resolve()

    def _run_shard(sid: int, idxs: list[int]) -> tuple[list[int], list[list[np.ndarray]]]:
        tmp_base = (REPO_ROOT / "work" / ".tmp_timvx") if use_wsl else None
        if tmp_base is not None:
            tmp_base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(tmp_base) if tmp_base else None) as td:
            td_path = Path(td)
            in_names: list[str] = []
            out_paths: list[list[Path]] = []
            for li, gi in enumerate(idxs):
                ip = td_path / f"in_{li:04d}.bin"
                np.ascontiguousarray(stimuli_u8[gi], dtype=np.uint8).tofile(ip)
                in_names.append(ip.name)
                out_paths.append([td_path / f"out_{li:04d}_{k}.bin" for k in range(len(output_shapes))])

            if use_wsl:
                wsl_repo = get_wsl_repo()
                wsl_stage = f"/tmp/{tag}_{os.getpid()}_{int(time.time() * 1000)}_{sid}"
                wsl_td = _win_to_wsl_path(td_path)
                wsl_nb = _win_to_wsl_path(nb_resolved)
                sdk = f"{wsl_repo}/third_party/TIM-VX/prebuilt-sdk/x86_64_linux"
                ld_lib = f"{wsl_repo}/third_party/TIM-VX/build/install/lib:{sdk}/lib"
                bin_path = f"{wsl_repo}/bin/nbg_runner"
                tsv_lines = [
                    "\t".join([f"{wsl_stage}/{in_names[li]}"] + [f"{wsl_stage}/{p.name}" for p in ops])
                    for li, ops in enumerate(out_paths)
                ]
                (td_path / "batch.tsv").write_bytes(("\n".join(tsv_lines) + "\n").encode("ascii"))
                cmd = (
                    f"set -e; trap 'rm -rf {shlex.quote(wsl_stage)}' EXIT; "
                    f"test -x {shlex.quote(bin_path)} || {{ echo MISSING_WSL_BIN:{bin_path} >&2; exit 127; }}; "
                    f"mkdir -p {shlex.quote(wsl_stage)}; "
                    f"cp {shlex.quote(wsl_nb)} {shlex.quote(wsl_stage)}/model.nb; "
                    f"cp {shlex.quote(wsl_td)}/in_*.bin {shlex.quote(wsl_td)}/batch.tsv {shlex.quote(wsl_stage)}/; "
                    f"VIVANTE_SDK_DIR={shlex.quote(sdk)} "
                    f"VSIMULATOR_CONFIG={shlex.quote(VSIMULATOR_CONFIG)} "
                    f"LD_LIBRARY_PATH={shlex.quote(ld_lib)} "
                    f"{shlex.quote(bin_path)} --nb {shlex.quote(wsl_stage)}/model.nb "
                    f"--batch {shlex.quote(wsl_stage)}/batch.tsv; "
                    f"cp {shlex.quote(wsl_stage)}/out_*.bin {shlex.quote(wsl_td)}/"
                )
                proc = subprocess.run(
                    ["wsl", "-e", "bash", "-lc", cmd],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                if proc.returncode == 127 and "MISSING_WSL_BIN:" in proc.stderr:
                    raise FileNotFoundError(proc.stderr.strip())
            else:
                tsv_path = td_path / "batch.tsv"
                tsv_lines = [
                    "\t".join([str(td_path / in_names[li])] + [str(p) for p in ops])
                    for li, ops in enumerate(out_paths)
                ]
                tsv_path.write_bytes(("\n".join(tsv_lines) + "\n").encode("ascii"))
                proc = subprocess.run(
                    [str(NBG_RUNNER), "--nb", str(nb_resolved), "--batch", str(tsv_path)],
                    env=timvx_env(),
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )

            if proc.returncode != 0:
                raise RuntimeError(
                    f"nbg_runner --batch failed (shard {sid}, rc={proc.returncode}):\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            rows = [
                [np.fromfile(p, dtype=dt).reshape(sh) for p, sh, dt in zip(ops, output_shapes, output_dtypes)]
                for ops in out_paths
            ]
            return idxs, rows

    buckets: list[list[int]] = [[] for _ in range(n_shards)]
    for i in range(n_items):
        buckets[i % n_shards].append(i)
    if n_shards == 1:
        _, rows = _run_shard(0, buckets[0])
        return rows

    out_all: list[list[np.ndarray] | None] = [None] * n_items
    with ThreadPoolExecutor(max_workers=n_shards) as ex:
        futs = [ex.submit(_run_shard, sid, idxs) for sid, idxs in enumerate(buckets) if idxs]
        for fut in futs:
            idxs, rows = fut.result()
            for gi, row in zip(idxs, rows):
                out_all[gi] = row
    return [r for r in out_all if r is not None]


def inspect_nbg(nb_path: Path | str) -> str:
    if _use_wsl_bridge():
        proc = _wsl_exec("nbg_runner", ["--nb", _win_to_wsl_path(nb_path), "--info-only"])
        if proc.returncode == 127 and "MISSING_WSL_BIN:" in proc.stderr:
            raise FileNotFoundError(proc.stderr.strip())
    else:
        proc = subprocess.run(
            [str(NBG_RUNNER), "--nb", str(Path(nb_path).resolve()), "--info-only"],
            env=timvx_env(),
            capture_output=True,
            text=True,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"nbg_runner --info-only failed:\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


def compile_dag(
    dag_path: Path | str,
    out_nb: Path | str,
    *,
    validate: bool = True,
    sanitize_ocb_remap: bool = True,
    hw_target: int | None = None,
) -> str:
    use_wsl = _use_wsl_bridge()
    if not use_wsl and not POSE_NBG_COMPILER.is_file():
        raise FileNotFoundError(f"Missing native compiler binary: {POSE_NBG_COMPILER}")
    out_nb = Path(out_nb).resolve()
    out_nb.parent.mkdir(parents=True, exist_ok=True)
    extra_flags: list[str] = []
    if not validate:
        extra_flags.append("--no-validate")
    if not sanitize_ocb_remap:
        extra_flags.append("--no-sanitize-ocb")
    if hw_target is not None:
        extra_flags.extend(["--hw-target", hex(int(hw_target))])

    if use_wsl:
        args = ["--dag", _win_to_wsl_path(dag_path), "--out", _win_to_wsl_path(out_nb), *extra_flags]
        proc = _wsl_exec("pose_nbg_compiler", args)
        if proc.returncode == 127 and "MISSING_WSL_BIN:" in proc.stderr:
            raise FileNotFoundError(proc.stderr.strip())
    else:
        cmd = [str(POSE_NBG_COMPILER), "--dag", str(Path(dag_path).resolve()), "--out", str(out_nb), *extra_flags]
        proc = subprocess.run(cmd, env=timvx_env(), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"pose_nbg_compiler failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    stdout = proc.stdout
    if sanitize_ocb_remap:
        from tools.nab_tool import parse_vpmn_info, sanitize_vpmn_ocb_remap

        raw_nb = out_nb.read_bytes()
        if parse_vpmn_info(raw_nb)["ocb_remap_op_clobbers"] > 0:
            clean_nb, stats = sanitize_vpmn_ocb_remap(raw_nb)
            out_nb.write_bytes(clean_nb)
            stdout += (
                f"[timvx_bridge] Sanitized GL.OCB_REMAP: "
                f"stripped={stats['stripped_cmd_buffers']} shifted_patches={stats['shifted_cmd_patches']}\n"
            )
    return stdout
