# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Python bridge to TIM-VX v1.1.34 native runner & NBG compiler for VIP9000NANODI_PID0XD4."""
from __future__ import annotations

import os
import shlex
import subprocess
import tempfile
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
VSIMULATOR_CONFIG = "VIP9000NANODI_PID0XD4"
WSL_REPO = os.environ.get("A7CR_WSL_TIMVX_ROOT", "/home/cmtfly/a7cr-fursuit-af")


def _use_wsl_bridge() -> bool:
    return os.name == "nt" and not POSE_NBG_COMPILER.with_suffix(".exe").is_file()


def _win_to_wsl_path(p: Path | str) -> str:
    rp = Path(p).resolve()
    drv = rp.drive.rstrip(":").lower()
    if not drv:
        return rp.as_posix()
    rel = rp.as_posix().split(":", 1)[1].lstrip("/")
    return f"/mnt/{drv}/{rel}"


def _wsl_exec(binary_name: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    sdk = f"{WSL_REPO}/third_party/TIM-VX/prebuilt-sdk/x86_64_linux"
    ld_lib = f"{WSL_REPO}/third_party/TIM-VX/build/install/lib:{sdk}/lib"
    bin_path = f"{WSL_REPO}/bin/{binary_name}"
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
) -> str:
    use_wsl = _use_wsl_bridge()
    if not use_wsl and not POSE_NBG_COMPILER.is_file():
        raise FileNotFoundError(f"Missing native compiler binary: {POSE_NBG_COMPILER}")
    out_nb = Path(out_nb).resolve()
    out_nb.parent.mkdir(parents=True, exist_ok=True)
    if use_wsl:
        args = ["--dag", _win_to_wsl_path(dag_path), "--out", _win_to_wsl_path(out_nb)]
        if not validate:
            args.append("--no-validate")
        proc = _wsl_exec("pose_nbg_compiler", args)
        if proc.returncode == 127 and "MISSING_WSL_BIN:" in proc.stderr:
            raise FileNotFoundError(proc.stderr.strip())
    else:
        cmd = [str(POSE_NBG_COMPILER), "--dag", str(Path(dag_path).resolve()), "--out", str(out_nb)]
        if not validate:
            cmd.append("--no-validate")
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
