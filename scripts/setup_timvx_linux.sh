#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
# Build VeriSilicon TIM-VX v1.1.34 (with GCC 13 patches) and native NBG tools on Ubuntu 22.04/24.04 or WSL2 x86_64.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TIMVX_DIR="${REPO_ROOT}/third_party/TIM-VX"

mkdir -p "${REPO_ROOT}/third_party"

if [ ! -d "${TIMVX_DIR}/.git" ]; then
  echo "[setup] Cloning VeriSilicon/TIM-VX v1.1.34..."
  git clone --branch v1.1.34 --depth 1 https://github.com/VeriSilicon/TIM-VX.git "${TIMVX_DIR}"
else
  echo "[setup] Reusing existing ${TIMVX_DIR}"
fi

echo "[setup] Applying idempotent GCC 13 / headless patch to TIM-VX CMakeLists.txt..."
python3 - "${TIMVX_DIR}/CMakeLists.txt" <<'PY'
import re
import sys
from pathlib import Path

p = Path(sys.argv[1])
text = p.read_text(encoding="utf-8")
orig = text

text = text.replace(
    'set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -Werror")',
    'set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -Wno-error -include cstdint -include limits")\n'
    'set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wno-error")',
)
text = text.replace(
    '        set(TIM_VX_ENABLE_TEST ON)',
    '        set(TIM_VX_ENABLE_TEST OFF)',
)
# Remove googletest FetchContent block so build stays offline-friendly after clone
text = re.sub(
    r'\nif\(TIM_VX_ENABLE_TEST\)\n.*?FetchContent_Populate\(googletest\).*?\n    endif\(\)\nendif\(\)\n',
    '\n',
    text,
    flags=re.DOTALL,
)
text = text.replace(
    'add_subdirectory("samples")',
    '# samples skipped for headless build',
)

if text != orig:
    p.write_text(text, encoding="utf-8")
    print("[setup] Patched CMakeLists.txt")
else:
    print("[setup] CMakeLists.txt already patched")
PY

echo "[setup] Building & installing TIM-VX v1.1.34..."
cmake -S "${TIMVX_DIR}" -B "${TIMVX_DIR}/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "${TIMVX_DIR}/build" -j"$(nproc)"
cmake --install "${TIMVX_DIR}/build"

echo "[setup] Building native tools into bin/..."
cmake -S "${REPO_ROOT}/native" -B "${REPO_ROOT}/native/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "${REPO_ROOT}/native/build" -j"$(nproc)"

echo "[setup] OK: $(ls -1 "${REPO_ROOT}/bin")"
