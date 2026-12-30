#!/usr/bin/env bash
set -euo pipefail

# One-command adaptive build script for causal-wam-ascendc (Ascend 910C / 910B).
# Auto-detects CANN path, Python interpreter, PyTorch/torch_npu headers & CXX11 ABI.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 1. Locate CANN installation
CANN_ROOT="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-$(ls -d /usr/local/Ascend/cann-* 2>/dev/null | sort -V | tail -n 1 || true)}}"
if [ -z "${CANN_ROOT}" ] || [ ! -d "${CANN_ROOT}" ]; then
    echo "ERROR: CANN not found. Run 'source /usr/local/Ascend/cann-*/set_env.sh' first." >&2
    exit 1
fi
ARCH_DIR="${CANN_ROOT}/$(uname -m)-linux"

# 2. Target SoC version (default Ascend910_9392 for 910C; override via SOC_VERSION=Ascend910B4 for 910B)
SOC_VERSION="${SOC_VERSION:-Ascend910_9392}"

# 3. Active Python / PyTorch / torch_npu introspection
PYBIN="${PYTHON:-$(command -v python3)}"
TORCH_DIR="$("$PYBIN" -c "import torch, os; print(os.path.dirname(torch.__file__))")"
TORCH_NPU_DIR="$("$PYBIN" -c "import torch_npu, os; print(os.path.dirname(torch_npu.__file__))")"
PY_INC="$("$PYBIN" -c "import sysconfig; print(sysconfig.get_path('include'))")"
EXT_SUFFIX="$("$PYBIN" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")"
CXX11_ABI="$("$PYBIN" -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))")"
JOBS="${MAX_JOBS:-$(nproc 2>/dev/null || echo 16)}"

echo "[causal-wam-ascendc] CANN_ROOT=${CANN_ROOT}"
echo "[causal-wam-ascendc] SOC_VERSION=${SOC_VERSION} | PY=${PYBIN} | CXX11_ABI=${CXX11_ABI} | JOBS=${JOBS}"

# 4. Build 9 Ascend C++ kernels -> build/libcausal_wam_kernels.so
rm -rf build && mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release \
      -DSOC_VERSION="${SOC_VERSION}" \
      -DRUN_MODE=npu \
      -DASCEND_CANN_PACKAGE_PATH="${CANN_ROOT}" \
      ..
make -j"${JOBS}"
cd "$SCRIPT_DIR"

# 5. Stage libcausal_wam_kernels.so inside package dir so $ORIGIN works for both pip install and PYTHONPATH
PKG_DIR="${SCRIPT_DIR}/causal_wam_ascendc"
cp -f build/libcausal_wam_kernels.so "${PKG_DIR}/libcausal_wam_kernels.so"

# 6. Build PyBind11/PyTorch extension with $ORIGIN RPATH (no LD_LIBRARY_PATH needed)
OUT_SO="${PKG_DIR}/_causal_wam_ascendc${EXT_SUFFIX}"
g++ -O3 -std=c++17 -fPIC -shared -D_GLIBCXX_USE_CXX11_ABI="${CXX11_ABI}" \
    -I"${PY_INC}" \
    -I"${TORCH_DIR}/include" \
    -I"${TORCH_DIR}/include/torch/csrc/api/include" \
    -I"${TORCH_NPU_DIR}/include" \
    -I"${ARCH_DIR}/include" \
    -I./csrc \
    csrc/torch_bindings.cpp \
    -L"${PKG_DIR}" -Wl,-rpath,'$ORIGIN' \
    -L"${TORCH_DIR}/lib" -Wl,-rpath,"${TORCH_DIR}/lib" \
    -L"${TORCH_NPU_DIR}/lib" -Wl,-rpath,"${TORCH_NPU_DIR}/lib" \
    -L"${ARCH_DIR}/lib64" -Wl,-rpath,"${ARCH_DIR}/lib64" \
    -lcausal_wam_kernels -ltorch -ltorch_cpu -ltorch_python -lc10 -ltorch_npu -lascendcl \
    -o "${OUT_SO}"

echo "[causal-wam-ascendc] Built successfully: ${OUT_SO}"
