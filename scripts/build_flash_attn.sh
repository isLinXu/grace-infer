#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────
# FlashAttention-2 Builder for Inkling / GB10 (SM121)
# ──────────────────────────────────────────────────────────────────────────
# Targets: NVIDIA GB10 (Grace Blackwell), SM121, aarch64
# CUDA Toolkit: 13.0+, PyTorch: 2.15+cu132
#
# This script builds flash-attn 2.8.3.post2 with two critical patches:
#   1. FLASH_ATTN_CUDA_ARCHS=121  — default skips SM121
#   2. -std=c++20                — PyTorch 2.15's intrusive_ptr.h uses
#                                  std::strong_ordering (C++20)
#
# Usage:
#   bash scripts/build_flash_attn.sh                    # build + install
#   bash scripts/build_flash_attn.sh --only-build        # build only
#   bash scripts/build_flash_attn.sh --skip-download     # skip if already downloaded
# ──────────────────────────────────────────────────────────────────────────
set -euo pipefail

VENV="${VENV:-/home/linxu/llm_infer}"
PYTHON="${VENV}/bin/python"
PIP="${VENV}/bin/pip"
NINJA="${VENV}/bin/ninja"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

# Where to build
WORKDIR="${WORKDIR:-/tmp/flash_src}"
VERSION="2.8.3.post2"
TARBALL="flash_attn-${VERSION}.tar.gz"
SRC_DIR="${WORKDIR}/flash_attn-${VERSION}"

export PATH="${VENV}/bin:${PATH}"
export FLASH_ATTN_CUDA_ARCHS="121"
export CFLAGS="-I/home/linxu/include/python3.12 -I/tmp/py312dev/usr/include"
export CXXFLAGS="-I/home/linxu/include/python3.12 -I/tmp/py312dev/usr/include"
export MAX_JOBS=$(nproc)
export TORCH_CUDA_ARCH_LIST="121"
export WERROR=0

echo "═══════════════════════════════════════════════════════════════"
echo "  FlashAttention-${VERSION} Builder for SM121 / GB10"
echo "═══════════════════════════════════════════════════════════════"
echo "  VENV:        ${VENV}"
echo "  CUDA_HOME:   ${CUDA_HOME}"
echo "  SM ARCH:     ${FLASH_ATTN_CUDA_ARCHS}"
echo "  MAX_JOBS:    ${MAX_JOBS}"
echo "  C++ STD:     c++20 (patched from c++17)"
echo "─────────────────────────────────────────────────────────────────"

# Check prerequisites
echo ""
echo "🔍 Checking prerequisites..."

# Python.h
if ! echo '#include <Python.h>' | gcc ${CFLAGS} -E - > /dev/null 2>&1; then
    echo "❌ Python.h not found. Check CFLAGS."
    exit 1
fi
echo "  ✅ Python.h accessible"

# ninja
if ! command -v ninja > /dev/null 2>&1; then
    echo "❌ ninja not found in PATH. Run: pip install ninja"
    exit 1
fi
echo "  ✅ ninja: $(which ninja)"

# nvcc
if ! command -v nvcc > /dev/null 2>&1; then
    echo "❌ nvcc not found. Check CUDA_HOME."
    exit 1
fi
echo "  ✅ nvcc: $(nvcc --version | tail -1)"

# torch
TORCH_VER=$(${PYTHON} -c "import torch; print(torch.__version__)" 2>/dev/null || echo "NOT_FOUND")
if [ "$TORCH_VER" = "NOT_FOUND" ]; then
    echo "❌ PyTorch not installed in venv."
    exit 1
fi
echo "  ✅ torch: ${TORCH_VER}"

# torch cuda
${PYTHON} -c "import torch; assert torch.cuda.is_available(); print(f'  ✅ CUDA: {torch.cuda.get_device_name(0)} sm_{torch.cuda.get_device_capability()[0]}{torch.cuda.get_device_capability()[1]}')"

# ──────────────────────────────────────────────────────────────────────────
# Step 1: Download sdist tarball
# ──────────────────────────────────────────────────────────────────────────
echo ""
echo "📦 Step 1: Download flash-attn sdist..."
mkdir -p "${WORKDIR}"
cd "${WORKDIR}"

if [ ! -f "${TARBALL}" ] || [ $(stat -c%s "${TARBALL}" 2>/dev/null || echo 0) -lt 10000000 ]; then
    echo "  Downloading from PyPI..."
    rm -f "${TARBALL}"
    ${PIP} download flash-attn==${VERSION} \
        --no-deps \
        --no-binary :all: \
        --no-build-isolation \
        -d . 2>&1 | tail -3
else
    echo "  ✅ Using cached ${TARBALL}"
fi

TARBALL_SIZE=$(stat -c%s "${TARBALL}")
echo "  Tarball size: ${TARBALL_SIZE} bytes"

# Extract
if [ ! -d "${SRC_DIR}" ]; then
    echo "  Extracting..."
    tar xzf "${TARBALL}"
fi

# ──────────────────────────────────────────────────────────────────────────
# Step 2: C++17 → C++20 patch
# ──────────────────────────────────────────────────────────────────────────
echo ""
echo "🔧 Step 2: Patch setup.py (C++17 → C++20)..."
SETUP_PY="${SRC_DIR}/setup.py"
if grep -q 'C++20_PATCHED' "${SETUP_PY}" 2>/dev/null; then
    echo "  ✅ Already patched"
else
    sed -i 's/-std=c++17/-std=c++20/g' "${SETUP_PY}"
    echo "  # C++20_PATCHED: PyTorch 2.15 uses std::strong_ordering" >> "${SETUP_PY}"
    echo "  ✅ Patched"
fi

# Verify CUTLASS is there
if [ -f "${SRC_DIR}/csrc/cutlass/include/cutlass/cutlass.h" ]; then
    echo "  ✅ CUTLASS vendored in sdist"
else
    echo "  ⚠️  CUTLASS missing — cloning manually..."
    cd "${SRC_DIR}/csrc"
    git clone --depth 1 --branch v3.8.0 https://github.com/NVIDIA/cutlass.git cutlass 2>&1 | tail -2
    cd "${SRC_DIR}"
fi

# ──────────────────────────────────────────────────────────────────────────
# Step 3: Build
# ──────────────────────────────────────────────────────────────────────────
echo ""
echo "🏗️  Step 3: Build (FLASH_ATTN_CUDA_ARCHS=${FLASH_ATTN_CUDA_ARCHS})..."
cd "${SRC_DIR}"
rm -rf build dist *.egg-info

BUILD_LOG="/tmp/flash_attn_build.log"
timeout 900 ${PYTHON} setup.py build_ext --inplace 2>&1 | tee "${BUILD_LOG}" | tail -20
BUILD_EXIT=${PIPESTATUS[0]}

if [ ${BUILD_EXIT} -ne 0 ]; then
    echo ""
    echo "❌ Build failed!"
    echo "  Last errors:"
    grep -E "FAILED|error:|fatal" "${BUILD_LOG}" | head -20
    exit 1
fi
echo "  ✅ Build succeeded"

# ──────────────────────────────────────────────────────────────────────────
# Step 4: Install
# ──────────────────────────────────────────────────────────────────────────
if [ "${1:-}" != "--only-build" ]; then
    echo ""
    echo "📥 Step 4: Install to venv..."
    cd "${SRC_DIR}"
    ${PIP} install . --no-build-isolation --no-deps 2>&1 | tail -5
    echo "  ✅ Installed"

    # Verify
    echo ""
    echo "🧪 Step 5: Verify import + kernel test..."
    ${PYTHON} -c "
import flash_attn, flash_attn_2_cuda
print(f'  ✅ flash_attn {flash_attn.__version__}')
import torch
q = torch.randn(1, 1, 64, 64, device='cuda', dtype=torch.bfloat16)
k = torch.randn(1, 1, 64, 64, device='cuda', dtype=torch.bfloat16)
v = torch.randn(1, 1, 64, 64, device='cuda', dtype=torch.bfloat16)
out = flash_attn.flash_attn_func(q, k, v, causal=True)
print(f'  ✅ flash_attn_func BF16 causal OK | GPU: {torch.cuda.get_device_name(0)}')
"
fi

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "  🎉 FlashAttention-${VERSION} ready!"
echo "═══════════════════════════════════════════════════════════════"
