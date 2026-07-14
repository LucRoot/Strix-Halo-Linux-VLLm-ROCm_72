#!/usr/bin/env bash
# Build vLLM from source for AMD gfx1151 (Strix Halo) on ROCm 7.2.2.
#
# [unverified — reconstructed from build logs and build notes]
# The exact sequence that produced the working wheel on 2026-07-01 is
# recorded in logs/vllm-build-v2-rocm722-SUCCESS.log; this script is a
# faithful reconstruction, not a byte-for-byte replay.
set -euo pipefail

VLLM_SRC="${VLLM_SRC:-/path/to/vllm-src}"
VENV="${VENV:-/path/to/venv-vllm}"
VLLM_COMMIT="${VLLM_COMMIT:-c9c1540e61}"   # upstream main, 2026-07-01
ROCM_HOME="${ROCM_HOME:-/opt/rocm-7.2.2}"  # system ROCm; see docs/BUILD.md
PIP_INDEX="https://rocm.nightlies.amd.com/v2/gfx1151/"

# --- venv + nightly torch stack -------------------------------------
python3.14 -m venv "$VENV"
source "$VENV/bin/activate"
pip install -U pip
# AMD gfx1151 nightly wheels bundle the ROCm SDK as pip packages
# (rocm-sdk-core, rocm-sdk-libraries-gfx1151). There are no stable
# gfx1151 wheels; the nightly index is the only source.
pip install --index-url "$PIP_INDEX" torch torchvision torchaudio triton
pip install ninja cmake ccache 'setuptools<81' setuptools-scm setuptools-rust

# --- vLLM source -----------------------------------------------------
if [ ! -d "$VLLM_SRC/.git" ]; then
    git clone https://github.com/vllm-project/vllm.git "$VLLM_SRC"
fi
git -C "$VLLM_SRC" fetch origin
git -C "$VLLM_SRC" checkout "$VLLM_COMMIT"

# --- local patches (see patches/UPSTREAM_PATCHES.md) -----------------
python3 "$(dirname "$0")/../patches/patch_vllm.py" --vllm-src "$VLLM_SRC"

# --- build -----------------------------------------------------------
# CRITICAL: ROCM_PATH must point at the *system* ROCm, not the venv.
# The pip-extracted ROCm SDK tree (_rocm_sdk_core inside site-packages)
# lacks the hip-lang CMake package and contained broken symlinks on
# this box; pointing CMake at it fails configure with
# "Optional package HIP not found" (logs/vllm-build-v2-rocm713-FAILED.log).
export ROCM_PATH="$ROCM_HOME"
export ROCM_HOME
export PYTORCH_ROCM_ARCH="gfx1151"
export VLLM_TARGET_DEVICE="rocm"
export MAX_JOBS="${MAX_JOBS:-16}"

pip install -e "$VLLM_SRC" --no-build-isolation

# --- post-install hardening (see docs/BUILD.md) ----------------------
pip uninstall -y tilelang            # TVM FFI conflict crashes vllm import
pip install -U 'tensorizer>=2.12'    # vLLM-pinned 2.10.1 breaks on Python 3.14

echo "Build complete. Verify with: python -c 'import vllm; print(vllm.__version__)'"
