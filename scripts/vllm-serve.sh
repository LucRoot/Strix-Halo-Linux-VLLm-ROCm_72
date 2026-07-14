#!/usr/bin/env bash
# vLLM OpenAI-compatible server launcher for gfx1151 / Strix Halo.
# Sanitized from a production unit that served a 120B AWQ MoE model.
# Adjust MODEL, port, and args for your model.
set -euo pipefail

VENV="${VENV:-/path/to/venv-vllm}"
MODEL="${MODEL:?set MODEL to a HF hub id or local path, e.g. /path/to/your/model}"
PORT="${PORT:-8001}"
SERVED_NAME="${SERVED_NAME:-$(basename "$MODEL")}"

source "$VENV/bin/activate"

export ROCM_HOME="/opt/rocm-7.2.2"
export PYTORCH_ROCM_ARCH="gfx1151"
export HSA_OVERRIDE_GFX_VERSION="11.5.1"
export HSA_NO_SCRATCH_RECLAIM="1"
export HIP_FORCE_DEV_KERNARG="1"
export FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE"
# Serialize HIP kernel launches and disable the native RDNA3 MoE kernel to
# avoid intermittent hipErrorLaunchFailure on gfx1151 / Strix Halo.
export AMD_SERIALIZE_KERNEL="3"
export VLLM_ROCM_DISABLE_RDNA3_MOE="1"
export PATH="$ROCM_HOME/bin:$PATH"

exec python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --quantization compressed-tensors \
    --dtype bfloat16 \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.90 \
    --trust-remote-code \
    --enforce-eager \
    --port "$PORT" \
    --served-model-name "$SERVED_NAME" \
    --mamba-ssm-cache-dtype float16 \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    "$@"
