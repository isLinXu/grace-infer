#!/bin/bash
# ============================================================================
# Qwen4-35B-A3B (FP8) launcher for DGX Spark / GB10
# ============================================================================
# Requires the nightly vLLM venv (Qwen4MoeForConditionalGeneration is only
# mapped to the qwen4_exp implementation in vLLM >= nightly 0.35.0rc1.dev597):
#   python3.12 -m venv /home/linxu/llm_infer_qwen4
#   pip install "vllm==0.35.0rc1.dev597+g2ef14f90f" \
#     --extra-index-url https://wheels.vllm.ai/nightly
#
# Usage:
#   bash scripts/serve_qwen4.sh
#   bash scripts/serve_qwen4.sh --port 8001 --max-len 65536 --kv-dtype fp8
# ============================================================================
set -euo pipefail

VENV="${VENV:-/home/linxu/llm_infer_qwen4}"
MODEL="${MODEL:-/home/linxu/Models/Qwen4-35B-A3B-FP8}"
SERVED_NAME="${SERVED_NAME:-Qwen4-35B-A3B}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.70}"
KV_DTYPE="${KV_DTYPE:-nvfp4}"
API_KEY="${API_KEY:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)      MODEL="$2"; shift 2 ;;
        --port)       PORT="$2"; shift 2 ;;
        --host)       HOST="$2"; shift 2 ;;
        --max-len)    MAX_MODEL_LEN="$2"; shift 2 ;;
        --max-seqs)   MAX_NUM_SEQS="$2"; shift 2 ;;
        --gpu-mem)    GPU_MEM_UTIL="$2"; shift 2 ;;
        --kv-dtype)   KV_DTYPE="$2"; shift 2 ;;
        --api-key)    API_KEY="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

EXTRA_ARGS=()
if [[ -n "$API_KEY" ]]; then
    EXTRA_ARGS+=(--api-key "$API_KEY")
fi

# ---- Triton needs Python headers; no root on this box, so headers are
# ---- unpacked from the Ubuntu debs and injected via CPATH.
PYDEV="${PYDEV:-/tmp/pydev}"
if [[ ! -f "$PYDEV/usr/include/python3.12/Python.h" ]]; then
    echo "❌ Python headers not found in $PYDEV"
    echo "   Fix: cd /tmp && apt-get download libpython3.12-dev python3.12-dev && \\"
    echo "        dpkg -x libpython3.12-dev_*.deb /tmp/pydev && dpkg -x python3.12-dev_*.deb /tmp/pydev"
    exit 1
fi
export CPATH="$PYDEV/usr/include/python3.12:$PYDEV/usr/include"

if [[ ! -x "$VENV/bin/vllm" ]]; then
    echo "❌ vLLM not found at $VENV/bin/vllm"
    exit 1
fi
if [[ ! -d "$MODEL" ]]; then
    echo "❌ Model directory does not exist: $MODEL"
    exit 1
fi

echo "================================================================"
echo "🚀 Qwen4-35B-A3B serving"
echo "  Model:      $MODEL"
echo "  vLLM:       $("$VENV/bin/vllm" --version 2>/dev/null | tail -1)"
echo "  KV dtype:   $KV_DTYPE"
echo "  Max len:    $MAX_MODEL_LEN"
echo "  GPU mem:    $GPU_MEM_UTIL"
echo "  Endpoint:   http://$HOST:$PORT/v1"
if [[ -n "$API_KEY" ]]; then
    echo "  Auth:       API key required (Authorization: Bearer ...)"
else
    echo "  Auth:       NONE (open access)"
fi
echo "================================================================"

# --language-model-only: driver 580.x is older than the R595+ required by the
# vision encoder's FlashAttention PTX JIT, so text-only on this host.
exec "$VENV/bin/vllm" serve "$MODEL" \
    --served-model-name "$SERVED_NAME" \
    --trust-remote-code \
    --language-model-only \
    --tensor-parallel-size 1 \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --kv-cache-dtype "$KV_DTYPE" \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --host "$HOST" \
    --port "$PORT" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
