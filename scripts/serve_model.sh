#!/bin/bash
# ============================================================================
# vLLM OpenAI-compatible server launcher
# ============================================================================
# Usage:
#   serve_model.sh --model /models/gemma-3-4b-it
#   serve_model.sh --model /models/qwen3-vl-2b --backend FLASHINFER --kv-dtype fp8_e4m3
#   serve_model.sh --config config.yaml
# ============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! " $* " =~ " --model " && ! " $* " =~ " --config " \
      && -d "${GRACE_INFER_MANIFESTS:-$REPO_ROOT}/models" ]]; then
    export GRACE_INFER_MANIFESTS="${GRACE_INFER_MANIFESTS:-$REPO_ROOT}"
    export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
    exec python3 -m grace_infer.cli serve "$@"
fi

# ---- Defaults (Grace Blackwell GB10 single-node tuning) ----
MODEL=""
BACKEND="FLASHINFER"                  # FlashInfer is the default for Blackwell
KV_DTYPE=""                            # empty = auto (FP16), options: fp8_e4m3 / fp8_e5m2 / nvfp4
MAX_MODEL_LEN=4096
GPU_MEM_UTIL=0.90
MAX_NUM_SEQS=256                       # GB10 has 128 GB VRAM, allow high concurrency
HOST="0.0.0.0"
PORT=8000
TRUST_REMOTE_CODE="--trust-remote-code"
CONFIG_FILE=""

# ---- CLI arg parsing ----
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)          MODEL="$2"; shift 2 ;;
        --backend)        BACKEND="$2"; shift 2 ;;
        --kv-dtype)       KV_DTYPE="$2"; shift 2 ;;
        --max-len)        MAX_MODEL_LEN="$2"; shift 2 ;;
        --gpu-mem)        GPU_MEM_UTIL="$2"; shift 2 ;;
        --max-seqs)       MAX_NUM_SEQS="$2"; shift 2 ;;
        --host)           HOST="$2"; shift 2 ;;
        --port)           PORT="$2"; shift 2 ;;
        --no-trust)       TRUST_REMOTE_CODE=""; shift ;;
        --config)         CONFIG_FILE="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ---- Override from config file (if provided) ----
if [[ -n "$CONFIG_FILE" && -f "$CONFIG_FILE" ]]; then
    echo "📄 Loading config: $CONFIG_FILE"
    # Use python to parse YAML (if available), otherwise skip
    if python -c "import yaml" 2>/dev/null; then
        eval "$(python -c "
import yaml, json
with open('$CONFIG_FILE') as f:
    c = yaml.safe_load(f) or {}
for k, v in c.items():
    print(f'{k.upper()}={json.dumps(v)}')
")"
    fi
fi

# ---- Required checks ----
if [[ -z "$MODEL" ]]; then
    echo "❌ Must specify --model /path/to/model"
    exit 1
fi
if [[ ! -d "$MODEL" ]]; then
    echo "❌ Model directory does not exist: $MODEL"
    exit 1
fi

echo ""
echo "================================================================"
echo "🚀 vLLM starting"
echo "================================================================"
echo "  Model:       $MODEL"
echo "  Backend:     $BACKEND"
echo "  KV dtype:    ${KV_DTYPE:-auto (FP16)}"
echo "  Max len:     $MAX_MODEL_LEN"
echo "  GPU mem:     ${GPU_MEM_UTIL}% GB10"
echo "  Host:        $HOST:$PORT"
echo "  CUDA:        $(nvcc --version | tail -1 2>/dev/null)"
echo "================================================================"
echo ""

# ---- Build vllm serve command ----
CMD=(
    vllm serve "$MODEL"
    --host "$HOST"
    --port "$PORT"
    --attention-backend "$BACKEND"
    --gpu-memory-utilization "$GPU_MEM_UTIL"
    --max-model-len "$MAX_MODEL_LEN"
    --max-num-seqs "$MAX_NUM_SEQS"
    --tensor-parallel-size 1
    --disable-custom-all-reduce
    --served-model-name "$(basename "$MODEL")"
    $TRUST_REMOTE_CODE
)

# Optional: KV cache dtype
if [[ -n "$KV_DTYPE" ]]; then
    CMD+=(--kv-cache-dtype "$KV_DTYPE")
fi

# Execute
echo "⚙️  Command: ${CMD[*]}"
echo ""
exec "${CMD[@]}"
