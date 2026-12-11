#!/bin/bash
# ============================================================================
# Qwen4-35B-A3B launcher — thin wrapper over `grace-infer serve`
# ============================================================================
# Usage:
#   bash scripts/serve_qwen4.sh
#   bash scripts/serve_qwen4.sh --port 8001 --kv-dtype fp8 --max-len 65536
#   bash scripts/serve_qwen4.sh --api-key sk-... --detach
#   bash scripts/serve_qwen4.sh --dry-run
# ============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export GRACE_INFER_MANIFESTS="${GRACE_INFER_MANIFESTS:-$REPO_ROOT}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# 兼容旧脚本的环境变量覆盖；命令行参数放在后面，优先级更高。
LEGACY_ARGS=()
[[ -n "${API_KEY:-}" ]] && LEGACY_ARGS+=(--api-key "$API_KEY")
[[ -n "${HOST:-}" ]] && LEGACY_ARGS+=(--host "$HOST")
[[ -n "${PORT:-}" ]] && LEGACY_ARGS+=(--port "$PORT")
[[ -n "${MAX_MODEL_LEN:-}" ]] && LEGACY_ARGS+=(--max-len "$MAX_MODEL_LEN")
[[ -n "${MAX_NUM_SEQS:-}" ]] && LEGACY_ARGS+=(--max-seqs "$MAX_NUM_SEQS")
[[ -n "${MAX_NUM_BATCHED_TOKENS:-}" ]] && LEGACY_ARGS+=(--max-batched-tokens "$MAX_NUM_BATCHED_TOKENS")
[[ -n "${GPU_MEM_UTIL:-}" ]] && LEGACY_ARGS+=(--gpu-mem "$GPU_MEM_UTIL")
[[ -n "${KV_DTYPE:-}" ]] && LEGACY_ARGS+=(--kv-dtype "$KV_DTYPE")

exec python3 -m grace_infer.cli serve qwen4-35b-a3b \
    ${LEGACY_ARGS[@]+"${LEGACY_ARGS[@]}"} "$@"
