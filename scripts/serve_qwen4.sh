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

exec python3 -m grace_infer.cli serve qwen4-35b-a3b "$@"
