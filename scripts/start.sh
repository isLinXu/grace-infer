#!/bin/bash
# ============================================================================
# Grace Blackwell vLLM + FlashInfer unified entry point
# ============================================================================
# Usage:
#   ./start.sh                              # interactive (patch + shell)
#   ./start.sh serve --model /models/gemma  # launch OpenAI-compatible server
#   ./start.sh benchmark                    # run long-context / quantization benchmark
#   ./start.sh check                        # inspect environment status
#   ./start.sh patch                        # FlashInfer patch only
# ============================================================================
set -euo pipefail

# ---- Auto FlashInfer patch (idempotent) ----
do_patch() {
    echo "🔧 FlashInfer mm_prefix patch..."
    python /usr/local/bin/apply_patch.py --verify 2>/dev/null || \
        python /usr/local/bin/apply_patch.py
}

case "${1:-interactive}" in
    serve)
        do_patch
        shift  # consume "serve"
        exec /usr/local/bin/serve_model.sh "$@"
        ;;
    benchmark)
        do_patch
        shift
        cd /workspace
        exec python bench_long_context.py "$@"
        ;;
    check)
        echo "===== Environment check ====="
        echo "OS: $(uname -m) $(cat /etc/os-release | head -1)"
        echo "CUDA: $(nvcc --version 2>/dev/null | tail -1 || echo 'no nvcc')"
        python --version
        python -c "import torch; print(f'PyTorch {torch.__version__}, SM {torch.cuda.get_device_capability(0)}')" 2>/dev/null || true
        python -c "import vllm; print(f'vLLM {vllm.__version__}')" 2>/dev/null || true
        python -c "import flashinfer; print(f'FlashInfer {flashinfer.__version__}')" 2>/dev/null || true
        python /usr/local/bin/apply_patch.py --check 2>/dev/null || true
        ;;
    patch)
        do_patch
        ;;
    *)
        do_patch
        echo "✅ Environment ready. Usage:"
        echo "  $0 serve --model /path/to/model [options]"
        echo "  $0 benchmark [options]"
        echo "  $0 check"
        echo "  $0 patch"
        exec /bin/bash
        ;;
esac
