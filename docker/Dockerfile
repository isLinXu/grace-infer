# ============================================================================
# Grace Blackwell (DGX Spark) vLLM + FlashInfer inference server image
# ============================================================================
# Target hardware: NVIDIA DGX Spark (Grace Blackwell GB10, SM 12.1, aarch64)
# Build:  docker build --platform linux/arm64 -t vllm-blackwell:0.1 .
# Run:    docker run --gpus all -p 8000:8000 -v /path/to/models:/models vllm-blackwell:0.1
# ============================================================================

FROM --platform=linux/arm64 vllm/vllm-openai:latest

# ---- Environment variables (Grace Blackwell / FlashInfer / V1 Engine) ----
ENV DEBIAN_FRONTEND=noninteractive
ENV CUDA_HOME=/usr/local/cuda-13.0
ENV PATH=/usr/local/cuda-13.0/bin:/usr/local/bin:/usr/bin:/bin:$PATH
ENV VLLM_WORKER_MULTIPROC_METHOD=spawn
ENV VLLM_HAS_FLASHINFER_CUBIN=1
ENV FLASHINFER_DISABLE_VERSION_CHECK=1
ENV VLLM_USE_FLASHINFER_SAMPLER=1
ENV PYTHONUNBUFFERED=1
ENV VLLM_ATTENTION_BACKEND=FLASHINFER

# ---- System dependencies ----
RUN apt-get update && apt-get install -y --no-install-recommends \
        cuda-toolkit-13-0 \
        build-essential \
        ninja-build \
        git \
        curl \
        ca-certificates \
        python3.12-dev \
    && rm -rf /var/lib/apt/lists/*

# Verify nvcc / ninja
RUN nvcc --version && ninja --version

# ---- Python dependency upgrade ----
# Note: vllm-openai:latest ships vLLM; we pin FlashInfer explicitly.
RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir \
        "flashinfer-python==0.7.5.post1" \
        "vllm==0.34.0" \
        "torch==2.15.0+cu132" --index-url https://download.pytorch.org/whl/cu132

# ---- FlashInfer site-packages patch (CRITICAL!) ----
# gemma3 / Qwen3-VL multimodal models need FlashInfer to accept mm_prefix.
# Original FlashInferBackend.supports_mm_prefix() returns False.
COPY scripts/apply_patch.py /tmp/apply_patch.py
RUN python /tmp/apply_patch.py && rm /tmp/apply_patch.py

# ---- Smoke test ----
RUN python -c "
import vllm, flashinfer, torch
print(f'vLLM: {vllm.__version__}')
print(f'FlashInfer: {flashinfer.__version__}')
print(f'PyTorch: {torch.__version__}')
from vllm.v1.attention.backends.flashinfer import FlashInferBackend
print(f'FlashInfer supports_mm_prefix: {FlashInferBackend.supports_mm_prefix()}')
"

# ---- Working directory ----
WORKDIR /workspace

# ---- Entry point scripts ----
COPY scripts/start.sh /usr/local/bin/start.sh
COPY scripts/serve_model.sh /usr/local/bin/serve_model.sh
RUN chmod +x /usr/local/bin/start.sh /usr/local/bin/serve_model.sh

# ---- Benchmark tools ----
COPY scripts/bench_long_context.py /workspace/bench_long_context.py
COPY scripts/config.example.yaml /workspace/config.example.yaml

# ---- Health check ----
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000 8001

# Default entry: interactive shell
CMD ["/bin/bash"]
