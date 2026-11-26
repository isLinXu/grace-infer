<div align="center">

# grace-infer

**vLLM + FlashInfer inference toolkit — built for NVIDIA Grace Blackwell**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![vLLM](https://img.shields.io/badge/vLLM-0.34.0-green.svg)](https://github.com/vllm-project/vllm)
[![FlashInfer](https://img.shields.io/badge/FlashInfer-0.7.5-orange.svg)](https://github.com/flashinfer-ai/flashinfer)
[![Arch](https://img.shields.io/badge/arch-aarch64-black.svg)](https://developer.nvidia.com/blog/nvidia-grace-blackwell/)
[![GPU](https://img.shields.io/badge/GPU-GB10%20%28SM12.1%29-red.svg)](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)

[Features](#-features) • [Hardware](#%EF%B8%8F-hardware) • [Quick Start](#-quick-start) • [Docker](#-docker) • [Benchmark](#-benchmark) • [FAQ](#-faq)

---

*Out-of-the-box LLM / VLM inference stack for Grace Blackwell (DGX Spark) — Dockerfile, mandatory FlashInfer patch, long-context + FP8/NVFP4 benchmark*

</div>

---

## ✨ Features

| Capability                | Description                                                                                      |
|---------------------------|--------------------------------------------------------------------------------------------------|
| 🚀 FlashInfer vLLM deploy | FlashInfer 0.7.5 + vLLM 0.34.0, tuned for Blackwell SM12.1                                       |
| 🎯 Multimodal models      | gemma-3 / Qwen3-VL / llava mm_prefix models — **FlashInfer rejection is fixed**                |
| 📦 One-shot patch tool    | `scripts/apply_patch.py`: idempotent patch / check / revert                                       |
| 🐳 Docker image           | `docker/Dockerfile` builds the Grace Blackwell aarch64 image, patch applied at build time        |
| 📏 Benchmark suite        | Long-context prefill / decode + FP8 / NVFP4 quantized KV cache                                    |
| 🔄 Portable environment   | Reproducible venv + patch, works across DGX Spark machines                                       |

---

## 🖥️ Hardware

This project is designed for NVIDIA Grace Blackwell (DGX Spark):

```
┌──────────────────────────────────────────────────┐
│  DGX Spark                                        │
│  ┌────────────────────────────────────────────┐  │
│  │  Grace Blackwell GB10 GPU   (SM 12.1)     │  │
│  │  Native: FP8 E4M3/E5M2, NVFP4, FP6       │  │
│  │  Unified memory: 128 GB LPDDR5x (UMA)     │  │
│  │  Bandwidth: 273 GB/s                      │  │
│  └────────────────────────────────────────────┘  │
│  ┌────────────────────────────────────────────┐  │
│  │  Grace CPU    (20-core ARM Cortex-X925)    │  │
│  └────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────┘
```

> ⚠️ **aarch64 only**. Docker image must be built with `--platform linux/arm64`. x86 machines cannot run the image (but can build it via buildx).

---

## 🚀 Quick Start (bare metal)

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/grace-infer.git
cd grace-infer

# 2. Create venv
python3.12 -m venv venv && source venv/bin/activate

# 3. Install vLLM + FlashInfer (Grace Blackwell pinned versions)
pip install torch==2.15.0+cu132 --index-url https://download.pytorch.org/whl/cu132
pip install "vllm==0.34.0" "flashinfer-python==0.7.5.post1" ninja

# 4. Auto FlashInfer patch (idempotent, auto-backup)
python scripts/apply_patch.py --verify
# ✅ Verified: supports_mm_prefix() = True

# 5. Launch OpenAI-compatible server
bash scripts/start.sh serve \
  --model /path/to/gemma-3-4b-it \
  --kv-dtype fp8_e4m3 \
  --backend FLASHINFER \
  --port 8000

# 6. Call it
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma-3-4b-it", "messages": [{"role": "user", "content": "hi"}]}'
```

---

## 🐳 Docker

```bash
# Build (one-time, ~10 min)
docker build --platform linux/arm64 -t grace-infer:0.1 docker/

# Run (auto-patch + vLLM serve)
docker run --gpus all -p 8000:8000 \
  -v /path/to/models:/models \
  grace-infer:0.1 start.sh serve \
    --model /models/gemma-3-4b-it \
    --kv-dtype fp8_e4m3
```

### What's in the Dockerfile

| Component                        | Version      | Notes                                                           |
|----------------------------------|--------------|-----------------------------------------------------------------|
| vLLM                             | 0.34.0       | V1 Engine, FlashInfer / TritonAttn / FlashAttn backends          |
| FlashInfer                       | 0.7.5.post1  | FP8/NVFP4 quantization kernels, SM12.1 tuned                    |
| PyTorch                          | 2.15.0+cu132 | CUDA 13.2 runtime                                                |
| CUDA Toolkit                     | 13.0         | nvcc + ninja — required for FlashInfer first-load JIT compile    |
| FlashInfer mm_prefix patch       | ✅           | Applied during image build                                       |

---

## 📏 Benchmark

### Quick validation (2 min)

```bash
python benchmark/bench_long_context.py --quick
# Scene: bs=4 max=64, two backends (TRITON_ATTN / FLASHINFER)
# Output: JSON + terminal table
```

### Full scene matrix (~25 min)

```bash
python benchmark/bench_long_context.py \
  --max-len 4096 \
  --runs 3 \
  --output ./bench_report.json
```

### Scene matrix

| Category | Scene                    | Notes                                  |
|----------|--------------------------|----------------------------------------|
| **prefill** | bs=1/8 prompt~2k      | Short generation (max_tok=64)          |
|          | bs=1/4 prompt~5k         | Longer context                         |
| **decode**  | bs=1 max=1024          | Long sequence decode                   |
|          | bs=8/16 max=512/1024     | High concurrency                       |
| **quant**   | FP8_KV decode + prefill| fp8_e4m3 KV cache, saves ~50% VRAM    |

### Sample output

```
## DECODE
  Scene                    Backend       KV           tp tok/s   ft ms  load s
  Decode bs=8  max=1024    TRITON_ATTN  fp16         183.3±2.1      8.7     53s
  Decode bs=8  max=1024    FLASHINFER   fp16         178.8±3.5      8.9     84s
                           ➡️  FLASHINFER vs TRITON_ATTN: 0.98x (-2.5%)

## QUANT
  FP8_Decode bs=8 max=1024 TRITON_ATTN  fp8_e4m3      201.5±1.8      7.5     48s
  FP8_Decode bs=8 max=1024 FLASHINFER   fp8_e4m3      196.2±2.9      7.7     72s
                           ➡️  FLASHINFER vs TRITON_ATTN: 0.97x (-2.6%)
```

### Why is the gap so small?

gemma-3-4b decode on a single GB10 is **memory-bandwidth-bound**, so both backends land close.
FlashInfer really shines when:

- **Prefill 5k+ tokens** — `BatchPrefillWithPagedKVCache` kernel takes over
- **NVFP4 KV cache** — hardware-accelerated FP4 read/write
- **Weight quantization + larger models** — FlashInfer FP4 GEMM

---

## 🔧 FlashInfer Patch Tool

### Why the patch is needed

FlashInfer upstream: `FlashInferBackend.supports_mm_prefix() → False`

This causes **all multimodal models** (gemma-3-mm / Qwen3-VL / llava-onevision, etc.) to be rejected
by the FlashInfer attention backend and silently fall back to TRITON_ATTN.

### Tool

```bash
python scripts/apply_patch.py              # apply patch (idempotent)
python scripts/apply_patch.py --check      # report current status only
python scripts/apply_patch.py --verify     # verify immediately after patching
python scripts/apply_patch.py --revert     # restore from .bak
python scripts/apply_patch.py --file /path/to/flashinfer.py  # target explicit file
```

### What the patch changes

```python
# Before (flashinfer.py)
@classmethod
def supports_mm_prefix(cls) -> bool:
    return False

# After
@classmethod
def supports_mm_prefix(cls) -> bool:
    # GRACE-INFER:FLASHINFER_MM_PREFIX_PATCH
    # Allow multimodal models (gemma-3 / Qwen3-VL / llava) to use FlashInfer attention.
    # Original AttentionBackend.supports_mm_prefix returns False.
    return True
```

### Safety

- ✅ **Idempotent**: marked with `PATCH_MARKER`; already-patched files are skipped
- ✅ **Auto-backup**: creates `flashinfer.py.bak` before patching
- ✅ **Revertible**: `--revert` restores the original

---

## 📁 Repository structure

```
grace-infer/
├── LICENSE                             # MIT
├── README.md
├── CONTRIBUTING.md
├── .gitignore
├── .github/
│   ├── topic.yml
│   └── workflows/lint.yml
├── docker/
│   └── Dockerfile                      # aarch64 Grace Blackwell image
├── scripts/
│   ├── apply_patch.py                  # FlashInfer mm_prefix patch tool
│   ├── start.sh                        # Unified entry: serve / benchmark / check / patch
│   ├── serve_model.sh                  # vLLM OpenAI server launcher
│   └── config.example.yaml             # Config template
├── benchmark/
│   └── bench_long_context.py           # Long-context + FP8/NVFP4 benchmark
└── docs/
    ├── flashinfer_patch.md             # Patch technical details
    └── hardware_matrix.md              # Blackwell support matrix
```

---

## ❓ FAQ

<details>
<summary><b>Q: Why is it called grace-infer?</b></summary>
Short for Grace (CPU) + Blackwell (GPU) architecture. "Infer" = inference serving.
</details>

<details>
<summary><b>Q: Can I run this on x86?</b></summary>
No. Grace Blackwell is aarch64; the Docker image requires `--platform linux/arm64`.
You **can** build the arm64 image on x86 via buildx, though.
</details>

<details>
<summary><b>Q: FlashInfer JIT compile is slow?</b></summary>
First model load does an on-the-fly SM121 kernel compile (~10–30 s). The Dockerfile already ships
CUDA Toolkit 13.0 + ninja. Subsequent loads of the same model / same `max_model_len` hit the cache.
</details>

<details>
<summary><b>Q: EngineCore spawn "bootstrap phase" error?</b></summary>
LLM must be launched inside `if __name__ == "__main__":`. `bench_long_context.py` handles this correctly.
</details>

<details>
<summary><b>Q: Not enough VRAM?</b></summary>
Grace Blackwell has 128 GB coherent UMA; vLLM offloads to CPU automatically.
Lower GPU utilization with `--gpu-mem 0.70`.
</details>

<details>
<summary><b>Q: Which models are verified?</b></summary>
gemma-3-4b-it ✅ | Qwen3-VL-2B ✅ | llava-onevision ✅ | llava-1.5 ✅ | MGM-2B ✅ (gemma3-based)
</details>

---

## 📚 References

- [vLLM Documentation](https://docs.vllm.ai/)
- [FlashInfer GitHub](https://github.com/flashinfer-ai/flashinfer)
- [NVIDIA DGX Spark Developer Guide](https://developer.nvidia.com/build-spark)
- [Grace Blackwell Whitepaper](https://www.nvidia.com/content/dam/en-zz/Solutions/dgx-spark/nvidia-gb10-superchip-whitepaper.pdf)

---

## 📝 Cite

```bibtex
@misc{grace-infer,
  author = {grace-infer contributors},
  title  = {grace-infer: vLLM + FlashInfer toolkit for NVIDIA Grace Blackwell},
  year   = {2025},
  url    = {https://github.com/YOUR_USERNAME/grace-infer}
}
```

---

<div align="center">

**MIT Licensed** • Built with ❤️ for NVIDIA Grace Blackwell

</div>
