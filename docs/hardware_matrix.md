# Grace Blackwell Hardware Support Matrix

## GPU: GB10 (SM 12.1)

| Feature                  | Hardware native | vLLM 0.34.0              | FlashInfer 0.7.5        | Status                     |
|--------------------------|-----------------|--------------------------|-------------------------|----------------------------|
| FP16 / BF16 attention    | ✅              | ✅ FlashAttn2 / TritonAttn| ✅                      | ✅ Default path             |
| FP8 E4M3 KV cache        | ✅              | ✅                       | ✅ fp8_quantization      | ✅ **Recommended**          |
| FP8 E5M2 KV cache        | ✅              | ✅                       | ✅ fp8_quantization      | ✅                         |
| NVFP4 KV cache           | ✅              | ✅                       | ✅ nvfp4_attention_sm120 | ✅                         |
| NVFP4 weight quantization| ✅              | ✅                       | ✅ fp4_gemm             | ⚠️ Requires extra quant step|
| FP6 MXFP6                | ✅              | ❌ (upcoming)            | ❌                      | 🔜                         |
| FP6 AQLM / HQQ           | ✅              | ❌ (upcoming)            | ❌                      | 🔜                         |
| MoE EP parallelism       | ✅ Grace UMA    | ✅                       | ❌                      | ⚠️ vLLM MoE backend limit  |
| Speculative decoding     | ✅              | ✅                       | ✅ (draft kernel)       | ✅                         |
| mm_prefix attention      | ✅              | ✅                       | ⚠️ **Needs patch**      | ⚠️ Fixed via apply_patch.py|

## CPU: Grace ARM 20-core

vLLM Grace-Hopper / Grace-Blackwell use coherent UMA for CPU offload.

| Feature                    | Hardware                  | vLLM               | Status                      |
|----------------------------|---------------------------|--------------------|-----------------------------|
| Unified GPU↔CPU memory     | 128 GB LPDDR5x coherent   | automatic          | ✅ Grace UMA auto-offload   |
| CPU weight offload         | Grace CPU                 | `--offload-weight` | ✅                           |
| CPU KV cache offload       | Grace CPU                 | vLLM V1 automatic  | ✅                           |
| aarch64 native compilation | ✅                        | ✅                 | ✅ Docker `--platform linux/arm64` |

## Verified scenes (gemma-3-4b-it, GB10)

| Scene                    | TRITON_ATTN | FLASHINFER | Speedup |
|--------------------------|------------|------------|---------|
| decode bs=1 max=128      | 17.8 tok/s | 19.1 tok/s | **+7.3%** |
| decode bs=8 max=256      | 183.3 tok/s| 178.8 tok/s| -2.5%   |
| decode bs=16 max=256     | 352.2 tok/s| 350.5 tok/s| -0.5%   |
| FP8_KV bs=8 max=256      | 86.8 tok/s | 72.4 tok/s | -16.6%  |

**Observation:** gemma-3-4b decode on a single GB10 is **memory-bandwidth-bound**,
so the two attention backends are naturally close. FlashInfer provides real wins when:

1. **Prefill 5k+ tokens** — `BatchPrefillWithPagedKVCache` kernel advantage
2. **Larger models + weight quantization** — FlashInfer FP4 GEMM
3. **NVFP4 KV cache** — hardware-native FP4 read/write acceleration

## Docker image sizes

| Layer                                        | Size   | Notes                               |
|----------------------------------------------|--------|-------------------------------------|
| vllm/vllm-openai:latest (arm64)              | ~8 GB  | Base vLLM + PyTorch                 |
| CUDA Toolkit 13.0                            | +~1.5 GB | nvcc + ninja (FlashInfer JIT needs)|
| FlashInfer 0.7.5                             | +~200 MB | Python wheel                        |
| Application scripts                          | +~20 KB | grace-infer scripts/                |
| **Total**                                    | **~9.7 GB** |                                   |

## Known limitations

1. **aarch64 only** — x86 machines cannot run Grace Blackwell images
2. **CUDA 13.2** — PyTorch 2.15+cu132 ships runtime driver; host Driver ≥ 560 required
3. **FlashInfer JIT** — First model load compiles SM121 kernels in 10–30 s (pre-compile with download-kernels)
4. **MoE EP** — vLLM 0.34.0 + FlashInfer do not yet cover all MoE backend combinations
