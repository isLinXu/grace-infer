# Contributing

Thanks for considering a contribution! Please read this before opening an Issue or PR.

## Environment

- **Hardware**: NVIDIA DGX Spark (Grace Blackwell, SM12.1) or equivalent aarch64 device
- **OS**: Ubuntu 24.04 (arm64) / Linux aarch64
- **CUDA**: 13.0+
- **Python**: 3.12
- **vLLM**: 0.34.0
- **FlashInfer**: 0.7.5+

This repo is tested on Grace Blackwell only. Compatibility with x86 / Grace-Hopper / other Blackwell SKUs is unknown.

## Code style

- Python: ruff (`line-length=100`, ignore `F401` unused imports)
- Shell: must pass `shellcheck`
- All Python scripts start with `#!/usr/bin/env python3`

## FlashInfer patch workflow

Do **not** edit vLLM site-packages directly. All patching goes through `scripts/apply_patch.py`:

```bash
python scripts/apply_patch.py --check    # status
python scripts/apply_patch.py           # apply
python scripts/apply_patch.py --revert  # undo
```

The tool auto-creates a `.bak` before patching. It is idempotent: already-patched files carry `PATCH_MARKER` and are skipped.

## Testing

```bash
# 1. Environment check
bash scripts/start.sh check

# 2. Patch verification
python scripts/apply_patch.py --verify

# 3. Benchmark quick mode (pipeline sanity check)
python benchmark/bench_long_context.py --quick

# 4. Full benchmark (~25 min)
python benchmark/bench_long_context.py --max-len 4096 --runs 3
```

## PR checklist

- [ ] New/changed code has a `# Grace Blackwell Note:` comment if it depends on specific hardware
- [ ] Python scripts pass `ruff check`
- [ ] Shell scripts pass `shellcheck`
- [ ] `apply_patch.py` idempotency tested (`--check` → `--verify` → `--check` again)
- [ ] `bench_long_context.py --quick` passes on Grace Blackwell for both backends

## Ideas for future work

- [ ] Multi TP / EP distributed inference
- [ ] NVFP4 weight quantization + FlashInfer FP4 GEMM
- [ ] MoE model EP parallelism (qwen3-moe / gemma4)
- [ ] Grace UMA CPU offload fine-tuning
- [ ] Pre-compile FlashInfer cubin into the Docker image (avoid first-load JIT)
- [ ] Larger `max_model_len` (16k+ / 32k+) tests
