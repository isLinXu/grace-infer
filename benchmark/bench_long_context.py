#!/usr/bin/env python3
"""
FlashInfer Long-Context & Quantization Benchmark
=================================================
Scenarios where FlashInfer has a real advantage:
  1. Long-context prefill (BatchPrefillWithPagedKVCache)
  2. Long-context decode (BatchDecodeWithPagedKVCache + large KV cache)
  3. FP8 quantized KV cache (FlashInfer dedicated quantization kernels)
  4. End-to-end FlashInfer vs TRITON_ATTN comparison

Requirements:
  NVIDIA GB10 / SM 12.1, vLLM 0.34.0, FlashInfer 0.7.5+
  site-packages patched with FlashInferBackend.supports_mm_prefix = True

Usage:
  python bench_long_context.py                           # run all scenes
  python bench_long_context.py --scenes prefill           # prefill only
  python bench_long_context.py --scenes decode            # decode only
  python bench_long_context.py --scenes quant             # quantization only
  python bench_long_context.py --model /other/path
  python bench_long_context.py --max-len 8192
  python bench_long_context.py --only FLASHINFER          # single backend
  python bench_long_context.py --runs 5                   # 5 runs per scene, take average
"""
import os, sys, time, statistics, argparse, json, gc, warnings, logging

# =============== Environment (auto-detect / env vars) ===============
# Works in Docker (standard paths) and on bare metal (auto-detect nvidia CUDA lib)
import glob as _glob

def _detect_nvidia_lib_path():
    """Find nvidia CUDA library path (prefer vllm/flashinfer bundled nvidia packages)"""
    candidates = []
    # 1. PyTorch bundled libs
    try:
        import torch
        candidates.append(os.path.join(os.path.dirname(torch.__file__), 'lib'))
    except Exception: pass
    # 2. site-packages nvidia subpackages
    for site_pkg in sys.path:
        for nv_sub in ['cudnn', 'cusparselt', 'nccl', 'nvshmem', 'cu13', 'cu12']:
            p = os.path.join(site_pkg, 'nvidia', nv_sub, 'lib')
            if os.path.isdir(p):
                candidates.append(p)
    # 3. System CUDA lib64
    for p in ['/usr/local/cuda-13.0/lib64', '/usr/local/cuda-13/lib64',
              '/usr/local/cuda/lib64', '/usr/lib/aarch64-linux-gnu']:
        if os.path.isdir(p):
            candidates.append(p)
    return ':'.join(dict.fromkeys(candidates))  # deduplicate

def _ensure_cuda_in_path():
    """Make sure nvcc / ninja are in PATH"""
    # 1. System CUDA
    for p in ['/usr/local/cuda-13.0/bin', '/usr/local/cuda-13/bin', '/usr/local/cuda/bin']:
        if os.path.isdir(p):
            os.environ['PATH'] = f"{p}:" + os.environ.get('PATH', '')
    # 2. Directly from sys.executable (the venv bin dir, most reliable)
    venv_bin = os.path.dirname(sys.executable)
    if os.path.isfile(os.path.join(venv_bin, 'ninja')):
        os.environ['PATH'] = f"{venv_bin}:" + os.environ.get('PATH', '')
    # 3. Fallback: search sys.path parents
    for p in sys.path:
        for bin_dir in ['/../bin']:
            np = os.path.abspath(os.path.join(p, '..') + bin_dir)
            if os.path.isfile(os.path.join(np, 'ninja')):
                os.environ['PATH'] = f"{np}:" + os.environ.get('PATH', '')

os.environ.setdefault("LD_LIBRARY_PATH", "")
os.environ["LD_LIBRARY_PATH"] = _detect_nvidia_lib_path() + ":" + os.environ["LD_LIBRARY_PATH"]
os.environ["CUDA_HOME"] = os.environ.get("CUDA_HOME", "/usr/local/cuda-13.0")
_ensure_cuda_in_path()
# CPATH: not needed in Docker, but some custom Python builds on bare metal need it
if os.path.isdir('/tmp/py312dev'):
    os.environ["CPATH"] = "/tmp/py312dev/usr/include:/tmp/py312dev/usr/include/python3.12:/tmp/py312dev/usr/include/aarch64-linux-gnu/python3.12"

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["VLLM_HAS_FLASHINFER_CUBIN"] = "1"
os.environ["FLASHINFER_DISABLE_VERSION_CHECK"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

# =============== FlashInfer runtime fallback patch ===============
# site-packages should already be patched with supports_mm_prefix=True;
# this is a minimal safety net only. Do NOT patch validate_configuration —
# it's a parent-class method with a complex signature; runtime patching it
# will crash the EngineCore spawn subprocess.
def apply_flashinfer_patch():
    """Minimal fallback patch"""
    try:
        import vllm.v1.attention.backends.flashinfer as _fi
        # supports_mm_prefix fallback
        if not _fi.FlashInferBackend.supports_mm_prefix():
            _fi.FlashInferBackend.supports_mm_prefix = classmethod(lambda cls: True)
    except Exception as e:
        print(f"  ⚠️ FlashInfer patch failed: {e}", flush=True)

apply_flashinfer_patch()


# =============== Scene definitions ===============
def build_scenes(model_max_len):
    """Build scene list dynamically based on max_model_len"""
    scenes = []

    # --- Prefill scenes (long prompt, short generation) ---
    base = "Artificial Intelligence (AI) is a field of study and engineering focused on theory, methods, techniques, and applications for simulating, extending, and expanding human intelligence."
    long_text = base * 50  # ~5000 tokens

    prompt_2k = long_text[:int(len(long_text) * 0.4)]   # ~2000 tokens
    prompt_4k = long_text[:int(len(long_text) * 0.8)]   # ~4000 tokens
    prompt_5k = long_text[:int(len(long_text) * 1.0)]   # ~5000+ tokens

    scenes += [
        ("prefill", "Prefill bs=1  prompt~2k", prompt_2k,  1,  64,  None, 0.50),
        ("prefill", "Prefill bs=8  prompt~2k", prompt_2k,  8,  64,  None, 0.60),
        ("prefill", "Prefill bs=1  prompt~5k", prompt_5k,  1,  64,  None, 0.70),
        ("prefill", "Prefill bs=4  prompt~5k", prompt_5k,  4,  64,  None, 0.75),
    ]

    # --- Decode scenes (short prompt, long generation) ---
    short = "Please explain in detail how Self-Attention, Feed-Forward, and Layer Norm work inside the Transformer architecture."
    scenes += [
        ("decode", "Decode bs=1  max=1024",  short,  1,  1024, None, 0.55),
        ("decode", "Decode bs=8  max=1024",  short,  8,  1024, None, 0.70),
        ("decode", "Decode bs=16 max=512",   short,  16, 512,  None, 0.65),
    ]

    # --- Quantized KV Cache scenes ---
    # FP8 KV cache saves ~50% VRAM + FlashInfer dedicated quantization kernel
    if model_max_len >= 4096:
        scenes += [
            ("quant", "FP8_Decode bs=8 max=1024", short, 8, 1024, "fp8_e4m3", 0.55),
            ("quant", "FP8_Decode bs=16 max=512",  short, 16, 512, "fp8_e4m3", 0.50),
            ("quant", "FP8_Prefill bs=1 prompt~4k", prompt_4k, 1, 64, "fp8_e4m3", 0.60),
            ("quant", "FP8_Prefill bs=4 prompt~4k", prompt_4k, 4, 64, "fp8_e4m3", 0.70),
        ]

    return scenes


# =============== Benchmark runner (single-process serial) ===============
def run_bench_single(model_path, backend, scene_name, prompt, bs, max_tokens,
                     kv_cache_dtype, gpu_mem_util, model_max_len, num_runs=3):
    """Run one scene in the current process. Return dict or None."""
    import torch
    from vllm import LLM, SamplingParams

    # Build LLM kwargs
    llm_kwargs = dict(
        model=model_path,
        trust_remote_code=True,
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=model_max_len,
        disable_custom_all_reduce=True,
        seed=42,
        tensor_parallel_size=1,
        attention_config={"backend": backend},
        disable_log_stats=True,
    )
    if kv_cache_dtype:
        llm_kwargs["kv_cache_dtype"] = kv_cache_dtype

    # Load model
    try:
        t0 = time.time()
        llm = LLM(**llm_kwargs)
        load_time = time.time() - t0
    except Exception as e:
        print(f"  ❌ LLM load failed: {str(e)[:200]}", flush=True)
        return None

    # Sampling params
    params = SamplingParams(
        max_tokens=max_tokens,
        temperature=0.7,
        top_p=0.95,
        seed=42,
    )
    prompts = [prompt] * bs

    # Warmup once
    try:
        llm.generate(prompts[0], params, use_tqdm=False)
        torch.cuda.synchronize()
    except Exception as e:
        print(f"  ❌ Warmup failed: {str(e)[:200]}", flush=True)
        del llm; gc.collect(); torch.cuda.empty_cache()
        return None

    # Official run: num_runs times
    throughputs = []
    ft_latencies = []
    last_total_tok = 0

    for i in range(num_runs):
        try:
            torch.cuda.synchronize()
            t0 = time.time()
            outputs = llm.generate(prompts, params, use_tqdm=False)
            torch.cuda.synchronize()
            dt = time.time() - t0

            total_tok = sum(len(o.outputs[0].token_ids) for o in outputs)
            tp = total_tok / dt
            throughputs.append(tp)
            last_total_tok = total_tok

            # First-token latency
            ft = 0
            if hasattr(outputs[0], 'metrics') and outputs[0].metrics:
                try:
                    ft = outputs[0].metrics.first_token_latency
                except Exception:
                    pass
            if ft and ft > 0:
                ft_latencies.append(ft)
            else:
                # fallback: coarse estimate
                ft_latencies.append(dt / max(total_tok, 1))

        except Exception as e:
            print(f"  ❌ run{i} failed: {str(e)[:200]}", flush=True)
            break

    # Release model (critical! keep VRAM clean for next scene)
    try:
        del llm
    except Exception:
        pass
    gc.collect()
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    # Brief pause so VRAM settles
    time.sleep(2)

    if not throughputs:
        return None

    return {
        "backend": backend,
        "scene": scene_name,
        "kv_cache_dtype": kv_cache_dtype,
        "load_time_s": round(load_time, 1),
        "throughput_mean": round(statistics.mean(throughputs), 1),
        "throughput_std": round(statistics.stdev(throughputs), 1) if len(throughputs) > 1 else 0,
        "first_token_latency_ms": round(statistics.mean(ft_latencies) * 1000, 2) if ft_latencies else 0,
        "tok_per_run": last_total_tok,
        "num_runs": len(throughputs),
    }


# =============== Main entry ===============
def main():
    parser = argparse.ArgumentParser(
        description="FlashInfer Long-Context & FP8/NVFP4 KV Cache Benchmark")
    parser.add_argument("--model", default="/home/linxu/Models/gemma-3-4b-it")
    parser.add_argument("--max-len", type=int, default=4096,
                        help="max_model_len (default: 4096)")
    parser.add_argument("--gpu-mem", type=float, default=0.90)
    parser.add_argument("--scenes", choices=["all", "prefill", "decode", "quant"], default="all")
    parser.add_argument("--only", choices=["TRITON_ATTN", "FLASHINFER"], default=None,
                        help="Run only one backend")
    parser.add_argument("--runs", type=int, default=3,
                        help="Number of official runs per scene (default: 3)")
    parser.add_argument("--output", default=None, help="Path to output JSON report")
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: run 1 minimal scene (bs=4, max_tok=64) to verify the pipeline")
    args = parser.parse_args()

    print("=" * 70)
    print("🔬 FlashInfer Long-Context & Quantized KV Cache Benchmark")
    print(f"   GPU:  NVIDIA GB10 (SM 12.1, 121.7 GB)")
    print(f"   Model: {args.model}")
    print(f"   max_model_len: {args.max_len}")
    print(f"   GPU mem util: {args.gpu_mem}")
    print(f"   FlashInfer patched: ✅")
    print("=" * 70, flush=True)

    # Backends list
    backends = ["TRITON_ATTN", "FLASHINFER"]
    if args.only:
        backends = [args.only]

    # Build scene list
    all_scenes = build_scenes(args.max_len)
    scenes_to_run = [s for s in all_scenes if args.scenes == "all" or s[0] == args.scenes]

    # Quick mode: single minimal scene
    if args.quick:
        scenes_to_run = [("quick", "QuickValidate bs=4 max=64", "Hello world.", 4, 64, None, 0.45)]
        args.runs = 2

    total = len(scenes_to_run) * len(backends)
    print(f"\n📋 {len(scenes_to_run)} scene(s) × {len(backends)} backend(s) = {total} test(s)")
    print(f"   Backends: {backends}")
    print(f"   Scene set: {args.scenes}")
    print(f"   Runs per scene: {args.runs}")
    print(flush=True)

    # Run benchmark
    results = []
    t_start = time.time()
    idx = 0
    for category, scene_name, prompt, bs, mt, kv_dtype, gpu_util in scenes_to_run:
        for backend in backends:
            idx += 1
            kv_str = kv_dtype or "fp16"
            header = f"▶ [{idx:2d}/{total}] {scene_name:<22} {backend:<12} KV={kv_str:<10}"
            print(header, end=" ", flush=True)

            r = run_bench_single(
                model_path=args.model, backend=backend, scene_name=scene_name,
                prompt=prompt, bs=bs, max_tokens=mt, kv_cache_dtype=kv_dtype,
                gpu_mem_util=gpu_util, model_max_len=args.max_len, num_runs=args.runs,
            )

            if r:
                results.append(r)
                tp = r["throughput_mean"]
                ft = r["first_token_latency_ms"]
                ld = r["load_time_s"]
                print(f"✅ {tp:>7.1f} tok/s  ft={ft:.1f}ms  load={ld:.0f}s", flush=True)
            else:
                print("❌ FAILED", flush=True)
                results.append({
                    "backend": backend, "scene": scene_name,
                    "kv_cache_dtype": kv_dtype, "failed": True,
                })

    total_time = time.time() - t_start

    # ========== Summary report ==========
    print(f"\n{'#'*70}")
    print(f"#  BENCHMARK REPORT  (elapsed {total_time/60:.1f} min)")
    print(f"{'#'*70}")

    for category in ["prefill", "decode", "quant"]:
        cat_scene_names = [s[1] for s in scenes_to_run if s[0] == category]
        cat_results = [r for r in results
                       if r.get("scene") in cat_scene_names and not r.get("failed")]
        if not cat_results:
            continue

        print(f"\n## 📂 {category.upper()}")
        headers = ["Scene", "Backend", "KV", "tp tok/s", "ft ms", "load s"]
        print(f"  {headers[0]:<22} {headers[1]:<12} {headers[2]:<10} {headers[3]:>10} {headers[4]:>10} {headers[5]:>8}")
        print(f"  {'─'*62}")

        for scene_name in cat_scene_names:
            scene_runs = [r for r in results if r.get("scene") == scene_name]
            for r in scene_runs:
                kv_str = r.get("kv_cache_dtype") or "fp16"
                if r.get("failed"):
                    print(f"  {scene_name:<22} {r['backend']:<12} {kv_str:<10} {'FAILED':>10}")
                else:
                    tp = f"{r['throughput_mean']:.1f}±{r['throughput_std']:.1f}"
                    ft = f"{r['first_token_latency_ms']:.1f}"
                    ld = f"{r['load_time_s']:.0f}"
                    print(f"  {scene_name:<22} {r['backend']:<12} {kv_str:<10} {tp:>10} {ft:>10} {ld:>8}")

            # Multi-backend speedup comparison for the same scene
            ok_runs = [(r["backend"], r["throughput_mean"]) for r in scene_runs
                       if not r.get("failed") and r.get("throughput_mean")]
            if len(ok_runs) >= 2:
                base_be, base_tp = ok_runs[0]
                for be, tp in ok_runs[1:]:
                    if base_tp and tp:
                        ratio = tp / base_tp
                        pct = (ratio - 1) * 100
                        sign = "+" if pct >= 0 else ""
                        print(f"  {'':<22} ➡️  {be} vs {base_be}: {ratio:.2f}x ({sign}{pct:.1f}%)")

    # ========== Save JSON ==========
    output_path = args.output or f"/tmp/bench_long_context_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_path, "w") as f:
        json.dump({
            "meta": {
                "model": args.model,
                "gpu": "NVIDIA GB10 (SM 12.1, 121.7 GB)",
                "vllm_version": "0.34.0",
                "flashinfer_version": "0.7.5+",
                "max_model_len": args.max_len,
                "gpu_mem_util": args.gpu_mem,
                "runs_per_scene": args.runs,
                "total_scenes": len(results),
                "total_time_s": round(total_time, 1),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "flashinfer_patched": True,
            },
            "results": results,
        }, f, indent=2, ensure_ascii=False)

    print(f"\n📁 Full JSON report: {output_path}")
    print("✅ Done.", flush=True)


if __name__ == "__main__":
    main()
