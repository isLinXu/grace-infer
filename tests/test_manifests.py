import os
from pathlib import Path

from grace_infer.backends.vllm import build_argv
from grace_infer.registry import load_models, load_runtimes, resolve_runtime

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_shipped_manifests_load():
    models = load_models(ROOT)
    runtimes = load_runtimes(ROOT)
    assert {"qwen4-35b-a3b", "inkling-2-mini"} <= set(models)
    assert {"vllm-0-34", "vllm-nightly", "transformers"} <= set(runtimes)


def test_qwen4_argv_matches_current_script():
    model = load_models(ROOT)["qwen4-35b-a3b"]
    runtime = resolve_runtime(model, ROOT)
    argv = build_argv(model, runtime, {})
    joined = " ".join(argv)
    for expected in ("--language-model-only", "--max-model-len 1048576",
                     "--max-num-seqs 32", "--max-num-batched-tokens 4096",
                     "--gpu-memory-utilization 0.7", "--kv-cache-dtype nvfp4",
                     "--enable-prefix-caching", "--tool-call-parser qwen4",
                     "--reasoning-parser qwen4"):
        assert expected in joined
