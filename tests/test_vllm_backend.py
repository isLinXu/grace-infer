from grace_infer.backends.vllm import build_argv, build_env
from grace_infer.schema import parse_model, parse_runtime

RUNTIME = parse_runtime(
    {"name": "vllm-nightly", "backend": "vllm", "venv": "/opt/venv",
     "env": {"CPATH": "/tmp/pydev/usr/include/python3.12"}},
    "runtimes/vllm-nightly.yaml")

QWEN4 = parse_model({
    "name": "qwen4-35b-a3b",
    "path": "/home/linxu/Models/Qwen4-35B-A3B-FP8",
    "runtime": "vllm-nightly",
    "served_name": "Qwen4-35B-A3B",
    "serve": {
        "language_model_only": True,
        "max_model_len": 131072,
        "max_num_seqs": 32,
        "max_num_batched_tokens": 4096,
        "gpu_memory_utilization": 0.70,
        "kv_cache_dtype": "nvfp4",
        "enable_prefix_caching": True,
        "enable_auto_tool_choice": True,
        "tool_call_parser": "qwen4",
        "reasoning_parser": "qwen4",
    },
}, "models/qwen4-35b-a3b.yaml")

EXPECTED = [
    "/opt/venv/bin/vllm", "serve", "/home/linxu/Models/Qwen4-35B-A3B-FP8",
    "--served-model-name", "Qwen4-35B-A3B",
    "--trust-remote-code", "--language-model-only",
    "--enable-prefix-caching",
    "--enable-auto-tool-choice",
    "--tensor-parallel-size", "1",
    "--max-model-len", "131072",
    "--max-num-seqs", "32",
    "--max-num-batched-tokens", "4096",
    "--gpu-memory-utilization", "0.7",
    "--kv-cache-dtype", "nvfp4",
    "--tool-call-parser", "qwen4",
    "--reasoning-parser", "qwen4",
    "--host", "0.0.0.0", "--port", "8000",
]


def test_golden_argv():
    assert build_argv(QWEN4, RUNTIME, {}) == EXPECTED


def test_overrides_take_precedence():
    argv = build_argv(QWEN4, RUNTIME, {"port": 8001, "kv_cache_dtype": "fp8",
                                       "gpu_memory_utilization": 0.6,
                                       "max_model_len": 65536, "api_key": "sk-x"})
    assert argv[argv.index("--port") + 1] == "8001"
    assert argv[argv.index("--kv-cache-dtype") + 1] == "fp8"
    assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.6"
    assert argv[argv.index("--max-model-len") + 1] == "65536"
    assert argv[argv.index("--api-key") + 1] == "sk-x"


def test_extra_args_appended_last():
    model = parse_model({"name": "demo", "path": "/m", "runtime": "vllm-nightly",
                         "serve": {"extra_args": ["--seed", "0"]}}, "models/demo.yaml")
    argv = build_argv(model, RUNTIME, {})
    assert argv[-2:] == ["--seed", "0"]


def test_build_env_injects_runtime_env():
    env = build_env(RUNTIME)
    assert env["CPATH"] == "/tmp/pydev/usr/include/python3.12"
