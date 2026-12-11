from __future__ import annotations

import os

from ..schema import ModelSpec, RuntimeSpec

BOOL_FLAGS = [
    ("trust_remote_code", "--trust-remote-code"),
    ("language_model_only", "--language-model-only"),
    ("enable_prefix_caching", "--enable-prefix-caching"),
    ("enable_auto_tool_choice", "--enable-auto-tool-choice"),
]
VALUE_FLAGS = [
    ("tensor_parallel_size", "--tensor-parallel-size"),
    ("max_model_len", "--max-model-len"),
    ("max_num_seqs", "--max-num-seqs"),
    ("max_num_batched_tokens", "--max-num-batched-tokens"),
    ("gpu_memory_utilization", "--gpu-memory-utilization"),
    ("kv_cache_dtype", "--kv-cache-dtype"),
    ("attention_backend", "--attention-backend"),
    ("tool_call_parser", "--tool-call-parser"),
    ("reasoning_parser", "--reasoning-parser"),
]
DEFAULTS = {"trust_remote_code": True, "tensor_parallel_size": 1}
OVERRIDABLE = ("kv_cache_dtype", "gpu_memory_utilization", "max_model_len",
               "max_num_seqs", "max_num_batched_tokens")


def resolve_serve(model: ModelSpec, overrides: dict) -> dict:
    serve = dict(DEFAULTS)
    serve.update(model.serve)
    for key in OVERRIDABLE:
        if overrides.get(key) is not None:
            serve[key] = overrides[key]
    return serve


def build_argv(model: ModelSpec, runtime: RuntimeSpec, overrides: dict) -> list[str]:
    serve = resolve_serve(model, overrides)
    argv = [f"{runtime.venv}/bin/vllm", "serve", model.path,
            "--served-model-name", model.served_name]
    for key, flag in BOOL_FLAGS:
        if serve.get(key):
            argv.append(flag)
    for key, flag in VALUE_FLAGS:
        value = serve.get(key)
        if value is not None:
            argv += [flag, str(value)]
    argv += ["--host", str(overrides.get("host", "0.0.0.0")),
             "--port", str(overrides.get("port", 8000))]
    if overrides.get("api_key"):
        argv += ["--api-key", str(overrides["api_key"])]
    argv += [str(a) for a in (serve.get("extra_args") or [])]
    return argv


def build_env(runtime: RuntimeSpec) -> dict[str, str]:
    env = dict(os.environ)
    env.update(runtime.env)
    return env
