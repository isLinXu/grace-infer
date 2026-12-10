from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Any

CAPABILITIES = {"text", "image", "video", "tools", "reasoning", "embedding"}
KV_DTYPES = {"auto", "fp8", "fp8_e4m3", "fp8_e5m2", "nvfp4"}
WEIGHT_DTYPES = {"fp8", "nvfp4", "mxfp8", "bf16", "auto"}
BACKENDS = {"vllm", "transformers"}

MODEL_FIELDS = {"name", "path", "runtime", "served_name", "capabilities",
                "weight_dtype", "serve", "requires", "hook", "notes"}
SERVE_FIELDS = {"language_model_only", "trust_remote_code", "tensor_parallel_size",
                "max_model_len", "max_num_seqs", "max_num_batched_tokens",
                "gpu_memory_utilization", "kv_cache_dtype", "enable_prefix_caching",
                "attention_backend", "enable_auto_tool_choice", "tool_call_parser",
                "reasoning_parser", "extra_args"}
REQUIRES_FIELDS = {"driver_min", "vllm_arch", "min_mem_gb", "min_disk_gb", "flashinfer_patch"}
RUNTIME_FIELDS = {"name", "backend", "venv", "version", "env", "ready_timeout_s", "notes"}

NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
POSITIVE_INT_KEYS = ("max_model_len", "max_num_seqs", "max_num_batched_tokens",
                     "tensor_parallel_size")


class ValidationError(Exception):
    def __init__(self, path: str, message: str, fix: str = ""):
        self.path = path
        self.message = message
        self.fix = fix
        text = f"{path}: {message}"
        if fix:
            text += f"（修复：{fix}）"
        super().__init__(text)


@dataclass
class ModelSpec:
    name: str
    path: str
    runtime: str
    served_name: str
    capabilities: list[str]
    weight_dtype: str | None
    serve: dict[str, Any]
    requires: dict[str, Any]
    hook: str | None
    notes: str
    source: str


@dataclass
class RuntimeSpec:
    name: str
    backend: str
    venv: str
    version: str | None
    env: dict[str, str]
    ready_timeout_s: int
    notes: str
    source: str


def _check_unknown(data: dict, allowed: set[str], path: str) -> None:
    for key in data:
        if key not in allowed:
            hint = difflib.get_close_matches(key, sorted(allowed), n=1)
            fix = f"是否想写 {hint[0]!r}？" if hint else f"合法字段：{sorted(allowed)}"
            raise ValidationError(f"{path}.{key}", "未知字段", fix)


def parse_model(data: dict, source: str) -> ModelSpec:
    if not isinstance(data, dict):
        raise ValidationError(source, "清单必须是映射")
    _check_unknown(data, MODEL_FIELDS, source)
    for req in ("name", "path", "runtime"):
        if req not in data:
            raise ValidationError(f"{source}.{req}", "缺少必填字段")
    name = data["name"]
    if not NAME_RE.match(str(name)):
        raise ValidationError(f"{source}.name", f"{name!r} 不是 kebab-case",
                              "改为小写字母、数字与连字符")
    serve = data.get("serve") or {}
    if not isinstance(serve, dict):
        raise ValidationError(f"{source}.serve", "必须是映射")
    _check_unknown(serve, SERVE_FIELDS, f"{source}.serve")
    requires = data.get("requires") or {}
    if not isinstance(requires, dict):
        raise ValidationError(f"{source}.requires", "必须是映射")
    _check_unknown(requires, REQUIRES_FIELDS, f"{source}.requires")

    caps = data.get("capabilities") or ["text"]
    bad = [c for c in caps if c not in CAPABILITIES]
    if bad:
        raise ValidationError(f"{source}.capabilities", f"非法取值 {bad}",
                              f"可选：{sorted(CAPABILITIES)}")
    kv = serve.get("kv_cache_dtype")
    if kv is not None and kv not in KV_DTYPES:
        raise ValidationError(f"{source}.serve.kv_cache_dtype", f"{kv!r} 不是合法取值",
                              f"可选：{sorted(KV_DTYPES)}")
    gmu = serve.get("gpu_memory_utilization")
    if gmu is not None and not (0 < float(gmu) <= 1):
        raise ValidationError(f"{source}.serve.gpu_memory_utilization", "必须在 (0, 1] 内",
                              "例如 0.70")
    for key in POSITIVE_INT_KEYS:
        val = serve.get(key)
        if val is not None and (not isinstance(val, int) or isinstance(val, bool) or val <= 0):
            raise ValidationError(f"{source}.serve.{key}", "必须是正整数", "例如 131072")
    weight_dtype = data.get("weight_dtype")
    if weight_dtype is not None and weight_dtype not in WEIGHT_DTYPES:
        raise ValidationError(f"{source}.weight_dtype", f"{weight_dtype!r} 不是合法取值",
                              f"可选：{sorted(WEIGHT_DTYPES)}")
    return ModelSpec(
        name=name,
        path=data["path"],
        runtime=data["runtime"],
        served_name=data.get("served_name", name),
        capabilities=list(caps),
        weight_dtype=weight_dtype,
        serve=dict(serve),
        requires=dict(requires),
        hook=data.get("hook"),
        notes=data.get("notes", ""),
        source=source,
    )


def parse_runtime(data: dict, source: str) -> RuntimeSpec:
    if not isinstance(data, dict):
        raise ValidationError(source, "清单必须是映射")
    _check_unknown(data, RUNTIME_FIELDS, source)
    for req in ("name", "backend", "venv"):
        if req not in data:
            raise ValidationError(f"{source}.{req}", "缺少必填字段")
    if not NAME_RE.match(str(data["name"])):
        raise ValidationError(f"{source}.name", f"{data['name']!r} 不是 kebab-case",
                              "改为小写字母、数字与连字符")
    if data["backend"] not in BACKENDS:
        raise ValidationError(f"{source}.backend", f"{data['backend']!r} 不是合法取值",
                              f"可选：{sorted(BACKENDS)}")
    env = data.get("env") or {}
    if not isinstance(env, dict):
        raise ValidationError(f"{source}.env", "必须是映射")
    timeout = data.get("ready_timeout_s", 1800)
    if not isinstance(timeout, int) or timeout <= 0:
        raise ValidationError(f"{source}.ready_timeout_s", "必须是正整数", "例如 1800")
    return RuntimeSpec(
        name=data["name"],
        backend=data["backend"],
        venv=data["venv"],
        version=data.get("version"),
        env={str(k): str(v) for k, v in env.items()},
        ready_timeout_s=timeout,
        notes=data.get("notes", ""),
        source=source,
    )
