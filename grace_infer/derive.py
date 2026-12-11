from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .schema import ModelSpec, RuntimeSpec

FAIL = "FAIL"
WARN = "WARN"
SCHEDULER_OVERHEAD_TOKENS = 2048
CHUNKED_OFF_FLAGS = {"--no-enable-chunked-prefill", "--disable-chunked-prefill"}


@dataclass
class Violation:
    code: str
    level: str
    message: str
    fix: str


def derived_values(model: ModelSpec, runtime: RuntimeSpec,
                   weights_bytes: int | None = None) -> dict[str, Any]:
    serve = model.serve
    max_len = int(serve.get("max_model_len") or 0)
    weights_gb = (weights_bytes or 0) / 1024**3
    min_mem = model.requires.get("min_mem_gb")
    if min_mem is None and weights_gb:
        min_mem = weights_gb * 1.3
    return {
        "effective_context": max_len + SCHEDULER_OVERHEAD_TOKENS,
        "kv_budget_gb": None,  # 需运行时 profiling 回填，P1 仅占位
        "min_mem_gb": min_mem,
        "gpu_memory_utilization": float(serve.get("gpu_memory_utilization") or 0.9),
    }


def check_invariants(model: ModelSpec, runtime: RuntimeSpec,
                     visible_gpus: int | None = None,
                     weight_config: dict | None = None) -> list[Violation]:
    out: list[Violation] = []
    serve = model.serve
    caps = set(model.capabilities)

    if caps & {"image", "video"} and serve.get("language_model_only"):
        out.append(Violation(
            "multimodal-vs-lmo", FAIL,
            "声明了 image/video 能力但 language_model_only=true",
            "关闭 language_model_only，或从 capabilities 移除 image/video"))

    kv = serve.get("kv_cache_dtype")
    if kv and kv != "auto" and runtime.backend != "vllm":
        out.append(Violation(
            "kv-dtype-backend", FAIL,
            f"kv_cache_dtype={kv} 仅 vLLM 后端支持，当前 backend={runtime.backend}",
            "改用 vllm 运行时，或移除 kv_cache_dtype"))

    batched = serve.get("max_num_batched_tokens")
    max_len = serve.get("max_model_len")
    if batched and max_len and batched < max_len:
        extra = set(serve.get("extra_args") or [])
        if extra & CHUNKED_OFF_FLAGS:
            out.append(Violation(
                "chunked-prefill", FAIL,
                f"max_num_batched_tokens({batched}) < max_model_len({max_len}) "
                "且分块 prefill 被关闭，长序列会被静默截断",
                "移除 --no-enable-chunked-prefill / --disable-chunked-prefill，"
                "或调大 max_num_batched_tokens"))

    tp = int(serve.get("tensor_parallel_size") or 1)
    if weight_config is None:
        out.append(Violation(
            "tp-heads", WARN,
            "未提供权重 config.json，无法校验注意力头整除",
            "确认权重目录含 config.json"))
    else:
        # 多模态/嵌套架构（如 Qwen4）把注意力配置放在 text_config 等子对象里，
        # 顶层字段缺失时深入一层查找，避免误报 WARN。
        configs = [weight_config]
        for key in ("text_config", "language_config", "llm_config"):
            nested = weight_config.get(key)
            if isinstance(nested, dict):
                configs.append(nested)
        for key in ("num_attention_heads", "num_key_value_heads"):
            value = next((cfg[key] for cfg in configs if cfg.get(key) is not None), None)
            if value is None:
                out.append(Violation(
                    f"tp-{key}", WARN, f"config.json 缺少 {key}",
                    "确认该架构的字段名后手动核对"))
            elif int(value) % tp:
                out.append(Violation(
                    f"tp-{key}", FAIL,
                    f"{key}={value} 不能被 tensor_parallel_size={tp} 整除",
                    f"改为能整除 {value} 的并行度"))

    if visible_gpus is not None and (tp > visible_gpus or visible_gpus % tp):
        out.append(Violation(
            "tp-devices", FAIL,
            f"tensor_parallel_size={tp} 与可见 GPU 数 {visible_gpus} 不匹配",
            "调整 CUDA_VISIBLE_DEVICES 或 tensor_parallel_size"))

    if model.requires.get("vllm_arch") and runtime.backend != "vllm":
        out.append(Violation(
            "arch-backend", FAIL,
            "requires.vllm_arch 仅对 vLLM 后端有意义",
            "改用 vllm 运行时，或移除 vllm_arch"))

    if model.hook and runtime.backend == "vllm" and not model.notes.strip():
        out.append(Violation(
            "hook-vllm-notes", FAIL,
            "vLLM 后端使用 hook 但未在 notes 说明原因",
            "在 notes 中说明为何需要 hook"))

    return out
