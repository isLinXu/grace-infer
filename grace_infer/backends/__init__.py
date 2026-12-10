from __future__ import annotations

from ..schema import ModelSpec, RuntimeSpec


def ready_check(model: ModelSpec, runtime: RuntimeSpec, base_url: str, timeout_s: int,
                api_key: str | None = None) -> bool:
    from ..process import wait_ready

    if model.hook:
        from .transformers import load_hook

        hook = load_hook(model.hook)
        if hasattr(hook, "ready_check"):
            return bool(hook.ready_check(base_url, timeout_s, api_key))
    return wait_ready(base_url, model.served_name, timeout_s, api_key)
