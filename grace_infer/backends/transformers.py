from __future__ import annotations

import importlib

from ..schema import ModelSpec, RuntimeSpec, ValidationError


def load_hook(name: str):
    try:
        return importlib.import_module(f"grace_infer.hooks.{name}")
    except ModuleNotFoundError as exc:
        raise ValidationError(f"hook:{name}", "hook 模块不存在",
                              f"创建 grace_infer/hooks/{name}.py") from exc


def build_argv(model: ModelSpec, runtime: RuntimeSpec, overrides: dict) -> list[str]:
    if not model.hook:
        raise ValidationError(f"{model.source}.hook", "transformers 后端必须声明 hook",
                              "在清单中增加 hook: <名称>")
    hook = load_hook(model.hook)
    return list(hook.build_command(model, runtime, overrides))
