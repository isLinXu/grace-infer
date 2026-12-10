from __future__ import annotations

import os
from pathlib import Path

import yaml

from .schema import ModelSpec, RuntimeSpec, ValidationError, parse_model, parse_runtime


class NotFoundError(Exception):
    pass


def manifests_root() -> Path:
    return Path(os.environ.get("GRACE_INFER_MANIFESTS", Path.cwd()))


def _load_dir(root: Path, sub: str, parse) -> dict:
    directory = root / sub
    if not directory.is_dir():
        raise NotFoundError(f"清单目录不存在：{directory}")
    out: dict = {}
    for file in sorted(directory.glob("*.yaml")):
        data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
        spec = parse(data, str(file))
        if spec.name != file.stem:
            raise ValidationError(f"{file}.name",
                                  f"name={spec.name!r} 与文件名 {file.stem!r} 不一致",
                                  "保持 name 与文件名一致")
        if spec.name in out:
            raise ValidationError(f"{file}.name", f"重复的 name {spec.name!r}",
                                  "改名或删除重复清单")
        out[spec.name] = spec
    return out


def load_runtimes(root: Path | None = None) -> dict[str, RuntimeSpec]:
    return _load_dir(root or manifests_root(), "runtimes", parse_runtime)


def load_models(root: Path | None = None) -> dict[str, ModelSpec]:
    return _load_dir(root or manifests_root(), "models", parse_model)


def get_model(name: str, root: Path | None = None) -> ModelSpec:
    models = load_models(root)
    if name not in models:
        raise NotFoundError(f"未知模型 {name!r}，可用：{sorted(models)}")
    return models[name]


def resolve_runtime(model: ModelSpec, root: Path | None = None) -> RuntimeSpec:
    runtimes = load_runtimes(root)
    if model.runtime not in runtimes:
        raise NotFoundError(
            f"模型 {model.name!r} 引用的运行时 {model.runtime!r} 不存在，可用：{sorted(runtimes)}")
    return runtimes[model.runtime]
