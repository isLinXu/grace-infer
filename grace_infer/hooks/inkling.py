from __future__ import annotations

from pathlib import Path

from ..schema import ModelSpec, RuntimeSpec


def build_command(model: ModelSpec, runtime: RuntimeSpec, overrides: dict) -> list[str]:
    if overrides.get("api_key"):
        raise NotImplementedError(
            "Inkling 服务不支持 API key 鉴权；请勿直接对外暴露，或在前面加反向代理")
    script = Path(__file__).resolve().parents[2] / "scripts" / "serve_inkling.py"
    argv = [f"{runtime.venv}/bin/python", str(script),
            "--model", model.path, "--port", str(overrides.get("port", 8000))]
    argv += [str(a) for a in (model.serve.get("extra_args") or [])]
    return argv
