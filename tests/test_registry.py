import pytest
import yaml
from grace_infer.registry import (NotFoundError, get_model, load_models,
                                  load_runtimes, manifests_root, resolve_runtime)
from grace_infer.schema import ValidationError

RUNTIME = {"name": "vllm-nightly", "backend": "vllm", "venv": "/opt/venv"}
MODEL = {"name": "demo", "path": "/models/demo", "runtime": "vllm-nightly"}


def _write(root, sub, name, data):
    d = root / sub
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")


def test_manifests_root_env(tmp_path, monkeypatch):
    monkeypatch.setenv("GRACE_INFER_MANIFESTS", str(tmp_path))
    assert manifests_root() == tmp_path


def test_load_and_resolve(tmp_path):
    _write(tmp_path, "runtimes", "vllm-nightly", RUNTIME)
    _write(tmp_path, "models", "demo", MODEL)
    assert set(load_models(tmp_path)) == {"demo"}
    assert set(load_runtimes(tmp_path)) == {"vllm-nightly"}
    model = get_model("demo", tmp_path)
    assert resolve_runtime(model, tmp_path).venv == "/opt/venv"


def test_unknown_model(tmp_path):
    _write(tmp_path, "models", "demo", MODEL)
    with pytest.raises(NotFoundError):
        get_model("nope", tmp_path)


def test_missing_runtime(tmp_path):
    _write(tmp_path, "models", "demo", MODEL)
    with pytest.raises(NotFoundError):
        resolve_runtime(get_model("demo", tmp_path), tmp_path)


def test_name_must_match_filename(tmp_path):
    _write(tmp_path, "models", "other-name", MODEL)
    with pytest.raises(ValidationError) as exc:
        load_models(tmp_path)
    assert "文件名" in exc.value.message


def test_duplicate_name(tmp_path):
    _write(tmp_path, "models", "demo", MODEL)
    d = tmp_path / "models"
    (d / "demo-copy.yaml").write_text(yaml.safe_dump(MODEL), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_models(tmp_path)
