import json

import pytest
import yaml
from grace_infer import cli

RUNTIME = {"name": "vllm-nightly", "backend": "vllm", "venv": "/opt/venv"}
MODEL = {"name": "demo", "path": "/models/demo", "runtime": "vllm-nightly",
         "serve": {"max_model_len": 131072, "kv_cache_dtype": "nvfp4"}}


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("GRACE_INFER_MANIFESTS", str(tmp_path))
    monkeypatch.setenv("GRACE_INFER_HOME", str(tmp_path / "state"))
    (tmp_path / "runtimes").mkdir()
    (tmp_path / "models").mkdir()
    (tmp_path / "runtimes" / "vllm-nightly.yaml").write_text(yaml.safe_dump(RUNTIME))
    (tmp_path / "models" / "demo.yaml").write_text(yaml.safe_dump(MODEL))
    return tmp_path


def test_list_json(root, capsys):
    assert cli.main(["list", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data[0]["name"] == "demo"
    assert data[0]["runtime"] == "vllm-nightly"


def test_show_prints_argv(root, capsys):
    assert cli.main(["show", "demo"]) == 0
    out = capsys.readouterr().out
    assert "--kv-cache-dtype nvfp4" in out


def test_serve_dry_run_does_not_spawn(root, capsys, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("dry-run 不应启动进程")

    monkeypatch.setattr(cli.process, "spawn", boom)
    assert cli.main(["serve", "demo", "--dry-run"]) == 0
    assert "vllm serve /models/demo" in capsys.readouterr().out


def test_unknown_model_exit_code(root):
    assert cli.main(["show", "nope"]) == 5


def test_invalid_manifest_exit_code(root):
    (root / "models" / "demo.yaml").write_text(yaml.safe_dump({**MODEL, "serve": {"kv_cache_dtype": "nvfp"}}))
    assert cli.main(["list"]) == 2


def test_doctor_failure_exit_code(root, monkeypatch):
    from grace_infer import doctor

    monkeypatch.setattr(doctor, "run_checks",
                        lambda *a, **k: [doctor.CheckResult("x", "FAIL", "bad", "fix")])
    assert cli.main(["doctor", "demo", "--no-cache"]) == 3


def test_api_key_from_env(root, capsys, monkeypatch):
    monkeypatch.setenv("GRACE_INFER_API_KEY", "sk-env")
    cli.main(["serve", "demo", "--dry-run"])
    assert "--api-key sk-env" in capsys.readouterr().out
