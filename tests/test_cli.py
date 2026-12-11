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


def test_status_probes_saved_endpoint(root, capsys, monkeypatch):
    calls = {}
    monkeypatch.setenv("GRACE_INFER_API_KEY", "sk-env")

    def fake_status(name, base_url=None, served_name=None, api_key=None):
        calls.update(name=name, base_url=base_url, served_name=served_name, api_key=api_key)
        return "running"

    monkeypatch.setattr(cli.process, "status_of", fake_status)
    cli.process.write_pid("demo", 4242)
    cli.process.write_info("demo", port=8001, host="127.0.0.1", served_name="demo")
    assert cli.main(["status", "--json"]) == 0
    row = json.loads(capsys.readouterr().out)[0]
    assert row["state"] == "running"
    assert row["port"] == 8001
    assert row["endpoint"] == "http://127.0.0.1:8001/v1"
    assert calls == {"name": "demo", "base_url": "http://127.0.0.1:8001/v1",
                     "served_name": "demo", "api_key": "sk-env"}


def test_serve_foreground_waits_for_child(root, capsys, monkeypatch):
    class FakeProc:
        pid = 4242

        def wait(self):
            return 0

    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **k: FakeProc())
    monkeypatch.setattr(cli.backends, "ready_check", lambda *a, **k: True)
    assert cli.main(["serve", "demo", "--skip-doctor"]) == 0


def test_list_rejects_cross_field_violation(root):
    (root / "models" / "demo.yaml").write_text(yaml.safe_dump({
        **MODEL, "capabilities": ["text", "image"],
        "serve": {"language_model_only": True}}))
    assert cli.main(["list"]) == 2


def test_serve_duplicate_requires_explicit_port(root, monkeypatch):
    process_pid = 4242
    monkeypatch.setattr(cli.process, "read_pid", lambda name: process_pid)
    monkeypatch.setattr(cli.process, "is_alive", lambda pid: True)
    monkeypatch.setattr(cli.process, "belongs_to_model", lambda pid, name: True)
    monkeypatch.setattr(cli.process, "spawn",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("不应启动")))
    assert cli.main(["serve", "demo", "--skip-doctor"]) == 2


def test_serve_detach_timeout_keeps_pid(root, capsys, monkeypatch):
    monkeypatch.setattr(cli.process, "spawn", lambda *a, **k: 4242)
    monkeypatch.setattr(cli.backends, "ready_check", lambda *a, **k: False)
    assert cli.main(["serve", "demo", "--detach", "--skip-doctor"]) == 4
    assert cli.process.read_pid("demo") == 4242
