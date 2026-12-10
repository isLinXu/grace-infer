import json

import pytest
from grace_infer import doctor
from grace_infer.schema import parse_model, parse_runtime

RUNTIME = parse_runtime({"name": "vllm-nightly", "backend": "vllm", "venv": "/opt/venv",
                         "env": {"CPATH": "/tmp/pydev/usr/include/python3.12"}},
                        "runtimes/vllm-nightly.yaml")
MODEL = parse_model({
    "name": "demo", "path": "/models/demo", "runtime": "vllm-nightly",
    "serve": {"max_model_len": 131072, "max_num_batched_tokens": 4096,
              "tensor_parallel_size": 1, "gpu_memory_utilization": 0.70},
    "requires": {"driver_min": "580", "vllm_arch": "Qwen4MoeForConditionalGeneration"},
}, "models/demo.yaml")


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("GRACE_INFER_HOME", str(tmp_path))
    return tmp_path


def _stub(monkeypatch, results):
    calls = {"n": 0}

    def fake_run(cmd, timeout=120):
        calls["n"] += 1
        for prefix, (code, out) in results.items():
            if any(str(part).startswith(prefix) for part in cmd):
                return code, out
        return 0, ""

    monkeypatch.setattr(doctor, "_run", fake_run)
    return calls


def test_missing_python_headers_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(doctor, "_python_headers_ok", lambda env: False)
    _stub(monkeypatch, {})
    results = doctor.run_checks(MODEL, RUNTIME, 8000, use_cache=False)
    item = next(r for r in results if r.name == "python-headers")
    assert item.level == "FAIL"
    assert "apt-get download" in item.fix


def test_arch_unsupported_is_reported(monkeypatch):
    monkeypatch.setattr(doctor, "_python_headers_ok", lambda env: True)
    _stub(monkeypatch, {"/opt/venv/bin/python": (1, "")})
    results = doctor.run_checks(MODEL, RUNTIME, 8000, use_cache=False)
    item = next(r for r in results if r.name == "arch-support")
    assert item.level == "FAIL"


def test_driver_too_old_is_reported(monkeypatch):
    monkeypatch.setattr(doctor, "_python_headers_ok", lambda env: True)
    _stub(monkeypatch, {"nvidia-smi": (0, "570.00")})
    results = doctor.run_checks(MODEL, RUNTIME, 8000, use_cache=False)
    item = next(r for r in results if r.name == "driver-version")
    assert item.level == "FAIL"
    assert "R595" in item.fix or "升级" in item.fix


def test_missing_weights_is_reported(monkeypatch):
    monkeypatch.setattr(doctor, "_python_headers_ok", lambda env: True)
    _stub(monkeypatch, {})
    results = doctor.run_checks(MODEL, RUNTIME, 8000, use_cache=False)
    item = next(r for r in results if r.name == "weights")
    assert item.level == "FAIL"


def test_results_are_cached(monkeypatch, tmp_path):
    monkeypatch.setattr(doctor, "_python_headers_ok", lambda env: True)
    calls = _stub(monkeypatch, {})
    doctor.run_checks(MODEL, RUNTIME, 8000, use_cache=True)
    first = calls["n"]
    doctor.run_checks(MODEL, RUNTIME, 8000, use_cache=True)
    # 第二次只允许重跑一次驱动探测（指纹需要），其余检查必须命中缓存
    assert calls["n"] - first <= 1
    cached = list((tmp_path / "doctor").glob("*.json"))
    assert cached and json.loads(cached[0].read_text())


def test_no_cache_reruns(monkeypatch):
    monkeypatch.setattr(doctor, "_python_headers_ok", lambda env: True)
    calls = _stub(monkeypatch, {})
    doctor.run_checks(MODEL, RUNTIME, 8000, use_cache=True)
    first = calls["n"]
    doctor.run_checks(MODEL, RUNTIME, 8000, use_cache=False)
    assert calls["n"] > first
