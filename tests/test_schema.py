import pytest
from grace_infer.schema import ValidationError, parse_model, parse_runtime

VALID_MODEL = {
    "name": "qwen4-35b-a3b",
    "path": "/models/qwen4",
    "runtime": "vllm-nightly",
    "capabilities": ["text", "tools"],
    "serve": {"max_model_len": 131072, "kv_cache_dtype": "nvfp4",
              "gpu_memory_utilization": 0.70, "max_num_seqs": 32},
}
VALID_RUNTIME = {"name": "vllm-nightly", "backend": "vllm", "venv": "/opt/venv"}


def test_parse_model_ok():
    spec = parse_model(VALID_MODEL, "models/qwen4-35b-a3b.yaml")
    assert spec.name == "qwen4-35b-a3b"
    assert spec.served_name == "qwen4-35b-a3b"
    assert spec.capabilities == ["text", "tools"]
    assert spec.serve["kv_cache_dtype"] == "nvfp4"
    assert spec.requires == {}
    assert spec.hook is None


def test_parse_runtime_defaults():
    spec = parse_runtime(VALID_RUNTIME, "runtimes/vllm-nightly.yaml")
    assert spec.ready_timeout_s == 1800
    assert spec.env == {}
    assert spec.version is None


@pytest.mark.parametrize("mutate,path", [
    (lambda d: d.update(name="Qwen4_35B"), "models/m.yaml.name"),
    (lambda d: d.update(capabilities=["text", "audio"]), "models/m.yaml.capabilities"),
    (lambda d: d["serve"].update(kv_cache_dtype="nvfp"), "models/m.yaml.serve.kv_cache_dtype"),
    (lambda d: d["serve"].update(gpu_memory_utilization=1.5), "models/m.yaml.serve.gpu_memory_utilization"),
    (lambda d: d["serve"].update(max_model_len=0), "models/m.yaml.serve.max_model_len"),
    (lambda d: d.pop("path"), "models/m.yaml.path"),
])
def test_parse_model_rejects(mutate, path):
    data = {**VALID_MODEL, "serve": dict(VALID_MODEL["serve"])}
    mutate(data)
    with pytest.raises(ValidationError) as exc:
        parse_model(data, "models/m.yaml")
    assert exc.value.path == path


def test_unknown_field_suggests_closest():
    data = {**VALID_MODEL, "serve": {**VALID_MODEL["serve"], "kv_cache_dytpe": "nvfp4"}}
    with pytest.raises(ValidationError) as exc:
        parse_model(data, "models/m.yaml")
    assert "kv_cache_dtype" in exc.value.fix


def test_runtime_rejects_unknown_backend():
    with pytest.raises(ValidationError) as exc:
        parse_runtime({**VALID_RUNTIME, "backend": "triton"}, "runtimes/r.yaml")
    assert exc.value.path == "runtimes/r.yaml.backend"
