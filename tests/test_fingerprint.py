from grace_infer.fingerprint import fingerprint
from grace_infer.schema import parse_model, parse_runtime

RUNTIME = parse_runtime({"name": "vllm-nightly", "backend": "vllm", "venv": "/opt/venv"},
                        "runtimes/vllm-nightly.yaml")


def model(**over):
    base = {"name": "demo", "path": "/models/demo", "runtime": "vllm-nightly",
            "serve": {"max_model_len": 131072}}
    base.update(over)
    return parse_model(base, "models/demo.yaml")


def test_fingerprint_is_stable():
    a = fingerprint(model(), RUNTIME, "580.173.02", "/models/demo")
    b = fingerprint(model(), RUNTIME, "580.173.02", "/models/demo")
    assert a == b and len(a) == 16


def test_fingerprint_changes_with_serve_params():
    a = fingerprint(model(), RUNTIME, "580.173.02", "/models/demo")
    b = fingerprint(model(serve={"max_model_len": 65536}), RUNTIME, "580.173.02", "/models/demo")
    assert a != b


def test_fingerprint_changes_with_driver():
    a = fingerprint(model(), RUNTIME, "580.173.02", "/models/demo")
    b = fingerprint(model(), RUNTIME, "590.00", "/models/demo")
    assert a != b
