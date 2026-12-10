import pytest
from grace_infer.backends.transformers import build_argv, load_hook
from grace_infer.schema import ValidationError, parse_model, parse_runtime

RUNTIME = parse_runtime({"name": "transformers", "backend": "transformers",
                         "venv": "/opt/venv"}, "runtimes/transformers.yaml")


def inkling_model(**over):
    base = {"name": "inkling-2-mini", "path": "/home/linxu/Models/Inkling-2-Mini",
            "runtime": "transformers", "hook": "inkling"}
    base.update(over)
    return parse_model(base, "models/inkling-2-mini.yaml")


def test_hook_is_required():
    model = parse_model({"name": "demo", "path": "/m", "runtime": "transformers"},
                        "models/demo.yaml")
    with pytest.raises(ValidationError) as exc:
        build_argv(model, RUNTIME, {})
    assert "hook" in exc.value.path


def test_unknown_hook_module():
    with pytest.raises(ValidationError):
        load_hook("does-not-exist")


def test_inkling_argv():
    argv = build_argv(inkling_model(), RUNTIME, {"port": 8002})
    assert argv[0] == "/opt/venv/bin/python"
    assert argv[1].endswith("scripts/serve_inkling.py")
    assert argv[2:6] == ["--model", "/home/linxu/Models/Inkling-2-Mini", "--port", "8002"]


def test_inkling_rejects_api_key():
    with pytest.raises(NotImplementedError) as exc:
        build_argv(inkling_model(), RUNTIME, {"api_key": "sk-x"})
    assert "不支持 API key" in str(exc.value)


def test_inkling_extra_args_passthrough():
    model = inkling_model(serve={"extra_args": ["--attn", "flash_attention_2"]})
    argv = build_argv(model, RUNTIME, {})
    assert argv[-2:] == ["--attn", "flash_attention_2"]
