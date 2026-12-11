from grace_infer.derive import check_invariants, derived_values
from grace_infer.schema import parse_model, parse_runtime

RUNTIME = parse_runtime({"name": "vllm-nightly", "backend": "vllm", "venv": "/opt/venv"},
                        "runtimes/vllm-nightly.yaml")


def model(**over):
    base = {"name": "demo", "path": "/models/demo", "runtime": "vllm-nightly",
            "serve": {"max_model_len": 131072, "max_num_batched_tokens": 4096,
                      "tensor_parallel_size": 1}}
    base.update(over)
    return parse_model(base, "models/demo.yaml")


def codes(violations):
    return {v.code for v in violations}


def test_derived_values():
    d = derived_values(model(), RUNTIME, weights_bytes=57 * 1024**3)
    assert d["effective_context"] == 131072 + 2048
    assert round(d["min_mem_gb"], 1) == round(57 * 1.3, 1)
    assert d["kv_budget_gb"] is None


def test_clean_config_has_no_failures():
    v = check_invariants(model(), RUNTIME, visible_gpus=1,
                         weight_config={"num_attention_heads": 64, "num_key_value_heads": 8})
    assert [x for x in v if x.level == "FAIL"] == []


def test_multimodal_conflicts_with_language_model_only():
    m = model(capabilities=["text", "image"], serve={"language_model_only": True})
    assert "multimodal-vs-lmo" in codes(check_invariants(m, RUNTIME))


def test_kv_dtype_requires_vllm_backend():
    rt = parse_runtime({"name": "tf", "backend": "transformers", "venv": "/opt/venv"},
                       "runtimes/tf.yaml")
    m = model(runtime="tf", serve={"kv_cache_dtype": "nvfp4"})
    assert "kv-dtype-backend" in codes(check_invariants(m, rt))


def test_chunked_prefill_disabled_is_rejected():
    m = model(serve={"max_model_len": 131072, "max_num_batched_tokens": 4096,
                     "extra_args": ["--no-enable-chunked-prefill"]})
    v = check_invariants(m, RUNTIME)
    assert "chunked-prefill" in codes(v)
    assert "静默截断" in next(x.message for x in v if x.code == "chunked-prefill")


def test_tensor_parallel_must_divide_heads():
    m = model(serve={"tensor_parallel_size": 3})
    v = check_invariants(m, RUNTIME, visible_gpus=3,
                         weight_config={"num_attention_heads": 64, "num_key_value_heads": 8})
    assert "tp-num_attention_heads" in codes(v)
    assert "tp-num_key_value_heads" in codes(v)


def test_missing_weight_config_is_warning_only():
    v = check_invariants(model(), RUNTIME, visible_gpus=1, weight_config=None)
    warn = [x for x in v if x.code == "tp-heads"]
    assert warn and warn[0].level == "WARN"


def test_visible_gpu_count_mismatch():
    m = model(serve={"tensor_parallel_size": 2})
    v = check_invariants(m, RUNTIME, visible_gpus=1,
                         weight_config={"num_attention_heads": 64, "num_key_value_heads": 8})
    assert "tp-devices" in codes(v)


def test_nested_text_config_heads_are_used():
    cfg = {"text_config": {"num_attention_heads": 64, "num_key_value_heads": 8}}
    v = check_invariants(model(), RUNTIME, visible_gpus=1, weight_config=cfg)
    assert [x for x in v if x.code.startswith("tp-")] == []


def test_vllm_arch_requires_vllm_backend():
    rt = parse_runtime({"name": "tf", "backend": "transformers", "venv": "/opt/venv"},
                       "runtimes/tf.yaml")
    m = model(runtime="tf", requires={"vllm_arch": "Qwen4MoeForConditionalGeneration"})
    assert "arch-backend" in codes(check_invariants(m, rt))


def test_hook_on_vllm_requires_notes():
    m = model(hook="inkling")
    assert "hook-vllm-notes" in codes(check_invariants(m, RUNTIME))
    m2 = model(hook="inkling", notes="需要自定义加载")
    assert "hook-vllm-notes" not in codes(check_invariants(m2, RUNTIME))
