import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(script, *args):
    env = dict(os.environ, GRACE_INFER_MANIFESTS=ROOT)
    return subprocess.run(["bash", os.path.join(ROOT, "scripts", script), *args],
                          capture_output=True, text=True, env=env, timeout=120)


def test_serve_qwen4_dry_run_delegates():
    result = _run("serve_qwen4.sh", "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "--kv-cache-dtype nvfp4" in result.stdout
    assert "--max-model-len 1048576" in result.stdout


def test_serve_qwen4_api_key_flag():
    result = _run("serve_qwen4.sh", "--dry-run", "--api-key", "sk-test")
    assert result.returncode == 0, result.stderr
    assert "--api-key sk-test" in result.stdout


def test_serve_qwen4_legacy_api_key_env():
    env = dict(os.environ, GRACE_INFER_MANIFESTS=ROOT, API_KEY="sk-env")
    result = subprocess.run(
        ["bash", os.path.join(ROOT, "scripts", "serve_qwen4.sh"), "--dry-run"],
        capture_output=True, text=True, env=env, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "--api-key sk-env" in result.stdout


def test_serve_model_delegates_without_model_flag():
    result = _run("serve_model.sh", "--dry-run")
    assert result.returncode == 2  # 委托给 CLI 后缺少模型名，属用法错误
    assert "usage" in (result.stdout + result.stderr).lower() or "模型" in result.stderr


def test_serve_model_keeps_legacy_path():
    text = open(os.path.join(ROOT, "scripts", "serve_model.sh"), encoding="utf-8").read()
    assert "--model" in text
    assert "vllm" in text
