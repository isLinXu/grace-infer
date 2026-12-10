# Model Registry & CLI (P1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让 grace-infer 用 YAML 清单 + 统一 CLI（`list/show/serve/stop/status/doctor`）替代"每模型一个脚本"，新增模型只需写配置。

**Architecture:** `grace_infer/` Python 包：schema（字段与单字段校验）→ registry（清单加载与引用解析）→ derive（派生值与跨字段不变式）→ backends（vLLM / transformers 命令生成）→ process（PID/日志/就绪/停止）→ doctor（17 项检查 + 指纹缓存）→ cli（命令面与退出码）。清单放在仓库根的 `models/`、`runtimes/`，根目录由 `GRACE_INFER_MANIFESTS` 指定（缺省当前工作目录）。

**Tech Stack:** Python 3.12、PyYAML（唯一运行时依赖）、pytest（仅开发）、argparse、urllib（无第三方 HTTP 客户端）、pyproject + console_scripts。

**Spec:** `docs/superpowers/specs/2026-12-10-model-registry-cli-design.md`（commit a957bef）

---

## 环境约定

- 开发虚拟环境：仓库根 `.venv-dev`（`python3 -m venv .venv-dev && .venv-dev/bin/pip install -e ".[dev]"`）
- 运行测试：`.venv-dev/bin/python -m pytest -q`
- 系统 `python3`（3.12.3）已自带 PyYAML 6.0.1，脚本薄封装用 `PYTHONPATH=<仓库根> python3 -m grace_infer.cli ...`，不需要往 vLLM venv 里安装本包
- 现有 vLLM 环境不要改动：`/home/linxu/llm_infer`（0.34.0）、`/home/linxu/llm_infer_qwen4`（nightly）
- 退出码：0 成功 / 1 未预期错误 / 2 用法或清单校验失败 / 3 doctor 有 FAIL / 4 启动失败或就绪超时 / 5 目标不存在

## File Structure

| 文件 | 职责 |
|---|---|
| `pyproject.toml` | 打包与 `grace-infer` 入口、pytest 配置 |
| `grace_infer/__init__.py` | 版本号 |
| `grace_infer/schema.py` | `ModelSpec` / `RuntimeSpec` / `ValidationError`、单字段校验、未知字段检测 |
| `grace_infer/registry.py` | 清单根目录、加载 `models/` 与 `runtimes/`、引用解析 |
| `grace_infer/derive.py` | 派生值、跨字段不变式（`Violation`） |
| `grace_infer/fingerprint.py` | 配置指纹（缓存键 / 基线标识） |
| `grace_infer/backends/vllm.py` | 清单 → `vllm serve` argv 与 env |
| `grace_infer/backends/transformers.py` | hook 加载、默认就绪判定 |
| `grace_infer/hooks/inkling.py` | Inkling 命令构建 |
| `grace_infer/process.py` | 状态目录、PID、就绪轮询、spawn、stop |
| `grace_infer/doctor.py` | 17 项检查、指纹缓存 |
| `grace_infer/cli.py` | 命令面与退出码 |
| `models/*.yaml`、`runtimes/*.yaml` | 初始清单 |
| `tests/*.py` | 纯 CPU 单测 |
| `docs/model-registry.md` | 清单字段与新增模型步骤 |

---

### Task 1: 包骨架与开发环境

**Files:**
- Create: `pyproject.toml`
- Create: `grace_infer/__init__.py`
- Create: `tests/test_package.py`
- Modify: `.gitignore`（追加 `.venv-dev/`）

- [ ] **Step 1: 写失败测试**

```python
# tests/test_package.py
import grace_infer


def test_version():
    assert grace_infer.__version__ == "0.1.0"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python3 -m pytest tests/test_package.py -q`
Expected: FAIL（`ModuleNotFoundError: No module named 'grace_infer'`）

- [ ] **Step 3: 写实现**

```toml
# pyproject.toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "grace-infer"
version = "0.1.0"
description = "Model registry and CLI for Grace Blackwell inference"
requires-python = ">=3.12"
dependencies = ["PyYAML>=6.0"]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[project.scripts]
grace-infer = "grace_infer.cli:main"

[tool.setuptools]
packages = ["grace_infer", "grace_infer.backends", "grace_infer.hooks"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

```python
# grace_infer/__init__.py
__version__ = "0.1.0"
```

- [ ] **Step 4: 建开发环境并跑测试**

```bash
python3 -m venv .venv-dev
.venv-dev/bin/pip install -e ".[dev]"
.venv-dev/bin/python -m pytest tests/test_package.py -q
printf '\n.venv-dev/\n' >> .gitignore
```

Expected: `1 passed`

- [ ] **Step 5: 提交**

```bash
git add pyproject.toml grace_infer/__init__.py tests/test_package.py .gitignore
git commit -m "feat: add package skeleton and dev environment"
```

---

### Task 2: schema — 字段与单字段校验

**Files:**
- Create: `grace_infer/schema.py`
- Create: `tests/test_schema.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_schema.py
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-dev/bin/python -m pytest tests/test_schema.py -q`
Expected: FAIL（`ModuleNotFoundError: No module named 'grace_infer.schema'`）

- [ ] **Step 3: 写实现**

```python
# grace_infer/schema.py
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Any

CAPABILITIES = {"text", "image", "video", "tools", "reasoning", "embedding"}
KV_DTYPES = {"auto", "fp8", "fp8_e4m3", "fp8_e5m2", "nvfp4"}
WEIGHT_DTYPES = {"fp8", "nvfp4", "mxfp8", "bf16", "auto"}
BACKENDS = {"vllm", "transformers"}

MODEL_FIELDS = {"name", "path", "runtime", "served_name", "capabilities",
                "weight_dtype", "serve", "requires", "hook", "notes"}
SERVE_FIELDS = {"language_model_only", "trust_remote_code", "tensor_parallel_size",
                "max_model_len", "max_num_seqs", "max_num_batched_tokens",
                "gpu_memory_utilization", "kv_cache_dtype", "enable_prefix_caching",
                "attention_backend", "enable_auto_tool_choice", "tool_call_parser",
                "reasoning_parser", "extra_args"}
REQUIRES_FIELDS = {"driver_min", "vllm_arch", "min_mem_gb", "min_disk_gb", "flashinfer_patch"}
RUNTIME_FIELDS = {"name", "backend", "venv", "version", "env", "ready_timeout_s", "notes"}

NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
POSITIVE_INT_KEYS = ("max_model_len", "max_num_seqs", "max_num_batched_tokens",
                     "tensor_parallel_size")


class ValidationError(Exception):
    def __init__(self, path: str, message: str, fix: str = ""):
        self.path = path
        self.message = message
        self.fix = fix
        text = f"{path}: {message}"
        if fix:
            text += f"（修复：{fix}）"
        super().__init__(text)


@dataclass
class ModelSpec:
    name: str
    path: str
    runtime: str
    served_name: str
    capabilities: list[str]
    weight_dtype: str | None
    serve: dict[str, Any]
    requires: dict[str, Any]
    hook: str | None
    notes: str
    source: str


@dataclass
class RuntimeSpec:
    name: str
    backend: str
    venv: str
    version: str | None
    env: dict[str, str]
    ready_timeout_s: int
    notes: str
    source: str


def _check_unknown(data: dict, allowed: set[str], path: str) -> None:
    for key in data:
        if key not in allowed:
            hint = difflib.get_close_matches(key, sorted(allowed), n=1)
            fix = f"是否想写 {hint[0]!r}？" if hint else f"合法字段：{sorted(allowed)}"
            raise ValidationError(f"{path}.{key}", "未知字段", fix)


def parse_model(data: dict, source: str) -> ModelSpec:
    if not isinstance(data, dict):
        raise ValidationError(source, "清单必须是映射")
    _check_unknown(data, MODEL_FIELDS, source)
    for req in ("name", "path", "runtime"):
        if req not in data:
            raise ValidationError(f"{source}.{req}", "缺少必填字段")
    name = data["name"]
    if not NAME_RE.match(str(name)):
        raise ValidationError(f"{source}.name", f"{name!r} 不是 kebab-case",
                              "改为小写字母、数字与连字符")
    serve = data.get("serve") or {}
    if not isinstance(serve, dict):
        raise ValidationError(f"{source}.serve", "必须是映射")
    _check_unknown(serve, SERVE_FIELDS, f"{source}.serve")
    requires = data.get("requires") or {}
    if not isinstance(requires, dict):
        raise ValidationError(f"{source}.requires", "必须是映射")
    _check_unknown(requires, REQUIRES_FIELDS, f"{source}.requires")

    caps = data.get("capabilities") or ["text"]
    bad = [c for c in caps if c not in CAPABILITIES]
    if bad:
        raise ValidationError(f"{source}.capabilities", f"非法取值 {bad}",
                              f"可选：{sorted(CAPABILITIES)}")
    kv = serve.get("kv_cache_dtype")
    if kv is not None and kv not in KV_DTYPES:
        raise ValidationError(f"{source}.serve.kv_cache_dtype", f"{kv!r} 不是合法取值",
                              f"可选：{sorted(KV_DTYPES)}")
    gmu = serve.get("gpu_memory_utilization")
    if gmu is not None and not (0 < float(gmu) <= 1):
        raise ValidationError(f"{source}.serve.gpu_memory_utilization", "必须在 (0, 1] 内",
                              "例如 0.70")
    for key in POSITIVE_INT_KEYS:
        val = serve.get(key)
        if val is not None and (not isinstance(val, int) or isinstance(val, bool) or val <= 0):
            raise ValidationError(f"{source}.serve.{key}", "必须是正整数", "例如 131072")
    weight_dtype = data.get("weight_dtype")
    if weight_dtype is not None and weight_dtype not in WEIGHT_DTYPES:
        raise ValidationError(f"{source}.weight_dtype", f"{weight_dtype!r} 不是合法取值",
                              f"可选：{sorted(WEIGHT_DTYPES)}")
    return ModelSpec(
        name=name,
        path=data["path"],
        runtime=data["runtime"],
        served_name=data.get("served_name", name),
        capabilities=list(caps),
        weight_dtype=weight_dtype,
        serve=dict(serve),
        requires=dict(requires),
        hook=data.get("hook"),
        notes=data.get("notes", ""),
        source=source,
    )


def parse_runtime(data: dict, source: str) -> RuntimeSpec:
    if not isinstance(data, dict):
        raise ValidationError(source, "清单必须是映射")
    _check_unknown(data, RUNTIME_FIELDS, source)
    for req in ("name", "backend", "venv"):
        if req not in data:
            raise ValidationError(f"{source}.{req}", "缺少必填字段")
    if not NAME_RE.match(str(data["name"])):
        raise ValidationError(f"{source}.name", f"{data['name']!r} 不是 kebab-case",
                              "改为小写字母、数字与连字符")
    if data["backend"] not in BACKENDS:
        raise ValidationError(f"{source}.backend", f"{data['backend']!r} 不是合法取值",
                              f"可选：{sorted(BACKENDS)}")
    env = data.get("env") or {}
    if not isinstance(env, dict):
        raise ValidationError(f"{source}.env", "必须是映射")
    timeout = data.get("ready_timeout_s", 1800)
    if not isinstance(timeout, int) or timeout <= 0:
        raise ValidationError(f"{source}.ready_timeout_s", "必须是正整数", "例如 1800")
    return RuntimeSpec(
        name=data["name"],
        backend=data["backend"],
        venv=data["venv"],
        version=data.get("version"),
        env={str(k): str(v) for k, v in env.items()},
        ready_timeout_s=timeout,
        notes=data.get("notes", ""),
        source=source,
    )
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv-dev/bin/python -m pytest tests/test_schema.py -q`
Expected: `10 passed`

- [ ] **Step 5: 提交**

```bash
git add grace_infer/schema.py tests/test_schema.py
git commit -m "feat(schema): model and runtime manifests with field validation"
```

---

### Task 3: registry — 清单加载与引用解析

**Files:**
- Create: `grace_infer/registry.py`
- Create: `tests/test_registry.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_registry.py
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-dev/bin/python -m pytest tests/test_registry.py -q`
Expected: FAIL（`ModuleNotFoundError: No module named 'grace_infer.registry'`）

- [ ] **Step 3: 写实现**

```python
# grace_infer/registry.py
from __future__ import annotations

import os
from pathlib import Path

import yaml

from .schema import ModelSpec, RuntimeSpec, ValidationError, parse_model, parse_runtime


class NotFoundError(Exception):
    pass


def manifests_root() -> Path:
    return Path(os.environ.get("GRACE_INFER_MANIFESTS", Path.cwd()))


def _load_dir(root: Path, sub: str, parse) -> dict:
    directory = root / sub
    if not directory.is_dir():
        raise NotFoundError(f"清单目录不存在：{directory}")
    out: dict = {}
    for file in sorted(directory.glob("*.yaml")):
        data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
        spec = parse(data, str(file))
        if spec.name != file.stem:
            raise ValidationError(f"{file}.name",
                                  f"name={spec.name!r} 与文件名 {file.stem!r} 不一致",
                                  "保持 name 与文件名一致")
        if spec.name in out:
            raise ValidationError(f"{file}.name", f"重复的 name {spec.name!r}",
                                  "改名或删除重复清单")
        out[spec.name] = spec
    return out


def load_runtimes(root: Path | None = None) -> dict[str, RuntimeSpec]:
    return _load_dir(root or manifests_root(), "runtimes", parse_runtime)


def load_models(root: Path | None = None) -> dict[str, ModelSpec]:
    return _load_dir(root or manifests_root(), "models", parse_model)


def get_model(name: str, root: Path | None = None) -> ModelSpec:
    models = load_models(root)
    if name not in models:
        raise NotFoundError(f"未知模型 {name!r}，可用：{sorted(models)}")
    return models[name]


def resolve_runtime(model: ModelSpec, root: Path | None = None) -> RuntimeSpec:
    runtimes = load_runtimes(root)
    if model.runtime not in runtimes:
        raise NotFoundError(
            f"模型 {model.name!r} 引用的运行时 {model.runtime!r} 不存在，可用：{sorted(runtimes)}")
    return runtimes[model.runtime]
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv-dev/bin/python -m pytest tests/test_registry.py -q`
Expected: `6 passed`

- [ ] **Step 5: 提交**

```bash
git add grace_infer/registry.py tests/test_registry.py
git commit -m "feat(registry): load manifests and resolve runtime references"
```

---

### Task 4: derive — 派生值与跨字段不变式

**Files:**
- Create: `grace_infer/derive.py`
- Create: `tests/test_derive.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_derive.py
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-dev/bin/python -m pytest tests/test_derive.py -q`
Expected: FAIL（`ModuleNotFoundError: No module named 'grace_infer.derive'`）

- [ ] **Step 3: 写实现**

```python
# grace_infer/derive.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .schema import ModelSpec, RuntimeSpec

FAIL = "FAIL"
WARN = "WARN"
SCHEDULER_OVERHEAD_TOKENS = 2048
CHUNKED_OFF_FLAGS = {"--no-enable-chunked-prefill", "--disable-chunked-prefill"}


@dataclass
class Violation:
    code: str
    level: str
    message: str
    fix: str


def derived_values(model: ModelSpec, runtime: RuntimeSpec,
                   weights_bytes: int | None = None) -> dict[str, Any]:
    serve = model.serve
    max_len = int(serve.get("max_model_len") or 0)
    weights_gb = (weights_bytes or 0) / 1024**3
    min_mem = model.requires.get("min_mem_gb")
    if min_mem is None and weights_gb:
        min_mem = weights_gb * 1.3
    return {
        "effective_context": max_len + SCHEDULER_OVERHEAD_TOKENS,
        "kv_budget_gb": None,  # 需运行时 profiling 回填，P1 仅占位
        "min_mem_gb": min_mem,
        "gpu_memory_utilization": float(serve.get("gpu_memory_utilization") or 0.9),
    }


def check_invariants(model: ModelSpec, runtime: RuntimeSpec,
                     visible_gpus: int | None = None,
                     weight_config: dict | None = None) -> list[Violation]:
    out: list[Violation] = []
    serve = model.serve
    caps = set(model.capabilities)

    if caps & {"image", "video"} and serve.get("language_model_only"):
        out.append(Violation(
            "multimodal-vs-lmo", FAIL,
            "声明了 image/video 能力但 language_model_only=true",
            "关闭 language_model_only，或从 capabilities 移除 image/video"))

    kv = serve.get("kv_cache_dtype")
    if kv and kv != "auto" and runtime.backend != "vllm":
        out.append(Violation(
            "kv-dtype-backend", FAIL,
            f"kv_cache_dtype={kv} 仅 vLLM 后端支持，当前 backend={runtime.backend}",
            "改用 vllm 运行时，或移除 kv_cache_dtype"))

    batched = serve.get("max_num_batched_tokens")
    max_len = serve.get("max_model_len")
    if batched and max_len and batched < max_len:
        extra = set(serve.get("extra_args") or [])
        if extra & CHUNKED_OFF_FLAGS:
            out.append(Violation(
                "chunked-prefill", FAIL,
                f"max_num_batched_tokens({batched}) < max_model_len({max_len}) "
                "且分块 prefill 被关闭，长序列会被静默截断",
                "移除 --no-enable-chunked-prefill / --disable-chunked-prefill，"
                "或调大 max_num_batched_tokens"))

    tp = int(serve.get("tensor_parallel_size") or 1)
    if weight_config is None:
        out.append(Violation(
            "tp-heads", WARN,
            "未提供权重 config.json，无法校验注意力头整除",
            "确认权重目录含 config.json"))
    else:
        for key in ("num_attention_heads", "num_key_value_heads"):
            value = weight_config.get(key)
            if value is None:
                out.append(Violation(
                    f"tp-{key}", WARN, f"config.json 缺少 {key}",
                    "确认该架构的字段名后手动核对"))
            elif int(value) % tp:
                out.append(Violation(
                    f"tp-{key}", FAIL,
                    f"{key}={value} 不能被 tensor_parallel_size={tp} 整除",
                    f"改为能整除 {value} 的并行度"))

    if visible_gpus is not None and (tp > visible_gpus or visible_gpus % tp):
        out.append(Violation(
            "tp-devices", FAIL,
            f"tensor_parallel_size={tp} 与可见 GPU 数 {visible_gpus} 不匹配",
            "调整 CUDA_VISIBLE_DEVICES 或 tensor_parallel_size"))

    if model.requires.get("vllm_arch") and runtime.backend != "vllm":
        out.append(Violation(
            "arch-backend", FAIL,
            "requires.vllm_arch 仅对 vLLM 后端有意义",
            "改用 vllm 运行时，或移除 vllm_arch"))

    if model.hook and runtime.backend == "vllm" and not model.notes.strip():
        out.append(Violation(
            "hook-vllm-notes", FAIL,
            "vLLM 后端使用 hook 但未在 notes 说明原因",
            "在 notes 中说明为何需要 hook"))

    return out
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv-dev/bin/python -m pytest tests/test_derive.py -q`
Expected: `10 passed`

- [ ] **Step 5: 提交**

```bash
git add grace_infer/derive.py tests/test_derive.py
git commit -m "feat(derive): derived values and cross-field invariants"
```

---

### Task 5: fingerprint — 配置指纹

**Files:**
- Create: `grace_infer/fingerprint.py`
- Create: `tests/test_fingerprint.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_fingerprint.py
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-dev/bin/python -m pytest tests/test_fingerprint.py -q`
Expected: FAIL（`ModuleNotFoundError: No module named 'grace_infer.fingerprint'`）

- [ ] **Step 3: 写实现**

```python
# grace_infer/fingerprint.py
from __future__ import annotations

import hashlib
import json

from .schema import ModelSpec, RuntimeSpec


def fingerprint(model: ModelSpec, runtime: RuntimeSpec,
                driver_version: str = "", weights_id: str = "") -> str:
    payload = {
        "model": {
            "name": model.name,
            "path": model.path,
            "runtime": model.runtime,
            "served_name": model.served_name,
            "capabilities": sorted(model.capabilities),
            "weight_dtype": model.weight_dtype,
            "serve": model.serve,
            "requires": model.requires,
            "hook": model.hook,
        },
        "runtime": {
            "backend": runtime.backend,
            "venv": runtime.venv,
            "version": runtime.version,
            "env": runtime.env,
            "ready_timeout_s": runtime.ready_timeout_s,
        },
        "driver": driver_version,
        "weights": weights_id,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv-dev/bin/python -m pytest tests/test_fingerprint.py -q`
Expected: `3 passed`

- [ ] **Step 5: 提交**

```bash
git add grace_infer/fingerprint.py tests/test_fingerprint.py
git commit -m "feat(fingerprint): stable config fingerprint for caching and baselines"
```

---

### Task 6: vLLM 后端 — argv 与 env 生成

**Files:**
- Create: `grace_infer/backends/__init__.py`
- Create: `grace_infer/backends/vllm.py`
- Create: `tests/test_vllm_backend.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_vllm_backend.py
from grace_infer.backends.vllm import build_argv, build_env
from grace_infer.schema import parse_model, parse_runtime

RUNTIME = parse_runtime(
    {"name": "vllm-nightly", "backend": "vllm", "venv": "/opt/venv",
     "env": {"CPATH": "/tmp/pydev/usr/include/python3.12"}},
    "runtimes/vllm-nightly.yaml")

QWEN4 = parse_model({
    "name": "qwen4-35b-a3b",
    "path": "/home/linxu/Models/Qwen4-35B-A3B-FP8",
    "runtime": "vllm-nightly",
    "served_name": "Qwen4-35B-A3B",
    "serve": {
        "language_model_only": True,
        "max_model_len": 131072,
        "max_num_seqs": 32,
        "max_num_batched_tokens": 4096,
        "gpu_memory_utilization": 0.70,
        "kv_cache_dtype": "nvfp4",
        "enable_prefix_caching": True,
        "enable_auto_tool_choice": True,
        "tool_call_parser": "qwen4",
        "reasoning_parser": "qwen4",
    },
}, "models/qwen4-35b-a3b.yaml")

EXPECTED = [
    "/opt/venv/bin/vllm", "serve", "/home/linxu/Models/Qwen4-35B-A3B-FP8",
    "--served-model-name", "Qwen4-35B-A3B",
    "--trust-remote-code", "--language-model-only",
    "--enable-prefix-caching",
    "--enable-auto-tool-choice",
    "--tensor-parallel-size", "1",
    "--max-model-len", "131072",
    "--max-num-seqs", "32",
    "--max-num-batched-tokens", "4096",
    "--gpu-memory-utilization", "0.7",
    "--kv-cache-dtype", "nvfp4",
    "--tool-call-parser", "qwen4",
    "--reasoning-parser", "qwen4",
    "--host", "0.0.0.0", "--port", "8000",
]


def test_golden_argv():
    assert build_argv(QWEN4, RUNTIME, {}) == EXPECTED


def test_overrides_take_precedence():
    argv = build_argv(QWEN4, RUNTIME, {"port": 8001, "kv_cache_dtype": "fp8",
                                       "gpu_memory_utilization": 0.6,
                                       "max_model_len": 65536, "api_key": "sk-x"})
    assert argv[argv.index("--port") + 1] == "8001"
    assert argv[argv.index("--kv-cache-dtype") + 1] == "fp8"
    assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.6"
    assert argv[argv.index("--max-model-len") + 1] == "65536"
    assert argv[argv.index("--api-key") + 1] == "sk-x"


def test_extra_args_appended_last():
    model = parse_model({"name": "demo", "path": "/m", "runtime": "vllm-nightly",
                         "serve": {"extra_args": ["--seed", "0"]}}, "models/demo.yaml")
    argv = build_argv(model, RUNTIME, {})
    assert argv[-2:] == ["--seed", "0"]


def test_build_env_injects_runtime_env():
    env = build_env(RUNTIME)
    assert env["CPATH"] == "/tmp/pydev/usr/include/python3.12"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-dev/bin/python -m pytest tests/test_vllm_backend.py -q`
Expected: FAIL（`ModuleNotFoundError: No module named 'grace_infer.backends'`）

- [ ] **Step 3: 写实现**

```python
# grace_infer/backends/__init__.py
```

```python
# grace_infer/backends/vllm.py
from __future__ import annotations

import os

from ..schema import ModelSpec, RuntimeSpec

BOOL_FLAGS = [
    ("trust_remote_code", "--trust-remote-code"),
    ("language_model_only", "--language-model-only"),
    ("enable_prefix_caching", "--enable-prefix-caching"),
    ("enable_auto_tool_choice", "--enable-auto-tool-choice"),
]
VALUE_FLAGS = [
    ("tensor_parallel_size", "--tensor-parallel-size"),
    ("max_model_len", "--max-model-len"),
    ("max_num_seqs", "--max-num-seqs"),
    ("max_num_batched_tokens", "--max-num-batched-tokens"),
    ("gpu_memory_utilization", "--gpu-memory-utilization"),
    ("kv_cache_dtype", "--kv-cache-dtype"),
    ("attention_backend", "--attention-backend"),
    ("tool_call_parser", "--tool-call-parser"),
    ("reasoning_parser", "--reasoning-parser"),
]
DEFAULTS = {"trust_remote_code": True, "tensor_parallel_size": 1}
OVERRIDABLE = ("kv_cache_dtype", "gpu_memory_utilization", "max_model_len", "max_num_seqs")


def resolve_serve(model: ModelSpec, overrides: dict) -> dict:
    serve = dict(DEFAULTS)
    serve.update(model.serve)
    for key in OVERRIDABLE:
        if overrides.get(key) is not None:
            serve[key] = overrides[key]
    return serve


def build_argv(model: ModelSpec, runtime: RuntimeSpec, overrides: dict) -> list[str]:
    serve = resolve_serve(model, overrides)
    argv = [f"{runtime.venv}/bin/vllm", "serve", model.path,
            "--served-model-name", model.served_name]
    for key, flag in BOOL_FLAGS:
        if serve.get(key):
            argv.append(flag)
    for key, flag in VALUE_FLAGS:
        value = serve.get(key)
        if value is not None:
            argv += [flag, str(value)]
    argv += ["--host", str(overrides.get("host", "0.0.0.0")),
             "--port", str(overrides.get("port", 8000))]
    if overrides.get("api_key"):
        argv += ["--api-key", str(overrides["api_key"])]
    argv += [str(a) for a in (serve.get("extra_args") or [])]
    return argv


def build_env(runtime: RuntimeSpec) -> dict[str, str]:
    env = dict(os.environ)
    env.update(runtime.env)
    return env
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv-dev/bin/python -m pytest tests/test_vllm_backend.py -q`
Expected: `4 passed`

- [ ] **Step 5: 提交**

```bash
git add grace_infer/backends/__init__.py grace_infer/backends/vllm.py tests/test_vllm_backend.py
git commit -m "feat(vllm): build serve argv and env from manifests"
```

---

### Task 7: transformers 后端与 Inkling hook

**Files:**
- Create: `grace_infer/backends/transformers.py`
- Create: `grace_infer/hooks/__init__.py`
- Create: `grace_infer/hooks/inkling.py`
- Modify: `grace_infer/backends/__init__.py`（加入统一 `ready_check`）
- Create: `tests/test_transformers_backend.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_transformers_backend.py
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-dev/bin/python -m pytest tests/test_transformers_backend.py -q`
Expected: FAIL（`ModuleNotFoundError: No module named 'grace_infer.backends.transformers'`）

- [ ] **Step 3: 写实现**

```python
# grace_infer/hooks/__init__.py
```

```python
# grace_infer/backends/__init__.py（替换 Task 6 创建的空文件）
from __future__ import annotations

from ..schema import ModelSpec, RuntimeSpec


def ready_check(model: ModelSpec, runtime: RuntimeSpec, base_url: str, timeout_s: int,
                api_key: str | None = None) -> bool:
    from ..process import wait_ready

    if model.hook:
        from .transformers import load_hook

        hook = load_hook(model.hook)
        if hasattr(hook, "ready_check"):
            return bool(hook.ready_check(base_url, timeout_s, api_key))
    return wait_ready(base_url, model.served_name, timeout_s, api_key)
```

```python
# grace_infer/backends/transformers.py
from __future__ import annotations

import importlib

from ..schema import ModelSpec, RuntimeSpec, ValidationError


def load_hook(name: str):
    try:
        return importlib.import_module(f"grace_infer.hooks.{name}")
    except ModuleNotFoundError as exc:
        raise ValidationError(f"hook:{name}", "hook 模块不存在",
                              f"创建 grace_infer/hooks/{name}.py") from exc


def build_argv(model: ModelSpec, runtime: RuntimeSpec, overrides: dict) -> list[str]:
    if not model.hook:
        raise ValidationError(f"{model.source}.hook", "transformers 后端必须声明 hook",
                              "在清单中增加 hook: <名称>")
    hook = load_hook(model.hook)
    return list(hook.build_command(model, runtime, overrides))
```

```python
# grace_infer/hooks/inkling.py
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
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv-dev/bin/python -m pytest tests/test_transformers_backend.py -q`
Expected: `5 passed`

- [ ] **Step 5: 提交**

```bash
git add grace_infer/backends/transformers.py grace_infer/hooks/__init__.py grace_infer/hooks/inkling.py tests/test_transformers_backend.py
git commit -m "feat(transformers): hook-based backend with Inkling command builder"
```

---

### Task 8: process — 状态目录、就绪、启停

**Files:**
- Create: `grace_infer/process.py`
- Create: `tests/test_process.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_process.py
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from grace_infer import process


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("GRACE_INFER_HOME", str(tmp_path))
    return tmp_path


class _Handler(BaseHTTPRequestHandler):
    payload = {"data": [{"id": "Qwen4-35B-A3B"}]}

    def do_GET(self):
        body = json.dumps(self.payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _serve():
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}/v1"


def test_pid_roundtrip():
    process.write_pid("demo", 4242)
    assert process.read_pid("demo") == 4242
    process.clear_pid("demo")
    assert process.read_pid("demo") is None


def test_is_alive_detects_dead_pid():
    assert process.is_alive(os.getpid()) is True
    assert process.is_alive(999999) is False
    assert process.is_alive(None) is False


def test_status_states():
    assert process.status_of("demo") == "absent"
    process.write_pid("demo", 999999)
    assert process.status_of("demo") == "stale"
    process.write_pid("demo", os.getpid())
    assert process.status_of("demo", "http://127.0.0.1:1/v1", "Qwen4-35B-A3B") == "starting"


def test_wait_ready_success_and_timeout():
    server, base = _serve()
    try:
        assert process.wait_ready(base, "Qwen4-35B-A3B", 5) is True
        assert process.wait_ready(base, "Other-Model", 2) is False
    finally:
        server.shutdown()


def test_stop_returns_false_when_absent():
    assert process.stop("demo") is False


def test_spawn_writes_log_and_pid(tmp_path):
    log = tmp_path / "logs" / "demo.log"
    pid = process.spawn(["python3", "-c", "print('hi')"], dict(os.environ), log)
    process.write_pid("demo", pid)
    assert log.exists()
    assert process.read_pid("demo") == pid
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-dev/bin/python -m pytest tests/test_process.py -q`
Expected: FAIL（`ModuleNotFoundError: No module named 'grace_infer.process'`）

- [ ] **Step 3: 写实现**

```python
# grace_infer/process.py
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path


def state_dir() -> Path:
    return Path(os.environ.get("GRACE_INFER_HOME", Path.home() / ".grace-infer"))


def pid_path(name: str) -> Path:
    return state_dir() / "run" / f"{name}.pid"


def log_path(name: str) -> Path:
    return state_dir() / "logs" / f"{name}.log"


def write_pid(name: str, pid: int) -> None:
    path = pid_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(pid), encoding="utf-8")


def read_pid(name: str) -> int | None:
    path = pid_path(name)
    if not path.exists():
        return None
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except ValueError:
        return None


def clear_pid(name: str) -> None:
    pid_path(name).unlink(missing_ok=True)


def is_alive(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def wait_ready(base_url: str, served_name: str | None, timeout_s: int,
               api_key: str | None = None) -> bool:
    deadline = time.time() + timeout_s
    url = base_url.rstrip("/") + "/models"
    while time.time() < deadline:
        request = urllib.request.Request(url)
        if api_key:
            request.add_header("Authorization", f"Bearer {api_key}")
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                data = json.load(response)
            ids = [item.get("id") for item in data.get("data", [])]
            if served_name is None or served_name in ids:
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def status_of(name: str, base_url: str | None = None, served_name: str | None = None,
              api_key: str | None = None) -> str:
    pid = read_pid(name)
    if pid is None:
        return "absent"
    if not is_alive(pid):
        return "stale"
    if base_url and wait_ready(base_url, served_name, 3, api_key):
        return "running"
    return "starting"


def spawn(argv: list[str], env: dict[str, str], log_file: Path) -> int:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "ab") as handle:
        proc = subprocess.Popen(argv, env=env, stdout=handle,
                                stderr=subprocess.STDOUT, start_new_session=True)
    return proc.pid


def stop(name: str, grace_s: int = 30) -> bool:
    pid = read_pid(name)
    if pid is None or not is_alive(pid):
        clear_pid(name)
        return False
    os.kill(pid, signal.SIGTERM)
    deadline = time.time() + grace_s
    while time.time() < deadline and is_alive(pid):
        time.sleep(0.5)
    if is_alive(pid):
        os.kill(pid, signal.SIGKILL)
    clear_pid(name)
    return True
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv-dev/bin/python -m pytest tests/test_process.py -q`
Expected: `6 passed`

- [ ] **Step 5: 提交**

```bash
git add grace_infer/process.py tests/test_process.py
git commit -m "feat(process): pid state, readiness polling, spawn and stop"
```

---

### Task 9: doctor — 17 项检查与指纹缓存

**Files:**
- Create: `grace_infer/doctor.py`
- Create: `tests/test_doctor.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_doctor.py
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-dev/bin/python -m pytest tests/test_doctor.py -q`
Expected: FAIL（`ModuleNotFoundError: No module named 'grace_infer.doctor'`）

- [ ] **Step 3: 写实现**

```python
# grace_infer/doctor.py
from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .derive import check_invariants, derived_values
from .fingerprint import fingerprint
from .process import is_alive, read_pid, state_dir
from .schema import ModelSpec, RuntimeSpec

CACHE_TTL_S = 60


@dataclass
class CheckResult:
    name: str
    level: str
    message: str
    fix: str = ""


def _run(cmd: list[str], timeout: int = 120) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, (proc.stdout + proc.stderr).strip()
    except Exception as exc:  # noqa: BLE001 - 诊断工具需吞掉所有异常
        return 127, str(exc)


def _python_headers_ok(env: dict[str, str]) -> bool:
    cpath = env.get("CPATH", "")
    return any((Path(p) / "Python.h").exists() for p in cpath.split(":") if p)


def _visible_gpus() -> int | None:
    code, out = _run(["nvidia-smi", "-L"])
    if code != 0:
        return None
    physical = len([line for line in out.splitlines() if line.startswith("GPU ")])
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        return len([x for x in visible.split(",") if x.strip()])
    return physical


def _driver_version() -> str:
    code, out = _run(["nvidia-smi", "--query-gpu=driver_version",
                      "--format=csv,noheader"])
    return out.splitlines()[0].strip() if code == 0 and out else ""


def _weights_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.glob("*.safetensors"))


def _weight_config(path: Path) -> dict | None:
    file = path / "config.json"
    if not file.exists():
        return None
    try:
        return json.loads(file.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _shards_ok(path: Path) -> tuple[bool, str]:
    index = path / "model.safetensors.index.json"
    if not index.exists():
        return any(path.glob("*.safetensors")), "无 index.json，按单文件校验"
    try:
        data = json.loads(index.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return False, f"index.json 解析失败：{exc}"
    missing = [name for name in set(data.get("weight_map", {}).values())
               if not (path / name).exists()]
    if missing:
        return False, f"缺失分片：{sorted(missing)[:3]}"
    return True, "分片齐全"


def _cache_path(fp: str) -> Path:
    return state_dir() / "doctor" / f"{fp}.json"


def _load_cache(fp: str) -> list[CheckResult] | None:
    path = _cache_path(fp)
    if not path.exists() or time.time() - path.stat().st_mtime > CACHE_TTL_S:
        return None
    return [CheckResult(**item) for item in json.loads(path.read_text(encoding="utf-8"))]


def _save_cache(fp: str, results: list[CheckResult]) -> None:
    path = _cache_path(fp)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps([asdict(r) for r in results], ensure_ascii=False),
                   encoding="utf-8")
    os.replace(tmp, path)


def run_checks(model: ModelSpec, runtime: RuntimeSpec, port: int,
               use_cache: bool = True, api_key: str | None = None) -> list[CheckResult]:
    driver = _driver_version()
    weights_path = Path(model.path)
    fp = fingerprint(model, runtime, driver, model.path)
    if use_cache:
        cached = _load_cache(fp)
        if cached is not None:
            return cached

    out: list[CheckResult] = []

    def add(name: str, level: str, message: str, fix: str = "") -> None:
        out.append(CheckResult(name, level, message, fix))

    vllm_bin = f"{runtime.venv}/bin/vllm"
    python_bin = f"{runtime.venv}/bin/python"
    if runtime.backend == "vllm":
        if os.access(vllm_bin, os.X_OK):
            add("runtime-executable", "PASS", f"{vllm_bin} 可执行")
        else:
            add("runtime-executable", "FAIL", f"{vllm_bin} 不存在或不可执行",
                f"确认 {runtime.venv} 是否为正确的 venv")
    else:
        if os.access(python_bin, os.X_OK):
            add("runtime-executable", "PASS", f"{python_bin} 可执行")
        else:
            add("runtime-executable", "FAIL", f"{python_bin} 不存在或不可执行",
                f"确认 {runtime.venv} 是否为正确的 venv")

    if runtime.version and runtime.backend == "vllm":
        code, text = _run([vllm_bin, "--version"])
        found = text.splitlines()[-1].strip() if text else ""
        if code == 0 and runtime.version in found:
            add("vllm-version", "PASS", f"版本匹配 {found}")
        else:
            add("vllm-version", "WARN",
                f"期望 {runtime.version}，实际 {found or '未知'}",
                "更新 runtimes 清单中的 version 或更换 venv")

    arch = model.requires.get("vllm_arch")
    if arch and runtime.backend == "vllm":
        code, _ = _run([python_bin, "-c",
                        "from vllm.model_executor.models.registry import ModelRegistry;"
                        "import sys;"
                        f"sys.exit(0 if {arch!r} in ModelRegistry.get_supported_archs() else 1)"])
        if code == 0:
            add("arch-support", "PASS", f"{arch} 已注册")
        else:
            add("arch-support", "FAIL", f"当前 vLLM 不支持 {arch}",
                "换用包含该架构的 vLLM 版本（如 nightly）并更新 runtime")

    driver_min = model.requires.get("driver_min")
    if driver_min:
        if not driver:
            add("driver-version", "FAIL", "无法读取驱动版本", "确认 nvidia-smi 可用")
        elif tuple(int(x) for x in driver.split(".")[:2]) < tuple(
                int(x) for x in str(driver_min).split(".")[:2]):
            add("driver-version", "FAIL", f"驱动 {driver} 低于要求 {driver_min}",
                "升级驱动（多模态视觉编码器需 R595+）")
        else:
            add("driver-version", "PASS", f"驱动 {driver}")

    if runtime.backend == "vllm":
        if _python_headers_ok(runtime.env):
            add("python-headers", "PASS", "CPATH 中找到 Python.h")
        else:
            add("python-headers", "FAIL", "CPATH 中未找到 Python.h，Triton 无法编译",
                "cd /tmp && apt-get download libpython3.12-dev python3.12-dev && "
                "dpkg -x libpython3.12-dev_*.deb /tmp/pydev && "
                "dpkg -x python3.12-dev_*.deb /tmp/pydev")

    if model.requires.get("flashinfer_patch"):
        code, text = _run(["python3", "scripts/apply_patch.py", "--check"])
        add("flashinfer-patch", "PASS" if code == 0 else "FAIL",
            text.splitlines()[-1] if text else "检查失败",
            "运行 python3 scripts/apply_patch.py 应用补丁")

    if not weights_path.is_dir():
        add("weights", "FAIL", f"权重目录不存在：{model.path}", "确认 path 或重新下载权重")
        weights_bytes = 0
        weight_config = None
    else:
        ok, detail = _shards_ok(weights_path)
        add("weights", "PASS" if ok else "FAIL", detail,
            "" if ok else "重新下载缺失分片")
        weights_bytes = _weights_bytes(weights_path)
        weight_config = _weight_config(weights_path)

    derived = derived_values(model, runtime, weights_bytes)
    code, text = _run(["free", "-g"])
    available = None
    if code == 0:
        for line in text.splitlines():
            if line.startswith("Mem:"):
                parts = line.split()
                available = float(parts[6]) if len(parts) > 6 else None
    min_mem = derived["min_mem_gb"]
    running = read_pid(model.name)
    if min_mem and available is not None:
        if available < min_mem:
            level = "WARN" if running and is_alive(running) else "FAIL"
            add("memory-fit", level,
                f"可用内存 {available} GiB 低于估计下限 {min_mem:.1f} GiB",
                "关闭其他进程、降低 gpu_memory_utilization 或换更小权重")
        else:
            add("memory-fit", "PASS", f"可用内存 {available} GiB ≥ {min_mem:.1f} GiB")

    code, text = _run(["ss", "-ltn"])
    occupied = code == 0 and f":{port} " in text
    if occupied:
        add("port", "FAIL", f"端口 {port} 已被占用", "换端口（--port）或停止占用进程")
    else:
        add("port", "PASS", f"端口 {port} 空闲")

    code, text = _run(["df", "-h", "/"])
    min_disk = model.requires.get("min_disk_gb")
    if code == 0 and min_disk:
        free_gb = float(text.splitlines()[-1].split()[3].rstrip("G"))
        add("disk", "PASS" if free_gb >= float(min_disk) else "WARN",
            f"根分区可用 {free_gb} GiB（要求 {min_disk} GiB）", "清理磁盘")

    gpus = _visible_gpus()
    if gpus is None:
        add("gpu-visible", "FAIL", "nvidia-smi 不可用或未检测到 GPU", "检查驱动与容器可见性")
    else:
        add("gpu-visible", "PASS", f"可见 GPU 数 {gpus}")

    if runtime.backend == "vllm":
        code, text = _run([python_bin, "-c",
                           "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"])
        if code == 0:
            add("platform-capability", "PASS", "torch.cuda 可用")
        else:
            add("platform-capability", "FAIL",
                f"torch 无法使用 CUDA：{text.splitlines()[-1] if text else '未知'}",
                "驱动或 CUDA 运行时不支持当前 venv 的 torch")

    code, text = _run(["nvidia-smi", "topo", "-m"])
    add("topology", "INFO", text.splitlines()[0] if text else "无法读取拓扑")

    batched = model.serve.get("max_num_batched_tokens")
    max_len = model.serve.get("max_model_len")
    if batched and max_len and batched < max_len:
        extra = set(model.serve.get("extra_args") or [])
        if extra & {"--no-enable-chunked-prefill", "--disable-chunked-prefill"}:
            add("chunked-prefill", "FAIL",
                "批 token 小于上下文长度且分块 prefill 被关闭，长序列会被静默截断",
                "移除关闭分块 prefill 的参数")
        else:
            add("chunked-prefill", "PASS", "分块 prefill 未被关闭")

    for violation in check_invariants(model, runtime, gpus, weight_config):
        add(f"invariant:{violation.code}", violation.level,
            violation.message, violation.fix)

    if running and is_alive(running):
        add("already-running", "WARN", f"模型 {model.name} 已有运行中的进程",
            "先执行 grace-infer stop 或使用 --port 启动新实例")

    if use_cache:
        _save_cache(fp, out)
    return out
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv-dev/bin/python -m pytest tests/test_doctor.py -q`
Expected: `6 passed`

- [ ] **Step 5: 提交**

```bash
git add grace_infer/doctor.py tests/test_doctor.py
git commit -m "feat(doctor): environment checks with fingerprint cache"
```

---

### Task 10: CLI — 命令面与退出码

**Files:**
- Create: `grace_infer/cli.py`
- Create: `tests/test_cli.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_cli.py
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-dev/bin/python -m pytest tests/test_cli.py -q`
Expected: FAIL（`ModuleNotFoundError: No module named 'grace_infer.cli'`）

- [ ] **Step 3: 写实现**

```python
# grace_infer/cli.py
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys

from . import backends, doctor, process
from .backends import transformers as tf_backend
from .backends import vllm as vllm_backend
from .registry import NotFoundError, get_model, load_models, manifests_root, resolve_runtime
from .schema import ValidationError

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_DOCTOR, EXIT_SERVE, EXIT_NOT_FOUND = 0, 1, 2, 3, 4, 5


def _overrides(args: argparse.Namespace) -> dict:
    return {
        "host": getattr(args, "host", None) or "0.0.0.0",
        "port": getattr(args, "port", None) or 8000,
        "api_key": getattr(args, "api_key", None),
        "kv_cache_dtype": getattr(args, "kv_dtype", None),
        "gpu_memory_utilization": getattr(args, "gpu_mem", None),
        "max_model_len": getattr(args, "max_len", None),
        "max_num_seqs": getattr(args, "max_seqs", None),
    }


def _backend(runtime):
    return vllm_backend if runtime.backend == "vllm" else tf_backend


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="grace-infer")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list").add_argument("--json", action="store_true")
    show = sub.add_parser("show")
    show.add_argument("name")
    show.add_argument("--json", action="store_true")

    serve = sub.add_parser("serve")
    serve.add_argument("name")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    serve.add_argument("--kv-dtype")
    serve.add_argument("--gpu-mem", type=float)
    serve.add_argument("--max-len", type=int)
    serve.add_argument("--max-seqs", type=int)
    serve.add_argument("--api-key")
    serve.add_argument("--detach", action="store_true")
    serve.add_argument("--dry-run", action="store_true")
    serve.add_argument("--skip-doctor", action="store_true")
    serve.add_argument("--log")

    stop = sub.add_parser("stop")
    stop.add_argument("name")
    stop.add_argument("--force", action="store_true")

    sub.add_parser("status").add_argument("--json", action="store_true")

    doc = sub.add_parser("doctor")
    doc.add_argument("name", nargs="?")
    doc.add_argument("--json", action="store_true")
    doc.add_argument("--no-cache", action="store_true")

    sub.add_parser("version")
    return parser


def _cmd_list(args) -> int:
    models = load_models()
    rows = [{"name": m.name, "runtime": m.runtime, "served_name": m.served_name,
             "capabilities": m.capabilities, "path_exists": os.path.isdir(m.path)}
            for m in models.values()]
    if args.json:
        print(json.dumps(rows, ensure_ascii=False))
    else:
        for row in rows:
            print(f"{row['name']:24} {row['runtime']:16} "
                  f"{','.join(row['capabilities']):20} path={'ok' if row['path_exists'] else 'missing'}")
    return EXIT_OK


def _cmd_show(args) -> int:
    model = get_model(args.name)
    runtime = resolve_runtime(model)
    argv = _backend(runtime).build_argv(model, runtime, _overrides(args))
    if args.json:
        print(json.dumps({"model": model.name, "runtime": runtime.name,
                          "argv": argv, "env": runtime.env}, ensure_ascii=False))
    else:
        print(shlex.join(argv))
    return EXIT_OK


def _cmd_serve(args) -> int:
    model = get_model(args.name)
    runtime = resolve_runtime(model)
    overrides = _overrides(args)
    if not overrides["api_key"]:
        import os
        overrides["api_key"] = os.environ.get("GRACE_INFER_API_KEY")
    backend = _backend(runtime)
    argv = backend.build_argv(model, runtime, overrides)
    env = vllm_backend.build_env(runtime) if runtime.backend == "vllm" else None
    if args.dry_run:
        print(shlex.join(argv))
        return EXIT_OK
    if not args.skip_doctor:
        results = doctor.run_checks(model, runtime, overrides["port"], use_cache=False,
                                    api_key=overrides["api_key"])
        failures = [r for r in results if r.level == "FAIL"]
        if failures:
            for item in failures:
                print(f"FAIL {item.name}: {item.message}\n     修复：{item.fix}")
            return EXIT_DOCTOR
    base_url = f"http://127.0.0.1:{overrides['port']}/v1"
    if args.detach:
        log_file = process.log_path(model.name)
        pid = process.spawn(argv, env or {}, log_file)
        process.write_pid(model.name, pid)
    else:
        import subprocess
        pid = subprocess.Popen(argv, env=env).pid
        process.write_pid(model.name, pid)
    if not backends.ready_check(model, runtime, base_url, runtime.ready_timeout_s,
                                overrides["api_key"]):
        print("启动失败或就绪超时", file=sys.stderr)
        return EXIT_SERVE
    print(f"端点：{base_url}  模型：{model.served_name}")
    print("鉴权：" + ("Bearer API Key" if overrides["api_key"] else "无（未设置 --api-key 或 GRACE_INFER_API_KEY）"))
    return EXIT_OK


def _cmd_stop(args) -> int:
    if args.name == "all":
        for name in [p.stem for p in (process.state_dir() / "run").glob("*.pid")]:
            process.stop(name)
        return EXIT_OK
    return EXIT_OK if process.stop(args.name) else EXIT_NOT_FOUND


def _cmd_status(args) -> int:
    rows = []
    for pid_file in sorted((process.state_dir() / "run").glob("*.pid")):
        name = pid_file.stem
        rows.append({"name": name, "pid": process.read_pid(name),
                     "state": process.status_of(name)})
    if args.json:
        print(json.dumps(rows, ensure_ascii=False))
    else:
        for row in rows:
            print(f"{row['name']:24} pid={row['pid']:<8} {row['state']}")
    return EXIT_OK


def _cmd_doctor(args) -> int:
    if not args.name:
        print("请指定模型名；全量环境检查将在后续版本提供")
        return EXIT_USAGE
    model = get_model(args.name)
    runtime = resolve_runtime(model)
    results = run_checks(model, runtime, 8000, use_cache=not args.no_cache)
    if args.json:
        print(json.dumps([r.__dict__ for r in results], ensure_ascii=False))
    else:
        for item in results:
            line = f"{item.level:5} {item.name}: {item.message}"
            if item.fix:
                line += f"\n      修复：{item.fix}"
            print(line)
    return EXIT_DOCTOR if any(r.level == "FAIL" for r in results) else EXIT_OK


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    handlers = {"list": _cmd_list, "show": _cmd_show, "serve": _cmd_serve,
                "stop": _cmd_stop, "status": _cmd_status, "doctor": _cmd_doctor}
    if args.command == "version":
        from . import __version__
        print(__version__)
        return EXIT_OK
    try:
        return handlers[args.command](args)
    except NotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_NOT_FOUND
    except ValidationError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_USAGE
    except Exception as exc:  # noqa: BLE001
        print(f"未预期错误：{exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv-dev/bin/python -m pytest tests/test_cli.py -q`
Expected: `7 passed`

- [ ] **Step 5: 提交**

```bash
git add grace_infer/cli.py tests/test_cli.py
git commit -m "feat(cli): list/show/serve/stop/status/doctor with exit codes"
```

---

### Task 11: 初始清单与使用文档

**Files:**
- Create: `models/qwen4-35b-a3b.yaml`
- Create: `models/inkling-2-mini.yaml`
- Create: `runtimes/vllm-0-34.yaml`
- Create: `runtimes/vllm-nightly.yaml`
- Create: `runtimes/transformers.yaml`
- Create: `docs/model-registry.md`
- Create: `tests/test_manifests.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_manifests.py
import os

from grace_infer.backends.vllm import build_argv
from grace_infer.registry import load_models, load_runtimes, resolve_runtime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_shipped_manifests_load():
    models = load_models(ROOT)
    runtimes = load_runtimes(ROOT)
    assert {"qwen4-35b-a3b", "inkling-2-mini"} <= set(models)
    assert {"vllm-0-34", "vllm-nightly", "transformers"} <= set(runtimes)


def test_qwen4_argv_matches_current_script():
    model = load_models(ROOT)["qwen4-35b-a3b"]
    runtime = resolve_runtime(model, ROOT)
    argv = build_argv(model, runtime, {})
    joined = " ".join(argv)
    for expected in ("--language-model-only", "--max-model-len 131072",
                     "--max-num-seqs 32", "--max-num-batched-tokens 4096",
                     "--gpu-memory-utilization 0.7", "--kv-cache-dtype nvfp4",
                     "--enable-prefix-caching", "--tool-call-parser qwen4",
                     "--reasoning-parser qwen4"):
        assert expected in joined
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-dev/bin/python -m pytest tests/test_manifests.py -q`
Expected: FAIL（`NotFoundError: 清单目录不存在`）

- [ ] **Step 3: 写清单与文档**

```yaml
# models/qwen4-35b-a3b.yaml
name: qwen4-35b-a3b
path: /home/linxu/Models/Qwen4-35B-A3B-FP8
runtime: vllm-nightly
served_name: Qwen4-35B-A3B
capabilities: [text, tools, reasoning]
weight_dtype: fp8
serve:
  language_model_only: true
  max_model_len: 131072
  max_num_seqs: 32
  max_num_batched_tokens: 4096
  gpu_memory_utilization: 0.70
  kv_cache_dtype: nvfp4
  enable_prefix_caching: true
  enable_auto_tool_choice: true
  tool_call_parser: qwen4
  reasoning_parser: qwen4
requires:
  driver_min: "580"
  vllm_arch: Qwen4MoeForConditionalGeneration
  min_mem_gb: 100
  min_disk_gb: 5
notes: |
  视觉编码器需驱动 R595+，当前仅文本（language_model_only）。
  MTP 投机解码在 GB10 上实测无收益，不启用。
```

```yaml
# models/inkling-2-mini.yaml
name: inkling-2-mini
path: /home/linxu/Models/Inkling-2-Mini
runtime: transformers
served_name: Inkling-2-Mini
capabilities: [text]
hook: inkling
notes: transformers 原生服务（FastAPI + uvicorn），不走 vLLM；不支持 API key 鉴权。
```

```yaml
# runtimes/vllm-nightly.yaml
name: vllm-nightly
backend: vllm
venv: /home/linxu/llm_infer_qwen4
version: 0.35.0rc1.dev597+g2ef14f90f
env:
  CPATH: /tmp/pydev/usr/include/python3.12:/tmp/pydev/usr/include
  VLLM_ENGINE_READY_TIMEOUT_S: "1800"
ready_timeout_s: 1800
notes: Qwen4MoeForConditionalGeneration 仅 nightly 映射到 qwen4_exp 实现
```

```yaml
# runtimes/vllm-0-34.yaml
name: vllm-0-34
backend: vllm
venv: /home/linxu/llm_infer
version: 0.34.0
notes: 现有环境，含 FlashInfer 0.7.5 patch
```

```yaml
# runtimes/transformers.yaml
name: transformers
backend: transformers
venv: /home/linxu/llm_infer
notes: Inkling 使用该环境的 python 运行 scripts/serve_inkling.py
```

```markdown
<!-- docs/model-registry.md -->
# 模型清单与 CLI

## 清单位置

清单根目录由环境变量 `GRACE_INFER_MANIFESTS` 指定，缺省为当前工作目录，其下需有 `models/` 与 `runtimes/`。

## 新增一个模型

1. 在 `runtimes/` 选一个已有运行时；没有合适的就新增一份（`backend` + `venv` + 可选 `env`/`version`）
2. 新建 `models/<name>.yaml`：`name`（kebab-case，与文件名一致）、`path`、`runtime` 必填
3. `grace-infer doctor <name>` 检查环境
4. `grace-infer serve <name> --dry-run` 复核命令
5. `grace-infer serve <name>` 启动

## 字段速查

见 `docs/superpowers/specs/2026-12-10-model-registry-cli-design.md` 第 5、6 节。

## 常用命令

    grace-infer list
    grace-infer show <name>
    grace-infer serve <name> [--port 8001] [--api-key sk-...] [--detach] [--dry-run]
    grace-infer status
    grace-infer stop <name|all>
    grace-infer doctor <name>

API key 也可用环境变量 `GRACE_INFER_API_KEY` 提供；不要把 key 写进清单。

## 退出码

0 成功 / 1 未预期错误 / 2 用法或清单校验失败 / 3 doctor 有 FAIL / 4 启动失败或就绪超时 / 5 目标不存在
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv-dev/bin/python -m pytest tests/test_manifests.py -q`
Expected: `2 passed`

- [ ] **Step 5: 提交**

```bash
git add models runtimes docs/model-registry.md tests/test_manifests.py
git commit -m "feat: ship initial model and runtime manifests with docs"
```

---

### Task 12: 脚本薄封装与手动 smoke

**Files:**
- Modify: `scripts/serve_qwen4.sh`
- Modify: `scripts/serve_model.sh`
- Modify: `scripts/serve_inkling.py`（仅在文件头注释中标注已由 `grace-infer serve inkling-2-mini` 接管，逻辑不改）
- Create: `tests/test_wrappers.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_wrappers.py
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
    assert "--max-model-len 131072" in result.stdout


def test_serve_qwen4_api_key_flag():
    result = _run("serve_qwen4.sh", "--dry-run", "--api-key", "sk-test")
    assert result.returncode == 0, result.stderr
    assert "--api-key sk-test" in result.stdout


def test_serve_model_delegates_without_model_flag():
    result = _run("serve_model.sh", "--dry-run")
    assert result.returncode == 2  # 委托给 CLI 后缺少模型名，属用法错误
    assert "usage" in (result.stdout + result.stderr).lower() or "模型" in result.stderr


def test_serve_model_keeps_legacy_path():
    text = open(os.path.join(ROOT, "scripts", "serve_model.sh"), encoding="utf-8").read()
    assert "--model" in text
    assert "vllm" in text
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-dev/bin/python -m pytest tests/test_wrappers.py -q`
Expected: FAIL（`serve_qwen4.sh --dry-run` 不认识该参数）

- [ ] **Step 3: 改写封装脚本**

```bash
# scripts/serve_qwen4.sh（整体替换为薄封装）
#!/bin/bash
# ============================================================================
# Qwen4-35B-A3B launcher — thin wrapper over `grace-infer serve`
# ============================================================================
# Usage:
#   bash scripts/serve_qwen4.sh
#   bash scripts/serve_qwen4.sh --port 8001 --kv-dtype fp8 --max-len 65536
#   bash scripts/serve_qwen4.sh --api-key sk-... --detach
#   bash scripts/serve_qwen4.sh --dry-run
# ============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export GRACE_INFER_MANIFESTS="${GRACE_INFER_MANIFESTS:-$REPO_ROOT}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

exec python3 -m grace_infer.cli serve qwen4-35b-a3b "$@"
```

```bash
# scripts/serve_model.sh —— 紧跟 set -euo pipefail 之后插入（参数解析之前）
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! " $* " =~ " --model " && ! " $* " =~ " --config " \
      && -d "${GRACE_INFER_MANIFESTS:-$REPO_ROOT}/models" ]]; then
    export GRACE_INFER_MANIFESTS="${GRACE_INFER_MANIFESTS:-$REPO_ROOT}"
    export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
    exec python3 -m grace_infer.cli serve "$@"
fi
```

```python
# scripts/serve_inkling.py —— 仅在文件头 docstring 末尾追加一行，不改逻辑
# 注意：推荐改用 `grace-infer serve inkling-2-mini`（清单 + hook 方式）；
#       本脚本保留用于直接调试，行为不变。
```

说明：`serve_model.sh` 保留原有 `--model` / `--config` 全部逻辑，仅在"未指定模型且存在清单"时委托给 CLI，确保旧用法行为不变（委托时用法为 `serve_model.sh <模型名> [--dry-run ...]`）。

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv-dev/bin/python -m pytest -q`
Expected: 全部通过（含前 11 个任务的测试）

- [ ] **Step 5: 手动 smoke（真机，不进 CI）**

```bash
# 1) dry-run 与旧脚本参数集合比对
bash scripts/serve_qwen4.sh --dry-run
# 2) doctor
python3 -m grace_infer.cli doctor qwen4-35b-a3b
# 3) 真机起停（会中断现有服务，需先停掉当前 vLLM 进程）
python3 -m grace_infer.cli serve qwen4-35b-a3b --api-key "$(cat /tmp/qwen4_api_key.txt)" --detach
python3 -m grace_infer.cli status
python3 -m grace_infer.cli stop qwen4-35b-a3b
```

Expected：dry-run 输出包含 `--kv-cache-dtype nvfp4 --max-model-len 131072`；doctor 无 FAIL；服务可起、`status` 显示 `running`、`stop` 后 `status` 显示 `absent`。

- [ ] **Step 6: 提交**

```bash
git add scripts/serve_qwen4.sh scripts/serve_model.sh scripts/serve_inkling.py tests/test_wrappers.py
git commit -m "refactor(scripts): delegate launchers to grace-infer CLI"
```

---

## 完成标准

- `.venv-dev/bin/python -m pytest -q` 全绿
- `grace-infer list` 列出 `qwen4-35b-a3b` 与 `inkling-2-mini`
- `grace-infer doctor qwen4-35b-a3b` 无 FAIL
- `grace-infer serve qwen4-35b-a3b --dry-run` 参数集合与旧 `serve_qwen4.sh` 一致
- 三个旧脚本仍可用
