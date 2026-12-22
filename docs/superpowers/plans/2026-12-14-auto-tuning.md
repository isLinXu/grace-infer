# P2 Auto-Tuning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 grace-infer 增加可比较的 HTTP 基准、维护窗口内的分阶段参数搜索，以及带备份/回滚的显式清单应用。

**Architecture:** `benchmark.py` 负责确定性负载与 SSE 指标；`tuning.py` 负责候选计划、预检、进程组生命周期、搜索与排名；`results.py` 负责环境绑定和 JSON/Markdown；`manifest_patch.py` 负责四键文本级修改与回滚。CLI 复用 P1 的 registry/backends/process/doctor，不复制命令生成逻辑。

**Tech Stack:** Python 3.12 标准库（urllib、ThreadPoolExecutor、dataclasses、fcntl）、PyYAML、pytest；不新增第三方依赖。

**Spec:** `docs/superpowers/specs/2026-12-11-auto-tuning-design.md`

---

## 环境与执行边界

- 开发环境：`.venv-dev/bin/python`，当前 P1 全量测试为 **76 passed**。
- 所有自动测试必须使用临时 `GRACE_INFER_HOME`、`GRACE_INFER_MANIFESTS` 和本地假服务，禁止连接 8000、读取真实 API key 或停止真实 vLLM。
- 当前机器上可能正在运行 Qwen4 和 cloudflared。**Task 1–10 不得执行 `tune --execute`、`stop` 或真实模型 apply**。`tune --dry-run` 可以运行。
- 只有 Task 11 的手动真机 smoke 允许操作真实候选，且必须先获得用户对维护窗口的明确确认，并由用户手动停止现有 Qwen4；不得停止 cloudflared。
- 退出码沿用 spec：0 成功 / 1 未预期错误或清理失败 / 2 用法、预检、作用域错误 / 4 全部候选失败或基准无效 / 5 目标或结果不存在 / 130 中断。

## File Structure

| 文件 | 职责 |
|---|---|
| `grace_infer/benchmark.py` | 场景、prompt、SSE/HTTP、并发轮次、统计 |
| `grace_infer/results.py` | weights/scope 指纹、结果存储、脱敏、Markdown |
| `grace_infer/tuning.py` | 候选、GPU/内存/锁预检、候选进程、搜索、排名 |
| `grace_infer/manifest_patch.py` | 四键 YAML 文本 patch、diff、备份、apply 校验/回滚 |
| `grace_infer/process.py` | 进程组等待与终止原语 |
| `grace_infer/schema.py` | 增加 `TUNABLE_KEYS` 常量 |
| `grace_infer/cli.py` | `bench` / `tune` / `apply` 命令与退出码 |
| `tests/test_benchmark.py`、`tests/test_tuning.py`、`tests/test_results.py`、`tests/test_manifest_patch.py`、`tests/test_process_group.py` | 纯单元测试 |
| `tests/test_tune_integration.py` | 假 OpenAI server + 注入 runner 的集成测试 |
| `docs/model-registry.md` | P2 使用说明 |

---

### Task 1: benchmark 场景、prompt 与 SSE chunk 解析

**Files:**
- Create: `grace_infer/benchmark.py`
- Create: `tests/test_benchmark.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_benchmark.py
from grace_infer.benchmark import (
    SCENARIOS,
    SUITES,
    build_prompt,
    parse_chunk,
    scenario_names,
)


def test_prompt_is_deterministic_and_varies_by_request():
    a = build_prompt("throughput", 0, 0)
    b = build_prompt("throughput", 0, 0)
    c = build_prompt("throughput", 0, 1)
    d = build_prompt("throughput", 1, 0)
    assert a == b
    assert a != c
    assert a != d
    assert len(a) > 100


def test_parse_chunk_reads_content_reasoning_and_usage():
    data = {
        "choices": [{"delta": {"content": "你", "reasoning": "思考"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2},
    }
    content, reasoning, usage = parse_chunk(data)
    assert content == "你"
    assert reasoning == "思考"
    assert usage["completion_tokens"] == 2


def test_suites_and_scenarios_are_fixed():
    assert scenario_names("smoke") == ["smoke"]
    assert scenario_names("all") == ["interactive", "throughput", "long-context"]
    assert SCENARIOS["throughput"].concurrency == 8
    assert SCENARIOS["long-context"].prompt_tokens == 32768
    assert set(SUITES) == {"smoke", "all"}
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-dev/bin/python -m pytest tests/test_benchmark.py -q`
Expected: FAIL（`ModuleNotFoundError: No module named 'grace_infer.benchmark'`）

- [ ] **Step 3: 写实现**

```python
# grace_infer/benchmark.py
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from typing import Any

WORDS = (
    "river", "stone", "lantern", "harbor", "meadow", "circuit", "ember",
    "glacier", "thunder", "willow", "copper", "signal", "canvas", "orbit",
    "kernel", "quartz", "beacon", "harvest", "canyon", "pioneer", "texture",
    "vector", "summit", "window", "memory", "thread", "sensor", "matrix",
)


@dataclass(frozen=True)
class Scenario:
    name: str
    concurrency: int
    prompt_tokens: int
    max_tokens: int
    requests: int


SCENARIOS = {
    "smoke": Scenario("smoke", 1, 128, 16, 1),
    "interactive": Scenario("interactive", 1, 2048, 64, 4),
    "throughput": Scenario("throughput", 8, 2048, 128, 16),
    "long-context": Scenario("long-context", 1, 32768, 32, 2),
}
SUITES = {
    "smoke": ["smoke"],
    "all": ["interactive", "throughput", "long-context"],
}
SCENARIO_INDEX = {name: i for i, name in enumerate(SCENARIOS)}


def scenario_names(suite: str) -> list[str]:
    if suite not in SUITES:
        raise ValueError(f"未知 suite {suite!r}，可选：{sorted(SUITES)}")
    return list(SUITES[suite])


def build_prompt(scenario: str, round_index: int, request_index: int) -> str:
    """生成可复现的随机词序列；不同场景/轮次/请求使用不同种子。"""
    seed = (20261211 + SCENARIO_INDEX[scenario] * 10000
            + round_index * 100 + request_index)
    rng = random.Random(seed)
    target_tokens = SCENARIOS[scenario].prompt_tokens
    words = [rng.choice(WORDS) for _ in range(max(16, int(target_tokens / 1.35)))]
    return " ".join(words)


def parse_chunk(data: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    choices = data.get("choices") or []
    delta = (choices[0].get("delta") or {}) if choices else {}
    content = delta.get("content") or ""
    reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
    usage = data.get("usage") or {}
    return str(content), str(reasoning), usage


@dataclass
class RequestResult:
    ok: bool
    ttft_s: float | None
    end_to_end_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    decode_s: float | None = None
    decode_tokens_per_s: float | None = None
    status: int | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv-dev/bin/python -m pytest tests/test_benchmark.py -q`
Expected: `3 passed`

- [ ] **Step 5: 提交**

```bash
git add grace_infer/benchmark.py tests/test_benchmark.py
git commit -m "feat(bench): fixed scenarios and SSE chunk parsing"
```

---

### Task 2: HTTP 流式请求、并发轮次、重试与统计

**Files:**
- Modify: `grace_infer/benchmark.py`
- Modify: `tests/test_benchmark.py`

- [ ] **Step 1: 追加失败测试**

```python
# 追加到 tests/test_benchmark.py
from grace_infer.benchmark import (
    RequestResult,
    RoundResult,
    percentile,
    summarize_rounds,
)


def _ok_request(ttft=1.0, completion=20, wall=2.0):
    return RequestResult(
        ok=True, ttft_s=ttft, end_to_end_s=wall, prompt_tokens=100,
        completion_tokens=completion, decode_s=1.0,
        decode_tokens_per_s=(completion - 1) / 1.0,
    )


def test_nearest_rank_percentile():
    assert percentile([1, 2, 3, 4], 50) == 2
    assert percentile([1, 2, 3, 4], 95) == 4
    assert percentile([], 95) is None


def test_round_aggregate_output_throughput():
    round_result = RoundResult(
        requests=[_ok_request(completion=20), _ok_request(completion=30)],
        wall_s=5.0,
    )
    assert round_result.valid is True
    assert round_result.total_completion_tokens == 50
    assert round_result.aggregate_output_tokens_per_s == 10.0


def test_summarize_rounds_reports_mean_std_p95_and_decode():
    rounds = [
        RoundResult(requests=[_ok_request(ttft=1.0)], wall_s=2.0),
        RoundResult(requests=[_ok_request(ttft=3.0)], wall_s=2.0),
    ]
    summary = summarize_rounds(rounds)
    assert summary["ttft_median_s"] == 2.0
    assert summary["ttft_p95_s"] == 3.0
    assert summary["ttft_std_s"] == pytest.approx(2 ** 0.5)
    assert summary["decode_tokens_per_s_mean"] == pytest.approx(19.0)
    assert summary["aggregate_output_tokens_per_s"] == pytest.approx(10.0)
```

同时在测试文件顶部加入 `import pytest`。

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-dev/bin/python -m pytest tests/test_benchmark.py -q`
Expected: FAIL（`ImportError: cannot import name 'RoundResult'` 或 `percentile`）

- [ ] **Step 3: 追加实现**

在 `grace_infer/benchmark.py` 顶部补充：

```python
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import field
```

在文件末尾追加：

```python
def percentile(values: list[float], p: int) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, (p * len(ordered) + 99) // 100)
    return float(ordered[min(rank, len(ordered)) - 1])


def _mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def _std(values: list[float]) -> float | None:
    return statistics.stdev(values) if len(values) > 1 else None


@dataclass
class RoundResult:
    requests: list[RequestResult]
    wall_s: float

    @property
    def valid(self) -> bool:
        return bool(self.requests) and all(item.ok for item in self.requests)

    @property
    def total_completion_tokens(self) -> int:
        return sum(item.completion_tokens for item in self.requests)

    @property
    def total_prompt_tokens(self) -> int:
        return sum(item.prompt_tokens for item in self.requests)

    @property
    def aggregate_output_tokens_per_s(self) -> float | None:
        if self.wall_s <= 0:
            return None
        return self.total_completion_tokens / self.wall_s

    def errors(self) -> list[str]:
        return [f"status={item.status} {item.error}" for item in self.requests if not item.ok]

    def to_dict(self) -> dict[str, Any]:
        return {"wall_s": self.wall_s, "requests": [r.to_dict() for r in self.requests]}


def request_once(base_url: str, model: str, prompt: str, max_tokens: int,
                 api_key: str | None, timeout_s: float) -> RequestResult:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "top_p": 1,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"reasoning_effort": "off"},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers, method="POST")
    started = time.perf_counter()
    first_output: float | None = None
    last_output: float | None = None
    usage: dict[str, Any] = {}
    done = False
    status: int | None = None
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            status = response.status
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data_text = line[5:].strip()
                if data_text == "[DONE]":
                    done = True
                    break
                try:
                    data = json.loads(data_text)
                except json.JSONDecodeError:
                    continue
                content, reasoning, chunk_usage = parse_chunk(data)
                if chunk_usage:
                    usage.update(chunk_usage)
                if content or reasoning:
                    now = time.perf_counter()
                    if first_output is None:
                        first_output = now
                    last_output = now
        end = time.perf_counter()
        ttft = (first_output - started) if first_output is not None else None
        decode_s = (last_output - first_output
                    if first_output is not None and last_output is not None
                    and last_output > first_output else None)
        completion = int(usage.get("completion_tokens") or 0)
        decode_rate = ((completion - 1) / decode_s
                       if decode_s and completion > 1 else None)
        error = None
        if not done:
            error = "stream ended without [DONE]"
        elif completion <= 0:
            error = "missing completion_tokens in usage"
        return RequestResult(
            ok=error is None, ttft_s=ttft, end_to_end_s=end - started,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=completion,
            reasoning_tokens=int((usage.get("completion_tokens_details") or {})
                                 .get("reasoning_tokens") or 0),
            decode_s=decode_s, decode_tokens_per_s=decode_rate,
            status=status, error=error)
    except urllib.error.HTTPError as exc:
        body = exc.read(500).decode("utf-8", "replace")
        return RequestResult(False, None, time.perf_counter() - started,
                             status=exc.code, error=body)
    except Exception as exc:  # 网络超时、连接重置等均作为请求失败记录
        return RequestResult(False, None, time.perf_counter() - started,
                             status=status, error=f"{type(exc).__name__}: {exc}")


def run_round(base_url: str, model: str, scenario: Scenario, round_index: int,
              api_key: str | None, timeout_s: float) -> RoundResult:
    prompts = [build_prompt(scenario.name, round_index, i)
               for i in range(scenario.requests)]
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=scenario.concurrency) as pool:
        futures = [pool.submit(request_once, base_url, model, prompt,
                               scenario.max_tokens, api_key, timeout_s)
                    for prompt in prompts]
        results = [future.result() for future in futures]
    return RoundResult(results, time.perf_counter() - started)


def summarize_rounds(rounds: list[RoundResult]) -> dict[str, Any]:
    ttft_by_round = [_median([r.ttft_s for r in rr.requests if r.ttft_s is not None])
                     for rr in rounds]
    ttft_by_round = [v for v in ttft_by_round if v is not None]
    throughput_by_round = [rr.aggregate_output_tokens_per_s
                           for rr in rounds if rr.aggregate_output_tokens_per_s is not None]
    ttft_all = [r.ttft_s for rr in rounds for r in rr.requests if r.ttft_s is not None]
    decode_all = [r.decode_tokens_per_s for rr in rounds
                  for r in rr.requests if r.decode_tokens_per_s is not None]
    return {
        "ttft_median_s": _mean(ttft_by_round),
        "ttft_std_s": _std(ttft_by_round),
        "ttft_p95_s": percentile(ttft_all, 95),
        "decode_tokens_per_s_mean": _mean(decode_all),
        "aggregate_output_tokens_per_s": _mean(throughput_by_round),
        "aggregate_std": _std(throughput_by_round),
        "error_count": sum(1 for rr in rounds for r in rr.requests if not r.ok),
    }


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


@dataclass
class ScenarioReport:
    name: str
    valid: bool
    rounds: list[RoundResult] = field(default_factory=list)
    retries: int = 0
    errors: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "retries": self.retries,
            "errors": self.errors[-10:],
            "rounds": [r.to_dict() for r in self.rounds],
            **self.summary,
        }


def run_scenario(base_url: str, model: str, scenario: Scenario, runs: int,
                 api_key: str | None, timeout_s: float) -> ScenarioReport:
    all_errors: list[str] = []
    retries = 0
    for attempt in range(2):
        warmup = Scenario(scenario.name, scenario.concurrency,
                          scenario.prompt_tokens, scenario.max_tokens,
                          scenario.requests)
        warm_round = run_round(base_url, model, warmup, 99, api_key, timeout_s)
        formal = [run_round(base_url, model, scenario, r, api_key, timeout_s)
                  for r in range(runs)]
        bad = [error for rr in formal if not rr.valid for error in rr.errors()]
        if warm_round.valid and all(rr.valid for rr in formal):
            return ScenarioReport(scenario.name, True, formal, retries,
                                  all_errors, summarize_rounds(formal))
        all_errors.extend((["warmup: "] if not warm_round.valid else []) + bad[:10])
        if attempt == 0:
            retries = 1
    return ScenarioReport(scenario.name, False, formal, retries, all_errors,
                          {key: None for key in (
                              "ttft_median_s", "ttft_std_s", "ttft_p95_s",
                              "decode_tokens_per_s_mean",
                              "aggregate_output_tokens_per_s", "aggregate_std")})


def run_suite(base_url: str, model: str, suite: str, runs: int = 2,
              api_key: str | None = None, timeout_s: float = 1800) -> dict[str, dict]:
    output: dict[str, dict] = {}
    for name in scenario_names(suite):
        report = run_scenario(base_url, model, SCENARIOS[name], runs,
                              api_key, timeout_s)
        output[name] = report.to_dict()
    return output
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv-dev/bin/python -m pytest tests/test_benchmark.py -q`
Expected: `6 passed`

- [ ] **Step 5: 提交**

```bash
git add grace_infer/benchmark.py tests/test_benchmark.py
git commit -m "feat(bench): streaming requests, rounds, retries and statistics"
```

---

### Task 3: weights/scope 指纹与结果存储

**Files:**
- Modify: `grace_infer/schema.py`
- Create: `grace_infer/results.py`
- Create: `tests/test_results.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_results.py
import json
import os

from grace_infer.results import (
    ResultStore,
    environment_key,
    load_latest,
    redact,
    scope_fingerprint,
    weights_metadata,
)
from grace_infer.schema import parse_model, parse_runtime

MODEL = parse_model({
    "name": "demo", "path": "/models/demo", "runtime": "fake",
    "serve": {"kv_cache_dtype": "nvfp4", "max_num_seqs": 32,
              "max_model_len": 131072},
}, "models/demo.yaml")
RUNTIME = parse_runtime({"name": "fake", "backend": "vllm", "venv": "/opt/v"},
                        "runtimes/fake.yaml")


def test_scope_fingerprint_ignores_only_tunable_keys():
    original = scope_fingerprint(MODEL, RUNTIME, "580", "/models/demo")
    changed = parse_model({
        "name": "demo", "path": "/models/demo", "runtime": "fake",
        "serve": {"kv_cache_dtype": "fp8", "max_num_seqs": 64,
                  "gpu_memory_utilization": 0.6,
                  "max_num_batched_tokens": 8192,
                  "max_model_len": 131072},
    }, "models/demo.yaml")
    assert scope_fingerprint(changed, RUNTIME, "580", "/models/demo") == original
    other = parse_model({
        "name": "demo", "path": "/models/demo", "runtime": "fake",
        "serve": {"kv_cache_dtype": "nvfp4", "max_num_seqs": 32,
                  "max_model_len": 65536},
    }, "models/demo.yaml")
    assert scope_fingerprint(other, RUNTIME, "580", "/models/demo") != original


def test_weights_metadata_tracks_file_changes(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    shard = tmp_path / "model-00001.safetensors"
    shard.write_bytes(b"abc")
    first = weights_metadata(tmp_path)
    assert first["weights_size_bytes"] == 3
    assert len(first["weights_id"]) == 16
    shard.write_bytes(b"abcd")
    assert weights_metadata(tmp_path)["weights_id"] != first["weights_id"]


def test_environment_key_changes_with_weights():
    a = environment_key("scope", "580", "v1", "w1")
    assert a == environment_key("scope", "580", "v1", "w1")
    assert a != environment_key("scope", "580", "v1", "w2")


def test_store_writes_and_loads_latest(tmp_path):
    env = {"environment_key": "abc123"}
    store = ResultStore("demo", env, run_id="run1", started_at="2026-12-14T00:00:00Z",
                        root=tmp_path)
    path = store.write({"schema_version": 1, "kind": "tune", "model": {"name": "demo"}})
    assert path.exists()
    latest = load_latest("demo", tmp_path)
    assert latest["kind"] == "tune"
    assert json.loads((tmp_path / "demo" / "latest.json").read_text())["result"] == path.name


def test_redact_hides_credentials():
    text = "Authorization: Bearer sk-secret123 --api-key sk-secret123"
    out = redact(text)
    assert "sk-secret123" not in out
    assert "***" in out
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-dev/bin/python -m pytest tests/test_results.py -q`
Expected: FAIL（`ModuleNotFoundError: No module named 'grace_infer.results'`）

- [ ] **Step 3: 写实现**

在 `grace_infer/schema.py` 的 `RUNTIME_FIELDS` 后追加：

```python
TUNABLE_KEYS = (
    "kv_cache_dtype",
    "gpu_memory_utilization",
    "max_num_seqs",
    "max_num_batched_tokens",
)
```

创建 `grace_infer/results.py`：

```python
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import secrets
import time
from pathlib import Path
from typing import Any

from .fingerprint import fingerprint
from .process import state_dir
from .schema import TUNABLE_KEYS, ModelSpec, RuntimeSpec


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def weights_metadata(path: Path | str) -> dict[str, Any]:
    root = Path(path)
    shards = sorted(root.glob("*.safetensors")) if root.is_dir() else []
    entries = []
    total = 0
    for file in shards:
        stat = file.stat()
        total += stat.st_size
        entries.append(f"{file.name}:{stat.st_size}:{int(stat.st_mtime)}")
    config = root / "config.json"
    index = root / "model.safetensors.index.json"
    config_hash = _sha256_file(config) if config.is_file() else ""
    index_hash = _sha256_file(index) if index.is_file() else ""
    raw = "\n".join(entries) + f"\nconfig={config_hash}\nindex={index_hash}"
    return {
        "weights_id": hashlib.sha256(raw.encode()).hexdigest()[:16],
        "weights_size_bytes": total,
        "weights_mtime": max((int(f.stat().st_mtime) for f in shards), default=0),
        "config_sha256": config_hash,
        "index_sha256": index_hash,
    }


def scope_fingerprint(model: ModelSpec, runtime: RuntimeSpec,
                      driver: str, weights_path: str) -> str:
    scoped = copy.deepcopy(model)
    scoped.serve = {k: v for k, v in model.serve.items() if k not in TUNABLE_KEYS}
    return fingerprint(scoped, runtime, driver, weights_path)


def environment_key(scope_fp: str, driver: str, runtime_version: str,
                    weights_id: str) -> str:
    raw = "|".join([scope_fp, driver, runtime_version or "", weights_id])
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def make_environment(model: ModelSpec, runtime: RuntimeSpec, driver: str,
                     gpu: str, weights: dict[str, Any]) -> dict[str, Any]:
    full_fp = fingerprint(model, runtime, driver, model.path)
    scope_fp = scope_fingerprint(model, runtime, driver, model.path)
    key = environment_key(scope_fp, driver, runtime.version or "",
                           weights["weights_id"])
    return {
        "fingerprint": full_fp,
        "scope_fingerprint": scope_fp,
        "environment_key": key,
        "gpu_contended": False,
        "contending_procs": [],
        "driver": driver,
        "gpu": gpu,
        "runtime_name": runtime.name,
        "runtime_version": runtime.version,
        **weights,
    }


def redact(text: str) -> str:
    text = re.sub(r"(?i)(bearer\s+)[^\s\"']+", r"\1***", text)
    text = re.sub(r"--api-key(?:=|\s+)[^\s]+", "--api-key ***", text)
    text = re.sub(r"sk-[A-Za-z0-9_-]{6,}", "sk-***", text)
    return text


def _utc_stamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class ResultStore:
    def __init__(self, model_name: str, environment: dict[str, Any],
                 run_id: str | None = None, started_at: str | None = None,
                 root: Path | None = None):
        self.model_name = model_name
        self.root = Path(root) if root else state_dir() / "bench"
        self.environment_key = environment["environment_key"]
        stamp = _utc_stamp()
        self.run_id = run_id or f"{stamp}-{secrets.token_hex(3)}"
        self.started_at = started_at or time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.env_dir = self.root / self.environment_key
        self.path = self.env_dir / f"{self.run_id}.json"
        self.latest_path = self.root / model_name / "latest.json"

    def write(self, result: dict[str, Any], update_latest: bool = True) -> Path:
        _atomic_json(self.path, result)
        if update_latest:
            _atomic_json(self.latest_path, {
                "environment_key": self.environment_key,
                "result": self.path.name,
                "finished_at": result.get("finished_at"),
            })
        return self.path

    def write_markdown(self, result: dict[str, Any]) -> Path:
        path = self.path.with_suffix(".md")
        tmp = path.with_suffix(".md.tmp")
        tmp.write_text(render_markdown(result), encoding="utf-8")
        os.replace(tmp, path)
        return path


def load_result(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_latest(model_name: str, root: Path | None = None) -> dict[str, Any]:
    base = Path(root) if root else state_dir() / "bench"
    pointer = json.loads((base / model_name / "latest.json").read_text(encoding="utf-8"))
    env_dir = (base / pointer["environment_key"]).resolve()
    path = (env_dir / pointer["result"]).resolve()
    if path.parent != env_dir or path.suffix != ".json":
        raise ValueError("latest 指针越界或不是 JSON 文件")
    return load_result(path)


def render_markdown(result: dict[str, Any]) -> str:
    env = result.get("environment", {})
    lines = [
        f"# 调优报告：{result.get('model', {}).get('name', '')}",
        "",
        f"- run: `{result.get('run_id', '')}`",
        f"- 驱动: {env.get('driver', '')}",
        f"- runtime: {env.get('runtime_name', '')} {env.get('runtime_version') or ''}",
        f"- weights: `{env.get('weights_id', '')}`",
        f"- suite: {env.get('suite', '')}，runs={env.get('runs_per_scenario', '')}",
        "",
        "| 候选 | 状态 | TTFT median (s) | decode tok/s | aggregate tok/s | KV tokens |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for candidate in result.get("candidates", []):
        scenarios = candidate.get("scenarios", {})
        primary = scenarios.get("throughput") or scenarios.get("interactive") or {}
        lines.append(
            f"| {candidate.get('id')} | {candidate.get('status')} | "
            f"{primary.get('ttft_median_s') or '-'} | "
            f"{primary.get('decode_tokens_per_s_mean') or '-'} | "
            f"{primary.get('aggregate_output_tokens_per_s') or '-'} | "
            f"{candidate.get('kv_cache_tokens') or '-'} |")
    lines += ["", "## 推荐", "", "```json",
              json.dumps(result.get("recommendations", {}), ensure_ascii=False, indent=2),
              "```", ""]
    for candidate in result.get("candidates", []):
        if candidate.get("error"):
            lines += [f"### {candidate['id']} 错误摘要", "",
                      "```text", redact(str(candidate["error"]))[:4000], "```", ""]
    return "\n".join(lines)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv-dev/bin/python -m pytest tests/test_results.py -q`
Expected: `5 passed`

- [ ] **Step 5: 提交**

```bash
git add grace_infer/schema.py grace_infer/results.py tests/test_results.py
git commit -m "feat(results): scoped fingerprints, result store and redaction"
```

---

### Task 4: 进程组清理原语

**Files:**
- Modify: `grace_infer/process.py`
- Create: `tests/test_process_group.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_process_group.py
import os
import signal
import subprocess
import sys

import pytest

from grace_infer import process


def _spawn_group():
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc


def test_terminate_group_kills_only_own_group():
    proc = _spawn_group()
    try:
        process.terminate_group(proc.pid, grace_s=2)
        assert proc.wait(timeout=5) is not None
        with pytest.raises(ProcessLookupError):
            os.kill(proc.pid, 0)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)


def test_terminate_group_force_after_grace():
    proc = subprocess.Popen(
        [sys.executable, "-c",
         "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        process.terminate_group(proc.pid, grace_s=1)
        assert proc.wait(timeout=5) is not None
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-dev/bin/python -m pytest tests/test_process_group.py -q`
Expected: FAIL（`AttributeError: module 'grace_infer.process' has no attribute 'terminate_group'`）

- [ ] **Step 3: 写实现**

在 `grace_infer/process.py` 末尾追加：

```python
def group_has_live_process(pgid: int) -> bool:
    """/proc 中僵尸进程仍有 pgid；必须排除 Z，否则会白等满 grace 期。"""
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "stat").read_text(encoding="utf-8", errors="replace")
            rest = raw[raw.rfind(")") + 2:].split()
            state, pgrp = rest[0], int(rest[2])
        except (OSError, ValueError, IndexError):
            continue
        if pgrp == pgid:
            if state != "Z":
                return True
    return False


def terminate_group(pid: int, grace_s: float = 60) -> None:
    """终止由 spawn(start_new_session=True) 创建的独立进程组。"""
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.time() + grace_s
    while time.time() < deadline:
        if not group_has_live_process(pid):
            return
        time.sleep(0.25)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv-dev/bin/python -m pytest tests/test_process_group.py -q`
Expected: `2 passed`

- [ ] **Step 5: 提交**

```bash
git add grace_infer/process.py tests/test_process_group.py
git commit -m "feat(process): terminate candidate process groups"
```

---

### Task 5: 候选计划、预检与排名纯函数

**Files:**
- Create: `grace_infer/tuning.py`
- Create: `tests/test_tuning.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_tuning.py
import pytest
from grace_infer.schema import parse_model, parse_runtime
from grace_infer.tuning import (
    Candidate,
    build_default_plan,
    effective_tunables,
    rank_candidates,
    validate_custom_candidates,
)

MODEL = parse_model({
    "name": "demo", "path": "/models/demo", "runtime": "fake",
    "serve": {"kv_cache_dtype": "nvfp4", "gpu_memory_utilization": 0.7,
              "max_num_seqs": 32, "max_num_batched_tokens": 4096,
              "max_model_len": 131072},
}, "models/demo.yaml")
RUNTIME = parse_runtime({"name": "fake", "backend": "vllm", "venv": "/opt/v"},
                        "runtimes/fake.yaml")


def test_default_plan_has_baseline_and_nine_planned_slots():
    plan = build_default_plan(MODEL)
    assert plan[0].id == "baseline"
    assert len([c for c in plan if c.stage == "stage1"]) == 4
    assert len([c for c in plan if c.stage == "stage2"]) == 4
    assert len(plan) == 9


def test_effective_tunables_preserves_missing_as_none():
    model = parse_model({"name": "m", "path": "/m", "runtime": "fake"},
                        "models/m.yaml")
    values = effective_tunables(model, {"max_num_seqs": 16})
    assert values == {"kv_cache_dtype": None, "gpu_memory_utilization": None,
                      "max_num_seqs": 16, "max_num_batched_tokens": None}


def test_custom_candidates_extend_and_reject_unknown_field():
    raw = {"version": 1, "candidates": [
        {"id": "a", "serve": {"kv_cache_dtype": "fp8"}},
        {"id": "b", "extends": "a", "serve": {"max_num_seqs": 16}},
    ]}
    candidates = validate_custom_candidates(raw, MODEL)
    assert candidates[1].serve["kv_cache_dtype"] == "fp8"
    assert candidates[1].serve["max_num_seqs"] == 16
    bad = {"version": 1, "candidates": [
        {"id": "a", "serve": {"path": "/etc"}},
    ]}
    with pytest.raises(ValueError):
        validate_custom_candidates(bad, MODEL)


def _candidate(cid, ttft, throughput, status="ok"):
    return Candidate(id=cid, stage="stage1", serve={}, status=status,
                      scenarios={"interactive": {
                          "valid": True, "ttft_median_s": ttft,
                          "ttft_std_s": 0.0,
                          "aggregate_output_tokens_per_s": throughput,
                          "decode_tokens_per_s_mean": 10.0,
                      }})


def test_rank_marks_small_improvement_equivalent_and_missing_scenario_absent():
    baseline = _candidate("baseline", 1.0, 100)
    better = _candidate("better", 1.01, 100)
    ranking = rank_candidates([baseline, better], "interactive")
    assert ranking[0]["candidate_id"] == "baseline"
    rec = ranking[0]["recommendation"]
    assert rec["status"] == "equivalent"
    assert rec["candidate_id"] == "baseline"


def test_rank_requires_significance_for_recommended():
    baseline = _candidate("baseline", 2.0, 100)
    candidate = _candidate("fast", 1.0, 100)
    candidate.scenarios["interactive"]["ttft_std_s"] = 1.0
    result = rank_candidates([baseline, candidate], "interactive")
    rec = next(r["recommendation"] for r in result if r["candidate_id"] == "fast")
    assert rec["status"] == "provisional"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-dev/bin/python -m pytest tests/test_tuning.py -q`
Expected: FAIL（`ModuleNotFoundError: No module named 'grace_infer.tuning'`）

- [ ] **Step 3: 写实现**

```python
# grace_infer/tuning.py
from __future__ import annotations

import copy
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .schema import TUNABLE_KEYS, ModelSpec, RuntimeSpec

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
STAGE1 = [
    {"kv_cache_dtype": "nvfp4", "gpu_memory_utilization": 0.70},
    {"kv_cache_dtype": "fp8", "gpu_memory_utilization": 0.70},
    {"kv_cache_dtype": "nvfp4", "gpu_memory_utilization": 0.65},
    {"kv_cache_dtype": "fp8", "gpu_memory_utilization": 0.75},
]
STAGE2 = [
    {"max_num_batched_tokens": 2048, "max_num_seqs": 16},
    {"max_num_batched_tokens": 4096, "max_num_seqs": 32},
    {"max_num_batched_tokens": 8192, "max_num_seqs": 32},
    {"max_num_batched_tokens": 8192, "max_num_seqs": 64},
]


@dataclass
class Candidate:
    id: str
    stage: str
    serve: dict[str, Any]
    status: str = "planned"
    scenarios: dict[str, Any] = field(default_factory=dict)
    effective_tunables: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    log_path: str = ""
    ready_s: float | None = None
    kv_cache_tokens: int | None = None
    max_concurrency: float | None = None
    started_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "stage": self.stage,
            "serve_overrides": self.serve,
            "effective_tunables": self.effective_tunables,
            "status": self.status, "scenarios": self.scenarios,
            "error": self.error, "log_path": self.log_path,
            "ready_s": self.ready_s, "kv_cache_tokens": self.kv_cache_tokens,
            "max_concurrency": self.max_concurrency, "started_at": self.started_at,
        }


def effective_tunables(model: ModelSpec, overrides: dict[str, Any]) -> dict[str, Any]:
    return {key: overrides.get(key, model.serve.get(key)) for key in TUNABLE_KEYS}


def _candidate(cid: str, stage: str, serve: dict[str, Any],
               model: ModelSpec) -> Candidate:
    item = Candidate(cid, stage, dict(serve))
    item.effective_tunables = effective_tunables(model, serve)
    return item


def build_default_plan(model: ModelSpec) -> list[Candidate]:
    baseline = {key: model.serve[key] for key in TUNABLE_KEYS if key in model.serve}
    plan = [_candidate("baseline", "baseline", baseline, model)]
    for index, values in enumerate(STAGE1):
        plan.append(_candidate(f"s1-{chr(97 + index)}", "stage1", values, model))
    for index, values in enumerate(STAGE2):
        plan.append(_candidate(f"s2-{chr(97 + index)}", "stage2", values, model))
    return plan


def validate_custom_candidates(raw: dict[str, Any], model: ModelSpec) -> list[Candidate]:
    if raw.get("version") != 1 or not isinstance(raw.get("candidates"), list):
        raise ValueError("自定义候选必须是 version: 1 且包含 candidates 列表")
    by_id: dict[str, dict[str, Any]] = {}
    output: list[Candidate] = []
    for item in raw["candidates"]:
        if not isinstance(item, dict):
            raise ValueError("每个候选必须是映射")
        cid = item.get("id", "")
        if not NAME_RE.match(str(cid)) or cid in by_id:
            raise ValueError(f"候选 id 非法或重复：{cid!r}")
        parent = item.get("extends")
        if parent is not None and parent not in by_id:
            raise ValueError(f"候选 {cid} extends 了不存在或靠前的 {parent!r}")
        serve = dict(by_id.get(parent, {}))
        updates = item.get("serve") or {}
        unknown = set(updates) - set(TUNABLE_KEYS)
        if unknown:
            raise ValueError(f"候选 {cid} 包含不可调字段：{sorted(unknown)}")
        serve.update(updates)
        by_id[cid] = serve
        output.append(_candidate(cid, "custom", serve, model))
    return output


def scenario_metric(candidate: Candidate, scenario: str) -> tuple[float, bool] | None:
    data = candidate.scenarios.get(scenario)
    if not data or not data.get("valid"):
        return None
    if scenario == "throughput":
        value = data.get("aggregate_output_tokens_per_s")
        higher_better = True
    else:
        value = data.get("ttft_median_s")
        higher_better = False
    if value is None:
        return None
    return float(value), higher_better


def rank_candidates(candidates: list[Candidate], scenario: str) -> list[dict[str, Any]]:
    rows = []
    for candidate in candidates:
        metric = scenario_metric(candidate, scenario)
        if metric is None:
            continue
        value, higher_better = metric
        rows.append((candidate, value, higher_better))
    if not rows:
        return []
    higher_better = rows[0][2]
    rows.sort(key=lambda row: row[1], reverse=higher_better)
    baseline = next((row for row in rows if row[0].id == "baseline"), None)
    baseline_value = baseline[1] if baseline else None
    output = []
    for candidate, value, _ in rows:
        if baseline_value in (None, 0):
            ratio = None
            change = None
        elif higher_better:
            ratio = value / baseline_value
            change = ratio - 1
        else:
            ratio = baseline_value / value
            change = ratio - 1
        std = (candidate.scenarios.get(scenario, {}).get("ttft_std_s")
               if scenario != "throughput" else
               candidate.scenarios.get(scenario, {}).get("aggregate_std"))
        baseline_std = (baseline[0].scenarios.get(scenario, {}).get("ttft_std_s")
                        if baseline and scenario != "throughput" else
                        baseline[0].scenarios.get(scenario, {}).get("aggregate_std")
                        if baseline else None)
        significant = True
        if std is None or baseline_std is None:
            significant = False
        elif change is not None and change >= 0.05:
            if higher_better:
                overlap = (value - (std or 0)) <= (baseline_value + (baseline_std or 0))
            else:
                overlap = (value + (std or 0)) >= (baseline_value - (baseline_std or 0))
            significant = not overlap
        if candidate.id == "baseline":
            status = "equivalent"
        elif change is None:
            status = "provisional"
        elif change < -0.05:
            status = "regressed"
        elif change < 0.05:
            status = "equivalent"
        elif not significant:
            status = "provisional"
        else:
            status = "recommended"
        output.append({
            "candidate_id": candidate.id,
            "value": value,
            "relative_change": change,
            "recommendation": {
                "candidate_id": candidate.id,
                "status": status,
                "scenario": scenario,
                "value": value,
                "relative_change": change,
            },
        })
    return output
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv-dev/bin/python -m pytest tests/test_tuning.py -q`
Expected: `5 passed`

- [ ] **Step 5: 提交**

```bash
git add grace_infer/tuning.py tests/test_tuning.py
git commit -m "feat(tuning): candidate planning and scenario ranking"
```

---

### Task 6: 预检、端口与单候选进程生命周期

**Files:**
- Modify: `grace_infer/tuning.py`
- Modify: `tests/test_tuning.py`

- [ ] **Step 1: 追加失败测试**

```python
# 追加到 tests/test_tuning.py
from grace_infer.tuning import (
    PreflightError,
    candidate_argv,
    parse_kv_from_log,
    preflight,
)


def test_candidate_argv_binds_loopback_and_random_port():
    argv = candidate_argv(MODEL, RUNTIME, {"max_num_seqs": 16}, 43210)
    assert argv[0] == "/opt/v/bin/vllm"
    assert argv[argv.index("--host") + 1] == "127.0.0.1"
    assert argv[argv.index("--port") + 1] == "43210"
    assert argv[argv.index("--max-num-seqs") + 1] == "16"
    assert "--api-key" not in argv


def test_parse_kv_from_log():
    text = "GPU KV cache size: 2,694,968 tokens, Maximum concurrency for 131,072 tokens per request: 20.56x"
    kv, concurrency = parse_kv_from_log(text)
    assert kv == 2694968
    assert concurrency == 20.56


def test_preflight_rejects_existing_gpu_compute_process(monkeypatch):
    monkeypatch.setattr("grace_infer.tuning.gpu_compute_procs",
                        lambda: [{"pid": 42, "name": "other", "used_mib": 100}])
    monkeypatch.setattr("grace_infer.tuning._managed_instance_alive", lambda model: False)
    monkeypatch.setattr("grace_infer.tuning._check_doctor", lambda *a, **k: [])
    monkeypatch.setattr("grace_infer.tuning._available_memory_gb", lambda: 200)
    with pytest.raises(PreflightError, match="GPU"):
        preflight(MODEL, RUNTIME, port=9000, unmanaged_target_alive=False)


def test_preflight_allows_other_procs_only_with_flag(monkeypatch):
    procs = [{"pid": 42, "name": "other", "used_mib": 100}]
    monkeypatch.setattr("grace_infer.tuning.gpu_compute_procs", lambda: procs)
    monkeypatch.setattr("grace_infer.tuning._managed_instance_alive", lambda model: False)
    monkeypatch.setattr("grace_infer.tuning._check_doctor", lambda *a, **k: [])
    monkeypatch.setattr("grace_infer.tuning._available_memory_gb", lambda: 200)
    info = preflight(MODEL, RUNTIME, port=9000, allow_other_gpu_procs=True,
                     unmanaged_target_alive=False)
    assert info["gpu_contended"] is True
    assert info["contending_procs"] == procs
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-dev/bin/python -m pytest tests/test_tuning.py -q`
Expected: FAIL（`ImportError: cannot import name 'PreflightError'`）

- [ ] **Step 3: 追加实现**

在 `grace_infer/tuning.py` 顶部补充：

```python
import socket
import time
import urllib.request

from . import doctor, process
from .backends import vllm as vllm_backend
from .derive import check_invariants
```

追加：

```python
class PreflightError(RuntimeError):
    pass


class CleanupError(RuntimeError):
    pass


def _run(cmd: list[str], timeout: int = 30) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, (proc.stdout + proc.stderr).strip()
    except Exception as exc:
        return 127, str(exc)


def gpu_compute_procs() -> list[dict[str, Any]]:
    code, text = _run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                       "--format=csv,noheader,nounits"])
    if code != 0:
        raise PreflightError(f"无法读取 GPU 计算进程：{text[:300]}")
    output = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0].isdigit():
            output.append({"pid": int(parts[0]), "name": parts[1],
                           "used_mib": int(float(parts[2] or 0))})
    return output


def _available_memory_gb() -> float | None:
    code, text = _run(["free", "-g"])
    if code != 0:
        return None
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 7 and all(p.isdigit() for p in parts[1:3]):
            return float(parts[6])
    return None


def _managed_instance_alive(model: ModelSpec) -> bool:
    pid = process.read_pid(model.name)
    return bool(pid and process.is_alive(pid) and process.belongs_to_model(pid, model.name))


def _check_doctor(model: ModelSpec, runtime: RuntimeSpec, port: int) -> list:
    return doctor.run_checks(model, runtime, port, use_cache=False)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def candidate_argv(model: ModelSpec, runtime: RuntimeSpec,
                   serve: dict[str, Any], port: int) -> list[str]:
    return vllm_backend.build_argv(
        model, runtime, {"host": "127.0.0.1", "port": port, **serve})


def parse_kv_from_log(text: str) -> tuple[int | None, float | None]:
    import re

    kv = None
    concurrency = None
    match = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", text)
    if match:
        kv = int(match.group(1).replace(",", ""))
    match = re.search(r"Maximum concurrency for [\d,]+ tokens per request:\s*([\d.]+)x", text)
    if match:
        concurrency = float(match.group(1))
    return kv, concurrency


def preflight(model: ModelSpec, runtime: RuntimeSpec, port: int, *,
              allow_other_gpu_procs: bool = False,
              allow_unmanaged_target: bool = False,
              unmanaged_target_alive: bool = False,
              available_gpu_procs: list[dict[str, Any]] | None = None,
              available_memory_gb: float | None = None) -> dict[str, Any]:
    if _managed_instance_alive(model):
        raise PreflightError(f"模型 {model.name} 已有运行实例，请先手动停止；tune 不会自动停服")
    failures = [r for r in _check_doctor(model, runtime, port)
                if r.level == "FAIL" and r.name not in {"port", "already-running"}]
    if failures:
        detail = "; ".join(f"{r.name}: {r.message}" for r in failures[:5])
        raise PreflightError(f"doctor 阻断项：{detail}")
    memory = available_memory_gb if available_memory_gb is not None else _available_memory_gb()
    minimum = model.requires.get("min_mem_gb")
    if memory is not None and minimum is not None and memory < float(minimum):
        raise PreflightError(
            f"可用内存 {memory:.1f} GiB 低于清单下限 {float(minimum):.1f} GiB；"
            "请关闭其他程序后重试，或由用户显式调整清单阈值")
    procs = available_gpu_procs if available_gpu_procs is not None else gpu_compute_procs()
    if procs and not allow_other_gpu_procs:
        raise PreflightError(f"GPU 存在计算进程，拒绝调优：{procs}")
    if not allow_unmanaged_target and unmanaged_target_alive:
        raise PreflightError(
            "8000 端口存在未由 CLI 管理的服务；请先确认它不是目标 Qwen4，"
            "再显式使用 --allow-unmanaged-target")
    return {"gpu_contended": bool(procs), "contending_procs": procs,
            "available_memory_gb": memory}


def _ready(base_url: str, served_name: str, timeout_s: int = 2) -> bool:
    return process.wait_ready(base_url, served_name, timeout_s)


def execute_candidate(candidate: Candidate, model: ModelSpec, runtime: RuntimeSpec,
                      run_dir: Path, *, suite: str, runs: int,
                      ready_timeout_s: int,
                      timeout_s: float = 1800,
                      poll_interval_s: float = 2) -> Candidate:
    """启动、测量并清理一个候选。测试可通过替换本函数注入假 runner。"""
    from . import benchmark

    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / f"{candidate.id}.log"
    candidate.log_path = str(log_path)
    port = free_port()
    argv = candidate_argv(model, runtime, candidate.serve, port)
    env = vllm_backend.build_env(runtime)
    env["VLLM_ENGINE_READY_TIMEOUT_S"] = str(ready_timeout_s)
    started = time.monotonic()
    with log_path.open("ab") as log:
        proc = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    base_url = f"http://127.0.0.1:{port}/v1"
    deadline = time.monotonic() + ready_timeout_s
    ready = False
    try:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                candidate.status = "startup_failed"
                break
            if _ready(base_url, model.served_name, 2):
                ready = True
                break
            time.sleep(poll_interval_s)
        if ready:
            candidate.ready_s = time.monotonic() - started
            text = log_path.read_text(encoding="utf-8", errors="replace")
            candidate.kv_cache_tokens, candidate.max_concurrency = parse_kv_from_log(text)
            candidate.scenarios = benchmark.run_suite(
                base_url, model.served_name, suite, runs=runs,
                api_key=None, timeout_s=timeout_s)
            valid = [v for v in candidate.scenarios.values() if v.get("valid")]
            candidate.status = "ok" if valid else "benchmark_failed"
        elif proc.poll() is None:
            candidate.status = "ready_timeout"
    except KeyboardInterrupt:
        candidate.status = "interrupted"
        raise
    finally:
        if proc.poll() is None:
            process.terminate_group(proc.pid, grace_s=60)
        else:
            # 主进程已退出时仍要回收 EngineCore/Worker 进程组。
            process.terminate_group(proc.pid, grace_s=60)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            raise CleanupError(f"候选进程 {proc.pid} 在进程组 SIGKILL 后仍未退出")
        if process.group_has_live_process(proc.pid):
            raise CleanupError(f"候选进程组 {proc.pid} 清理后仍有存活进程")
    if candidate.status in {"startup_failed", "ready_timeout", "benchmark_failed"}:
        text = log_path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        hits = [i for i, line in enumerate(lines)
                if any(k in line for k in ("ERROR", "Traceback", "out of memory",
                                           "EngineCore failed", "RuntimeError"))]
        if hits:
            start = max(0, hits[0] - 2)
            candidate.error = "\n".join(lines[start:start + 20])[-4000:]
        else:
            candidate.error = "\n".join(lines[-20:])[-4000:]
    if candidate.error:
        from .results import redact

        candidate.error = redact(candidate.error)
    return candidate
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv-dev/bin/python -m pytest tests/test_tuning.py -q`
Expected: `9 passed`

- [ ] **Step 5: 提交**

```bash
git add grace_infer/tuning.py tests/test_tuning.py
git commit -m "feat(tuning): preflight and isolated candidate lifecycle"
```

---

### Task 7: 分阶段搜索、推荐汇总与 tune 结果

**Files:**
- Modify: `grace_infer/tuning.py`
- Modify: `tests/test_tuning.py`

- [ ] **Step 1: 追加失败测试**

```python
# 追加到 tests/test_tuning.py
from grace_infer.tuning import search_candidates


def test_search_reuses_duplicate_baseline_and_respects_max_starts():
    plan = build_default_plan(MODEL)
    calls = []

    def fake_execute(candidate, model, runtime, run_dir, **kwargs):
        calls.append(candidate.id)
        candidate.status = "ok"
        candidate.scenarios = {
            name: {"valid": True, "ttft_median_s": 1.0, "ttft_std_s": 0.0,
                    "aggregate_output_tokens_per_s": 100.0,
                    "aggregate_std": 0.0}
            for name in ("smoke",)
        }
        return candidate

    result = search_candidates(
        MODEL, RUNTIME, plan, Path("/tmp/unused"),
        execute=fake_execute, suite="smoke", runs=1,
        ready_timeout_s=60, max_candidates=1)
    assert calls == ["baseline"]
    assert result["search"]["truncated"] is True
    assert result["recommendations"]["smoke"]["candidate_id"] == "baseline"


def test_search_builds_stage2_from_top_stage1_combo():
    plan = build_default_plan(MODEL)
    calls = []

    def fake_execute(candidate, model, runtime, run_dir, **kwargs):
        calls.append((candidate.id, dict(candidate.serve)))
        candidate.status = "ok"
        score = 1.0 if candidate.id in {"baseline", "s1-a"} else 2.0
        candidate.scenarios = {
            name: {"valid": True, "ttft_median_s": score, "ttft_std_s": 0.0,
                    "aggregate_output_tokens_per_s": 100.0 / score,
                    "aggregate_std": 0.0}
            for name in ("interactive", "throughput", "long-context")
        }
        return candidate

    result = search_candidates(
        MODEL, RUNTIME, plan, Path("/tmp/unused"),
        execute=fake_execute, suite="all", runs=1,
        ready_timeout_s=60, max_candidates=6)
    ids = [c[0] for c in calls]
    result_ids = [c["id"] for c in result["candidates"]]
    assert "baseline" in ids and "s1-a" in result_ids
    assert any(cid.startswith("s2-") for cid in ids)
    s2 = [serve for cid, serve in calls if cid.startswith("s2-")]
    assert all(item.get("kv_cache_dtype") == "nvfp4" for item in s2)
```

在测试文件顶部补充 `from pathlib import Path`。

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-dev/bin/python -m pytest tests/test_tuning.py -q`
Expected: FAIL（`ImportError: cannot import name 'search_candidates'`）

- [ ] **Step 3: 追加实现**

```python
def _fingerprint_tunables(serve: dict[str, Any], model: ModelSpec) -> tuple:
    values = effective_tunables(model, serve)
    return tuple(values[key] for key in TUNABLE_KEYS)


def _recommendation_map(candidates: list[Candidate], scenarios: list[str]) -> dict:
    recommendations = {}
    for scenario in scenarios:
        ranking = rank_candidates(candidates, scenario)
        recommendations[scenario] = ranking[0]["recommendation"] if ranking else None
    recommendations["balanced"] = None
    return recommendations


def search_candidates(model: ModelSpec, runtime: RuntimeSpec,
                      plan: list[Candidate], run_dir: Path, *,
                      execute, suite: str, runs: int, ready_timeout_s: int,
                      max_candidates: int | None = None,
                      on_candidate=None,
                      allowed_gpu_pids: set[int] | None = None) -> dict[str, Any]:
    scenarios = (["interactive", "throughput", "long-context"]
                 if suite == "all" else ["smoke"])
    executed: list[Candidate] = []
    by_config: dict[tuple, Candidate] = {}
    started = 0
    truncated = False

    def run_one(candidate: Candidate) -> Candidate:
        nonlocal started, truncated
        config = _fingerprint_tunables(candidate.serve, model)
        if config in by_config:
            source = by_config[config]
            candidate.status = source.status
            candidate.scenarios = copy.deepcopy(source.scenarios)
            candidate.effective_tunables = copy.deepcopy(source.effective_tunables)
            candidate.error = source.error
            candidate.log_path = source.log_path
            executed.append(candidate)
            if on_candidate is not None:
                on_candidate(candidate)
            return candidate
        if max_candidates is not None and started >= max_candidates:
            candidate.status = "skipped"
            truncated = True
            return candidate
        if allowed_gpu_pids is not None:
            current_pids = {p["pid"] for p in gpu_compute_procs()}
            new_pids = current_pids - allowed_gpu_pids
            if new_pids:
                raise PreflightError(f"调优期间出现新的 GPU 计算进程：{sorted(new_pids)}")
        started += 1
        try:
            result = execute(candidate, model, runtime, run_dir, suite=suite,
                             runs=runs, ready_timeout_s=ready_timeout_s)
        except KeyboardInterrupt:
            if on_candidate is not None:
                on_candidate(candidate)
            raise
        by_config[config] = result
        executed.append(result)
        if on_candidate is not None:
            on_candidate(result)
        return result

    baseline = next(c for c in plan if c.id == "baseline")
    run_one(baseline)
    custom = [c for c in plan if c.stage == "custom"]
    if custom:
        for candidate in custom:
            run_one(candidate)
        all_candidates = [baseline] + custom
        return {
            "candidates": [c.to_dict() for c in all_candidates],
            "recommendations": _recommendation_map(all_candidates, scenarios),
            "search": {"truncated": truncated, "planned": len(plan),
                       "executed": started,
                       "failed": sum(c.status not in {"ok", "planned", "skipped"}
                                     for c in all_candidates),
                       "skipped": sum(c.status == "skipped" for c in all_candidates)},
        }
    stage1 = [c for c in plan if c.stage == "stage1"]
    for candidate in stage1:
        if max_candidates is not None and started >= max_candidates:
            candidate.status = "skipped"
            truncated = True
            continue
        run_one(candidate)

    if suite == "all" and (max_candidates is None or started < max_candidates):
        rankings = {name: rank_candidates(executed, name) for name in scenarios}
        combo_votes: dict[tuple, int] = {}
        combo_serve: dict[tuple, dict[str, Any]] = {}
        for ranking in rankings.values():
            for row in ranking[:2]:
                candidate = next(c for c in executed if c.id == row["candidate_id"])
                if candidate.stage != "stage1":
                    continue
                keys = ("kv_cache_dtype", "gpu_memory_utilization")
                selected = {key: candidate.effective_tunables[key] for key in keys}
                config = tuple(selected[key] for key in keys)
                combo_votes[config] = combo_votes.get(config, 0) + 1
                combo_serve[config] = selected
        ordered = sorted(combo_votes, key=lambda key: (-combo_votes[key], key))[:3]
        new_count = 0
        stage2_order = [STAGE2[0], STAGE2[2], STAGE2[3]]
        for config in ordered:
            for schedule in stage2_order:
                if new_count >= 4 or (max_candidates is not None and started >= max_candidates):
                    truncated = truncated or (max_candidates is not None and started >= max_candidates)
                    break
                serve = dict(combo_serve[config])
                serve.update(schedule)
                candidate = Candidate(f"s2-{chr(97 + new_count)}", "stage2", serve)
                candidate.effective_tunables = effective_tunables(model, serve)
                run_one(candidate)
                new_count += 1
        if new_count < 4 and (max_candidates is None or started < max_candidates):
            for config in ordered:
                if new_count >= 4 or (max_candidates is not None and started >= max_candidates):
                    break
                serve = dict(combo_serve[config])
                serve.update(STAGE2[1])
                candidate = Candidate(f"s2-{chr(97 + new_count)}", "stage2", serve)
                candidate.effective_tunables = effective_tunables(model, serve)
                run_one(candidate)
                new_count += 1
        for item in plan:
            if item.stage == "stage2" and item.status == "planned":
                item.status = "skipped"

    all_candidates = [baseline] + stage1 + [
        c for c in executed if c.stage == "stage2"]
    materialized = {c.id for c in all_candidates}
    for item in plan:
        if item.stage == "stage2" and item.id not in materialized:
            item.status = "skipped"
            all_candidates.append(item)
    recommendations = _recommendation_map(all_candidates, scenarios)
    if suite == "all":
        for candidate in all_candidates:
            if candidate.stage != "stage2":
                continue
            rows = [rank_candidates(all_candidates, name) for name in scenarios]
            selected = [next((r["recommendation"] for r in ranking
                              if r["candidate_id"] == candidate.id), None)
                        for ranking in rows]
            if all(selected) and all(r and r["status"] != "regressed" for r in selected) \
                    and sum(bool(r and r["relative_change"] is not None
                                 and r["relative_change"] >= 0.05) for r in selected) >= 2:
                recommendations["balanced"] = {
                    "candidate_id": candidate.id,
                    "status": ("recommended" if all(
                        r["status"] in {"recommended", "equivalent"} for r in selected)
                        else "provisional"),
                    "scenario": "balanced"}
                break
    return {
        "candidates": [c.to_dict() for c in all_candidates],
        "recommendations": recommendations,
        "search": {"truncated": truncated, "planned": len(plan),
                   "executed": started,
                   "failed": sum(c.status not in {"ok", "planned", "skipped"}
                                 for c in all_candidates),
                   "skipped": sum(c.status == "skipped" for c in all_candidates)},
    }
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv-dev/bin/python -m pytest tests/test_tuning.py -q`
Expected: `11 passed`

- [ ] **Step 5: 提交**

```bash
git add grace_infer/tuning.py tests/test_tuning.py
git commit -m "feat(tuning): staged search and per-scenario recommendations"
```

---

### Task 8: apply 的受控 YAML 编辑、备份与回滚

**Files:**
- Create: `grace_infer/manifest_patch.py`
- Create: `tests/test_manifest_patch.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_manifest_patch.py
import json
from pathlib import Path

import pytest
from grace_infer.manifest_patch import (
    ApplyError,
    build_patch,
    apply_recommendation,
    replace_tunables_text,
)
from grace_infer.registry import load_models

SOURCE = """\
name: demo
path: /models/demo
runtime: fake
serve:
  max_model_len: 131072  # 保留行内注释
  max_num_seqs: 32
notes: |
  第一行
  第二行
"""


def test_replace_values_preserves_comments_and_notes():
    text, changed = replace_tunables_text(
        SOURCE, {"kv_cache_dtype": "fp8", "gpu_memory_utilization": None,
                 "max_num_seqs": 16, "max_num_batched_tokens": 4096})
    assert "max_model_len: 131072  # 保留行内注释" in text
    assert "max_num_seqs: 16" in text
    assert "kv_cache_dtype: fp8" in text
    assert "max_num_batched_tokens: 4096" in text
    assert "第一行\n  第二行" in text
    assert "gpu_memory_utilization" not in text
    assert changed is True


def test_null_deletes_existing_key():
    text, _ = replace_tunables_text(
        SOURCE, {"kv_cache_dtype": None, "gpu_memory_utilization": None,
                 "max_num_seqs": None, "max_num_batched_tokens": None})
    assert "max_num_seqs" not in text
    assert "max_model_len" in text


def test_flow_mapping_is_rejected():
    text = "name: demo\npath: /m\nruntime: fake\nserve: {max_num_seqs: 32}\n"
    with pytest.raises(ApplyError, match="flow"):
        replace_tunables_text(text, {"kv_cache_dtype": None,
                                      "gpu_memory_utilization": None,
                                      "max_num_seqs": 16,
                                      "max_num_batched_tokens": None})


def _result(scope="scope1", status="recommended"):
    return {
        "schema_version": 1, "kind": "tune",
        "model": {"name": "demo"},
        "environment": {"scope_fingerprint": scope, "driver": "580",
                         "runtime_version": "v1", "weights_id": "w1",
                         "gpu_contended": False},
        "candidates": [{"id": "fast", "status": "ok",
                        "effective_tunables": {
                            "kv_cache_dtype": "fp8",
                            "gpu_memory_utilization": 0.7,
                            "max_num_seqs": 16,
                            "max_num_batched_tokens": 4096},
                        "scenarios": {"throughput": {"valid": True}}}],
        "recommendations": {"throughput": {
            "candidate_id": "fast", "status": status,
            "relative_change": 0.2}},
    }


def test_apply_without_yes_only_returns_diff(tmp_path):
    manifest = tmp_path / "models" / "demo.yaml"
    manifest.parent.mkdir()
    manifest.write_text(SOURCE)
    result = _result()
    diff = apply_recommendation(result, manifest, "scope1", "580", "v1", "w1",
                                yes=False)
    assert "max_num_seqs: 16" in diff
    assert "max_num_seqs: 32" in manifest.read_text()
    assert not list(tmp_path.glob("models/*.bak-*"))


def test_apply_yes_writes_and_backs_up(tmp_path):
    manifest = tmp_path / "models" / "demo.yaml"
    manifest.parent.mkdir()
    manifest.write_text(SOURCE)
    apply_recommendation(_result(), manifest, "scope1", "580", "v1", "w1",
                         yes=True)
    assert "max_num_seqs: 16" in manifest.read_text()
    assert list(tmp_path.glob("models/*.bak-*"))


def test_scope_mismatch_is_rejected(tmp_path):
    manifest = tmp_path / "models" / "demo.yaml"
    manifest.parent.mkdir()
    manifest.write_text(SOURCE)
    with pytest.raises(ApplyError, match="作用域"):
        apply_recommendation(_result(), manifest, "other", "580", "v1", "w1",
                             yes=True)
    assert "max_num_seqs: 32" in manifest.read_text()


def test_regressed_requires_explicit_flag(tmp_path):
    manifest = tmp_path / "models" / "demo.yaml"
    manifest.parent.mkdir()
    manifest.write_text(SOURCE)
    with pytest.raises(ApplyError, match="regressed|回退"):
        apply_recommendation(_result(status="regressed"), manifest,
                             "scope1", "580", "v1", "w1", yes=True)


def test_validation_failure_restores_backup(tmp_path, monkeypatch):
    manifest = tmp_path / "models" / "demo.yaml"
    manifest.parent.mkdir()
    manifest.write_text(SOURCE)
    import grace_infer.manifest_patch as patch

    real_validate = patch._validate_manifest
    calls = {"n": 0}

    def flaky(path, runtime=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("模拟写后不变式失败")
        return real_validate(path, runtime)

    monkeypatch.setattr(patch, "_validate_manifest", flaky)
    with pytest.raises(ApplyError, match="恢复"):
        apply_recommendation(_result(), manifest, "scope1", "580", "v1", "w1",
                             yes=True)
    assert manifest.read_text() == SOURCE
    assert list(tmp_path.glob("models/*.bak-*"))


def test_second_scenario_apply_keeps_scope_and_replaces_all_four_keys(tmp_path):
    from grace_infer.results import scope_fingerprint
    from grace_infer.schema import parse_runtime

    runtime = parse_runtime({"name": "fake", "backend": "vllm", "venv": "/opt/v"},
                            "runtimes/fake.yaml")
    manifest = tmp_path / "models" / "demo.yaml"
    manifest.parent.mkdir()
    manifest.write_text(SOURCE)
    model = parse_model_for_scope = __import__(
        "grace_infer.schema", fromlist=["parse_model"]).parse_model(
        __import__("yaml").safe_load(SOURCE), str(manifest))
    before = scope_fingerprint(model, runtime, "580", "/models/demo")
    first = _result()
    second = _result()
    second["candidates"][0]["id"] = "other"
    second["candidates"][0]["effective_tunables"].update(
        kv_cache_dtype="nvfp4", max_num_seqs=64)
    second["recommendations"]["throughput"]["candidate_id"] = "other"
    apply_recommendation(first, manifest, before, "580", "v1", "w1", yes=True)
    changed_model = __import__("grace_infer.schema", fromlist=["parse_model"]).parse_model(
        __import__("yaml").safe_load(manifest.read_text()), str(manifest))
    after_first = scope_fingerprint(changed_model, runtime, "580", "/models/demo")
    assert after_first == before
    apply_recommendation(second, manifest, before, "580", "v1", "w1", yes=True)
    text = manifest.read_text()
    assert "max_num_seqs: 64" in text
    assert "kv_cache_dtype: nvfp4" in text
    assert "kv_cache_dtype: fp8" not in text
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-dev/bin/python -m pytest tests/test_manifest_patch.py -q`
Expected: FAIL（`ModuleNotFoundError: No module named 'grace_infer.manifest_patch'`）

- [ ] **Step 3: 写实现**

```python
# grace_infer/manifest_patch.py
from __future__ import annotations

import difflib
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

from .schema import TUNABLE_KEYS, ValidationError, parse_model

INDENT_RE = re.compile(r"^( *)")
KEY_RE = re.compile(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*):(.*)$")


class ApplyError(RuntimeError):
    pass


def _serve_bounds(lines: list[str]) -> tuple[int, int] | None:
    start = None
    for i, line in enumerate(lines):
        if re.match(r"^serve:\s*(?:#.*)?$", line):
            start = i
            break
        if re.match(r"^serve:\s*\{", line):
            raise ApplyError("serve 使用 flow mapping，无法可靠保留注释；请手动修改")
    if start is None:
        return None
    end = len(lines)
    for i in range(start + 1, len(lines)):
        line = lines[i]
        if line.strip() and not line.startswith((" ", "\t")) and not line.lstrip().startswith("#"):
            end = i
            break
        if "\t" in line[:len(line) - len(line.lstrip())]:
            raise ApplyError("serve 块使用 tab 缩进，拒绝自动修改")
    return start, end


def replace_tunables_text(text: str, values: dict[str, Any]) -> tuple[str, bool]:
    if "\n\t" in text:
        raise ApplyError("YAML 含 tab 缩进，拒绝自动修改")
    lines = text.splitlines(keepends=True)
    bounds = _serve_bounds(lines)
    if bounds is None:
        if all(value is None for value in values.values()):
            return text, False
        if re.search(r"^serve:\s*\{", text, re.MULTILINE):
            raise ApplyError("serve 使用 flow mapping，请手动修改")
        if not text.endswith("\n"):
            lines.append("\n")
        lines.append("serve:\n")
        bounds = (len(lines) - 1, len(lines))
    start, end = bounds
    block = lines[start + 1:end]
    seen = set()
    output = []
    for line in block:
        match = KEY_RE.match(line.rstrip("\n"))
        if not match or match.group(2) not in TUNABLE_KEYS:
            output.append(line)
            continue
        key = match.group(2)
        if key in seen:
            raise ApplyError(f"serve.{key} 重复出现，拒绝自动修改")
        seen.add(key)
        value = values.get(key)
        if value is None:
            continue
        newline = "\n" if line.endswith("\n") else ""
        comment = ""
        if "#" in match.group(3):
            raw_value = match.group(3)
            hash_index = raw_value.find("#")
            comment = "  " + raw_value[hash_index:].strip()
        output.append(f"  {key}: {_yaml_scalar(value)}{comment}{newline}")
    for key in TUNABLE_KEYS:
        if key in seen:
            continue
        value = values.get(key)
        if value is not None:
            output.append(f"  {key}: {_yaml_scalar(value)}\n")
    new_lines = lines[:start + 1] + output + lines[end:]
    new_text = "".join(new_lines)
    return new_text, new_text != text


def _yaml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _validate_manifest(path: Path, runtime=None) -> None:
    import yaml

    from .derive import check_invariants

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    model = parse_model(data, str(path))
    if model.name != path.stem:
        raise ValidationError(f"{path}.name", "name 必须与文件名一致")
    if runtime is not None:
        failures = [v for v in check_invariants(model, runtime) if v.level == "FAIL"]
        if failures:
            raise ValidationError(f"{path}.invariants", failures[0].message,
                                  failures[0].fix)


def build_patch(old: str, new: str, path: Path) -> str:
    return "".join(difflib.unified_diff(
        old.splitlines(keepends=True), new.splitlines(keepends=True),
        fromfile=str(path) + " (before)", tofile=str(path) + " (after)"))


def apply_recommendation(result: dict[str, Any], manifest: Path,
                         current_scope: str, driver: str, runtime_version: str,
                         weights_id: str, *, scenario: str = "throughput",
                         yes: bool = False, force: bool = False,
                         allow_regressed: bool = False, runtime=None) -> str:
    if result.get("schema_version") != 1 or result.get("kind") != "tune":
        raise ApplyError("结果不是 P2 tune schema_version=1")
    env = result.get("environment", {})
    mismatches = []
    if env.get("scope_fingerprint") != current_scope:
        mismatches.append("清单作用域")
    if env.get("driver") != driver:
        mismatches.append("驱动")
    if env.get("runtime_version") != runtime_version:
        mismatches.append("runtime 版本")
    if env.get("weights_id") != weights_id:
        mismatches.append("权重元数据")
    if mismatches and not force:
        raise ApplyError(f"环境/作用域不匹配：{mismatches}；如确认可应用请显式 --force")
    recommendation = result.get("recommendations", {}).get(scenario)
    if not recommendation:
        raise ApplyError(f"结果中没有场景 {scenario} 的推荐")
    if recommendation.get("status") == "regressed" and not allow_regressed:
        raise ApplyError("推荐状态为 regressed/回退；如仍要应用请显式 --allow-regressed")
    if env.get("gpu_contended") and recommendation.get("status") == "recommended":
        raise ApplyError("GPU 受干扰的结果只能以 provisional 应用")
    candidate = next((c for c in result.get("candidates", [])
                      if c.get("id") == recommendation.get("candidate_id")), None)
    if not candidate or candidate.get("status") != "ok":
        raise ApplyError("推荐候选不存在或状态不是 ok")
    scenario_data = candidate.get("scenarios", {}).get(scenario)
    if scenario != "balanced" and not (scenario_data and scenario_data.get("valid")):
        raise ApplyError("推荐候选在该场景没有有效测量")
    values = candidate.get("effective_tunables")
    if not isinstance(values, dict) or set(values) != set(TUNABLE_KEYS):
        raise ApplyError("候选缺少完整 effective_tunables，拒绝部分写入")
    old = manifest.read_text(encoding="utf-8")
    new, changed = replace_tunables_text(old, values)
    diff = build_patch(old, new, manifest)
    if not yes or not changed:
        return diff
    stamp = time.strftime("%Y%m%dT%H%M%S%f", time.gmtime())
    backup = manifest.with_name(manifest.name + f".bak-{stamp}")
    shutil.copy2(manifest, backup)
    tmp = manifest.with_name(manifest.name + ".tmp")
    try:
        tmp.write_text(new, encoding="utf-8")
        os.chmod(tmp, manifest.stat().st_mode)
        os.replace(tmp, manifest)
        _validate_manifest(manifest, runtime)
    except Exception as exc:
        shutil.copy2(backup, manifest)
        try:
            _validate_manifest(manifest, runtime)
        except Exception as restore_exc:
            raise ApplyError(
                f"写入失败且回滚校验失败：{exc}; restore={restore_exc}; backup={backup}") from exc
        raise ApplyError(f"写入后校验失败，已从 {backup} 恢复：{exc}") from exc
    return diff
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv-dev/bin/python -m pytest tests/test_manifest_patch.py -q`
Expected: `9 passed`

- [ ] **Step 5: 提交**

```bash
git add grace_infer/manifest_patch.py tests/test_manifest_patch.py
git commit -m "feat(apply): safe four-key manifest patches with backup and rollback"
```

---

### Task 9: CLI 命令面、结果落盘与退出码

**Files:**
- Modify: `grace_infer/benchmark.py`
- Modify: `grace_infer/tuning.py`
- Modify: `grace_infer/cli.py`
- Modify: `tests/test_cli.py`

- [ ] **Step 1: 追加失败测试**

```python
# 追加到 tests/test_cli.py
def test_tune_default_is_dry_run(root, capsys, monkeypatch):
    from grace_infer import tuning

    def boom(*args, **kwargs):
        raise AssertionError("dry-run 不得执行候选")

    monkeypatch.setattr(tuning, "execute_candidate", boom)
    assert cli.main(["tune", "demo"]) == 0
    out = capsys.readouterr().out
    assert "baseline" in out and "s1-a" in out
    assert not (root / "state" / "bench").exists()


def test_bench_live_writes_result(root, capsys, monkeypatch):
    from grace_infer import benchmark, results

    monkeypatch.setattr(benchmark, "check_models", lambda *a, **k: True)
    monkeypatch.setattr(benchmark, "run_suite", lambda *a, **k: {
        "smoke": {"valid": True, "ttft_median_s": 0.1,
                  "aggregate_output_tokens_per_s": 100.0}})
    monkeypatch.setattr(cli, "_current_environment", lambda *a, **k: {
        "fingerprint": "f", "scope_fingerprint": "s",
        "environment_key": "e", "driver": "580", "gpu": "GPU",
        "runtime_version": "v1", "weights_id": "w1",
        "weights_size_bytes": 0, "weights_mtime": 0, "config_sha256": ""})
    assert cli.main(["bench", "demo", "--suite", "smoke",
                     "--base-url", "http://127.0.0.1:9/v1"]) == 0
    latest = results.load_latest("demo", root / "state" / "bench")
    assert latest["kind"] == "live"
    assert latest["scenarios"]["smoke"]["valid"] is True


def test_apply_without_yes_prints_diff(root, capsys, monkeypatch):
    result = {
        "schema_version": 1, "kind": "tune",
        "model": {"name": "demo"},
        "environment": {"scope_fingerprint": "s", "driver": "580",
                         "runtime_version": None, "weights_id": "w1"},
        "candidates": [{"id": "fast", "status": "ok", "effective_tunables": {
            "kv_cache_dtype": "nvfp4", "gpu_memory_utilization": 0.7,
            "max_num_seqs": 16, "max_num_batched_tokens": 4096},
            "scenarios": {"throughput": {"valid": True}}}],
        "recommendations": {"throughput": {"candidate_id": "fast",
                                            "status": "recommended"}},
    }
    (root / "models" / "demo.yaml").write_text(yaml.safe_dump({
        **MODEL, "serve": {**MODEL["serve"], "max_num_seqs": 32}}))
    result_path = root / "result.json"
    result_path.write_text(json.dumps(result))
    monkeypatch.setattr(cli, "_current_environment", lambda *a, **k: {
        "scope_fingerprint": "s", "driver": "580",
        "runtime_version": None, "weights_id": "w1"})
    assert cli.main(["apply", str(result_path), "--scenario", "throughput"]) == 0
    assert "max_num_seqs: 16" in capsys.readouterr().out
    assert "max_num_seqs: 32" in (root / "models" / "demo.yaml").read_text()
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv-dev/bin/python -m pytest tests/test_cli.py -q`
Expected: FAIL（`SystemExit: 2`，tune/apply 子命令尚不存在）

- [ ] **Step 3: 增加模型存活检查与 tune 锁**

在 `grace_infer/benchmark.py` 末尾追加：

```python
def check_models(base_url: str, served_name: str, api_key: str | None) -> bool:
    request = urllib.request.Request(base_url.rstrip("/") + "/models")
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            data = json.load(response)
        ids = [item.get("id") for item in data.get("data", [])]
        return not ids or served_name in ids
    except Exception:
        return False
```

在 `grace_infer/tuning.py` 顶部增加 `from contextlib import contextmanager`，并追加：

```python
@contextmanager
def tune_lock(model_name: str):
    import fcntl

    from .process import state_dir

    path = state_dir() / "tune" / f"{model_name}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise PreflightError(f"模型 {model_name} 已有另一个 tune 在运行") from exc
        yield
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
```

- [ ] **Step 4: 接入 CLI**

在 `grace_infer/cli.py` 顶部补充：

```python
import time
from pathlib import Path

from . import benchmark, results, tuning
from .manifest_patch import ApplyError, apply_recommendation
```

将 `_build_parser()` 中 `sub.add_parser("version")` 之前追加：

```python
    bench = sub.add_parser("bench")
    bench.add_argument("name")
    bench.add_argument("--base-url")
    bench.add_argument("--suite", choices=["smoke", "all"], default="all")
    bench.add_argument("--runs", type=int, default=2)
    bench.add_argument("--timeout-s", type=float, default=1800)
    bench.add_argument("--api-key-env")
    bench.add_argument("--output")

    tune = sub.add_parser("tune")
    tune.add_argument("name")
    tune.add_argument("--execute", action="store_true")
    tune.add_argument("--dry-run", action="store_true")
    tune.add_argument("--suite", choices=["smoke", "all"], default="all")
    tune.add_argument("--runs", type=int, default=2)
    tune.add_argument("--max-candidates", type=int)
    tune.add_argument("--ready-timeout-s", type=int)
    tune.add_argument("--candidates")
    tune.add_argument("--allow-other-gpu-procs", action="store_true")
    tune.add_argument("--allow-unmanaged-target", action="store_true")

    apply_cmd = sub.add_parser("apply")
    apply_cmd.add_argument("result")
    apply_cmd.add_argument("--model")
    apply_cmd.add_argument("--scenario", choices=[
        "interactive", "throughput", "long-context", "balanced"], required=True)
    apply_cmd.add_argument("--yes", action="store_true")
    apply_cmd.add_argument("--force", action="store_true")
    apply_cmd.add_argument("--allow-regressed", action="store_true")
```

在 `grace_infer/cli.py` 末尾、`def main` 之前追加：

```python
def _api_key(args) -> str | None:
    names = ([args.api_key_env] if getattr(args, "api_key_env", None)
             else ["GRACE_INFER_API_KEY", "QWEN4_API_KEY"])
    for name in names:
        if name and os.environ.get(name):
            return os.environ[name]
    return None


def _gpu_name() -> str:
    code, text = tuning._run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    return text.splitlines()[0].strip() if code == 0 and text else "unknown"


def _current_environment(model, runtime):
    driver = doctor._driver_version()
    weights = results.weights_metadata(model.path)
    return results.make_environment(model, runtime, driver, _gpu_name(), weights)


def _manifest_path(model) -> Path:
    return Path(model.source).resolve()


def _finish_result(result: dict) -> None:
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _cmd_bench(args) -> int:
    model = get_model(args.name)
    runtime = resolve_runtime(model)
    info = process.read_info(model.name)
    base_url = args.base_url or (f"http://127.0.0.1:{info['port']}/v1"
                                  if info.get("port") else "http://127.0.0.1:8000/v1")
    api_key = _api_key(args)
    if not benchmark.check_models(base_url, model.served_name, api_key):
        print(f"无法访问 {base_url}/models 或鉴权失败；请检查服务与 API key 环境变量",
              file=sys.stderr)
        return EXIT_USAGE
    scenarios = benchmark.run_suite(base_url, model.served_name, args.suite,
                                     runs=args.runs, api_key=api_key,
                                     timeout_s=args.timeout_s)
    env = _current_environment(model, runtime)
    env.update({"suite": args.suite, "runs_per_scenario": args.runs})
    result = {
        "schema_version": 1, "kind": "live", "run_id": None,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {"name": model.name, "path": model.path,
                  "served_name": model.served_name,
                  "manifest_source": str(_manifest_path(model))},
        "environment": env, "scenarios": scenarios,
    }
    _finish_result(result)
    store = results.ResultStore(model.name, env)
    result["run_id"] = store.run_id
    result["started_at"] = store.started_at
    path = store.write(result)
    store.write_markdown(result)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    for name, data in scenarios.items():
        print(f"{name}: valid={data.get('valid')} "
              f"ttft_median={data.get('ttft_median_s')} "
              f"aggregate_tok_s={data.get('aggregate_output_tokens_per_s')}")
    print(f"结果：{path}")
    return EXIT_OK if all(v.get("valid") for v in scenarios.values()) else EXIT_SERVE


def _cmd_tune(args) -> int:
    import yaml

    if args.execute and args.dry_run:
        print("--execute 与 --dry-run 不能同时使用", file=sys.stderr)
        return EXIT_USAGE
    if args.max_candidates is not None and args.max_candidates < 1:
        print("--max-candidates 必须 ≥ 1", file=sys.stderr)
        return EXIT_USAGE
    model = get_model(args.name)
    runtime = resolve_runtime(model)
    if args.candidates:
        raw = yaml.safe_load(Path(args.candidates).read_text(encoding="utf-8"))
        custom = tuning.validate_custom_candidates(raw, model)
        baseline_serve = {key: model.serve[key] for key in __import__(
            "grace_infer.schema", fromlist=["TUNABLE_KEYS"]).TUNABLE_KEYS
            if key in model.serve}
        plan = [tuning.Candidate("baseline", "baseline", baseline_serve)] + custom
    else:
        plan = tuning.build_default_plan(model)
    print(f"模型 {model.name}，候选 {len(plan)} 个：")
    for candidate in plan:
        print(f"  {candidate.id:10} {json.dumps(candidate.serve, ensure_ascii=False)}")
    if not args.execute:
        print("dry-run：未启动任何候选；确认维护窗口后加 --execute")
        return EXIT_OK
    if args.runs < 1:
        print("--runs 必须 ≥ 1", file=sys.stderr)
        return EXIT_USAGE

    preflight = tuning.preflight(
        model, runtime, tuning.free_port(),
        allow_other_gpu_procs=args.allow_other_gpu_procs,
        allow_unmanaged_target=args.allow_unmanaged_target,
        unmanaged_target_alive=tuning.port_open(8000))
    env = _current_environment(model, runtime)
    env.update({"suite": args.suite, "runs_per_scenario": args.runs,
                "gpu_contended": preflight["gpu_contended"],
                "contending_procs": preflight["contending_procs"]})
    store = results.ResultStore(model.name, env)
    run_dir = process.state_dir() / "tune" / store.run_id
    base_result = {
        "schema_version": 1, "kind": "tune", "run_id": store.run_id,
        "started_at": store.started_at,
        "model": {"name": model.name, "path": model.path,
                  "served_name": model.served_name,
                  "manifest_source": str(_manifest_path(model))},
        "environment": env, "candidates": [], "recommendations": {},
        "search": {"truncated": False, "executed": 0, "failed": 0, "skipped": 0},
    }
    completed = []

    def progress(candidate):
        completed.append(candidate.to_dict())
        snapshot = dict(base_result)
        snapshot["candidates"] = list(completed)
        snapshot["search"] = {"executed": len(completed), "truncated": False}
        store.write(snapshot)

    try:
        with tuning.tune_lock(model.name):
            search = tuning.search_candidates(
                model, runtime, plan, run_dir,
                execute=tuning.execute_candidate, suite=args.suite,
                runs=args.runs,
                ready_timeout_s=args.ready_timeout_s or runtime.ready_timeout_s,
                max_candidates=args.max_candidates, on_candidate=progress,
                allowed_gpu_pids={p["pid"] for p in preflight["contending_procs"]})
    except KeyboardInterrupt:
        base_result["candidates"] = completed
        base_result["search"]["interrupted"] = True
        _finish_result(base_result)
        store.write(base_result)
        print("已中断并保存已完成候选；当前候选的清理由进程生命周期逻辑执行",
              file=sys.stderr)
        return 130
    result = dict(base_result)
    result.update(search)
    if env["gpu_contended"]:
        for recommendation in result["recommendations"].values():
            if recommendation and recommendation.get("status") == "recommended":
                recommendation["status"] = "provisional"
    _finish_result(result)
    store.write(result)
    markdown = store.write_markdown(result)
    print(f"结果：{store.path}\n报告：{markdown}")
    return EXIT_OK if any(c["status"] == "ok" for c in result["candidates"]) else EXIT_SERVE


def _cmd_apply(args) -> int:
    if args.result == "latest":
        if not args.model:
            raise ApplyError("apply latest 必须用 --model 指定模型")
        result = results.load_latest(args.model)
        model = get_model(args.model)
    else:
        result = results.load_result(args.result)
        model = get_model(result["model"]["name"])
    runtime = resolve_runtime(model)
    env = _current_environment(model, runtime)
    scenario = args.scenario
    diff = apply_recommendation(
        result, _manifest_path(model), env["scope_fingerprint"],
        env["driver"], runtime.version, env["weights_id"],
        scenario=scenario, yes=args.yes, force=args.force,
        allow_regressed=args.allow_regressed, runtime=runtime)
    print(diff or "配置无需变化")
    if not args.yes:
        print("以上为预览；加 --yes 才会备份并写入。当前运行实例不变。")
    else:
        print("已写入清单；下次启动生效，当前运行实例未改变。")
    return EXIT_OK
```

在 `main()` 的 `handlers` 字典中加入：

```python
                "bench": _cmd_bench, "tune": _cmd_tune, "apply": _cmd_apply}
```

并在 `except NotFoundError` 之后加入：

```python
    except tuning.CleanupError as exc:
        print(f"候选资源清理失败：{exc}", file=sys.stderr)
        return EXIT_ERROR
    except (tuning.PreflightError, ApplyError) as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_USAGE
    except FileNotFoundError as exc:
        print(f"文件不存在：{exc}", file=sys.stderr)
        return EXIT_NOT_FOUND
```

- [ ] **Step 5: 运行测试与全量回归**

Run: `.venv-dev/bin/python -m pytest tests/test_cli.py -q`
Expected: `10 passed`

Run: `.venv-dev/bin/python -m pytest -q`
Expected: 全部通过（含原有 76 个测试）

- [ ] **Step 6: 提交**

```bash
git add grace_infer/benchmark.py grace_infer/tuning.py grace_infer/cli.py tests/test_cli.py
git commit -m "feat(cli): bench, tune and apply commands"
```

---

### Task 10: 假 vLLM 端到端集成测试与使用文档

**Files:**
- Create: `tests/test_tune_integration.py`
- Modify: `docs/model-registry.md`

- [ ] **Step 1: 写假服务集成测试**

```python
# tests/test_tune_integration.py
import os
import socket
import stat
import textwrap
from pathlib import Path

from grace_infer.schema import parse_model, parse_runtime
from grace_infer.tuning import Candidate, execute_candidate


FAKE_VLLM = r'''#! /usr/bin/env python3
import argparse, json, time
from http.server import BaseHTTPRequestHandler, HTTPServer

p = argparse.ArgumentParser()
p.add_argument("command")
p.add_argument("model")
p.add_argument("--port", type=int, required=True)
p.add_argument("--served-model-name", default="demo")
p.add_argument("--host", default="127.0.0.1")
args, _ = p.parse_known_args()

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        if self.path.startswith("/v1/models"):
            body = json.dumps({"data": [{"id": args.served_model_name}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body)
        else:
            self.send_response(404); self.end_headers()
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(length) or b"{}")
        if self.path != "/v1/chat/completions":
            self.send_response(404); self.end_headers(); return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        def chunk(data):
            self.wfile.write(("data: " + json.dumps(data) + "\n\n").encode())
            self.wfile.flush()
        chunk({"choices": [{"delta": {"content": "ok"}}]})
        chunk({"choices": [{"delta": {}}],
               "usage": {"prompt_tokens": 16, "completion_tokens": 2}})
        self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()

HTTPServer(("127.0.0.1", args.port), H).serve_forever()
'''


def test_execute_candidate_with_fake_vllm(tmp_path):
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    script = venv / "bin" / "vllm"
    script.write_text(FAKE_VLLM)
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    model = parse_model({"name": "demo", "path": str(tmp_path / "model"),
                         "runtime": "fake"}, "models/demo.yaml")
    runtime = parse_runtime({"name": "fake", "backend": "vllm",
                             "venv": str(venv), "ready_timeout_s": 20},
                            "runtimes/fake.yaml")
    candidate = Candidate("baseline", "baseline", {})
    result = execute_candidate(candidate, model, runtime, tmp_path / "logs",
                              suite="smoke", runs=1, ready_timeout_s=20,
                              timeout_s=10, poll_interval_s=0.2)
    assert result.status == "ok", result.error
    assert result.scenarios["smoke"]["valid"] is True
    assert result.log_path.endswith("baseline.log")
```

- [ ] **Step 2: 运行集成测试**

Run: `.venv-dev/bin/python -m pytest tests/test_tune_integration.py -q`
Expected: `1 passed`。若失败，先查看 `tmp_path` 下候选日志；不得改用真实 vLLM 或 8000 端口。

- [ ] **Step 3: 在 `docs/model-registry.md` 末尾追加使用说明**

```markdown
## P2 基准与自动调优

    # 对运行中的服务做基准（不重启）
    grace-infer bench qwen4-35b-a3b --suite smoke
    grace-infer bench qwen4-35b-a3b --suite all --runs 2

    # 查看候选计划；默认不会执行
    grace-infer tune qwen4-35b-a3b --dry-run

    # 维护窗口内执行：需先手动停止目标模型，不会自动停服
    grace-infer tune qwen4-35b-a3b --execute --suite all

    # 查看某场景推荐 diff，然后显式写入
    grace-infer apply latest --model qwen4-35b-a3b --scenario throughput
    grace-infer apply latest --model qwen4-35b-a3b --scenario throughput --yes

结果保存在 `~/.grace-infer/bench/`，候选日志在 `~/.grace-infer/tune/<run>/`。
`apply` 只修改 `kv_cache_dtype`、`gpu_memory_utilization`、`max_num_seqs`、
`max_num_batched_tokens`，写入前自动备份，写后校验失败会回滚；不会重启当前服务。
完整规则见 `docs/superpowers/specs/2026-12-11-auto-tuning-design.md`。
```

- [ ] **Step 4: 全量测试并提交**

Run: `.venv-dev/bin/python -m pytest -q`
Expected: 全部通过

```bash
git add tests/test_tune_integration.py docs/model-registry.md
git commit -m "test(bench): fake vllm lifecycle integration and P2 docs"
```

---

### Task 11: 真机手动验收（需单独授权，不进 CI）

**Files:** 无代码修改

- [ ] **Step 1: 只读检查**

```bash
cd /home/linxu/Projects/grace-infer
export GRACE_INFER_API_KEY="$(cat /tmp/qwen4_api_key.txt)"
.venv-dev/bin/grace-infer tune qwen4-35b-a3b --dry-run
.venv-dev/bin/grace-infer bench qwen4-35b-a3b --suite smoke \
  --base-url http://127.0.0.1:8000/v1
```

Expected: 计划列出 baseline + 4 个阶段一 + 4 个阶段二；bench 不重启服务并生成 JSON。

- [ ] **Step 2: 申请维护窗口**

必须先向用户说明：完整调优会停止现有 Qwen4（由用户手动执行 `grace-infer stop`），并在随后 40–70 分钟内反复启动候选；cloudflared 保持运行但公网请求会失败。只有用户明确同意后才继续。

- [ ] **Step 3: 单候选 smoke**

用户停止现有服务后：

```bash
.venv-dev/bin/grace-infer tune qwen4-35b-a3b --execute \
  --suite smoke --max-candidates 1 --ready-timeout-s 900
.venv-dev/bin/grace-infer status --json
```

Expected: baseline 为 `ok`，结果 JSON/Markdown 生成；候选停止后 8000 以外的测试端口释放，无残留 EngineCore。`status` 不应显示已停止的候选，因为候选不写模型 PID 文件。

- [ ] **Step 4: 完整搜索与 apply 预览**

```bash
.venv-dev/bin/grace-infer tune qwen4-35b-a3b --execute --suite all
.venv-dev/bin/grace-infer apply latest --model qwen4-35b-a3b \
  --scenario throughput
```

Expected: 每场景有独立推荐或明确的无有效数据；apply 只显示 diff，不写文件。完整搜索属于可选验收，时间不足时只保留 Step 3 结果。

- [ ] **Step 5: 恢复服务**

由用户确认采用哪个配置后，才执行 `apply --yes`，并用 P1 CLI 重新启动 Qwen4；是否恢复公网对话由用户决定。不要在验收结束时自动恢复或停止 cloudflared。

---

## 完成标准

- `bench` 对假服务和真实运行实例均可生成统一指标，且不改变进程状态。
- `tune` 默认 dry-run；execute 不修改清单、不停止已有服务，候选均绑定回环随机端口。
- 默认计划为 baseline + 4 阶段一 + 4 阶段二；实际启动 6–9 个候选，阶段二最多 4 个新启动。
- 候选失败、超时、Ctrl-C 均执行进程组清理；已完成候选结果即时落盘。
- 推荐按场景独立输出，5% 阈值、provisional、缺失场景与 regressed 规则有测试。
- `apply` 仅改四个可调键，完整四值切换、备份、校验、回滚、作用域校验均有测试。
- 原有 76 个 P1 测试不回归，新增单元/集成测试全绿。
- 真机单候选 smoke 经用户授权后通过；完整 all 搜索可另约维护窗口。

