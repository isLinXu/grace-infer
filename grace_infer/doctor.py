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
        import re

        versions = [line.strip() for line in text.splitlines()
                    if re.match(r"^\d+\.\d+", line.strip())]
        found = versions[-1] if versions else ""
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
                "mkdir -p ~/.grace-infer/pydev && "
                "dpkg -x libpython3.12-dev_*.deb ~/.grace-infer/pydev && "
                "dpkg -x python3.12-dev_*.deb ~/.grace-infer/pydev")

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
            parts = line.split()
            # 兼容本地化输出（如中文“内存：”）：找到含 total/used/free 数值的那一行，
            # available 为第 7 列；旧版 free 无 available 列时退回 free（第 4 列）。
            if len(parts) >= 3 and all(p.isdigit() for p in parts[1:3]):
                if len(parts) >= 7 and parts[6].isdigit():
                    available = float(parts[6])
                elif parts[3].isdigit():
                    available = float(parts[3])
                break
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
