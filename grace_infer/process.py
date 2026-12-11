from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


def state_dir() -> Path:
    return Path(os.environ.get("GRACE_INFER_HOME", Path.home() / ".grace-infer"))


def pid_path(name: str) -> Path:
    return state_dir() / "run" / f"{name}.pid"


def log_path(name: str) -> Path:
    return state_dir() / "logs" / f"{name}.log"


def info_path(name: str) -> Path:
    return state_dir() / "run" / f"{name}.json"


def write_info(name: str, **fields) -> None:
    path = info_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fields, ensure_ascii=False), encoding="utf-8")


def read_info(name: str) -> dict:
    path = info_path(name)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (ValueError, OSError):
        return {}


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
    info_path(name).unlink(missing_ok=True)


def is_alive(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def _cmdline(pid: int) -> list[str]:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace").split("\0")
    except OSError:
        return []


def belongs_to_model(pid: int, name: str) -> bool:
    """PID 复用保护：有 model_path 记录时，命令行必须仍包含该路径。"""
    marker = read_info(name).get("model_path")
    if not marker:
        return True
    return marker in _cmdline(pid)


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
        except urllib.error.HTTPError as exc:
            # 服务已在监听但需要鉴权：无法核对模型 id，也说明进程已就绪。
            # 不把 API key 写入状态文件，因此 status 可能走到这里。
            if exc.code in (401, 403):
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
    if not belongs_to_model(pid, name):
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


def stop(name: str, grace_s: int = 30, force: bool = False) -> bool:
    pid = read_pid(name)
    if pid is None or not is_alive(pid) or not belongs_to_model(pid, name):
        clear_pid(name)
        return False
    os.kill(pid, signal.SIGKILL if force else signal.SIGTERM)
    if not force:
        deadline = time.time() + grace_s
        while time.time() < deadline and is_alive(pid):
            time.sleep(0.5)
        if is_alive(pid):
            os.kill(pid, signal.SIGKILL)
    clear_pid(name)
    return True
