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


def test_wait_ready_accepts_auth_challenge():
    class AuthHandler(_Handler):
        def do_GET(self):
            self.send_response(401)
            self.send_header("Content-Length", "0")
            self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), AuthHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        assert process.wait_ready(base, "Qwen4-35B-A3B", 2) is True
    finally:
        server.shutdown()


def test_stop_returns_false_when_absent():
    assert process.stop("demo") is False


def test_stop_force_sends_sigkill(monkeypatch):
    import signal

    calls = []
    monkeypatch.setattr(process, "read_pid", lambda name: 4242)
    monkeypatch.setattr(process, "is_alive", lambda pid: True)
    monkeypatch.setattr(process.os, "kill", lambda pid, sig: calls.append(sig))
    monkeypatch.setattr(process, "clear_pid", lambda name: None)
    assert process.stop("demo", force=True) is True
    assert calls == [signal.SIGKILL]


def test_stop_refuses_reused_pid(monkeypatch):
    calls = []
    monkeypatch.setattr(process, "read_pid", lambda name: 4242)
    monkeypatch.setattr(process, "is_alive", lambda pid: True)
    monkeypatch.setattr(process, "read_info",
                        lambda name: {"model_path": "/models/demo"})
    monkeypatch.setattr(process, "_cmdline", lambda pid: ["/usr/bin/python", "unrelated"])
    monkeypatch.setattr(process.os, "kill", lambda pid, sig: calls.append(sig))
    monkeypatch.setattr(process, "clear_pid", lambda name: None)
    assert process.stop("demo") is False
    assert calls == []


def test_spawn_writes_log_and_pid(tmp_path):
    log = tmp_path / "logs" / "demo.log"
    pid = process.spawn(["python3", "-c", "print('hi')"], dict(os.environ), log)
    process.write_pid("demo", pid)
    assert log.exists()
    assert process.read_pid("demo") == pid
