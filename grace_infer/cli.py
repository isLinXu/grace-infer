from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys

from . import backends, derive, doctor, process
from .backends import transformers as tf_backend
from .backends import vllm as vllm_backend
from .registry import NotFoundError, get_model, load_models, load_runtimes, resolve_runtime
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
        "max_num_batched_tokens": getattr(args, "max_batched_tokens", None),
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
    serve.add_argument("--max-batched-tokens", type=int)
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
    doc.add_argument("--port", type=int, default=8000)

    sub.add_parser("version")
    return parser


def _cmd_list(args) -> int:
    models = load_models()
    runtimes = load_runtimes()
    rows = []
    for m in models.values():
        if m.runtime not in runtimes:
            raise ValidationError(
                f"{m.source}.runtime", f"引用的运行时 {m.runtime!r} 不存在",
                f"可用：{sorted(runtimes)}")
        # list 做结构校验（含跨字段不变式），但不要求权重路径存在。
        for violation in derive.check_invariants(m, runtimes[m.runtime]):
            if violation.level == "FAIL":
                raise ValidationError(f"{m.source}.invariants", violation.message,
                                      violation.fix)
        rows.append({"name": m.name, "runtime": m.runtime, "served_name": m.served_name,
                     "capabilities": m.capabilities, "path_exists": os.path.isdir(m.path)})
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
        overrides["api_key"] = os.environ.get("GRACE_INFER_API_KEY")
    backend = _backend(runtime)
    argv = backend.build_argv(model, runtime, overrides)
    env = vllm_backend.build_env(runtime)
    if args.dry_run:
        print(shlex.join(argv))
        if runtime.env:
            print("# runtime env: " + shlex.join(f"{k}={v}" for k, v in runtime.env.items()))
        return EXIT_OK
    existing_pid = process.read_pid(model.name)
    if (args.port is None and process.is_alive(existing_pid)
            and process.belongs_to_model(existing_pid, model.name)):
        print(f"模型 {model.name} 已有运行中的实例；如需再起一个，请显式指定 --port",
              file=sys.stderr)
        return EXIT_USAGE
    if not args.skip_doctor:
        results = doctor.run_checks(model, runtime, overrides["port"], use_cache=False,
                                    api_key=overrides["api_key"])
        failures = [r for r in results if r.level == "FAIL"]
        if failures:
            for item in failures:
                print(f"FAIL {item.name}: {item.message}\n     修复：{item.fix}")
            return EXIT_DOCTOR
    base_url = f"http://127.0.0.1:{overrides['port']}/v1"
    host = "127.0.0.1" if overrides["host"] in ("0.0.0.0", "::") else overrides["host"]
    process.write_info(model.name, port=overrides["port"], host=host,
                       served_name=model.served_name, model_path=model.path,
                       auth=bool(overrides["api_key"]))
    if args.detach:
        log_file = process.log_path(model.name)
        if args.log:
            log_file = os.path.abspath(args.log)
        try:
            pid = process.spawn(argv, env, log_file)
        except Exception:
            process.clear_pid(model.name)
            raise
        process.write_pid(model.name, pid)
    else:
        try:
            proc = subprocess.Popen(argv, env=env)
        except Exception:
            process.clear_pid(model.name)
            raise
        pid = proc.pid
        process.write_pid(model.name, pid)
    if not backends.ready_check(model, runtime, base_url, runtime.ready_timeout_s,
                                overrides["api_key"]):
        print("启动失败或就绪超时", file=sys.stderr)
        if args.detach:
            # 保留 pid/info：进程可能仍在加载，交由 status/stop 管理。
            print(f"进程仍在运行（pid {pid}），可用 status 查看或 stop {model.name} 停止",
                  file=sys.stderr)
        else:
            proc.terminate()
            process.clear_pid(model.name)
        return EXIT_SERVE
    print(f"端点：{base_url}  模型：{model.served_name}")
    print("鉴权：" + ("Bearer API Key" if overrides["api_key"] else "无（未设置 --api-key 或 GRACE_INFER_API_KEY）"))
    if args.detach:
        return EXIT_OK
    # 前台模式与旧脚本一致：等待子进程退出；Ctrl-C 时转发 SIGINT。
    try:
        return proc.wait()
    except KeyboardInterrupt:
        proc.send_signal(signal.SIGINT)
        try:
            return proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            return EXIT_SERVE
    finally:
        process.clear_pid(model.name)


def _cmd_stop(args) -> int:
    if args.name == "all":
        for name in [p.stem for p in (process.state_dir() / "run").glob("*.pid")]:
            process.stop(name, force=args.force)
        return EXIT_OK
    return EXIT_OK if process.stop(args.name, force=args.force) else EXIT_NOT_FOUND


def _cmd_status(args) -> int:
    rows = []
    api_key = os.environ.get("GRACE_INFER_API_KEY")
    for pid_file in sorted((process.state_dir() / "run").glob("*.pid")):
        name = pid_file.stem
        info = process.read_info(name)
        port = info.get("port")
        host = info.get("host", "127.0.0.1")
        base_url = f"http://{host}:{port}/v1" if port else None
        served_name = info.get("served_name")
        state = process.status_of(name, base_url, served_name, api_key)
        rows.append({"name": name, "pid": process.read_pid(name), "state": state,
                     "port": port, "endpoint": base_url})
    if args.json:
        print(json.dumps(rows, ensure_ascii=False))
    else:
        for row in rows:
            endpoint = row["endpoint"] or "-"
            print(f"{row['name']:24} pid={str(row['pid']):<8} {row['state']:9} {endpoint}")
    return EXIT_OK


def _cmd_doctor(args) -> int:
    if not args.name:
        print("请指定模型名；全量环境检查将在后续版本提供")
        return EXIT_USAGE
    model = get_model(args.name)
    runtime = resolve_runtime(model)
    results = doctor.run_checks(model, runtime, args.port, use_cache=not args.no_cache)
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
