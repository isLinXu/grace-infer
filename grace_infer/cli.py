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
    results = doctor.run_checks(model, runtime, 8000, use_cache=not args.no_cache)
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
