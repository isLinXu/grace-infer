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

    grace-infer list [--json]
    grace-infer show <name> [--json]
    grace-infer serve <name> [--host 0.0.0.0] [--port 8001] [--kv-dtype nvfp4] \
        [--gpu-mem 0.7] [--max-len 131072] [--max-seqs 32] \
        [--max-batched-tokens 4096] [--api-key sk-...] [--detach] [--log PATH] \
        [--dry-run] [--skip-doctor]
    grace-infer status [--json]
    grace-infer stop <name|all> [--force]
    grace-infer doctor <name> [--port 8000] [--no-cache] [--json]
    grace-infer version

API key 也可用环境变量 `GRACE_INFER_API_KEY` 提供；不要把 key 写进清单。

前台 `serve`（默认）会等待服务进程退出并转发 Ctrl-C；`--detach` 后台运行，
日志写入 `${GRACE_INFER_HOME:-~/.grace-infer}/logs/<name>.log`（可用 `--log` 覆盖）。
`status` 会探测状态文件中记录的端点：`running` / `starting` / `stale` / `absent`。
PID 状态同时记录模型路径，若 PID 已被系统复用，`stop` 不会误杀无关进程。

## 旧脚本兼容

`scripts/serve_qwen4.sh` 是 `grace-infer serve qwen4-35b-a3b` 的薄封装，
原有环境变量 `API_KEY` / `HOST` / `PORT` / `MAX_MODEL_LEN` / `MAX_NUM_SEQS` /
`MAX_NUM_BATCHED_TOKENS` / `GPU_MEM_UTIL` / `KV_DTYPE` 仍然有效，命令行参数优先级更高。
`scripts/serve_model.sh` 在未指定 `--model` / `--config` 时委托给 CLI；
指定时沿用原有逻辑。`scripts/serve_inkling.py` 逻辑不变，可直接调试，
也可用 `grace-infer serve inkling-2-mini` 启动。

## 退出码

0 成功 / 1 未预期错误 / 2 用法或清单校验失败 / 3 doctor 有 FAIL / 4 启动失败或就绪超时 / 5 目标不存在
