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
