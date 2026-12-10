# P1 设计：模型接入层与 CLI 基础

- 日期：2026-12-10
- 状态：待评审
- 范围：仅 P1（模型清单 + 运行时清单 + `list/show/serve/stop/status/doctor`）。P2（自动调优）与 P3（多模型共存）不在本 spec 内。

## 1. 背景

grace-infer 目前是面向 DGX Spark / GB10 的 vLLM + FlashInfer 推理工具链。模型接入方式是"每个模型一个脚本"：

- `scripts/serve_model.sh`：通用 vLLM 启动器（`--model/--backend/--kv-dtype/--config`）
- `scripts/serve_qwen4.sh`：Qwen4-35B-A3B 专属（nightly vLLM、nvfp4 KV、131k 上下文、鉴权）
- `scripts/serve_inkling.py`：Inkling-2-Mini 的 transformers 原生 OpenAI 服务（FastAPI + uvicorn，含 NVFP4/MXFP8 权重加载）

问题：

1. 新增模型要复制/改脚本，参数散落，无法统一查看"有哪些模型、各自需要什么环境"
2. 启动失败的原因（缺 Python.h、vLLM 不含该架构、驱动过低、端口被占）只能靠人工排查，本次部署即逐个踩过
3. 效率相关参数（KV dtype、显存占比、并发、上下文）没有统一位置，无法被工具读写（这是 P2 自动调优的前置条件）

## 2. 目标与非目标

### 目标

1. 新增一个 vLLM 类模型只需新增一份 `models/*.yaml`，不改代码
2. 提供统一 CLI：`list` / `show` / `serve` / `stop` / `status` / `doctor`
3. `doctor` 能诊断环境问题并给出可复制的修复命令
4. 保留代码级扩展点（hook），覆盖 Inkling 与自研模型
5. 现有三个脚本继续可用，行为不回退

### 非目标

- 自动 benchmark 与调优推荐（P2）
- 多模型共存、显存预算调度、统一路由（P3）
- 模型下载、权重转换
- Docker 镜像改造、CI 真机测试、监控告警
- 自动重启 / watchdog

## 3. 概念模型

| 概念 | 说明 |
|---|---|
| 模型清单 | `models/<name>.yaml`，描述一个模型：路径、运行时、服务参数、能力、要求 |
| 运行时清单 | `runtimes/<name>.yaml`，描述一个执行环境：backend、venv、版本、环境变量 |
| 后端 | 把清单翻译成可执行命令的适配器：`vllm` / `transformers` |
| hook | 模型清单可选引用的 Python 模块，用于非标准加载/服务逻辑 |
| 派生值 | 由清单计算得到、不允许手填的量：有效上下文长度、KV 预算估算、显存下限 |
| 不变式 | 跨字段必须同时成立的条件（如并行度整除、批 token 与上下文长度关系） |
| 配置指纹 | 清单内容 + 运行时版本 + 驱动版本 + 权重标识的哈希，用于缓存探测结果与标记基线 |
| 覆盖优先级 | CLI 参数 > 模型清单 > 内置默认值 |

一个模型清单引用一个运行时清单；一个运行时可被多个模型复用。

## 4. 目录结构

```
grace_infer/
  __init__.py
  registry.py          # 加载 + 校验 models/*.yaml、runtimes/*.yaml
  schema.py            # 字段定义与校验错误类型
  derive.py            # 派生值计算 + 跨字段不变式
  fingerprint.py       # 配置指纹（缓存键 / 基线标识）
  backends/
    __init__.py
    vllm.py            # 清单 → vllm serve argv
    transformers.py    # 校验 hook + 默认就绪判定
  hooks/
    __init__.py
    inkling.py         # Inkling 专用命令构建与就绪检查
  process.py           # PID/日志、启动、就绪轮询、停止
  doctor.py            # 环境检查项
  cli.py               # argparse 入口
models/
  qwen4-35b-a3b.yaml
  inkling-2-mini.yaml
runtimes/
  vllm-0.34.yaml
  vllm-nightly.yaml
  transformers.yaml
pyproject.toml         # 打包 + console_scripts: grace-infer
docs/model-registry.md # 使用说明
```

状态目录（`${GRACE_INFER_HOME:-~/.grace-infer}`）除 `run/`、`logs/` 外，预留 `doctor/<fingerprint>.json`（探测结果缓存）与 `bench/`（P2 落盘位置，P1 只定义路径不实现采集）。

打包形式：`pyproject.toml` + `console_scripts` 入口 `grace-infer = grace_infer.cli:main`。唯一第三方依赖：PyYAML。

## 5. 模型清单（`models/*.yaml`）

### 5.1 字段

| 字段 | 必填 | 类型 | 说明 |
|---|---|---|---|
| `name` | 是 | str | 唯一标识，kebab-case，与文件名一致 |
| `path` | 是 | str | 权重目录绝对路径 |
| `runtime` | 是 | str | 引用 `runtimes/<name>.yaml` |
| `served_name` | 否 | str | 对外模型名，默认等于 `name` |
| `capabilities` | 否 | list | 取值 `text` / `image` / `video` / `tools` / `reasoning` / `embedding`，默认 `[text]` |
| `weight_dtype` | 否 | str | 权重精度声明（`fp8` / `nvfp4` / `mxfp8` / `bf16` / `auto`）；与 KV 精度解耦，doctor 与权重 config 交叉校验 |
| `serve` | 否 | dict | 服务参数，见 5.2 |
| `requires` | 否 | dict | 环境要求，见 5.3 |
| `hook` | 否 | str | 引用 `grace_infer/hooks/<name>.py`，存在时优先于 backend 默认命令构建 |
| `notes` | 否 | str | 人类可读备注 |

### 5.2 `serve` 字段（vLLM 后端）

| key | 类型 | 映射 flag |
|---|---|---|
| `language_model_only` | bool | `--language-model-only` |
| `trust_remote_code` | bool（默认 true） | `--trust-remote-code` |
| `tensor_parallel_size` | int（默认 1） | `--tensor-parallel-size` |
| `max_model_len` | int | `--max-model-len` |
| `max_num_seqs` | int | `--max-num-seqs` |
| `max_num_batched_tokens` | int | `--max-num-batched-tokens` |
| `gpu_memory_utilization` | float | `--gpu-memory-utilization` |
| `kv_cache_dtype` | str | `--kv-cache-dtype` |
| `enable_prefix_caching` | bool | `--enable-prefix-caching` |
| `attention_backend` | str | `--attention-backend`（`FLASHINFER` / `TRITON_ATTN` / `FLASH_ATTN`） |
| `enable_auto_tool_choice` | bool | `--enable-auto-tool-choice` |
| `tool_call_parser` | str | `--tool-call-parser` |
| `reasoning_parser` | str | `--reasoning-parser` |
| `extra_args` | list[str] | 原样追加（逃生舱） |

`host` / `port` / `api_key` **不放模型清单**（同一模型可能被不同端口/鉴权启动），由 CLI 或环境变量提供。

布尔值为 `true` 时只追加 flag，不带值；`false` 或缺省时不追加。

### 5.3 `requires` 字段

| key | 类型 | 说明 |
|---|---|---|
| `driver_min` | str | 最低驱动版本，如 `"580"`；`doctor` 比较 |
| `vllm_arch` | str | 需要 vLLM 支持的架构名，如 `Qwen4MoeForConditionalGeneration`；`doctor` 校验 |
| `min_mem_gb` | float | 预估最小可用内存 |
| `min_disk_gb` | float | 预估最小可用磁盘 |
| `flashinfer_patch` | bool | 是否要求 FlashInfer 多模态补丁已应用 |

### 5.4 校验规则

**单字段校验**

1. `name` 唯一、kebab-case、与文件名一致
2. `runtime` 必须能在 `runtimes/` 中找到
3. `kv_cache_dtype` ∈ {`auto`, `fp8`, `fp8_e4m3`, `fp8_e5m2`, `nvfp4`}
4. `gpu_memory_utilization` ∈ (0, 1]
5. `max_model_len` / `max_num_seqs` / `max_num_batched_tokens` 为正整数
6. **未知字段报错**（避免拼写错误静默失效），并给出最相近的合法字段名
7. 校验错误必须指出文件路径与字段路径，例如 `models/qwen4.yaml: serve.kv_cache_dtype: 'nvfp' 不是合法取值，可选 [...]`

**跨字段不变式**（任一不成立即 FAIL，报错必须包含"为什么错 + 怎么改"）

1. `capabilities` 含 `image` 或 `video` 时，`serve.language_model_only` 必须为 `false`
2. `serve.kv_cache_dtype` 声明非 `auto` 时，`runtime.backend` 必须是 `vllm`
3. `serve.max_num_batched_tokens < serve.max_model_len` 时，必须确认分块 prefill 生效（vLLM V1 默认开启；若被显式关闭则 FAIL，否则长序列会被静默截断）
4. `tensor_parallel_size` 必须整除权重 `config.json` 的 `num_attention_heads` 与 `num_key_value_heads`；字段缺失时降级为 WARN
5. `tensor_parallel_size` 不得超过可见 GPU 数，且必须整除可见 GPU 数
6. `requires.vllm_arch` 存在时，`runtime.backend` 必须是 `vllm`
7. 声明 `hook` 时，`runtime.backend` 为 `transformers` 才允许缺省命令构建；`vllm` 后端使用 hook 需显式说明（`notes`）

**派生值**（由清单计算，不接受手填）

| 派生值 | 计算方式 | 用途 |
|---|---|---|
| 有效上下文长度 | `max_model_len` + 调度开销余量 | doctor 内存估算、报错提示 |
| KV 预算估算 | 由 `gpu_memory_utilization` × 可用内存 − 权重占用 | doctor 第 8 项、P2 调优初值 |
| 显存下限 | `requires.min_mem_gb`，缺省时 = 权重大小 × 1.3 | doctor 第 8 项 |

**校验时机**：`list` 只做结构校验（单字段 + 不变式，不要求路径存在）；`serve` / `doctor` 在**加载权重之前**完成全部校验，避免"起服务 5 分钟后才报错"。

### 5.5 示例

```yaml
# models/qwen4-35b-a3b.yaml
name: qwen4-35b-a3b
path: /home/linxu/Models/Qwen4-35B-A3B-FP8
served_name: Qwen4-35B-A3B
runtime: vllm-nightly
capabilities: [text, tools, reasoning]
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
served_name: Inkling-2-Mini
runtime: transformers
capabilities: [text]
hook: inkling
notes: transformers 原生服务（FastAPI + uvicorn），不走 vLLM；含 NVFP4/MXFP8 权重加载。
```

## 6. 运行时清单（`runtimes/*.yaml`）

| 字段 | 必填 | 类型 | 说明 |
|---|---|---|---|
| `name` | 是 | str | 唯一标识，与文件名一致 |
| `backend` | 是 | str | `vllm` 或 `transformers` |
| `venv` | 是 | str | 虚拟环境绝对路径 |
| `version` | 否 | str | 期望版本（`doctor` 比对，不一致给 WARN） |
| `env` | 否 | dict | 启动时注入的环境变量 |
| `ready_timeout_s` | 否 | int | 就绪等待上限，默认 1800 |
| `notes` | 否 | str | 备注 |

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
# runtimes/vllm-0.34.yaml
name: vllm-0.34
backend: vllm
venv: /home/linxu/llm_infer
version: 0.34.0
notes: 现有环境，含 FlashInfer 0.7.5 patch
```

## 7. 后端与命令生成

### 7.1 vLLM 后端

生成 argv 顺序固定（便于 diff 与 golden 测试）：

```
<venv>/bin/vllm serve <path>
  --served-model-name <served_name>
  [--trust-remote-code]
  [--language-model-only]
  --tensor-parallel-size <n>
  --max-model-len <n>
  --max-num-seqs <n>
  --max-num-batched-tokens <n>
  --gpu-memory-utilization <f>
  [--kv-cache-dtype <dt>]
  [--enable-prefix-caching]
  [--attention-backend <b>]
  [--enable-auto-tool-choice] [--tool-call-parser <p>] [--reasoning-parser <p>]
  --host <h> --port <p>
  [--api-key <k>]
  [extra_args...]
```

内置默认值（仅当清单与 CLI 都未给）：`host=0.0.0.0`、`port=8000`、`tensor_parallel_size=1`、`trust_remote_code=true`。

### 7.2 transformers 后端

P1 不提供内置的 transformers 服务实现：`backend: transformers` 的模型**必须**声明 `hook`，由 hook 的 `build_command` 给出完整 argv（见 7.3）。后端本身只负责：校验 hook 存在、提供默认 `ready_check`、在 `doctor` 中按 transformers 检查集检查（可执行文件、依赖、权重）。

### 7.3 hook 接口

```python
# grace_infer/hooks/inkling.py
def build_command(model, runtime, overrides) -> list[str]:
    """返回完整 argv；overrides 含 host/port/api_key 等 CLI 覆盖项。"""

def ready_check(base_url: str, timeout_s: int) -> bool:
    """可选；缺省使用内置的 GET {base_url}/v1/models 判定。"""
```

模型清单写 `hook: inkling` 时，命令构建与就绪判定都走该模块；`backend` 仍用于决定默认实现与 `doctor` 的检查集。

### 7.4 覆盖优先级

CLI 参数 > 模型清单 `serve` > 内置默认值。`--dry-run` 打印最终 argv 与环境变量，供人工复核。

## 8. CLI 命令面

| 命令 | 用途 | 关键参数 |
|---|---|---|
| `grace-infer list` | 列出模型、运行时、能力、路径是否存在 | `--json` |
| `grace-infer show <name>` | 展示解析后的清单 + 将生成的命令 | `--json` |
| `grace-infer serve <name>` | 启动服务 | `--host --port --kv-dtype --gpu-mem --max-len --max-seqs --api-key --detach --dry-run --skip-doctor --log` |
| `grace-infer stop <name\|all>` | 停止服务 | `--force` |
| `grace-infer status` | 列出运行中的服务（name/pid/port/端点/就绪） | `--json` |
| `grace-infer doctor [name]` | 环境诊断 | `--json` |
| `grace-infer version` | 版本 | — |

`serve` 行为：

1. 校验清单；2. 运行 `doctor` 阻断项（含端口占用，可用 `--skip-doctor` 跳过）；3. 构建 argv 与 env；4. `--dry-run` 则打印并退出；
5. 前台启动（默认）或 `--detach` 后台；6. 轮询就绪（`GET {base}/v1/models` 返回 200 且含 `served_name`），最长 `ready_timeout_s`；7. 打印端点与鉴权提示。

API key 来源优先级：`--api-key` > 环境变量 `GRACE_INFER_API_KEY`；两者都无则不启用鉴权，并在输出中明确提示"无鉴权"。

## 9. 进程与状态管理

- 状态目录：`${GRACE_INFER_HOME:-~/.grace-infer}`，含 `run/<name>.pid`、`logs/<name>.log`
- `stop`：SIGTERM → 等待 30 s → SIGKILL；清理 pid 文件
- `status`：读 pid 文件 + 校验进程存活 + 探测端点；状态定义：`running`（进程存活且端点返回 200）、`starting`（进程存活但端点未就绪）、`stale`（pid 文件存在但进程已不存在）
- 不做自动重启、不做 watchdog（P1 范围外）
- 端口：默认 8000；同一模型重复启动必须显式 `--port`。P3 将改为"base 端口 + 实例序号"确定性派生，以规避 TIME_WAIT 复用与端口冲突

## 10. doctor 检查项

| # | 检查项 | 方法 | 级别 |
|---|---|---|---|
| 1 | 运行时可执行 | `venv/bin/vllm` 或 `venv/bin/python` 存在且可执行 | FAIL |
| 2 | vLLM 版本 | `<venv>/bin/vllm --version` 与 `version` 比对 | WARN |
| 3 | 架构支持 | `<venv>/bin/python -c "from vllm.model_executor.models.registry import ModelRegistry; import sys; sys.exit(0 if '<arch>' in ModelRegistry.get_supported_archs() else 1)"` | FAIL |
| 4 | 驱动版本 | `nvidia-smi --query-gpu=driver_version` ≥ `requires.driver_min` | FAIL/WARN |
| 5 | Python 头文件 | `env.CPATH` 中每个路径下存在 `Python.h` | FAIL |
| 6 | FlashInfer 补丁 | `python scripts/apply_patch.py --check`（仅当 `requires.flashinfer_patch`） | FAIL |
| 7 | 权重完整性 | 目录存在；`model.safetensors.index.json` 中所有分片存在且大小一致 | FAIL |
| 8 | 内存是否装得下 | 估计值 = `requires.min_mem_gb`（缺省则用 权重总大小 × 1.3）vs `free -g` 的 available；已有服务在运行时降级为 WARN | FAIL/WARN |
| 9 | 端口占用 | `ss -ltn` 检查目标端口 | FAIL |
| 10 | 内存/磁盘余量 | `free -g`、`df -h` 对比 `requires.min_mem_gb` / `min_disk_gb` | WARN |
| 11 | GPU 可见性 | `nvidia-smi` 可用且 GPU 数 ≥ `tensor_parallel_size` | FAIL |
| 12 | 同名服务已运行 | pid 文件存在且进程存活 | WARN |
| 13 | 可见/物理设备数 | `nvidia-smi -L` 与 `CUDA_VISIBLE_DEVICES` 解析；可见数 ≥ 且整除 `tensor_parallel_size` | FAIL |
| 14 | 注意力头整除 | 读权重 `config.json` 的 `num_attention_heads` / `num_key_value_heads` 是否被 `tensor_parallel_size` 整除 | FAIL/WARN |
| 15 | 平台库能力 | 不只比版本号：`<venv>/bin/python -c "import torch; assert torch.cuda.is_available()"` + 关键符号可导入（如 `flashinfer` 入口）；失败时提示"驱动/运行时不支持"而非仅版本不符 | FAIL |
| 16 | 硬件拓扑 | 记录 NUMA 归属与设备拓扑（`nvidia-smi topo -m`、`numactl -H`）；仅输出信息，不阻断 | INFO |
| 17 | 分块 prefill 生效 | 当 `max_num_batched_tokens < max_model_len` 时确认分块 prefill 未被关闭 | FAIL |

每项输出：`PASS` / `WARN` / `FAIL` / `INFO` + 一句说明 + 失败时给可复制的修复命令。`--json` 输出结构化结果。存在任一 FAIL 时退出码为 3。

探测结果按**配置指纹**缓存到 `~/.grace-infer/doctor/<fingerprint>.json`（指纹 = 清单内容 + 运行时版本 + 驱动版本 + 权重目录标识；TTL 60 s；原子写）。指纹同时作为 P2 基准结果的标识，保证跨环境不误比。`--no-cache` 强制重测。

## 11. 错误处理与退出码

| 退出码 | 含义 |
|---|---|
| 0 | 成功 |
| 1 | 未预期错误 |
| 2 | 用法错误或清单校验失败 |
| 3 | `doctor` 发现阻断项 |
| 4 | 服务启动失败或就绪超时 |
| 5 | 目标不存在（模型 / 运行时） |

子进程启动失败时打印日志尾部（最后 40 行）与退出码，不吞掉原始错误。

## 12. 迁移与兼容

- `scripts/serve_model.sh`、`scripts/serve_qwen4.sh`、`scripts/serve_inkling.py` 保留为薄封装，转调 `grace-infer`
- 封装脚本参数映射：`--kv-dtype` / `--max-len` / `--gpu-mem` / `--port` / `--api-key` 同名透传
- `serve_qwen4.sh` 现有的 CPATH 检查与"无鉴权"提示改由 `serve` 启动前的 doctor 阻断项检查与 `serve` 输出承担（见 §8），脚本不再重复实现
- 初始清单：`qwen4-35b-a3b`（当前已验证配置）、`inkling-2-mini`（从 `serve_inkling.py` 参数迁移）
- `scripts/config.example.yaml` 与 `serve_model.sh --config` 的关系：P1 不迁移该配置格式，保留原脚本可用；后续再决定是否统一
- `benchmark/bench_long_context.py` 不动（P2 处理）
- 新增 `docs/model-registry.md`：清单字段说明 + 新增模型步骤

## 13. 测试策略

- 单元测试（pytest，纯 CPU，可进 CI）：
  - schema 校验：合法样例通过；每条校验规则各有一个非法样例
  - 命令生成 golden：`models/qwen4-35b-a3b.yaml` → 期望 argv 快照；CLI 覆盖优先级
  - hook 加载与 `build_command` 返回值
  - `doctor` 各检查项：用临时目录 + monkeypatch 伪造环境（缺 Python.h、架构不支持、端口占用、权重缺分片、可见设备数不足、头数不整除）
  - 跨字段不变式：每条不变式各一个反例
  - 派生值与配置指纹：给定清单 → 期望的估算值与指纹稳定性（内容不变则指纹不变）
- 集成 smoke（手动，不进 CI）：
  - `grace-infer serve qwen4-35b-a3b --dry-run` 与现有 `serve_qwen4.sh` 生成的参数集合比对
  - 真机起一次服务 → `status` → `stop`
- 不做真机 CI、不做长时压测

## 14. 验收标准

1. 新增一个 vLLM 类模型只需新增一份 `models/*.yaml`，不改任何代码即可 `serve`
2. `grace-infer serve qwen4-35b-a3b --dry-run` 生成的参数集合与当前 `serve_qwen4.sh` 一致
3. `grace-infer doctor qwen4-35b-a3b` 能识别并给出修复命令：缺 Python.h、vLLM 不含该架构、驱动低于要求、端口被占、权重分片缺失
4. Inkling 通过 hook 路径可 `serve`，行为与 `serve_inkling.py` 一致
5. 现有三个脚本仍可用且行为不变
6. `list` / `show` / `status` 人类可读，`--json` 可用
7. 单元测试覆盖 schema 校验、命令生成、doctor 三类逻辑
8. 跨字段不变式能在**加载权重之前**拦下错误配置（如批 token 与上下文长度冲突、并行度不整除、声明多模态却开 `language_model_only`），且报错含原因与修复动作
9. `doctor` 结果按指纹缓存：清单与环境不变时二次运行不重复探测

## 15. 风险与未决问题

| 项 | 说明 | 处理 |
|---|---|---|
| Inkling 的 Python 环境 | `serve_inkling.py` 直接用 `sys.executable` 并在缺依赖时自动 `pip install` | 需确认用哪个 venv、是否允许自动装依赖；P1 先按现有行为封装，不改语义 |
| VLM 可用性 | 驱动 580 < R595+，视觉编码器可能无法启动 | `doctor` 只做检查与提示；VLM 清单先作为待验证项，不承诺可运行 |
| PyYAML 依赖 | 目标环境可能没有 PyYAML | `pyproject` 声明依赖；`doctor` 检测并提示安装 |
| 状态目录位置 | `~/.grace-infer` vs 仓库内 | 采用 `~/.grace-infer`，可用 `GRACE_INFER_HOME` 覆盖 |
| 配置格式并存 | 已有 `scripts/config.example.yaml` 与新清单并存 | P1 不迁移旧格式，文档说明两者关系 |
| 密钥安全 | 清单可能被提交到仓库 | 清单中禁止出现 key；key 只走 CLI 或 `GRACE_INFER_API_KEY` |
| `attention_backend` flag | flag 名称随 vLLM 版本变化（0.34 与 nightly 可能不同） | 实现时按 runtime 校验；未验证前不纳入 golden 测试，必要时先只支持 vllm-0.34 |
| 头数整除校验依赖 `config.json` | 不同架构字段名可能不同（`num_key_value_heads` 可能缺失或改名） | 字段缺失时降级为 WARN，不阻断；报错提示实际读到的字段名 |
| 指纹缓存失效 | 指纹未覆盖的环境变化（如其他进程占用显存）会导致误判 | 指纹包含可用显存与驱动版本；提供 `--no-cache`，且 `serve` 启动前始终重跑阻断项 |
| 拓扑信息价值 | GB10 为统一内存单卡，NUMA/拓扑收益有限 | P1 仅记录为 INFO，不做绑定策略 |
