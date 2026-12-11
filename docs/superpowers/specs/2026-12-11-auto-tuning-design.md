# P2 自动调优设计

- 日期：2026-12-11
- 状态：待评审
- 范围：单模型、单 GPU、维护窗口内的服务级基准与参数搜索；结果显式应用。P3 的多模型共存、显存预算调度与统一路由不在本 spec 内。

## 1. 背景与目标

P1 已将模型启动参数收敛到 YAML 清单，并提供配置指纹、进程状态、doctor 与统一 CLI。当前参数主要来自单次部署经验：`kv_cache_dtype=nvfp4`、`gpu_memory_utilization=0.70`、`max_num_seqs=32`、`max_num_batched_tokens=4096`。这些值在当时的内存限制下可用，但尚不知道它们对单流交互、并发吞吐和长上下文是否分别最优。

现有 `/tmp` 压测脚本和 `benchmark/bench_long_context.py` 能产生局部数据，但存在四个问题：

1. 负载、输出长度、统计口径和随机种子不统一，结果难以横向比较。
2. 结果未与模型权重、运行时、驱动和完整候选配置绑定，跨环境容易误比。
3. 每组参数需要人工停服、起服、记录和清理，失败后可能残留 EngineCore。
4. 推荐参数没有受控的清单应用流程，容易误改其他字段或在未经确认时上线。

P2 的目标是：

1. 用统一的 OpenAI 兼容 HTTP 负载测量 TTFT、逐请求 decode 速度、聚合吞吐、尾延迟和错误率。
2. 在维护窗口内分阶段测试少量候选，为 `interactive`、`throughput`、`long-context` 三类场景分别给出推荐。
3. 保存可追溯、可比较、脱敏的结果，并能生成 Markdown 报告。
4. 只有用户显式确认后，才把指定场景的推荐参数写回模型清单；不自动重启服务。

### 非目标

- 不评测模型精度、工具调用成功率或推理正确性。
- 不自动停止或接管正在运行的生产/演示实例，不自动恢复公网隧道。
- 不搜索模型架构、权重精度、量化方案、投机解码和 MTP 配置。
- 不做多模型并发、GPU 分区、统一路由或自动资源调度。
- 不引入数据库、Web UI、后台 daemon 或常驻采集 agent。
- 不替换或删除 `benchmark/bench_long_context.py`；旧脚本保持原样可用。

## 2. 关键决策与术语

| 术语 | 含义 |
|---|---|
| 场景（scenario） | 一组固定并发、prompt 长度、输出长度与请求数的负载 |
| 套件（suite） | `smoke` 或 `all`；`all` 包含三个场景 |
| 候选（candidate） | 在基线模型清单上叠加一组 `serve` 覆盖参数得到的完整测试配置 |
| 基线（baseline） | 当前清单中的 `serve` 参数；四个可调键未显式出现时值为 `null`，不猜测 vLLM 默认值；必须实际测量 |
| 配置指纹 | 复用 P1 `fingerprint()`，覆盖模型清单、运行时、驱动和权重路径标识 |
| 环境指纹 | 权重元数据、驱动、runtime 版本与“可调四键之外的清单作用域指纹”的集合；用于判断结果能否应用。四键自身变化不使作用域指纹失效 |
| 可调四键 | `kv_cache_dtype`、`gpu_memory_utilization`、`max_num_seqs`、`max_num_batched_tokens` |
| 进程组 | 候选 vLLM 主进程及其 EngineCore/Worker 子进程；由独立 session 管理 |
| 有效轮次 | 一组并发请求全部成功、usage 完整且未超时，才计入统计 |
| 噪声阈值 | 相对基线至少提升 5% 才标记为“建议采用”，否则为“与基线相当” |

覆盖优先级沿用 P1：**CLI 显式参数 > 候选覆盖 > 模型清单 `serve` > 内置默认值**。P2 的候选值通过内存中的覆盖层注入，不修改 YAML。

## 3. 总体架构

```text
CLI (bench / tune / apply)
  │
  ├── benchmark.py     负载生成、SSE 解析、请求与轮次统计
  ├── tuning.py        候选计划、预检、起停、分阶段搜索、排名
  ├── results.py       环境元数据、指纹、JSON/Markdown、原子写入
  └── manifest_patch.py apply 白名单、diff、备份、校验与回滚
```

复用 P1 的 `registry`、`schema`、`derive`、`fingerprint`、`backends.vllm`、`process` 和 `doctor`。不复制参数生成逻辑。

### 3.1 模块职责

| 文件 | 职责 | 不负责 |
|---|---|---|
| `grace_infer/benchmark.py` | 确定性 prompt、HTTP/SSE 客户端、并发执行、指标计算 | 启动/停止服务、读写清单 |
| `grace_infer/tuning.py` | 候选网格、预检、候选生命周期、搜索编排、场景排名 | 修改 YAML、渲染 CLI 输出 |
| `grace_infer/results.py` | 结果 schema、环境采集、脱敏、JSON/Markdown、`latest` 指针 | 执行请求 |
| `grace_infer/manifest_patch.py` | 白名单合并、文本 diff、备份、原子写、写后校验与回滚 | 决定推荐候选 |
| `grace_infer/cli.py` | 参数解析、人类可读输出、退出码 | 实现测量或进程细节 |
| `grace_infer/process.py` | 增加进程组终止与等待原语 | 搜索策略 |

结果与状态目录：

```text
${GRACE_INFER_HOME:-~/.grace-infer}/
  bench/<environment_key>/<timestamp>-<run_id>.json
  bench/<environment_key>/<timestamp>-<run_id>.md
  bench/<model>/latest.json
  tune/<run_id>/candidate-<index>.log
  tune/<model>.lock
```

日志按候选单独保存。结果 JSON 只记录日志中分类后的首因摘要和日志路径，不复制完整日志，也不记录 prompt、Authorization、API key 或环境变量全量值。

## 4. 命令面与退出码

### 4.1 `grace-infer bench`

对已经运行的 OpenAI 兼容服务执行基准，不启动、不停止进程，不要求目标模型由 CLI 管理。

```bash
grace-infer bench qwen4-35b-a3b \
  --base-url http://127.0.0.1:8000/v1 \
  --suite all --runs 2 \
  --api-key-env QWEN4_API_KEY \
  --output /tmp/qwen4-baseline.json
```

- `--base-url` 缺省为 `http://127.0.0.1:<按状态文件或 8000>/v1`。
- API key 只从 `--api-key-env` 指定的环境变量读取，默认依次尝试 `GRACE_INFER_API_KEY`、`QWEN4_API_KEY`；不提供命令行明文 key 参数。
- `--suite smoke|all`，默认 `all`。
- `--runs` 为每个场景的**正式**轮数，默认 2；每轮前执行一次不计入结果的 warmup。
- `--timeout-s` 覆盖单请求超时，默认 1800 秒。
- `--output` 可选；未指定时写入 results 默认目录。独立 `bench` 结果的 `kind` 为 `live`，不产生候选排名，也不能直接作为 `tune apply` 的推荐依据。
- 基准前调用 `/v1/models` 校验 served model；返回 401/403 时给出明确鉴权错误。

### 4.2 `grace-infer tune`

```bash
# 只打印候选、预计阶段与预检结果，不启动进程
grace-infer tune qwen4-35b-a3b --dry-run

# 真正执行；必须显式 --execute
grace-infer tune qwen4-35b-a3b --execute --suite all --runs 2

# 只跑基线和一个最小候选，用于验证真机链路
grace-infer tune qwen4-35b-a3b --execute --suite smoke --max-candidates 2
```

- 默认 `--dry-run`。`--execute` 与 `--dry-run` 互斥。dry-run 只做静态校验和只读环境探测，始终打印完整候选计划；GPU 非空闲等执行期阻断以警告展示，不因此隐藏计划。execute 才强制预检。
- `--max-candidates N` 用于调试，表示**整个运行最多实际启动 N 个候选进程**（baseline 计 1，复用测量的重复候选不计）；达到 N 后不再启动，报告标注“搜索被截断”。N 必须 ≥ 1。
- 默认拒绝任何 GPU 计算进程。`--allow-other-gpu-procs` 只允许在目标模型已停止时绕过**其他**进程的占用阻断；该次结果标记 `gpu_contended=true`，所有推荐降为 `provisional`，报告必须显示占用 PID。它不能用于允许第二个目标模型实例。
- `--allow-unmanaged-target` 只用于确认 8000/状态端点上的未知进程**不是**目标模型且不会占用目标 GPU；它不能绕过 GPU compute-apps 检查。
- `--ready-timeout-s N` 覆盖单候选就绪超时，最小 60 秒；未指定时沿用 `runtime.ready_timeout_s`。
- `--candidates PATH` 可选，使用用户自定义候选 YAML 替代默认网格；格式见 §6.3。P2 不做贝叶斯优化或随机搜索。

### 4.3 `grace-infer apply`

```bash
grace-infer apply latest --model qwen4-35b-a3b --scenario throughput
grace-infer apply ~/.grace-infer/bench/<environment_key>/<run>.json \
  --scenario interactive --yes
```

- 结果路径模式从 JSON 的 `model.name` 确定模型；`latest` 模式必须用 `--model` 指定模型，读取 `bench/<model>/latest.json`，避免多个模型共用 `latest` 时产生歧义。
- `--scenario interactive|throughput|long-context|balanced` 必填；`balanced` 只在结果包含有效综合候选时允许，P2 默认不生成该推荐。
- 默认只打印 unified diff 和将要写入的值；`--yes` 才执行。
- `--force` 允许环境/清单作用域不匹配的结果；帮助文本明确说明“跨驱动/运行时/权重或已修改其他清单字段时应用可能无效”。
- `--allow-regressed` 允许应用被标记为 `regressed` 的推荐；它与 `--force` 独立，默认拒绝回退推荐。
- apply 不启动、不停止、不重启服务。

### 4.4 退出码

沿用 P1 并补充语义：

| 码 | 含义 |
|---:|---|
| 0 | 成功；`apply` 仅展示 diff 未写文件也算成功 |
| 1 | 未预期错误、结果写入失败、apply 回滚失败等 |
| 2 | 参数用法错误、清单校验失败、预检失败、GPU 非空闲、重复实例、结果/指纹不匹配且未 `--force` |
| 3 | 保留给 doctor 有 FAIL；tune 不因候选失败使用 3 |
| 4 | 搜索执行完成但没有任何有效候选，或全部基准失败/就绪超时 |
| 5 | 模型、结果文件、`latest` 或指定场景推荐不存在 |
| 130 | 用户中断，当前候选已清理，已完成结果已保存 |

## 5. 固定负载与指标

### 5.1 负载定义

所有 prompt 由固定词表和 `seed = 20261211 + 场景序号×10000 + 轮次×100 + 请求序号` 生成，warmup 使用轮次 99。先按目标 token 数换算词数，再以服务端返回的 `usage.prompt_tokens` 记录真实长度。不同候选使用完全相同的场景、轮次与请求种子；不同正式轮次使用不同 prompt，避免重复命中 prefix cache。不使用上一轮输出作为输入。

| 场景 | 并发数 | 目标 prompt tokens | 最大输出 tokens | 单轮请求数 | 主要用途 |
|---|---:|---:|---:|---:|---|
| `smoke` | 1 | 128 | 16 | 1 | 验证服务、SSE、usage 与清理链路 |
| `interactive` | 1 | 2,048 | 64 | 4 | 单流交互 |
| `throughput` | 8 | 2,048 | 128 | 16 | 连续批处理与聚合吞吐 |
| `long-context` | 1 | 32,768 | 32 | 2 | 长 prompt prefill 与少量 decode |

`all` 包含 `interactive`、`throughput`、`long-context`，不包含 `smoke`。采样参数固定为 `temperature=0`、`top_p=1`、`max_tokens` 如上，并通过 `chat_template_kwargs={"reasoning_effort": "off"}` 尽量关闭思考。若服务端忽略该字段，仍以实际流式正文和 usage 为准，不把 reasoning token 从 completion 统计中剔除；报告必须保存 `reasoning_tokens`（若 usage 提供）。

请求使用 `/v1/chat/completions`、`stream=true`、`stream_options={"include_usage": true}`。HTTP 客户端只使用 Python 标准库；并发由 `ThreadPoolExecutor` 实现。

### 5.2 计时与统计

每个请求记录：

- `ttft_s`：从发出请求到收到第一个非空 `content`、`reasoning` 或 `reasoning_content` 增量。
- `end_to_end_s`：从发出请求到流结束。
- `decode_s`：首个输出增量到最后一个输出增量的时间；没有至少两个输出增量时为 `null`，不计算 decode 速率。
- `prompt_tokens`、`completion_tokens`、`reasoning_tokens`。
- `decode_tokens_per_s`：`(completion_tokens - 1) / decode_s`，仅当 `decode_s > 0`。
- `prompt_tokens_per_s`：`prompt_tokens / ttft_s`，仅用于单请求 prefill 参考；并发场景不把它当作引擎总 prefill 吞吐。
- HTTP 状态、错误类型、是否超时、是否收到 `[DONE]`、usage 是否完整。

每个场景、每个候选聚合：

- TTFT 的 mean、median、p95；端到端延迟的 mean、p95。
- 单请求 decode 速率的 mean、median、p95。
- **聚合输出吞吐** = 该轮所有请求的 `completion_tokens` 之和 ÷ 从本轮第一个请求发出到最后一个请求结束的墙钟时间。
- 聚合 prefill 参考速率 = 所有 `prompt_tokens` 之和 ÷ 同一轮墙钟时间，并明确标注为“含排队与调度开销”，不是纯 prefill kernel 指标。
- 成功请求数、失败请求数、超时数、重试次数。
- 各正式轮次的原始值、均值、标准差和变异系数。P95 使用最近秩法（nearest-rank），不依赖 NumPy。

### 5.3 有效性与重试

1. 每个场景先做 1 个**同并发、同长度分布但不同 prompt 种子**的 warmup 轮次（throughput 场景仍发出完整并发请求），结果不计入，也不与正式轮次共享 prompt。
2. 每个正式轮次的所有请求都必须 HTTP 200、收到结束标记、`usage.completion_tokens > 0`，且没有超时。
3. 任一正式轮失败，丢弃该场景本轮已完成的全部正式轮数据，并将该场景的 `runs` 个正式轮整体重跑一次；仍失败则该候选在此场景标记 `failed`，其他场景可继续。失败轮的错误摘要保留在结果中，但不参与聚合。
4. 一个候选至少有一个场景有效，才进入该场景的排名；缺失场景不得按 0 分参与排名。
5. 不把不同输出长度、不同并发或不同 prompt 长度的结果合并比较。

## 6. 候选空间与搜索流程

### 6.1 预检

按顺序执行，任一阻断项失败则不启动任何候选：

1. 模型、运行时、清单引用和跨字段不变式有效。
2. 权重目录与分片完整；运行时可执行；`doctor.run_checks` 中除 `port`、`already-running` 外的检查无 FAIL。`port` 只针对实际分配给候选的端口逐个检查，`already-running` 由第 3 条处理。
3. 目标模型没有存活的 CLI 管理实例，状态文件中的 PID 通过模型路径归属校验。没有 PID 文件但 8000/状态端点可访问时，按“目标模型可能由脚本或 systemd 管理”处理，execute 默认拒绝；只有用户显式 `--allow-unmanaged-target` 且确认该端点不是目标模型时才继续。P2 不会自行停止它。
4. `nvidia-smi --query-compute-apps=pid,process_name,used_memory` 中不得存在任何计算进程。`--allow-other-gpu-procs` 可放宽为允许其他进程，但必须记录 PID、名称与显存，并将结果标记为受干扰；它不能放宽第 3 条的目标模型保护。
5. 对目标模型加 `tune/<model>.lock` 独占文件锁（`fcntl.flock`），防止两个 tune 同时启动；进程退出自动释放。锁不阻止用户手动起服，因此每个候选启动前仍重新检查 GPU compute apps：若出现预检允许列表之外的新 PID，立即停止搜索；`--allow-other-gpu-procs` 只放行预检时记录的 PID，不放行新出现的进程。
6. 每个候选使用由操作系统分配的空闲端口，`--host 127.0.0.1` 仅绑定回环；不复用 8000，不修改防火墙、隧道或反代。
7. 结果目录可写、磁盘剩余空间满足日志与 JSON 需求（最低 1 GiB）。
8. 记录当前内存与 GPU 信息。预检时可用主机内存低于 `requires.min_mem_gb` 或派生下限，直接失败，避免无意义 OOM。

`doctor` 的端口检查针对候选端口逐个执行；不把 8000 被现有服务占用当成 tune 的阻断项。

### 6.2 默认候选网格

所有候选固定 `max_model_len=131072`（若模型清单不同则沿用清单值，P2 不搜索上下文长度）、`tensor_parallel_size=1`、工具解析与语言模型开关等其余清单字段。

**baseline**：当前清单的 `kv_cache_dtype`、`gpu_memory_utilization`、`max_num_seqs`、`max_num_batched_tokens`；缺失字段保持 `null`。P1 后端的 `trust_remote_code=true`、`tensor_parallel_size=1` 等既有默认仍正常生效，但它们不属于可调四键。结果必须保存 `effective_tunables`，不能把 vLLM 隐式默认值伪造成清单值。

**阶段一：KV/显存**

| 候选 | `kv_cache_dtype` | `gpu_memory_utilization` |
|---|---|---:|
| S1-A | `nvfp4` | 0.70 |
| S1-B | `fp8` | 0.70 |
| S1-C | `nvfp4` | 0.65 |
| S1-D | `fp8` | 0.75 |

若 baseline 与某候选完全相同，不重复启动，直接复用 baseline 的测量结果和候选 id。

**阶段二：调度参数**

阶段一每个候选按场景分别排名。对每个场景，取该场景前 2 名且状态为 `ok` 的 KV/显存组合；合并后最多 3 个不同组合（避免三个场景各取两个导致阶段二膨胀）。若不足 2 个有效组合，则取全部有效组合；若只有 baseline 有效，只围绕 baseline 搜索。

对每个入选组合测试以下 4 个调度点，其中与 baseline 调度参数相同的点直接复用 baseline：

| 调度点 | `max_num_batched_tokens` | `max_num_seqs` |
|---|---:|---:|
| S2-A | 2048 | 16 |
| S2-B | 4096 | 32 |
| S2-C | 8192 | 32 |
| S2-D | 8192 | 64 |

为控制维护窗口，阶段二最多实际启动 4 个新候选：按“在阶段一各场景前 2 名中出现次数”排序组合，每个组合依次测试 S2-A、S2-C、S2-D，然后再处理下一组合，直到达到 4 个；S2-B 若与 baseline 不同，优先级最低。默认计划为 **1 个 baseline + 最多 4 个阶段一 + 最多 4 个阶段二，共 6–9 个实际启动**（重复配置复用 baseline 或已有候选的测量，不占启动数，但保留候选计划项）。`--max-candidates` 可进一步截断实际启动数。

在启动前，`derive.check_invariants` 已判 FAIL 的组合标记 `skipped`，不启动。静态预检无法确定的 OOM、架构不支持和 kernel 失败，由实际启动结果记录。

### 6.3 自定义候选文件

```yaml
version: 1
candidates:
  - id: low-mem
    serve:
      kv_cache_dtype: nvfp4
      gpu_memory_utilization: 0.60
  - id: big-batch
    extends: low-mem
    serve:
      max_num_batched_tokens: 8192
      max_num_seqs: 32
```

- `id` 必须匹配 `^[a-z0-9][a-z0-9-]{0,63}$`，且在本次运行内唯一。
- `extends` 可选，只能引用同文件中靠前的候选；合并采用浅层覆盖，不做深度合并。
- `serve` 只允许 P1 `SERVE_FIELDS` 中与启动参数相关的键；P2 不允许借候选修改 `path`、`runtime`、`hook`、`requires` 或模型名。
- 自定义模式只运行文件列出的候选，并始终先测一次 baseline 作为对照；文件中与 baseline 完全相同的候选 id 作为复用别名，不重复启动。`--max-candidates` 对 baseline 同样计数。

### 6.4 单候选生命周期

1. 生成随机空闲端口；候选统一使用 `--host 127.0.0.1`，不启用 API key。由于只绑定回环且运行在单用户开发机上，不再生成或保存临时 key；若端口在启动前被抢占，该候选记为 `startup_failed`，不自动改用新端口重试。
2. 使用 `backends.vllm.build_argv` 和 `build_env` 生成命令。额外设置 `VLLM_ENGINE_READY_TIMEOUT_S` 不小于该候选的就绪超时。
3. 以 `start_new_session=True` 启动子进程，stdout/stderr 合并写入该候选日志。
4. 轮询 `/v1/models`，最长 `runtime.ready_timeout_s`；同时监控主进程退出。启动超时默认沿用 runtime（Qwen4 为 1800 秒），但 `tune` 可用 `--ready-timeout-s` 下调，最小 60 秒。
5. 就绪后先读取 `/metrics`（若可用）和启动日志，记录 KV cache tokens、最大并发、版本等；再执行 warmup 与正式套件。
6. 测试结束或失败后，先对整个进程组发送 SIGTERM，等待最多 60 秒；仍存活则 SIGKILL 整个进程组。等待主进程退出后，再检查其 EngineCore 子进程与 GPU compute apps。
7. 若 GPU 上仍有属于该候选的残留计算进程，禁止启动下一个候选并返回 1；不按进程名全局 `pkill`。
8. 每完成一个候选（包括失败）就原子重写一次结果 JSON 并更新模型级 latest，避免长搜索中断后只留下内存数据；最终再写 Markdown 报告。
9. 无论成功、失败、超时还是 Ctrl-C，都必须执行清理。清理失败要显式报告 PID，不能宣称“已清理”。

候选状态与错误分类：

- `ok`：至少一个场景有效。
- `startup_failed`：主进程在就绪前退出。
- `ready_timeout`：就绪超时但进程可能仍在加载。
- `benchmark_failed`：服务就绪，但所有场景均未得到有效轮次。
- `cleanup_failed`：测试结束但进程组或 GPU 资源未释放。
- `skipped`：静态规则或 `--max-candidates` 截断，未启动。
- `interrupted`：用户中断。

错误摘要取日志中第一个 `ERROR`、`Traceback`、`OutOfMemoryError`、`CUDA out of memory` 或 `EngineCore failed` 附近最多 20 行，并做 API key 模式脱敏；摘要最长 4000 字符。

### 6.5 排名与推荐

每个场景独立排名，不计算跨场景加权总分。

1. 只允许该场景 `ok`、请求错误率为 0 的候选参与。
2. `interactive` 的主指标为 TTFT median，次指标为 decode tok/s；TTFT 相差不足 5% 时优先 decode 更高者。
3. `throughput` 的主指标为聚合 output tok/s，次指标为 P95 TTFT。
4. `long-context` 的主指标为 TTFT median（prefill 等待），次指标为 decode tok/s。
5. 与 baseline 比较时，主指标提升 ≥ 5% 才标记 `recommended`；提升不足 5% 标记 `equivalent`；下降超过 5% 标记 `regressed`。若排序第一的就是 baseline，则推荐 `candidate_id="baseline"`、状态 `equivalent`，apply 可恢复基线四键。
6. 若最优候选与 baseline 的主指标均值 ± std 区间重叠（`--runs=1` 时没有 std，直接标 `provisional`），即使均值提升 ≥ 5%，也只能标记 `provisional`，建议增加 `--runs` 复测。对越低越好的 TTFT，区间为 `[mean-std, mean+std]`；对越高越好的吞吐同理。
7. 每个推荐同时展示 KV cache tokens、最大并发、启动耗时和资源代价。若两个候选主指标差异 < 5%，优先选择 `gpu_memory_utilization` 更低者；若显存配置相同，再优先 KV cache tokens 更多者。

`balanced` 候选仅在以下条件全部满足时生成：三个场景都进入该候选、没有场景相对 baseline 回退超过 5%、至少两个场景的主指标提升 ≥ 5%，且这些提升未被统计区间重叠判为不显著。否则结果中 `balanced` 为 `null`，apply 明确拒绝。

## 7. 结果 schema 与环境绑定

结果 JSON 的顶层结构：

```json
{
  "schema_version": 1,
  "kind": "tune",
  "run_id": "20261211T120000Z-ab12cd",
  "started_at": "ISO-8601",
  "finished_at": "ISO-8601",
  "model": {
    "name": "qwen4-35b-a3b",
    "path": "/home/linxu/Models/Qwen4-35B-A3B-FP8",
    "served_name": "Qwen4-35B-A3B",
    "manifest_source": "/home/linxu/Projects/grace-infer/models/qwen4-35b-a3b.yaml"
  },
  "environment": {
    "fingerprint": "16-hex",
    "scope_fingerprint": "16-hex",
    "environment_key": "16-hex",
    "gpu_contended": false,
    "contending_procs": [],
    "driver": "580.173.02",
    "gpu": "NVIDIA GB10",
    "runtime_name": "vllm-nightly",
    "runtime_version": "0.35.0rc1.dev597+g2ef14f90f",
    "weights_id": "path:size:mtime-or-sha256",
    "weights_size_bytes": 0,
    "weights_mtime": 0,
    "config_sha256": "",
    "suite": "all",
    "runs_per_scenario": 2
  },
  "baseline": {"candidate_id": "baseline", "serve": {}},
  "candidates": [],
  "recommendations": {
    "interactive": null,
    "throughput": null,
    "long-context": null,
    "balanced": null
  },
  "search": {
    "truncated": false,
    "planned": 0,
    "executed": 0,
    "failed": 0,
    "skipped": 0
  }
}
```

`weights_id` 不读取 57 GB 权重做全量哈希：对 `model.safetensors.index.json` 和 `config.json` 做 SHA-256，再加上所有分片的文件名、大小和 mtime；目录无 index 时省略 index 哈希，但保留 config 与分片元数据。它能识别常见替换/改动，但不声称证明权重位级一致。

`environment_key = sha256(scope_fingerprint + driver + runtime.version + weights_id)[:16]`，用作结果分目录。`fingerprint` 仍是 P1 的完整清单/运行时/驱动/路径指纹（包含可调四键，仅供追溯）；`scope_fingerprint` 排除可调四键，供 apply 校验，避免每次调参后结果换目录或被误判环境变化。两者分开保存，也避免把权重元数据混入 P1 缓存键而使 doctor 缓存频繁失效。`latest.json` 由 results 模块原子写入 `bench/<model>/latest.json`，内容包含 `environment_key`、`result` 文件名和 `finished_at`；apply 将其解析为 `bench/<environment_key>/<result>`，不把 `result` 当作相对于 `bench/<model>/` 的路径。它指向该模型最近一次写入结果的 tune（包括中断时保存的部分结果）。

`candidates[]` 至少包含：

```json
{
  "id": "s1-a",
  "stage": "stage1",
  "serve_overrides": {},
  "effective_serve": {},
  "effective_tunables": {
    "kv_cache_dtype": "nvfp4",
    "gpu_memory_utilization": 0.7,
    "max_num_seqs": 32,
    "max_num_batched_tokens": 4096
  },
  "status": "ok",
  "started_at": "",
  "ready_s": 0,
  "load_s": 0,
  "kv_cache_tokens": 0,
  "max_concurrency": 0,
  "log_path": "",
  "error": null,
  "scenarios": {
    "interactive": {
      "valid": true,
      "rounds": [],
      "ttft_median_s": 0,
      "ttft_p95_s": 0,
      "decode_tokens_per_s_mean": 0,
      "aggregate_output_tokens_per_s": 0,
      "error_count": 0
    }
  }
}
```

每个 `<environment_key>/` 目录不维护独立 latest；模型级 latest 的格式如上。所有 JSON 写入均使用同目录临时文件和 `os.replace`，避免半写文件。

Markdown 报告包含：运行环境、套件参数、候选总表、每场景排名、相对 baseline 变化、推荐状态、失败原因摘要和 apply 命令。报告不展示 API key、prompt 或完整环境变量。

## 8. apply 安全设计

### 8.1 接受条件

- `schema_version == 1`、`kind == "tune"`。
- 结果中的模型名与当前清单一致，且清单文件路径仍可解析。
- 指定场景存在推荐，对应候选状态为 `ok`，该场景 `valid=true`。
- 推荐为 `recommended`、`provisional` 或 `equivalent`；`regressed` 默认拒绝，只有显式 `--allow-regressed` 才可应用。任何情况下都不能应用无效/失败候选。
- **作用域指纹匹配**：`scope_fingerprint` 的计算方式是复制当前 `ModelSpec`，从 `serve` 中删除可调四键后，再调用 P1 `fingerprint(model, runtime, driver, weights_path)`。因此四键之外的模型路径、runtime、hook、requires、其他 serve 字段或驱动变化都会导致不匹配；而 apply 自身修改四键不会使后续 apply 失效。
- 当前 runtime 版本和 `weights_id` 也必须与结果一致。任一不匹配默认拒绝，只有 `--force` 可绕过。`gpu_contended=true` 的结果只能以 `provisional` 应用，且必须在 diff 和确认提示中显示干扰进程。
- `provisional` 必须在 diff 和确认提示中再次显示“统计上不显著，建议复测”，但不阻止 `--yes`。

### 8.2 白名单与文件修改

只允许修改以下 `serve` 键：

- `kv_cache_dtype`
- `gpu_memory_utilization`
- `max_num_seqs`
- `max_num_batched_tokens`

`max_model_len`、`tensor_parallel_size`、`attention_backend`、`enable_prefix_caching` 虽属于 P1 字段，但 P2 默认搜索不产生它们的推荐，因此 **P2 apply 也不写这些键**。这样避免把未实测的上下文长度或 backend 变更带入生产。

合并规则：结果为每个候选保存 `effective_tunables`，即四个可调键在该候选中的完整有效值；基线未显式设置的键为 `null`，表示“清单中不存在、由 vLLM 使用默认值”。apply 时把选中候选的四个值作为**完整场景配置**写入：非 `null` 键新增或替换，`null` 键若存在则删除。这样：

- 应用某个场景推荐后，该候选的 KV/显存/调度组合被完整复现，而不是残留上一场景的调度值。
- 再次应用另一场景时，四键整体切换，作用域指纹保持不变。
- 选择 baseline 推荐可恢复调优前的四键状态，包括删除原本不存在的键。
- 其他 `serve` 字段、notes、requires、runtime 引用一律不动。YAML 中不存在 `serve` 且所有值均为 `null` 时，不创建空映射。

为了保留注释、顺序和多行 notes，P2 不使用“解析后整文件 `yaml.safe_dump`”。实现采用受控文本编辑：

1. 定位顶层 `serve:` 块（下一个非缩进行的顶层键之前）。
2. 对白名单中每个待写键，若已存在则替换其标量值，保留行内注释；若不存在，按固定顺序插入 `serve` 块末尾。
3. 若无法可靠定位（例如 `serve` 使用行内 flow mapping、重复键或 tab 缩进），拒绝自动修改并输出原因，让用户手动应用；不得猜测性重写。
4. 生成 unified diff；没有 `--yes` 时到此结束。
5. 备份原文件为 `<manifest>.bak-<YYYYmmddTHHMMSS>`，权限与原文件一致。
6. 在同目录写临时文件并 `os.replace`，随后调用 `parse_model` / `load_models` 和 `check_invariants` 校验。
7. 写后校验失败时，用备份原子恢复原文件并再次校验；恢复失败返回 1，同时明确给出备份路径。
8. 成功后输出“已写入，下次启动生效；当前运行实例未改变”。

同一结果连续应用不同场景时，后一次读取的是当前清单，但作用域指纹仍以结果采集时为准；由于只改可调四键，正常连续切换不会改变作用域指纹。若两次 apply 之间清单的其他字段被人工修改导致作用域变化，默认拒绝，需要重新 tune 或显式 `--force`。

## 9. 异常处理

| 情况 | 行为 |
|---|---|
| 鉴权失败 | `bench` 立即终止并提示设置正确的环境变量；候选仅监听回环且不启用鉴权，不受影响 |
| 单个 HTTP 请求超时 | 记录错误，取消该轮；场景重试一次；不留下后台线程等待到全局超时之后 |
| 服务返回非 200 | 记录状态码与脱敏响应前 500 字符；不打印请求头 |
| 候选启动 OOM | 保存日志摘要，清理进程组，继续下一个候选 |
| 候选就绪超时 | 终止进程组；状态 `ready_timeout`，不算有效结果 |
| 清理后仍有子进程 | 停止搜索，报告 PID 与日志路径，返回 1；不执行全局 pkill |
| Ctrl-C 一次 | 停止当前候选进程组，保存已完成候选和 `interrupted` 状态，返回 130 |
| 第二次 Ctrl-C | 允许强制退出，但仍尽力对当前进程组发 SIGKILL；输出残留 PID（如有） |
| 磁盘写满 | 结果写入失败立即返回 1；不删除已有结果；候选日志仍尽力写至失败 |
| 时钟/时区 | 时间戳使用 UTC ISO-8601；文件名使用 UTC，避免本地时区歧义 |
| 结果文件损坏 | `latest` 或指定 JSON 解析失败返回 1，并提示文件路径；不静默覆盖 |

## 10. 测试策略

### 10.1 单元测试（不启动真实模型）

新增：

- `tests/test_benchmark.py`：固定 prompt 可复现且不同请求不同；SSE 内容/reasoning/usage 解析；缺 usage、`[DONE]` 缺失、超时、HTTP 401；TTFT/decode/聚合吞吐计算；nearest-rank P95。
- `tests/test_tuning.py`：默认网格去重与数量；阶段一取前 2、阶段二最多 4 个新候选；自定义 `extends`；非法字段/重复 id；`--max-candidates`；不变式跳过；推荐阈值与 provisional 规则；缺失场景不参与排名。
- `tests/test_results.py`：JSON 往返、`latest` 原子指针与路径解析、日志与结果脱敏、weights_id 稳定性、scope fingerprint 不受可调四键影响但受其他字段影响、环境不匹配检测、损坏 JSON。
- `tests/test_manifest_patch.py`：无 `--yes` 不写；完整四键新增/替换/删除（`null` 恢复默认）；保留注释和 notes；flow mapping/重复键拒绝；diff；备份；模拟写后校验失败并回滚；作用域指纹不匹配拒绝；连续应用两个场景仍通过校验。
- `tests/test_process_group.py`：用独立 session 的 `python3` 假进程组验证 SIGTERM、超时后 SIGKILL、进程组清理和 PID 复用保护。

现有测试必须保持通过。所有测试通过 `GRACE_INFER_HOME`、`GRACE_INFER_MANIFESTS` 与临时端口隔离，禁止读取真实 API key 或连接 8000。

### 10.2 集成测试（本地临时 HTTP 服务）

- 启动一个支持 `/v1/models` 和流式 `/v1/chat/completions` 的假 OpenAI server，跑 `smoke` 套件并验证结果 schema。
- 用两个不同延迟/吞吐的假后端验证排名与报告；测试不要求真实 tokenizer，usage 由假服务生成。
- 验证 tune 对假候选执行“起服 → 测量 → 停止 → 端口释放”的完整链路，候选命令通过测试注入的可执行脚本生成，不调用真实 vLLM。

### 10.3 手动真机验收（不进 CI）

需要用户明确安排维护窗口并停止现有 Qwen4 实例：

1. `grace-infer tune qwen4-35b-a3b --dry-run`，核对候选数与不重启现有服务的提示。
2. 单候选 + `smoke` 跑通，确认日志、KV 指标、进程组清理与状态文件。
3. 完整 `all` 搜索；检查报告和推荐是否与已知部署数据一致。
4. 对选定结果执行不带 `--yes` 的 apply，核对 diff；再用 `--yes` 应用并检查 YAML 可加载、注释保留、备份存在。
5. 用新配置启动服务做一次聊天验证；确认无误后再由用户决定是否恢复公网隧道。

## 11. 完成标准

1. `bench` 可对现有运行实例执行 `smoke` 与 `all`，输出每轮原始指标和聚合指标，且不中断服务。
2. `tune` 默认只打印计划；`--execute` 才启动候选，全程不修改清单、不停止已有实例。
3. 默认搜索为 1 个 baseline + 最多 4 个阶段一 + 4 个阶段二，实际启动 6–9 个候选；阶段二最多 4 个新启动，重复配置复用测量；失败候选有分类、日志路径和脱敏摘要。
4. 每个候选结束后不遗留自己的 vLLM 主进程、EngineCore 或 Worker；异常时有明确残留报告。
5. 结果与配置指纹、运行时、驱动、权重元数据绑定；Markdown 报告可直接用于比较三类场景。
6. 每个场景独立推荐；提升不足 5% 不夸大，统计不显著标 `provisional`，缺失场景不排名。
7. `apply` 默认只显示 diff；`--yes` 后仅修改四个实测白名单键，保留其他 YAML 内容，写后校验和失败回滚可用。
8. 现有 76 个测试与新增测试全部通过；真机单候选 smoke 通过。

## 12. 风险与未决问题

| 风险 | 影响 | 缓解 |
|---|---|---|
| 维护窗口仍然较长 | 6–9 个实际启动候选 × 启动/预热约 3–5 分钟，加测量可能 40–70 分钟 | 先 dry-run；支持 `smoke`、`--max-candidates`；失败快速跳过；后续再考虑缓存 kernel 与缩短就绪检查 |
| 同一参数仍有运行间波动 | 错误推荐或过度自信 | 固定 prompt、seed、并发和轮次；记录 std；5% 阈值与 provisional；必要时增加 `--runs` |
| reasoning 无法被完全关闭 | 输出长度和 decode 指标受思考内容影响 | 固定 `reasoning_effort=off`，保存 reasoning tokens；报告注明服务端是否忽略；不比较不同模板/模型的绝对值 |
| GB10 统一内存与页缓存影响加载时间 | 启动耗时波动，内存估算偏差 | 区分 ready_s 与测量指标；记录可用内存；不把 load_s 作为排名主指标 |
| 其他 GPU/计算进程占用 | 候选 OOM 或结果不可比 | 默认拒绝非空闲 GPU；`--allow-other-gpu-procs` 需显式指定且报告警告 |
| 权重元数据不是全量哈希 | 权重内容被原地修改但大小/mtime 未变时可能漏检 | 明确只做常见变更识别；高安全场景可后续增加可选全量 SHA-256 |
| 日志首因摘要不完整 | OOM 根因可能位于更靠前的 Worker 日志 | 保存完整候选日志；摘要只用于分类，不替代人工排查 |
| YAML 文本编辑受限 | 部分合法 YAML 无法自动 apply | 遇到 flow mapping、重复键等无法可靠定位的结构时拒绝写入并给出手动指引，不做整文件重写 |
| 公网隧道中断后仍指向旧服务 | 调优期间公网请求失败 | tune 不操作隧道；开始前提示用户自行停止公网入口或维护公告，不自动修改 cloudflared |

## 13. 与 P1 文档的关系

- P1 的 `docs/superpowers/plans/2026-12-10-model-registry-cli.md` 已预留 `~/.grace-infer/bench/` 和配置指纹，本 spec 填充其具体格式。
- P1 的 `derive.derived_values()["kv_budget_gb"]` 仍为占位值；P2 以实际 vLLM 启动日志中的 KV cache tokens 为准，不在本阶段实现精确显存模型。
- P1 `doctor` 的内存估算和不变式继续用于预检；P2 不把 WARN 当作阻断，只把 FAIL 作为阻断。
- P3 若实现多模型共存，可复用本 spec 的请求指标与结果 schema，但资源调度、端口分配和统一路由需另行设计。
