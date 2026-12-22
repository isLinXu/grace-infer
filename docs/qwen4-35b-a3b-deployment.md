# Qwen4-35B-A3B (FP8) 部署总结

> 部署日期：2026-12-09 ~ 2026-12-10
> 主机：DGX Spark (NVIDIA GB10, 128 GB 统一内存, aarch64)

## 1. 结论摘要

| 项 | 值 |
|---|---|
| 服务端点 | `http://localhost:8000/v1`（OpenAI 兼容） |
| 模型名 | `Qwen4-35B-A3B` |
| 权重 | 官方 FP8 checkpoint，57 GB，本地路径 `/home/linxu/Models/Qwen4-35B-A3B-FP8` |
| 运行时 | vLLM nightly `0.35.0rc1.dev597+g2ef14f90f`，独立 venv `/home/linxu/llm_infer_qwen4` |
| 上下文长度 | 131,072 |
| KV cache | nvfp4，16 – 18 GiB，**1,870,173 – 1,982,064 tokens**，131k 上下文并发 **14.27x – 15.12x**（随启动时可用内存波动） |
| Prefill 吞吐 | 4,000 – 4,300 tok/s（26k tokens 以上稳态；1.7k – 6.8k 短 prompt 为 2,300 – 3,400 tok/s） |
| Decode 吞吐 | 单流 24 – 32 tok/s；4 路并发 67.4 tok/s、8 路并发 90.3 tok/s |
| 模态 | 纯文本（`--language-model-only`） |
| 启动脚本 | `scripts/serve_qwen4.sh` |

## 2. 环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA GB10，统一内存 121 GiB（`nvidia-smi` 报告 128 GB） |
| 驱动 / CUDA | 580.173.02 / CUDA 13.0 |
| OS | Ubuntu 24.04，Python 3.12.3 |
| vLLM | `0.35.0rc1.dev597+g2ef14f90f`（nightly wheel，aarch64） |
| torch / transformers | 2.14.0 / 5.26.0 |
| flashinfer-python / xgrammar / tiktoken | 0.7.6.post1 / 0.2.9 / 0.14.0 |

原有 `/home/linxu/llm_infer` 环境（vLLM 0.34.0 + FlashInfer 0.7.5 patch）**未改动**，grace-infer 现有脚本不受影响。

## 3. 权重选型

| 方案 | 体积 | 结论 |
|---|---|---|
| 本地 BF16（`/home/linxu/Models/Qwen4-35B-A3B`） | 113.6 GB | **不可用**：需 72.7 GB 常驻 GPU + 41 GB n-gram 表在主机内存，合计 ~114 GB，超出可用内存 |
| 官方 FP8（`Qwen/Qwen4-35B-A3B-FP8`） | 57 GB | **采用**：39.7 GB GPU + 20.5 GB 主机 n-gram 表 |

- 来源：ModelScope（HF 直连仅 ~300 KB/s，ModelScope 多连接可达 23 MB/s）
- 校验：33 个分片全部通过 safetensors 头与文件长度一致性检查
- 备注：ModelScope 的 `-C -` 断点续传会返回完整 body 导致文件超长损坏，续传必须删除重下

## 4. 当前生效配置

```bash
bash scripts/serve_qwen4.sh
```

等价命令行：

```bash
CPATH="/tmp/pydev/usr/include/python3.12:/tmp/pydev/usr/include" \
VLLM_ENGINE_READY_TIMEOUT_S=1800 \
/home/linxu/llm_infer_qwen4/bin/vllm serve /home/linxu/Models/Qwen4-35B-A3B-FP8 \
  --served-model-name Qwen4-35B-A3B --trust-remote-code --language-model-only \
  --tensor-parallel-size 1 --max-model-len 131072 --max-num-seqs 32 \
  --max-num-batched-tokens 4096 --gpu-memory-utilization 0.70 \
  --kv-cache-dtype nvfp4 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --host 0.0.0.0 --port 8000
```

| 参数 | 值 | 原因 |
|---|---|---|
| `--language-model-only` | 开 | 驱动 580 < R595+，视觉编码器的 FlashAttention PTX JIT 会失败 |
| `--kv-cache-dtype nvfp4` | nvfp4 | 容量为 fp8 的 2.4 倍，吞吐持平；Qwen4 对 nvfp4 KV 做过 QAT |
| `--gpu-memory-utilization` | 0.70 | 0.55 无 KV 空间、0.60 仅 3.31 GiB；0.70 为内存上限下的最优值 |
| `--max-model-len` | 131072 | 官方支持 1M，当前内存只够 131k |
| `--max-num-seqs` / `--max-num-batched-tokens` | 32 / 4096 | 压低 profile 阶段激活峰值，为 KV cache 腾空间 |
| `--speculative-config` | 不启用 | 实测 MTP 反而变慢，见 §5 |
| `CPATH` | `/tmp/pydev/...` | 系统缺 Python.h 且无 root，从 deb 解包注入供 Triton 编译 |

## 5. 关键决策与实测对比

### 5.1 vLLM 版本

已装 0.34.0 与 PyPI 稳定版 0.35.0 均**不含** `Qwen4MoeForConditionalGeneration`（只有 `Qwen4Exp*` 命名），仅 nightly 已映射到 `qwen4_exp` 实现，因此新建独立 venv 装 nightly。

### 5.2 KV cache dtype 与显存占比

| 配置 | KV 显存 | KV 容量 | 并发倍数 |
|---|---|---|---|
| fp8 @ 0.60 / 65k | 3.31 GiB | 151,460 tokens | 2.31x |
| fp8 @ 0.70 / 65k | 13.94 GiB | 817,015 tokens | 12.47x |
| **nvfp4 @ 0.70 / 131k** | **16 – 18 GiB** | **1,870,173 – 1,982,064 tokens** | **14.27x – 15.12x** |

模型权重常驻 35.66 GiB（加载耗时 ~250 s）。

### 5.3 MTP 投机解码（结论：不启用）

| 配置 | 单流 decode |
|---|---|
| MTP 3 token | ~14 tok/s |
| MTP 1 token | ~15 – 16 tok/s |
| 不启用 | ~15 tok/s |

vLLM 自身警告 `num_speculative_tokens > 1` 会在同一 MTP 层多次前向、接受率下降；GB10 受统一内存带宽限制，投机解码无收益。

### 5.4 Triton 编译绕过

首次启动因系统无 `/usr/include/python3.12/Python.h` 失败（Triton 无法编译 CUDA driver）。无 root，处理方式：

```bash
cd /tmp && apt-get download libpython3.12-dev python3.12-dev
dpkg -x libpython3.12-dev_*.deb /tmp/pydev
dpkg -x python3.12-dev_*.deb /tmp/pydev
```

之后用 `CPATH="/tmp/pydev/usr/include/python3.12:/tmp/pydev/usr/include"` 启动。`serve_qwen4.sh` 已内置该检查与修复提示。

## 6. 压测数据

测试方式：HTTP 流式请求，统计首 token 延迟（TTFT）与生成速率；prompt 为随机词序列以避免 prefix cache 命中。脚本 `/tmp/bench_long_ctx.py`、`/tmp/bench_concurrent.py`（临时脚本，未入库）。

> **2026-12-10 14:30 刷新**：本节数据为重跑结果。上一次测量（prefill 1,900 – 2,200 tok/s、decode 13 – 16 tok/s）是在服务刚启动、QSA kernel JIT 缓存尚未预热时测得，偏低约 2 倍，已被本次取代。本次另用**全新随机种子**做了对照（见 §6.2 末），确认不是 prefix cache 造成的虚高。

### 6.1 Prefill（`max_tokens=1`）

| prompt tokens | TTFT | prefill 吞吐 |
|---|---|---|
| 1,727 | 0.51 s | 3,372 tok/s |
| 6,830 | 2.96 s | 2,311 tok/s |
| 27,295 | 6.35 s | 4,296 tok/s |
| 54,621 | 14.64 s | 3,732 tok/s |
| 99,838 | 23.99 s | 4,161 tok/s |

### 6.2 Decode（`max_tokens=64`）

| prompt tokens | TTFT | 生成 tokens | decode 吞吐 |
|---|---|---|---|
| 6,830 | 0.21 s | 64 | 29.2 tok/s |
| 27,295 | 0.77 s | 64 | 24.2 tok/s |
| 54,621 | 0.48 s | 64 | 32.5 tok/s |

说明：decode 三行复用了 prefill 的相同 prompt，TTFT 受益于 prefix cache，不代表冷启动首字延迟。

**对照（全新随机种子，无 prefix cache 命中）**

| 项目 | prompt tokens | TTFT | 吞吐 |
|---|---|---|---|
| prefill | 26,319 | 6.13 s | 4,291 tok/s |
| prefill | 52,599 | 12.28 s | 4,282 tok/s |
| prefill | 96,248 | 23.87 s | 4,032 tok/s |
| decode（64 tokens） | 26,330 | 6.17 s | 32.1 tok/s |
| decode（64 tokens） | 52,606 | 12.36 s | 32.3 tok/s |

### 6.3 并发（nvfp4 / 131k，每路 ~1.7k tokens prompt、200 max_tokens）

| 并发数 | 总生成 tokens | 墙钟时间 | 聚合吞吐 | 单路吞吐 | 平均 TTFT |
|---|---|---|---|---|---|
| 4 | 800 | 11.88 s | **67.4 tok/s** | 16.8 tok/s | 1.52 s |
| 8 | 1,556 | 17.23 s | **90.3 tok/s** | 11.3 tok/s | 2.09 s |

并发从 4 提到 8 时聚合吞吐提升 34%，单路吞吐下降 33%，平均 TTFT 从 1.52 s 升到 2.09 s。

### 6.4 精度基线对比（nvfp4 vs fp8 KV）

同一套题在两种 KV dtype 下各跑一遍（其余参数完全相同，贪心解码 `temperature=0`），脚本 `/tmp/kv_eval.py`（临时脚本，未入库），结果 `/tmp/kv_eval_nvfp4.json`、`/tmp/kv_eval_fp8.json`。

| 任务 | 样本数 | nvfp4 | fp8 | 差异 |
|---|---|---|---|---|
| 短答知识题 | 28 | 25 / 28 | 25 / 28 | 无差异（3 个"失败"为评分口径问题，见下） |
| 四选一 MCQ | 20 | 19 / 20 | 19 / 20 | 无差异 |
| 长上下文 needle 检索 | 15 | **14 / 15** | **15 / 15** | nvfp4 少 1 例 |
| 贪心续写（64 tokens × 8） | 8 | 5 / 8 完全一致 | — | 词级一致率 86.3% |

**长上下文 needle 检索**（haystack 为随机词序列，needle 插入深度 0.1 / 0.3 / 0.5 / 0.7 / 0.9）：

| 实际上下文长度 | nvfp4 | fp8 |
|---|---|---|
| ~13,150 tokens | 5 / 5 | 5 / 5 |
| ~52,600 tokens | **4 / 5** | 5 / 5 |
| ~96,300 tokens | 5 / 5 | 5 / 5 |

nvfp4 唯一失败项：52.6k tokens、深度 0.9（needle 靠近文本末尾），模型未按指令只输出口令。

**短答 3 个"失败"是评分口径问题，非模型错误**：模型答"堪培拉"（期望 Canberra）、"简·奥斯汀"（期望 Jane Austen）、"H₂O"（期望 H2O，下标字符），两种配置答案完全相同。MCQ 唯一失败项（维生素 D 题，两种配置都答 A）同样是基线模型自身行为，与 KV 量化无关。

**生成一致性**（8 段 4k tokens 随机词 prompt，贪心续写 64 tokens）：

| 指标 | 数值 |
|---|---|
| 续写完全一致 | 5 / 8 |
| 首次分歧位置 | 3 例分别在第 0、0、1 个 token |
| 共同前缀 logprob \|Δ\| 均值 | 0.0227 |
| 共同前缀 logprob \|Δ\| p95 / max | 0.1281 / 0.6073 |
| 全序列 logprob \|Δ\| 均值 / p95 / max | 0.0419 / 0.1902 / 2.2307 |

分歧集中在高熵文本（随机词序列的续写分布很平），微小 logprob 偏移就会翻转 argmax，且一旦翻转后续 token 全部级联不同；结构化任务（短答、MCQ）输出完全一致。

**结论**：nvfp4 KV 在短上下文知识与推理任务上与 fp8 无可测差异；长上下文检索 15 例中少 1 例（单样本，不具统计显著性）；token 级分布偏移很小（共同前缀 mean |Δlogprob| 0.023）。

**局限**：自建题样本量小（28 / 20 / 15）、单次运行、未做重复采样；needle 最长仅 ~96k tokens。标准基准结果见 §6.5。

### 6.5 标准基准对比（MMLU + LongBench）

脚本 `/tmp/std_eval.py`（临时脚本，未入库），两种 KV dtype 各跑一遍，贪心解码 `temperature=0`，其余参数完全相同。原始结果 `/tmp/std_eval_{nvfp4,fp8,nvfp4_lb,fp8_lb}.json`。

**MMLU**（`cais/mmlu` test，57 学科各抽 20 题，共 1,140 题，zero-shot 生成式作答）：

| 配置 | 准确率 | 两者都答对 | 仅 nvfp4 对 | 仅 fp8 对 | McNemar p |
|---|---|---|---|---|---|
| nvfp4 | **75.79%** | 793 | 71 | 66 | 0.7327 |
| fp8 | 75.35% | — | — | — | — |

Δ = +0.44 pp，McNemar 检验 p = 0.73，**无统计显著差异**；分歧题数（71 vs 66）处于噪声水平。学科级差异最大 ±20 pp（单学科仅 20 题，不具参考意义）。

**LongBench**（`zai-org/LongBench` 4 个 QA 子集，各抽 20 条，共 80 条，token F1，未做中间截断）：

| 子集 | nvfp4 F1 | fp8 F1 | Δ |
|---|---|---|---|
| narrativeqa（~32k tokens） | 0.3329 | 0.3507 | -0.0177 |
| qasper（~5k tokens） | 0.3177 | 0.3436 | -0.0259 |
| multifieldqa_en（~1.5k tokens） | 0.5927 | 0.6534 | -0.0607 |
| hotpotqa（~13k tokens） | 0.7086 | 0.6964 | +0.0121 |
| **整体均值** | **0.4880** | **0.5110** | **-0.0230** |

配对 bootstrap（10,000 次重采样）整体 Δ 的 95% CI 为 **[-0.0504, +0.0013]**，包含 0，**未达统计显著**；但区间上界接近 0，长上下文 QA 上 nvfp4 略偏低的趋势存在（主要来自 multifieldqa_en 与 qasper）。

**结论**：两种 KV dtype 在 MMLU 上完全等价；在 LongBench 上 nvfp4 平均低 2.3 pp 但不显著。nvfp4 换来 1.9M vs 1.08M tokens 的 KV 容量（约 1.8 倍）与 14.5x vs 8.22x 并发，**默认维持 nvfp4**；若业务以长上下文 QA 精度为第一优先，可改用 `--kv-dtype fp8`。

**局限**：MMLU 为 zero-shot 生成式（非 5-shot loglikelihood），与官方分数不可直接对比；LongBench 每子集仅 20 条、未做官方中间截断策略；两种配置各只跑一次，未做重复采样。

## 7. 运维

```bash
# 启动
bash scripts/serve_qwen4.sh                 # 默认 nvfp4 / 131072 / 0.70
bash scripts/serve_qwen4.sh --port 8001 --kv-dtype fp8 --max-len 65536

# 健康检查
curl http://localhost:8000/v1/models

# 停止
pkill -f "vllm serve /home/linxu/Models/Qwen4-35B-A3B-FP8"

# 日志
tail -f /tmp/vllm_qwen4.log
```

调用示例：

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "你好"}],
    "max_tokens": 256,
    "temperature": 0.7, "top_p": 0.8, "top_k": 20,
    "chat_template_kwargs": {"reasoning_effort": "off"}
  }'
```

- 思考模式：`chat_template_kwargs.reasoning_effort` 取 `off` / `low` / `high`；开启后响应含 `reasoning` 字段与 `reasoning_tokens` 统计
- 工具调用：`--enable-auto-tool-choice` + `--tool-call-parser qwen4` 已开启

## 8. 对外访问

| 用途 | Base URL |
|---|---|
| 公网（HTTPS，Cloudflare quick tunnel） | `https://may-lives-explains-textbooks.trycloudflare.com/v1` |
| 局域网 | `http://172.16.7.46:8000/v1` |

- 模型名：`Qwen4-35B-A3B`
- 鉴权：`Authorization: Bearer <API_KEY>`；无 key 或错误 key 均返回 401
- 端点：`GET /v1/models`、`POST /v1/chat/completions`、`POST /v1/completions`
- 思考模式：`chat_template_kwargs.reasoning_effort` = `off` / `low` / `high`；工具调用已开启；上下文 131,072；纯文本

**API Key**：48 位随机串，保存在 `/tmp/qwen4_api_key.txt`（权限 600）。**未写入本报告**，避免密钥随仓库提交。轮换方式：

```bash
API_KEY="$(python3 -c 'import secrets; print("sk-qwen4-" + secrets.token_hex(24))')" bash scripts/serve_qwen4.sh
```

**curl 调用**

```bash
export QWEN4_API_KEY="$(cat /tmp/qwen4_api_key.txt)"
curl https://may-lives-explains-textbooks.trycloudflare.com/v1/chat/completions \
  -H "Authorization: Bearer $QWEN4_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "你好"}],
    "max_tokens": 512,
    "temperature": 0.7, "top_p": 0.8, "top_k": 20,
    "chat_template_kwargs": {"reasoning_effort": "off"}
  }'
```

**Python（openai SDK）**

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://may-lives-explains-textbooks.trycloudflare.com/v1",
    api_key=os.environ["QWEN4_API_KEY"],
)

resp = client.chat.completions.create(
    model="Qwen4-35B-A3B",
    messages=[{"role": "user", "content": "你好"}],
    max_tokens=512,
    temperature=0.7, top_p=0.8,
    extra_body={"top_k": 20, "chat_template_kwargs": {"reasoning_effort": "off"}},
)
print(resp.choices[0].message.content)
```

**启动与隧道**

```bash
# 服务（带鉴权）
API_KEY="$(cat /tmp/qwen4_api_key.txt)" bash scripts/serve_qwen4.sh

# 公网隧道（cloudflared 2026.12.0，位于 /tmp/cf/）
/tmp/cf/cloudflared tunnel --url http://localhost:8000 --no-autoupdate
```

**验证结果**（2026-12-10）：无 key → 401、错误 key → 401、正确 key → 200；经公网 URL 实际跑通一次对话（27 prompt + 20 completion tokens）。

**限制**

- quick tunnel 的 URL 为随机分配，**cloudflared 每次重启都会变**；cloudflared 或 vLLM 进程任一停止，公网访问立即失效
- 无 SLA、有限速，仅适合演示与临时共享；长期方案建议 Cloudflare 命名隧道 + 自有域名，或 frp + 云服务器
- 公网流量经 Cloudflare 中转，**不要传输敏感数据**；需要端到端私密时改用局域网地址
- key 与 cloudflared 二进制都在 `/tmp`，机器重启后会丢失，需重新生成 key 并重新下载 cloudflared

## 9. 已知限制与后续建议

| 限制 | 说明 | 建议 |
|---|---|---|
| 内存余量小 | 99 – 106 / 121 GiB 已用，可用仅 15 – 22 GiB（随负载波动） | 不要再上调 `--gpu-memory-utilization`；启动前先关闭 Chrome 等大内存应用 |
| 磁盘紧张 | 根分区仅剩 35 GB | BF16 权重（113.6 GB）已不需要，可考虑清理 |
| 纯文本 | 驱动 580 < R595+ | 升级驱动至 R595+ 后去掉 `--language-model-only` 即可支持图像/视频 |
| 上下文 131k | 官方支持 1M | 需更大 KV cache（降并发或降精度） |
| nvfp4 质量 | 已完成自建题（§6.4）与标准基准（§6.5）对比：MMLU 与 fp8 等价（p=0.73），LongBench 平均低 2.3 pp 但不显著（CI 含 0） | 若业务以长上下文 QA 精度为第一优先，可改用 `--kv-dtype fp8`（容量降到 1,077,894 – 1,295,198 tokens、并发 8.22x – 9.88x） |
| FlashInfer kernels 未启用 | 缺 flashinfer-cubin / nvcc，日志有告警 | 可执行 `vllm download-kernels` 补齐；当前 QSA kernel 走 CuTe-DSL JIT（首次启动约 5 分钟，已缓存） |
| `/tmp/pydev` 依赖 | 位于 /tmp，重启或清理后会失效 | 脚本会检测并给出修复命令；也可把头文件放到持久路径并设置 `PYDEV` |
| 单流 decode | 24 – 32 tok/s（受 GB10 统一内存带宽限制） | 靠提高并发：4 路 67.4 tok/s、8 路 90.3 tok/s |
