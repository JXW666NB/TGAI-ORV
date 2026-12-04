# V100 推理基线（TGAI GO / NB V2.7）

日期：2026-12-04　机器：DESKTOP-5F9M8MB，Tesla V100-PCIE-32GB（32 GB），Windows 10
引擎：`D:\tgai\libtgai_engine_gpu.dll`（产线 C/CUDA 引擎，189 KB）
服务：`D:\tgai\TGAI-GO-wt\tgai_server.py`（git worktree HEAD 59a9008）
模型：`D:\tgai_gguf\TGAI_NB_V2.7.tg`（5777.5 MB）
测试端口：**11451**（不占用产线 11435/11440/11441/11450；测完即杀）

## 加载与显存

| 项 | 实测 |
|---|---|
| 启动到 `/v1/models` 就绪 | **20 s** |
| 常驻显存（nvidia-smi） | **13.7 GiB**（≈13711 MiB） |
| 生成时 GPU 利用率 | 78% |

## 基线数字（单请求、无并发、temperature 0.3 / top_k 60 / top_p 0.9）

| 用例 | 非流式 wall | 输出 token | 吞吐（含 prefill） | 流式 TTFT | 流式 decode |
|---|---:|---:|---:|---:|---:|
| 短问答（自我介绍） | 1.25 s | 110 | 88.3 tok/s | **0.125 s** | **90.2 tok/s** |
| 代码（快排） | 1.61 s | 191 | **118.7 tok/s** | 0.142 s | 68.8 tok/s |
| 中文解释（MoE） | 1.81 s | 176 | 97.1 tok/s | 0.172 s | 83.9 tok/s |

> 注：`/v1/completions` 的 `usage.completion_tokens` 与非流式 wall 计算得 88–119 tok/s；
> 流式 decode 速率 = (token 数) / (wall − TTFT)，69–90 tok/s。
> 该引擎为**单请求串行**（`server.py` 有请求锁），以上是 batch=1 口径，**不能代表并发吞吐**。

## 产线现状（只读确认）

| 项 | 状态 |
|---|---|
| 端口 11435 / 11440 / 11441 / 11450 | **全部未监听（产线当前停机）** |
| GPU 空闲占用 | 9 MiB / 0%（无训练、无推理常驻） |
| 产线启动脚本 `D:\tgai\run_tgaigo_server.py` | **存在但 ACL 拒绝当前 SSH 会话**（`Permission denied`），无法直接读出内容或直接执行；需计划任务（SYSTEM）或提权 |
| 可用的等价启动入口 | `D:\tgai\TGAI-GO-wt\tgai_server.py`（本基线即用它 + 产线 DLL 跑通） |
| GO 源码 | `D:\tgai\TGAI-GO-wt`（git HEAD `59a9008`，工作区有未提交改动）；部署副本 `D:\tgai_nlp\TGAI GO` 非 git |

## 复现命令（本机 → V100）

```python
# 用 v100.py 客户端（EncodedCommand 规避引号问题）
cmd = [r"C:\Python311\python.exe", "-u", r"D:\tgai\TGAI-GO-wt\tgai_server.py",
       "-m", r"D:\tgai_gguf\TGAI_NB_V2.7.tg",
       "--dll", r"D:\tgai\libtgai_engine_gpu.dll",
       "--host", "127.0.0.1", "--port", "11451"]
```

## 对照口径（后续升级验收）

- 同一机器、同一模型、同一 prompt 集、同一采样参数；
- 指标：TTFT、decode tok/s、端到端 tok/s、并发聚合吞吐（batch=1/2/4/8）、显存峰值、首 token 前 CPU 时间；
- 每个升级项都必须先记录**改动前基线**，并用同一脚本复测（脚本：`_review/_v100_bench2.py`）。

## 并发与扩展性（2026-12-04 实测，验收 harness `bench/infer/bench_serving.py`）

| 并发 | 聚合吞吐 | TTFT p50 | TTFT p95 | 单请求 p95 |
|---:|---:|---:|---:|---:|
| 1 | 82.3 tok/s | 0.188 s | 0.188 s | 1.15 s |
| 4 | 80.5 tok/s | 1.820 s | 2.375 s | 3.34 s |
| 8 | 77.2 tok/s | 4.048 s | 6.799 s | 7.77 s |

- **聚合吞吐不随并发增长（≈1.0×）**，但 **TTFT 随并发线性恶化**（C=8 p95 6.8 s）。
- KV 槽池 POOL=4 vs POOL=8：吞吐相同（100.8 vs 99.4 tok/s）、显存相同（13.7 GiB）⇒ 加槽无效。
- 结论：单序列 decode 是**权重带宽瓶颈**（3.0B fp16 权重 5.65 GiB/token，V100 上限 ≈159 tok/s，实测 ~63% 效率），
  并发只能排队。企业级吞吐必须做 **batched decode / continuous batching**（规格见
  `docs/design/GO_BATCHED_DECODE_SPEC.md`）。

