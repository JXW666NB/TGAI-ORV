# TGAI GO 企业级并行推理方案（单端口 + 批处理）

日期：2026-12-04　目标机：V100-PCIE-32GB / Windows / C 引擎（`tgai_engine.c` + `libtgai_engine_gpu.dll`）
模型：TGAI NB V2.7（3.0B MoE，`TGAI_NB_V2.7.tg` 5.65 GiB，推理常驻 13.7 GiB）

## 0. 一句话结论

> **靠"多开请求/多开端口"提升吞吐是徒劳的**：实测 C=1→8 聚合吞吐 **98.8→100.1 tok/s（1.01×）**，
> 延迟线性变长。decode 每生成 1 个 token 都要把全部权重读一遍（V100 32GB、79% 利用率），
> 单序列已接近带宽极限（≈100 tok/s）。
> **企业级并行的唯一有效路径 = 一次权重读取服务多个序列（batched decode / continuous batching）**，
> 目标是 batch=8 时聚合吞吐 5–7×（待实测），同时用真流式把单用户 TTFT 压到毫秒级。

## 1. 现状实测（都是本次现场数据）

| 项 | 实测值 |
|---|---|
| 单请求非流式吞吐 | 88–119 tok/s（含 prefill） |
| 流式 TTFT / decode | 0.125–0.172 s / 69–90 tok/s |
| 并发 C=1/2/4/8 聚合吞吐 | **98.8 / 99.9 / 108.1 / 100.1 tok/s（基本 1.0×）** |
| 并发 C=8 单请求延迟 | 1.14 s → **6.57 s（均值）**，最大 11.69 s |
| 显存常驻 | 13.7 GiB（模型 + KV 槽） |
| 启动 | 17–20 s |

## 2. 引擎现状（审计结论，`_review/design/GO_ENGINE_AUDIT.md`）

| 能力 | 现状 | 影响 |
|---|---|---|
| 多序列 | 每请求线程 + 每序列 CUDA 槽（独立 KV/workspace/stream/cuBLAS），**槽池 4 个**，借不到回 503 | 最多 4 并发，且无排队/公平性 |
| 批处理 | **无**：`tg_forward` 只接受单序列；无 batched decode / continuous batching / chunked prefill | 单序列带宽瓶颈，吞吐封顶 ≈100 tok/s |
| KV cache | 每序列连续 fp32；CUDA 按 2048 起翻倍+relayout；**无分页/块表、无跨请求 prefix cache、无量化** | 槽数受显存限制；prefix 重复计算 |
| 解码开销 | 无 CUDA Graph；每层 `slot_sync`；MoE 每层 D2H；每 token×每专家 3 次 M=1 GEMM；权重 fp32 | 单 token 的 GPU 时间偏大，batch 后更明显 |
| 流式 | 仓库版 `stream` 伪流式（整段生成完再发，见 `server.py:528-615`）；worktree 实测 TTFT 0.125 s | 用户感知延迟差 |
| 版本 | V100 site-packages 是 **1.0.20**：`temperature` 空分支不生效、无 KV 守卫、last_logits 竞态、过载自建 1.88GB KV、stderr 打 prompt 尾巴（1.0.31–35 已修） | 线上行为与预期不符 |

## 3. 参考：DeepInfer / vLLM 的对应设计（来自官方 README，已核对）

DeepInfer（DeepSeek 官方，2026-10 开源，Apache 2.0，基于 vLLM 深度定制）关键能力与我们的映射：

| DeepInfer 能力 | 作用 | 我们对应方案 |
|---|---|---|
| **MoE EP + EPLB** 专家并行/负载均衡 | 多卡分摊专家 | V100 单卡暂不需要；未来多卡时做 |
| **P/D 分离**（prefill 与 decode 分实例） | 两种负载互不干扰 | 单卡暂不做；多卡演进 |
| **SWA bounded replay**（只重放有界后缀） | 砍 decode 阶段重复 prefill | 我们做**跨请求 prefix cache** 的对应收益 |
| **paged KV（块表）+ KV 落 3FS** | 显存按块分配、支持大并发/长上下文 | **Phase 2 核心**：paged KV block allocator |
| **DSpark 投机解码 + 置信度调度验证** | 用 draft token 换 decode 速度 | Phase 3：小 draft 模型或 n-gram prompt-lookup |
| **异步零开销批调度** | CPU 组批与设备执行重叠 | Phase 1 的 scheduler 直接采用（线程池+队列） |
| **batch-invariant / 确定性采样** | 结果与 batch 组成无关 | 采样下沉 C 后实现（当前 Python/numpy 采样有竞态） |
| **结构化输出（regex/JSON/EBNF）** | 约束生成 | 服务层可选特性（非吞吐） |

DeepInfer 只支持 SM100/昇腾 950，**V100 不能直接跑它**；只能借鉴设计。

## 4. 落地方案（三阶段，按收益/风险排序）

### Phase 1：单端口并发网关 + 修复（1–2 天，低风险，先做）

1. **升到 1.0.35**（修 temperature/竞态/KV 守卫/伪流式），在测试目录部署，不碰产线端口。
2. **单端口统一网关**（替代 11440/11441 双端口）：
   - 一个 HTTP 端点；`think`/`preset`/`model` 作为**请求参数**（不再分端口）；
   - 请求队列 + 公平调度 + 背压（503→排队，超时保护）；
   - 槽池从固定 4 扩到"显存允许的上限"，并做**槽位复用/租约**；
   - 并发指标：聚合 tok/s、TTFT p50/p95、排队时长、槽利用率。
3. **真流式 + 断连取消**：逐 token 发送（或 ≥8 token 小批），客户端断开立即释放 KV 槽。
4. **验收**：C=1/2/4/8 聚合吞吐不下降、TTFT p95 <300 ms、槽耗尽不 503 而是排队、
   与旧端口行为等价性对拍（同 seed 同参数逐字节一致）。

> Phase 1 预期：并发体验/公平性/稳定性大幅改善，但**聚合吞吐上限仍 ≈100 tok/s**（受 batch=1 带宽限制）。

### Phase 2：batched decode（1–2 周，真正的吞吐跃升）

1. 引擎加 **静态 batch 解码**：同一轮里 N 个序列共享一次权重读取（padded 或 ragged）。
   - 先做"同长度 batch"（实现简单、风险低），再推广到变长/连续批。
2. **continuous batching**：完成序列退出、新请求在 decode 轮间插入；slot→块表管理。
3. **paged KV**：块分配表替代连续槽（显存利用率↑，槽数↑）。
4. **验收**：batch=8 聚合吞吐目标 **500–700 tok/s**（5–7×），TTFT p95 可控；
   与 batch=1 输出逐字节一致（同参数同 seed，batch-invariant 门）。

### Phase 3：进阶（按需）

- CUDA Graph 捕获 decode（减少每 token 启动开销；依赖 Phase 2 的批形状稳定）；
- 投机解码（prompt-lookup 免 draft 模型优先；或小 draft 模型）；
- KV int8/fp8 量化（省显存、可再扩 batch/上下文）；
- multi-LoRA 适配器（为"小适配器提升能力"的实验提供线上通道）。

## 5. 为什么这样排序（证据）

- **批处理收益最大**：decode 是权重带宽瓶颈，batch 8 共享一次权重读取 ⇒ 吞吐上限 ×8（扣掉算力/调度开销后 5–7×）。
- **并发网关收益其次**：它解决公平性/排队/取消/单端口，但**不提升聚合吞吐**（已实测 1.0×）。
- **CUDA Graph / 投机解码收益第三**：前者降固定开销（batch 越大占比越小），后者省 decode 步数（模型相关）。
- **KV 量化/分页**：主要是**扩容量**（并发数/上下文），吞吐次之。

## 6. 需要授权/确认

1. **是否允许改 GO 引擎 C 代码**（`src/tgai_engine.c`/`tgai_cuda.cu`）并只在**测试端口 11451 + 测试目录**部署？（产线端口 11435/11440/11441/11450 暂不动）
2. **产线当前全停**：是否需要我先恢复产线（这属于线上操作，需要你明确同意；目前 GPU 空闲、我未动计划任务）。
3. Phase 1 先做还是直接上 Phase 2 batching？（建议 Phase 1 先打通单端口+真流式，再进 batching）
