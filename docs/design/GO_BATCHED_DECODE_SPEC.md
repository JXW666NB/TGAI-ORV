# TGAI GO 引擎批处理改造规格（对标 vLLM / DeepInfer）

日期：2026-12-04　目标：单端口、单卡 V100 32GB，把聚合吞吐从 **~100 tok/s（batch=1 上限）**
提升到 **batch=8 时 500–700 tok/s**，并同时具备并发请求的公平调度。

## 0. 为什么必须改引擎（实测证据）

| 实验 | 结果 | 结论 |
|---|---|---|
| 并发 C=1/2/4/8（现服务） | 聚合 98.8/99.9/108.1/100.1 tok/s（≈1.0×），延迟线性增长（C=8 均值 6.57 s） | 多请求并发**不提升吞吐** |
| KV 槽 POOL=4 vs POOL=8 | 吞吐完全相同（100.8 vs 99.4 tok/s），显存均 13.7 GiB | 加槽位无用 |
| 单流 decode | 69–90 tok/s；GPU 利用率 79% | 权重带宽瓶颈：3.0B fp16 权重 5.65 GiB/token 读取 ⇒ 带宽上限 ≈159 tok/s，实测 ~63% 效率 |

> 根因：`tg_forward` 一次只算 **1 个序列**、每次 decode 都要把所有层权重读一遍（M=1 的 GEMV）。
> 唯一能把吞吐拉起来的方式是 **batch 内共享权重读取**（同一次层计算里算 B 个 token）。

## 1. 现状引擎接口（C 层，实测约束）

`src/tgai_engine.h`：

```c
TGModel* tg_load(const char* path, int use_mmap, TGError* out_err);
TGKVCache* tg_kvcache_new(const TGModel* model, int max_seq_len);
const float* tg_forward(TGModel*, const int32_t* input_ids, int seq_len,
                        TGKVCache* cache, int cache_pos);
```

- `tg_forward` 返回**只有最后一个位置**的 logits（单行 `vocab_size`），不支持多行；
- 无 batch 入口、无 seq 维度、无 KV 截断/分页 API；
- 每请求 = 一个线程 + 一个 KV 槽（CUDA 槽独立 workspace/stream/cuBLAS），槽池 4；
- decode 侧无 CUDA Graph；MoE 每层有 D2H；每 token×每专家 3 次 M=1 GEMM；权重 fp32（`.tg` 存 fp16/int8）。

## 2. 目标架构（vLLM/DeepInfer 对应关系）

| 层 | 我们现状 | vLLM/DeepInfer | 本项目目标 |
|---|---|---|---|
| 请求调度 | 每请求线程、槽池 4、超时 503 | 异步连续批调度（CPU 组批与设备重叠） | 单端口调度器：队列 + 公平 + 背压 + 取消；**continuous batching** |
| 批计算 | 单序列 forward | batched decode（paged attn + 变长序列） | 新增 `tg_forward_batch`：B 序列一次层计算 |
| KV | 每序列连续 fp32，满则翻倍 | paged KV（块表） | 阶段 2 先连续槽 + 批量；阶段 3 paged block allocator |
| 采样 | Python/numpy，单序列 | GPU 采样、batch-invariant、确定性 | 阶段 2 采样下沉 C，支持 per-seq seed |
| 投机解码 | 无 | DSpark + 置信度调度 | 阶段 4：多位置 logits API + prompt-lookup/小 draft |

## 3. 需要新增的 C API（第一批，最小可行）

```c
/* 批量解码：B 个序列各自追加 1 个 token（或变长 chunk），返回每个序列最后位置 logits */
TG_EXPORT int tg_forward_batch(
    TGModel* model,
    const int32_t* token_ids,      /* [n_seq] 每个序列本轮新增的 token（变长时用 offsets） */
    int n_seq,
    TGKVCache** caches,            /* 每序列一个 KV 槽 */
    const int* cache_pos,          /* 每序列写入位置 */
    float** out_logits,            /* 调用方提供 B 个 vocab 缓冲；也可用返回的内部批缓冲 */
    TGError* out_err);

/* KV 截断（投机解码验收回滚、取消请求回收） */
TG_EXPORT int tg_kvcache_truncate(TGKVCache* cache, int new_len, TGError* out_err);

/* 变长批（阶段 2 用） */
typedef struct { int32_t* ids; int len; int cache_pos; TGKVCache* kv; } TGSeqInput;
TG_EXPORT int tg_forward_batch_varlen(TGModel*, const TGSeqInput* seqs, int n_seq,
                                      float** out_logits, TGError* out_err);
```

## 4. 内核改造清单（`src/tgai_cuda.cu`）

| 算子 | 现状 | 批处理版 |
|---|---|---|
| RMSNorm | 单行 | `rmsnorm_rows(x[B,d])`：一个 block 一行，B 行并行 |
| QKV GEMM | 每 token 3×M=1 GEMM | 一次 `gemm(B×d, d×3d)`（cuBLAS SGEMM），B≥4 时吞吐显著改善 |
| RoPE | 单序列位置 | `rope_rows(x[B,nh,dh], pos[B])` |
| Attention | 单序列 GQA decode | `gqa_decode_batch(q[B], kv_ptr[B], kv_len[B])`：每序列独立 KV 槽 |
| MoE | 每 token 路由后逐专家 M=1 GEMM | 对 B token 先全局路由，**按专家 gather 出 M=count 的行**，每专家 1 次 GEMM(M×d, d×2dff)，再 scatter |
| LM Head | 单行 | 只对 B 个最后位置做 `gemm(B×d, d×V)`；若 V 大，按行分块 |
| 采样 | Python | C 内 per-seq 采样（温度/top-k/top-p/重复惩罚），支持确定性 seed |
| 同步 | 每层 `slot_sync` + MoE D2H | 批内合并 D2H（一次拷 B 个路由结果），减少同步次数 |

## 5. 里程碑与验收

| 阶段 | 内容 | 验收指标 | 预计 |
|---|---|---|---|
| **M1 静态批解码** | 新 API + 上述内核；请求按 batch 组装（同长度先做） | batch=8 聚合 ≥3×（对比 100 tok/s）；同参数同 seed 与单序列**逐位一致** | 1–2 周 |
| **M2 连续批 + 调度器** | 单端口调度、队列公平、chunked prefill、取消回收 | C=8 下 TTFT p95 可控；聚合 ≥5×；无 503 | 2–4 周 |
| **M3 paged KV + prefix cache** | block 分配表、空闲链表、跨请求前缀复用 | 同显存下并发槽 ×2–4；重复前缀 TTFT 降 50%+ | 3–6 周 |
| **M4 投机解码 / CUDA Graph / multi-LoRA** | 多位置 logits、prompt-lookup 或小 draft；decode 图捕获；适配器热切换 | 代码/文档类 1.3–2×；decode 启动开销 −30%；支持按请求选 adapter | 按需 |

## 6. 风险与回退

- 引擎是单文件 C + CUDA，改动面大 ⇒ **所有改动走新 API，不动旧 `tg_forward`**，旧路径保持原样（回退 = 不调用新 API）。
- V100 无 bf16、无 TF32（fp32 内核路径）；CUDA 路径对 V3 AttnRes/QK-Norm 不支持（本模型 NB 架构不受影响，但需现场确认 `tg_load` 日志）。
- MoE 路由在 CPU 侧截断专家（审计：CPU 专家截 16）⇒ 批量时要把路由也搬到 GPU/C 内，否则 batch 收益被 CPU 吃掉。
- 每个里程碑都必须用同一套 harness（`bench/infer/bench_serving.py`）复测并归档前后对比。
