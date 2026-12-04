# TGAI ORV 推理引擎（GO 引擎）现状审计 & vLLM / DeepInfer 差距清单

> **审计性质**：只读静态审计。**未使用 GPU、未加载模型推理、未修改被测仓库任何文件**。
> 唯一写盘是本报告。
> **审计对象**：`D:\DSH-Workspace\TGAI-对话档案\_tgai_orv`（仓库快照，`__version__ = 1.0.35`，
> `python/tgai_go/_engine.py` 45 178 B）。
> **对照物 1**：本机 `site-packages/tgai_go`，**`tgai_go.__version__ == 1.0.20`**
> （与 V100 产线安装版同版本号；Python 层逐文件 diff 见 §2.7）。
> **对照物 2**：V100 产线 `run_tgaigo_server.py` + `libtgai_engine_gpu.dll`（端口 11450，
> 依据 `docs/ENGINEERING_STANDARD.md:97`）——该脚本不在本快照内，**未直接审计**。
> **基座事实**：推理引擎是「Python ctypes ↔ 单个 C/CUDA 动态库」，不依赖 torch；
> V100 走 `cuda/tgai_cuda.cu`（整模型驻留 GPU），CPU 兜底走 `src/tgai_engine.c`。
> 本文所有「有/无/部分」均给 `file:line`；「预期收益」均标注为待实测，**不把推测写成结论**。

---

## 0. TL;DR（一页结论）

1. **KV cache 是"每序列一块连续显存、建时按上限分配、按需翻倍重排"，没有分页/块表、
   没有 KV 量化、没有跨请求前缀缓存**。V2.7 是 MHA（`num_kv_heads=0`），8192 上下文
   单序列 host KV ≈ 1.88 GB（`cuda/tgai_cuda.cu:1092-1104` 自述）。
2. **没有 batching**：`tg_forward` 的签名只有一条序列（`src/tgai_engine.h:95-101`），
   没有连续批处理、没有 prefill/decode 分离、没有 chunked prefill。
   「多并发」= 每个 HTTP 请求一个线程 + 每序列一个 CUDA 槽（KV/工作区/流/cuBLAS 各一份），
   属于**多路并行执行**，不是把多个 token 拼进一次前向。产物是 4 槽池、借不到回 503。
3. **解码路径没有任何"图优化"**：推理侧**没有 CUDA Graph**（`cuda/` 目录 grep `cudaGraph`
   零命中）；CUDA 每层末尾强制 `slot_sync`（`cuda/tgai_cuda.cu:1629`），
   MoE 每层一次 D2H 取 top-k id（`:1553-1559`），专家计算是"每 token × 每专家 × 3 次
   M=1 cuBLAS GEMV"（`:1560-1598`），权重全 fp32（`:845-855`）。
   采样在 **Python/numpy 里逐 token 做**（`python/tgai_go/_sampling.py:133-246`）。
4. **服务层 OpenAI 兼容但 `stream=true` 是假的**：先跑完整段生成再按 SSE 发
   （`python/tgai_go/server.py:528-615`，注释自承"失去增量流式的观感"）；
   单轮、无 tools/logprobs/stop 参数映射、无鉴权/限流。
5. **安装版 1.0.20 是"已知缺陷版本"**：`temperature` 参数**完全不生效**（空分支，
   1.0.31 才修）、CPU 前向 KV 越界无守卫、`last_logits` 有竞态、过载时自建 1.88 GB KV、
   每请求把用户 prompt 尾巴打到 stderr。**升级到 1.0.35 是当前性价比最高的动作**。
6. **模型支持面**：TGAI-MoE + Llama/Qwen2/Qwen3(QK-Norm)/Phi3 稠密 SwiGLU + GQA + NTK/YaRN；
   **无 MLA、无 MTP/投机解码、无 LoRA（推理侧）**；Gemma/ChatGLM/Mistral 滑窗只有枚举没有实现。
   **CUDA 路径缺口更硬**：不认 TG4/version=4 头、不支持 V3 的 AttnRes/QK-Norm、不支持
   q/k/v bias、`head_dim` 用 `d_model/n_heads` 而不是真实值——前两条会**静默回退 CPU**，
   后两条会**静默算错**。

---

## 1. 审计边界与方法

### 1.1 版本事实（先对齐口径）

| 事实 | 证据 |
|---|---|
| 仓库版本 `1.0.35`（2026-12-04） | `python/tgai_go/__init__.py:42`；`CHANGELOG.md:1` |
| 本机安装版 `1.0.20`（2026-11-21），与 V100 产线同版本号 | `python -c "import tgai_go; print(tgai_go.__version__)"` → `1.0.20`；`CHANGELOG.md:407` |
| 安装版 Python 层与仓库同源、可逐文件 diff | `_meta.py/chat.py/params.py/read_tg.py/tg4.py/pack.py` 逐字节相同；`_engine.py/_session.py/server.py/_sampling.py` 有差异（§2.7） |
| 仓库 `_native/` 只有 Windows DLL（CPU + Vulkan 逐算子版），**没有整模型 CUDA 的 `.dll/.so`**。整模型 CUDA 前向只在 nvcc 编出的 `libtgai_engine_gpu.dll`/`.so` 里 | `python/tgai_go/_native/` 目录清单；`_engine.py:34-41, 135-154`（`_pick_gpu_dll` 只找 vk 版）；V100 的 `libtgai_engine.so` 来源（PyPI wheel 是否 nvcc 构建）【未验证】 |
| **CUDA 前向必须显式 `TGAI_USE_GPU=1`**，否则 `tg_load` 只打印 "CPU fallback (TGAI_USE_GPU not enabled)" | `cuda/tgai_cuda_bridge.c:84-102`；`src/tgai_engine.c:2723-2734` |
| `_native/libtgai_engine.dll` 时间戳 2026-11-25（1.0.31 重建批次） | 文件 `LastWriteTime`；C 侧守卫是否已进二进制存疑，见 `src/tgai_engine.c:4606-4607` 自述【未验证】 |

### 1.2 引擎拓扑（按代码实际调用链）

```
OpenAI 客户端
   │ HTTP (ThreadingHTTPServer，一请求一线程)          server.py:42,678
   ▼
tgai_go.server.Handler.do_POST                         server.py:396-472
   │ 借 KV 槽（固定池，默认 4，借不到 5s 超时→503）      server.py:250,271-299
   ▼
ChatSession.build_prompt → token ids                    _session.py:560-666
   ▼
generate(): Python 自回归循环（每 token 一次跨界调用）   _session.py:112-495
   │ LCP 前缀复用 → prefill 增量                         _session.py:224-255
   ▼
engine.forward_logits → lib.tg_forward(...)             _engine.py:668-698
   ▼
C 引擎 tg_forward（唯一分派点）                         tgai_engine.c:4576-4744
   ├─ CUDA 桥 tg_engine_cuda_forward（TGAI_USE_GPU=1）   tgai_gpu_bridge.c:141-182
   │      └─ tg_cuda_forward → 每层 cuda_block            tgai_cuda.cu:1634,1459
   └─ CPU 兜底 transformer_block × n_layers              tgai_engine.c:4036,4671-4682
   ▼
logits [vocab] 拷回 numpy（CUDA 每 token 一次 D2H）      _engine.py:690-698
   ▼
sample_numpy（numpy 实现 top-k/top-p/min-p/temp/惩罚/DRY） _sampling.py:133-246
   ▼
engine.decode(tid)（SentencePiece detok）→ yield        _session.py:409-458
```

### 1.3 证据口径

- **【已实现】**：代码路径存在且有多处自证/测试（给 file:line）。
- **【部分】**：能力存在但有明确边界（如"多并发但不是 batching"）。
- **【未验证】/【不应声称】**：本机无法证实（GPU 实测、V100 安装状态、二进制内容），
  集中列在 §6，不混进能力表。

---

## 2. 现状能力表

### 2.1 KV cache

| 子项 | 结论 | 证据 / 说明 |
|---|---|---|
| 分配形态 | **有（连续）**，非分页 | CPU：`tg_kvcache_new` 一次 `calloc(n_layers × n_kv_heads × max_seq_len × d_k)` × K/V 两份（`src/tgai_engine.c:2889-2892`）；CUDA：每槽 `[n_layers, nkv, kv_cap, d_head]` 两份 fp32（`cuda/tgai_cuda.cu:86-90, 534-536`） |
| 容量怎么定 | CPU 建时即满额 `max_seq_len`（Python 可压小）；CUDA 初始 2048 位置、按需 ×2 增长并**重排已写位置** | `src/tgai_engine.c:2876-2887`；`cuda/tgai_cuda.cu:615-671`（`slot_kv_reserve` + `kv_relayout_kernel` `:457-470`）；槽上限 `TGAI_CUDA_KV_SLOTS` 默认 16（`:790-836`）；初始容量 `TGAI_CUDA_KV_SLOT_SEQ` 默认 2048（`:181`） |
| CPU 侧槽容量 | 新槽默认 `min(engine.max_seq, TGAI_KV_CPU_SLOT_SEQ=2048)`，CUDA 接管时给 1（只当槽键） | `_engine.py:746-758, 778-783` |
| **`kv_cache_capacity` 用在哪** | ① `load()` 里记 `actual_seq`（= `extend_ctx` 或模型 `max_seq`）；② `kv_handle()` 把它写进句柄 `.capacity`；③ `generate()` 用 `_kv_capacity_of()` 取容量、`_check_kv_capacity()` 做**越界前置守卫**（超了抛 `[KV overflow]`）；④ **CUDA 前向生效时该守卫关闭**（`_kv_capacity_of` 返回 None，因为 CUDA 不读 host 数组） | `_engine.py:227,451,720`；`_session.py:64-97, 243-255, 460-462`；`tgai_engine.c:4596-4616`（C 侧同款守卫） |
| 分页 / 块管理 | **无**（无 block table、无 block allocator、无 copy-on-write） | 全仓 `src/` + `cuda/` 无 `paged/block_table/page`（`src/tgai_kv_cache.c` 是 Vulkan 后端的简化 KV，不是 CUDA 路径，且也是连续 `2*max_seq*kv_dim*4`：`:11-20`） |
| 跨 session 复用 | **仅同会话内 LCP 前缀复用**；跨请求/跨会话无共享 | `_session.py:218-237`（最长公共前缀 → 只 prefill 后缀）；服务端每请求 `reset()` 后归还池（`server.py:271-299`）；`TGAI_KV_REUSE` 默认**关**（`server.py:185-197`，注释：GPU 下复用会读到脏 K/V） |
| 跨请求 prefix cache | **无** | 同上；无 hash/block 级缓存 |
| KV 量化（int8/fp8） | **无**，全程 fp32 | `cuda/tgai_cuda.cu:87-88`（`float *d_k_cache`）；`src/tgai_engine.c:2890-2891`（`float*`） |
| 复位语义 | CPU 只清 `pos`（不清数据，靠 len 控有效）；CUDA 按槽 `memset` | `tgai_engine.c:2912-2926`；`cuda/tgai_cuda.cu:673-679, 1356-1371` |
| 显存/内存量级（自述） | V2.7（28L/16 头/8192/32779）旧方案 KV≈1875 MB、新方案每槽≈470 MB | `cuda/tgai_cuda.cu:1092-1104` 注释 |

**一句话**：能跑、能多轮、能多序列；但"容量按上限拍死 + 连续 + fp32 + 无跨请求复用"
在 3B/8K 上下文下是显存与吞吐的双重天花板。

### 2.2 批处理与调度

| 子项 | 结论 | 证据 |
|---|---|---|
| 多请求并发 | **部分（有）**：CUDA 每序列一个槽（独立 KV/激活工作区/stream/cuBLAS handle），权重只一份；C 层前向**不加锁** | `cuda/tgai_cuda.cu:81-128`（槽结构）；`tgai_cuda_bridge.c:141-182`（"这里故意不加锁"）；`cuda/tgai_cuda.cu:120-127`（每槽 non-blocking 流 + 绑定 cuBLAS） |
| 连续批处理（continuous batching） | **无**：没有 iteration-level 调度器；请求在 Python 线程里一路跑到结束 | `_session.py:337-495`（单请求 for 循环）；`server.py:435-472`（`do_POST` 里直接跑完） |
| 单次前向是否可 batch | **无 batch 维度**：`tg_forward(model, ids, seq_len, cache, cache_pos)` 只有一条序列 | `src/tgai_engine.h:95-101`；`cuda/tgai_cuda.cu:1634-1636` |
| prefill / decode 分离 | **无**：同一个 `tg_forward`，`seq_len>1`=prefill，`seq_len=1`=decode | `_session.py:247-255`（prefill）、`:460-467`（decode） |
| chunked prefill | **无**：prompt 一次 forward 全量算（工作区按 seq 翻倍） | `tgai_engine.c:2810-2861`（`ensure_work`）；`cuda/tgai_cuda.cu:1698-1702` |
| 变长 prefill | **有**：任意 `seq_len`，KV 写到 `cache_pos` | 同上 |
| 线程 / 协程模型 | **线程**：`ThreadingHTTPServer` 每请求一线程；无 asyncio；Python 生成循环占住线程；`TGAI_SERIALIZE=1` 可回退全局串行 | `server.py:42, 169-172, 326, 437, 678-683` |
| 队列 / 背压 | **固定池**：`TGAI_KV_POOL_SIZE` 默认 4；借不到等 5 s → `503 + Retry-After: 1`（1.0.31+） | `server.py:199-229, 250, 271-314` |
| CPU 路径并发 | **串行**：引擎 C 自旋锁 + Python `_cpu_fwd_lock`（`last_logits` 共享缓冲） | `tgai_engine.c:4618`；`_engine.py:219-225, 684-692` |
| 自报实测 | "4 并发槽号 [1,2,3,4] 互不串扰、N=8 吞吐 90.2 tok/s、重叠度 7.15"（2026-10-13 注释，**仅注释，无独立文档/脚本**） | `server.py:163-166` |

**一句话**：有能力"同时服务 N 条序列"，但没有能力"把 N 条序列的 token 拼进一次前向"。
这正是 vLLM 与 GO 的分水岭：GO 的 GPU 在每个 decode step 只做 1 个 token 的 GEMV，
权重带宽几乎无法摊薄。

### 2.3 解码优化与采样

| 子项 | 结论 | 证据 |
|---|---|---|
| 采样实现 | **Python/numpy**，非 C：penalties(repeat/frequency/presence) → DRY 防复读 → soft-stop 收尾偏置 → temperature → top-k → top-p → min-p → multinomial | `_sampling.py:28-66, 71-128, 133-246`；参数表 `params.py:42-77` |
| temperature | 1.0.35 正确（≤0 贪心 / 1.0 恒等 / 否则 `logits/temp`）；**1.0.20 是空分支=完全不生效** | `_sampling.py:187-205`；`CHANGELOG.md:76-78`；安装版 diff 见 §2.7 |
| seed 语义 | 有隐患：每个 token 都 `np.random.default_rng(seed)` 重建 RNG ⇒ 固定 seed 时每步抽到的均匀数序列重复 | `_sampling.py:243-246` |
| CUDA graph 捕获 decode | **无**（推理侧零命中；训练侧 `graph_train.py` 与推理无关） | `cuda/` 目录 grep `cudaGraph\|Graph` 无命中；`src/` 同样无 |
| 算子融合 | **部分**：rmsnorm / rope / silu_mul / residual / moe_add / kv_store / emb_gather 是手写 kernel（`cuda/tgai_cuda.cu:207-296, 422-436`）；但 **GEMM 全走 cuBLAS fp32**（`:473-479`），**attention 是逐 head 的朴素 softmax kernel**（`:349-418`），没有 FlashAttention / Tensor Core 路径 |
| 每层同步 | CUDA **每层一次 `slot_sync`**（`cudaStreamSynchronize`）；注释自述去掉会算错 | `cuda/tgai_cuda.cu:1609-1629` |
| MoE 每层 D2H | **每层一次** top-k id/weight 回拷 + 同步，再在 CPU 循环里发专家 GEMM | `cuda/tgai_cuda.cu:1525-1598` |
| 专家 GEMM | 每 token、每专家、3 次 `M=1` cuBLAS（w1/w2/w3），**无 grouped/batched GEMM**；w1/w2 融合曾试过但 V100 数值错，已回退 | `cuda/tgai_cuda.cu:1560-1598`；`:1570-1579`（融合失败记录） |
| LM head | 只算最后一行（`[1, vocab]`），CUDA/CPU 都做了 | `tgai_engine.c:4702-4717`；`cuda/tgai_cuda.cu:1728-1732` |
| prefill 变长 | 支持（无 chunk） | 同 §2.2 |
| speculative decoding / MTP | **无** | 全仓无 draft/verify/MTP 推理实现；`docs/能力差距与优化路线图_20261009.md:405` 明确列为未来项 |
| 权重精度（推理） | CPU：fp32/fp16/int8/Q8_0/Q4_0/BF16/Q4K，且 bf16/Q4 有"直算"路径；CUDA：**一律解码成 fp32 上卡** | `tgai_format.h:136-156`；`tgai_engine.c:1339-1343, 4084-4092`；`cuda/tgai_cuda.cu:845-855, 900-1030` |
| 采样吞吐影响 | 每 token 把 32 779 float logits 拷进 numpy，再做 argsort/argpartition（vocab=32779）——GPU decode 时这是可见固定开销 | `_engine.py:690-698`（copy）；`_sampling.py:208-239`（numpy 排序） |

### 2.4 模型支持

| 子项 | 结论 | 证据 |
|---|---|---|
| 架构枚举 | TGAI-MoE(0)/Llama(1)/Mistral(2)/Qwen2(3)/Gemma(4)/Phi3(5)/ChatGLM(6) + 多模态子模型 100+ | `tgai_format.h:82-119` |
| 实际实现 | **部分**：MoE 与"稠密 SwiGLU"两条 FFN 分支；`tg_arch_is_swiglu` 仅对 Llama/Mistral/Qwen2/Phi3 为真，**Gemma 的 GeGLU、ChatGLM、Mistral 滑窗都只有枚举没有实现**（dense 也走 SwiGLU 分支，语义可能不符） | `tgai_format.h:121-130`；`tgai_engine.c:4332-4360`（`ne==0` 统一 SwiGLU） |
| Qwen3 | CPU **支持**：QK-Norm（按权重名探测）+ 真实 head_dim（从 q_proj 形状反推）；GGUF 转换器会映射 `attn.q_norm/k_norm` | `tgai_engine.c:1808-1827, 1907-1915, 4127-4130`；`tools/gguf_to_tg.py:1281-1283` |
| MoE 专家怎么算 | **top-k（`n_activated`，默认 2），不是全专家**；CPU 把 `n_experts` **硬截到 16**，CUDA top-k 上限 8；每 token 逐专家串行 GEMV | `tgai_engine.c:1794, 4379, 4426-4555`；`cuda/tgai_cuda.cu:315-343, 1543-1544, 1560-1598` |
| QB 路由偏置（V2.7） | 有，且 CPU/CUDA 语义一致（top-k 前加 bias） | `tgai_engine.c:4392-4399`；`cuda/tgai_cuda.cu:300-343, 987-1055` |
| GQA / MQA | **有**：K/V 按 `num_kv_heads` 分配与投影，attention 做 `h*nkv/nh` 映射；`num_kv_heads=0` 回退 MHA。**V2.7 实际是 MHA**（`nkv=n_heads`） | `tgai_engine.c:2879-2887, 4043-4046, 4166`；`cuda/tgai_cuda.cu:134, 355, 429`；`cuda/tgai_cuda.cu:242`（V2.7 nkv=0 注释） |
| MLA | **无** | 无 latent KV / 无 absorption kernel；`docs/能力差距与优化路线图_20261009.md:404` 列为未来 |
| RoPE 变体 | CPU：普通 + **NTK-by-parts + YaRN mscale**（`tg_set_extend`）；CUDA：有 NTK-by-parts 重算 cos/sin 表，但 **attention 没用 mscale** ⇒ 长上下文与 CPU 数值不一致 | `tgai_engine.c:3585-3705, 4132-4136`；`cuda/tgai_cuda.cu:1193-1318` vs `:1503-1507`（只有 `1/sqrt(dh)`） |
| 上下文上限 | `header.max_seq_len`（V2.7=8192）+ `load(extend_ctx=)` 扩展；CUDA 硬上限=`max_seq_len`，超了拒绝 KV 扩容；CPU 有 Python+C 双重越界守卫 | `tgai_format.h:183`；`_engine.py:441-451`；`cuda/tgai_cuda.cu:617-621`；`tgai_engine.c:4596-4616` |
| V3 架构（AttnRes 深度注意力 + QK-Norm） | **CPU 有**（含 block 边界从 extension 段读取）；**CUDA 没有**，而且**没有拒绝守卫** ⇒ 会把 V3 模型当普通模型算（静默错） | CPU：`tgai_engine.c:1798-1860, 1966-2004, 4056-4078, 4247-4308, 4312-4330`；CUDA 无 qk_norm/attn_res 实现（`cuda/` grep 仅注释），load 只读标准权重 `cuda/tgai_cuda.cu:900-1090` |
| 文件格式 | CPU：v3 家族（magic `0x49414754`，version 3/4）+ TG4 容器（magic `0x00344754`）都支持；**CUDA 桥只认 `0x49414754` 且 version ∈ {1,2,3}** ⇒ TG4 与 version=4 的模型 **CUDA 静默回退 CPU** | `src/tgai_engine.c:2231-2376`（`tg4_attach`，`:2262-2263` 写 magic/version=4）；`tgai_cuda_bridge.c:116-120`（magic 检查）；`cuda/tgai_cuda.cu:867-870`（version 检查） |
| CUDA head_dim | 用 `d_head = d_model / n_heads`，**不读 engine 的 `m->head_dim`**（TG4 头里明明带 head_dim）⇒ Qwen3 类 `head_dim ≠ d_model/n_heads` 的模型在 CUDA 上会算错 | `cuda/tgai_cuda.cu:874` vs `tgai_engine.c:2282`（`hd>0` 时设 `m->head_dim`） |
| CUDA q/k/v bias | **不支持**（Llama 部分版本/Qwen2 有 bias）⇒ 静默错 | `cuda/tgai_cuda.cu:1470-1483`（只有 3 个 GEMM + RoPE，无 bias）；CPU 有 `tgai_engine.c:4099-4121` |

### 2.5 适配器 / LoRA

| 子项 | 结论 | 证据 |
|---|---|---|
| 推理侧加载/切换 LoRA | **没有**。GO 引擎无 adapter 概念、无 LoRA 权重合并/旁路、无多适配器 API | `python/tgai_go/` 全目录无 `lora/adapter` 实现；`src/`、`cuda/` 无命中 |
| 唯一相关线索 | `read_tg.py` 注释："不能枚举参数就没法做优化器映射 / **LoRA 挂载** / 部分加载 / diff"；TG4 的 `NAM` 名字表让"按名定位参数"成为可能（v3 家族只有 FNV 哈希，不可枚举） | `read_tg.py:328`；`read_tg.py:371-404`；`tg4.py:38-130`；`src/tgai_engine.c:2301-2359` |
| 训练侧 LoRA | 只有训练侧话题，且 2026-10 的 LoRA 交付记录是**不可交付**（alpha 硬编码 0、MoE 专家未冻结） | `docs/MISSION_V27_FULL_TRAIN.md:9,50`；`docs/交接文档_TGAI_GO与V2.7_20261009.md:397-420` |
| 多适配器并发 | **无** | 同上 |

### 2.6 服务层

| 子项 | 结论 | 证据 |
|---|---|---|
| HTTP 框架 | 纯标准库 `ThreadingHTTPServer`（进程内后台线程） | `server.py:42, 678-683` |
| 端点 | `GET /v1/models`、`POST /v1/chat/completions`、`POST /v1/completions`、`GET /health` | `server.py:31-36, 380-399, 398` |
| OpenAI 兼容度 | 部分：映射 `temperature/top_p/frequency_penalty/presence_penalty/seed/max_tokens` + 非标 `top_k`；**不映射 `stop`**、无 `tools`/`logprobs`/`n`/`response_format` | `server.py:58-79` |
| 流式 | **假流式**：先把整段生成收进 `toks`，再逐 token 写 SSE；TTFT = 整段生成时间。注释自述原因（曾出现 30 s 零字节） | `server.py:528-615` |
| 会话/历史 | 单次调用语义：每请求新建 `ChatSession`，只取最后一条 user 消息，**服务端不带历史** | `server.py:82-93, 657-659` |
| 引擎配置透传 | `think_level`/`reasoning_effort`/`enable_thinking` → `think_mode`（direct/think）；`TGAI_THINK_LEVEL` 可设默认档 | `server.py:96-156, 415-428, 663-676` |
| 并发模型 | 默认并发（`TGAI_SERIALIZE=1` 才串行）；共享一颗引擎；每请求借一个池槽 | `server.py:161-181, 435-437` |
| 过载语义 | 1.0.31+：503 + `Retry-After`；1.0.20：返回 None → 调用方自建 1.88 GB KV（雪崩） | `server.py:199-229, 364-368`；§2.7 |
| 与 chat.py 的调用链 | `Chat.ask/ask_stream` → `generate(...)` → `engine.forward_logits`；`Chat` 另有 auto/single/stateless 三种上下文模式 | `chat.py:47-103, 125-177, 172` |
| `api.py` | **不是推理接口**：是 `api.train(...)` 训练入口（SFT/pretrain；DPO/GRPO 计划中） | `api.py:1-27, 45-52` |
| 独立进程 server | 仓库根 `tgai_server.py`：**真正边生成边发 SSE**，但用旧 `tgai_chat` 封装、全局锁串行、`kv=None` 每请求新建 | `tgai_server.py:46, 166-172, 272, 318, 378, 470` |
| `launcher.py` | 全部 subprocess 转发 `tgai_chat.py/tgai_tui.py/tgai_server.py`（非库内实现） | `launcher.py:161-234`（`:228` 转发 server） |
| 生产口径 | V100：`run_tgaigo_server.py` + `libtgai_engine_gpu.dll`，端口 11450（脚本不在本快照）【未验证】 | `docs/ENGINEERING_STANDARD.md:97` |
| 鉴权/限流/metrics | 无（只有 `/health` 的请求数与 token 计数） | `server.py:388-394` |
| 隐私 | 1.0.20 会把请求参数与 prompt 尾巴打到 stderr；1.0.35 已删 | §2.7；`CHANGELOG.md:84-86` |

### 2.7 安装版 1.0.20 ⚠ 仓库 1.0.35 的落差（**生产实际跑的是 1.0.20**）

本机 site-packages 与仓库逐文件 diff（UTF-8 unified diff，`+`=仓库新增）：

| 项 | 1.0.20（V100 安装版） | 1.0.35（仓库） | 证据 |
|---|---|---|---|
| `temperature` | **完全无效**（第③步是空分支，恒定等价 temp=1） | 按 llama.cpp 语义生效 | 安装版 `_sampling.py:186`；仓库 `_sampling.py:187-205`；`CHANGELOG.md:76-78` |
| CPU KV 越界 | 无守卫（C 侧按 `cache_pos+t` 无边界写） | Python `_check_kv_capacity` + C `tg_forward` 守卫 + `tg_kvcache_new` 参数校验 | `_engine.py:168-181, 451`；`_session.py:64-97, 243-255`；`tgai_engine.c:2864-2872, 4596-4616`；`CHANGELOG.md:79-81` |
| `last_logits` 竞态 | 有（拿指针→copy 之间可被另一线程覆盖 ⇒ 偶发错 token） | `forward_logits()` + CPU 锁 | `_engine.py:219-225, 668-698`；`CHANGELOG.md:82-83` |
| 服务过载 | 池空返回 None → 自建 1.88 GB host KV ⇒ 雪崩 | 503 + Retry-After | `server.py:199-229`；`CHANGELOG.md:84-86` |
| `finish_reason` | 恒 `stop`（截断不上报） | `stop`/`length` | `_session.py:158-160, 468-479` |
| DRY 开销 | 每 token 256 次 ctypes 跨界解码（实测 13.2→1.6 tok/s 的坑） | `dry_decode()` token 缓存 + 无状态 | `_engine.py:620-649`；`CHANGELOG.md:87-88` |
| CPU 槽默认容量 | **恒为 1**，且注释断言"给大给小于正确性无影响"（对 CPU 回落路径是错的） | `min(max_seq, 2048)`，并记录 `capacity` 供守卫 | 安装版 `_engine.py:634-656`（`_KV_CPU_SEQ_MIN=1`）；仓库 `_engine.py:735-783` |
| KV 池默认大小 | 2 | 4 | `server.py:238-252` |
| 请求日志隐私 | 打印 `body`/`prompt_tail` 到 stderr | 已删 | 安装版 `server.py:402-418`（diff） |
| 文件格式/采样参数/chat 包装 | 与仓库**逐字节相同** | — | `_meta.py/chat.py/params.py/read_tg.py/tg4.py/pack.py` IDENTICAL |

**⇒ 结论：V100 现在跑的 Python 层是"温度失效 + 无 KV 守卫 + 有竞态 + 无过载语义"的版本。**
其中温度失效与 KV 越界是**产出质量/稳定性**问题，不只是性能问题。

---

## 3. 与 vLLM / DeepInfer 的差距清单

### 3.1 参考系统事实（外网核实，2026-12-04）

**vLLM**（`docs.vllm.ai`；PagedAttention 论文 arXiv:2309.06180）：
PagedAttention 块式 KV + 块表；continuous batching（iteration-level 调度）；
chunked prefill；automatic prefix caching；CUDA Graph（full/piecewise）；
投机解码（含 n-gram / MTP）；多种量化（FP8/INT8 KV cache、W8A8、W4A16 等）；
TP/PP/EP/DP 并行；多 LoRA（Punica 类批式适配器服务）；OpenAI 兼容 API Server + async engine。

**DeepInfer**（DeepSeek 开源，PyPI `deepinfer 0.1.0`，2026-10-20；
[PyPI 页面](https://pypi.org/project/deepinfer/)、[华为云拆解](https://bbs.huaweicloud.com/blogs/503572)、
[腾讯云解析](https://cloud.tencent.com.cn/developer/article/2765228)、[七牛解读](https://news.qiniu.com/archives/1792487632434)）：
- 明确"**最初主要基于 vLLM 构建**"，借鉴 SGLang / TensorRT-LLM；
- 只支持一个模型：**DeepSeek-V4.1-Flash**；硬件只有 **NVIDIA SM100（CUDA 13）与华为昇腾 950（CANN 9.2）**；
- 算子栈：**FlashMLA / DeepGEMM / DeepEP / TileKernels / DeepSelect + 自研 TileLang 内核**；
- 并行：**Attention DP / balanced CP、MoE EP + EPLB**；
- 解码：**DSpark + 置信度调度验证**（`DEEPINFER_ENABLE_MTP_VARLEN=1`，draft 上限 5）；
- 长上下文：**SWA bounded replay**（prefill 只重放有界后缀，默认保留 140 token）；
- 工程特性：**异步调度（零开销 batch scheduler）**、batch-invariant 推理、确定性采样、结构化输出；
- **开源版不含**：完整 KV cache 系统、VE/Prefill/Decode 分离、DP 副本间负载均衡（README 明确列出）。

> 也就是说：DeepInfer 的可借鉴点是"vLLM 架构 + 自研算子栈 + 自家模型结构特化"，
> 而它的硬件/模型范围（SM100/昇腾 950、V4.1-Flash）与 TGAI（V100/单卡/3B MoE）**不重合**，
> 不能照抄，只能按"能力项"取经。

### 3.2 差距矩阵

| # | 能力域 | vLLM | DeepInfer | TGAI GO 现状 | 差距 | 优先级 |
|---|---|---|---|---|---|---|
| 1 | KV 管理 | PagedAttention 块表 + 块分配器 + COW | KV 系统未开源 | 每序列连续、按上限分配/翻倍重排、fp32 | **结构性差距** | P1 |
| 2 | 请求调度 | continuous batching（每 step 重排） | 异步零开销 batch scheduler | 无调度器；线程跑到底 + 4 槽池 | **结构性差距** | P1 |
| 3 | Prefill/Decode | chunked prefill；可配 PD 分离 | PD 分离（开源版未含） | 同一 forward；一次性全量 prefill | 大 | P2 |
| 4 | 前缀复用 | 自动 prefix caching（块哈希，跨请求） | SWA bounded replay（模型结构特化） | 仅会话内 LCP；服务端默认关复用 | 大 | P2 |
| 5 | 解码图优化 | CUDA Graph（full/piecewise）+ torch.compile 级融合 | TileLang 定制内核 + 异步调度 | 无 Graph；每层 `slot_sync`；逐算子 kernel | 大 | P1 |
| 6 | 注意力 kernel | FlashAttention/FlashInfer/FlashMLA 多后端 | **FlashMLA** | 逐 head 朴素 softmax；无 TC；V100 无 m16n8k8（本项目已核实 FlashAttention 不支持 Volta，`CHANGELOG.md:389-392`） | 大（但 V100 上限受限） | P1 |
| 7 | MoE | fused MoE / grouped GEMM | **DeepGEMM + DeepEP + EPLB** | 每 token×每专家 M=1 GEMM；CPU 多行点积；无 EP | **结构性差距** | P1 |
| 8 | 量化 | FP8/INT8 KV、W8A8、W4A16 | DeepGEMM FP8/FP4 | 权重 Q4_0/Q4K/BF16（仅 CPU）；CUDA 全 fp32；KV fp32 | 大 | P2 |
| 9 | 投机解码/MTP | spec decode（含 MTP） | **DSpark + confidence-scheduled verify** | 无 | 新功能 | P3 |
| 10 | MLA | 支持 DeepSeek MLA | **FlashMLA** | 无 | 新架构 | P3 |
| 11 | 并行 | TP/PP/EP/DP | Attention DP/CP + MoE EP+EPLB | 单卡单进程（DP 只在训练侧 `dist.py`） | 大（当前硬件用不上） | P4 |
| 12 | 服务协议 | OpenAI Server + async engine + metrics | 结构化输出/确定性/batch-invariant | 同步 HTTP、假流式、无结构化输出/无 metrics | 中 | P2 |
| 13 | 多 LoRA | 多适配器批式服务 | —（未提及） | **无** | 新功能 | P3 |
| 14 | 硬件可移植 | NVIDIA/AMD/TPU/CPU | SM100 + Ascend 950 | CPU + Vulkan(逐算子) + CUDA(整模型) | 参考即可 | P4 |
| 15 | 确定性 | seed 可复现 | deterministic sampling + batch-invariant | 固定 seed 时 RNG 每步重置（会重复抽样） | 小改动 | P2 |

### 3.3 差距归因（为什么 GO 现在这样）

- **定位不同**：GO 的起点是"端侧/单机、零依赖、单文件 .TG、能在 8 GB 内存 PC 上跑 3B"，
  不是"数据中心多租户 serving"。它的 CPU 路径优化（bf16 direct / Q4 direct / 融合点积）
  在单序列场景是合理的；**但 CUDA 路径是 2026-10 才接线的"整模型驻留"最小实现**
  （`cuda/tgai_cuda_bridge.c:1-31` 自述此前的"GPU 版"算力 100% 在 CPU）。
- **没有独立调度层**：调度寄生在 `ThreadingHTTPServer + KV 槽池`里，天然做不了 batching。
- **所有"大改"都卡在同一个前提**：KV/attention 接口是"一条序列、连续 KV、Python 逐 token"，
  要上 PagedAttention/连续批处理必须动 C API 与 attention kernel，属于架构级改造。
- **训练侧能力反而更强**（CUDA Graph、bf16/int8 优化器、DP/EP 规划都在训练侧），
  推理侧因为"够用就先不动"，积累成了结构性差距。

---

## 4. 可落地升级路线（按 收益/风险/工作量 排序）

> 排序原则：**先拿"低风险高收益"的确定性收益，再动架构**。
> 每项给：改什么 / 收益 / 风险 / 工作量 / 验收（详见 §5 统一口径）。
> 工作量按"1 名熟悉该仓库的工程师"估算，含测试与文档。

### 4.0 总表

| 序 | 阶段 | 动作 | 收益 | 风险 | 工作量 |
|---|---|---|---|---|---|
| 1 | P0 | 版本对齐 1.0.20 → 1.0.35（或 cherry-pick 修复） | 质量/稳定性（温度、KV 守卫、竞态、503） | 低 | 0.5–1 天 |
| 2 | P0 | 服务层**真流式** + 断连取消 | TTFT 从"整段"降到"首 token" | 低 | 0.5–1 天 |
| 3 | P0 | CUDA 正确性收口（TG4/v4、V3 特性拒绝、head_dim、bias、mscale） | 消除"静默回退/静默算错" | 低–中 | 1–3 天 + 重编 |
| 4 | P1 | 采样下沉 C + seed 语义修复 | 去掉 Python 逐 token 开销；可复现 | 低–中 | 3–5 天 |
| 5 | P1 | **Batched decode（无分页）**：B 条序列一次前向 | decode 吞吐随 B 近线性（摊薄权重带宽） | 中 | 1–2 周 |
| 6 | P1 | **Paged KV + continuous batching** | 吞吐/显存/长上下文全面 | 高 | 3–6 周 |
| 7 | P1 | CUDA Graph 捕获 decode step | 去掉每层同步与 ~300 次发射 | 中–高 | 1–2 周（依赖 5/6） |
| 8 | P2 | chunked prefill + 跨请求 prefix cache | 长 prompt TTFT、多轮/共享系统提示 | 中 | 2–3 周 |
| 9 | P2 | KV int8/fp8 量化 + GPU bf16/fp8 权重 | 显存 2–4×↓，decode 带宽↓ | 中–高（精度） | 2–4 周 |
| 10 | P3 | multi-LoRA（加载/切换/并发） | 新业务能力 | 高 | 3–4 周 |
| 11 | P3 | LoopCD / 循环深度推理 | 新能力（需训练配合） | 高 | 2–4 周 |

### 4.1 P0-1 版本对齐（最高性价比）

- **改什么**：产线 `pip install tgai-orv==1.0.35`（或把 1.0.31 的 5 个修复 cherry-pick 进
  1.0.20 的 Python 层）；**注意 C 侧 KV 守卫需要重编 native 库**（`CHANGELOG.md:90-93`）。
- **收益**：`temperature` 恢复生效（当前所有温度设置都是无效的）、CPU KV 越界从
  "静默写坏内存"变"报错"、`last_logits` 竞态消除、过载变 503、DRY 采样提速。
- **风险**：低。1.0.31–1.0.35 已在 V100 上重编并做过 logits 逐位对比
  （`CHANGELOG.md:91-92`）；但 **TG4/version=4 与 CUDA 的兼容问题见 4.3**。
- **工作量**：0.5–1 天（含回滚 DLL 备份、按 `docs/ENGINEERING_STANDARD.md:99` 备份）。
- **验收**：同一 prompt、`temperature=0` 的 token 序列在升级前后**应不同**（旧版温度不生效）；
  `temperature=0/0.5/1.5` 三档输出的熵应显著不同；`tests/test_sampling_temperature.py`、
  `tests/test_kv_capacity_guard.py`、`tests/test_server_overload.py` 全绿。

### 4.2 P0-2 真流式 + 断连取消

- **改什么**：`server.py::_stream` 改为 `for tok in generate(...): send(delta)` 边生成边发；
  `BrokenPipeError` 时停止生成并归还槽（现在生成完才发，客户端断开也无法取消）。
  注意保持 1.0.31 的 `finish_reason`、槽归还 `finally`、首 token 失败回 500 语义。
- **收益**：TTFT 从"整段生成"降到"首 token"（当前等于 100% 生成时间），体感提升最大；
  配合断连取消可省无效算力。
- **风险**：低（该文件已有 SSE 发送骨架，只需前移）。历史教训：2026-10-13 曾因
  "流式 30 s 零字节"改成先算后发（`server.py:531-539`）——必须先在 V100 实测
  首字节时间，再删旧路径。
- **工作量**：0.5–1 天 + 实测。
- **验收**：`curl -N` 收到首字节时间 ≈ TTFT；`stream=true` 与 `false` 的最终文本逐字一致；
  客户端 kill 后服务端日志显示提前停止且 KV 池归还（`busy` 回到 0）。

### 4.3 P0-3 CUDA 正确性收口（**必做，否则后面优化都是空中楼阁**）

当前 5 个硬缺口（全部有代码证据）：

| # | 缺口 | 后果 | 证据 | 修法 |
|---|---|---|---|---|
| a | CUDA 桥只认 `magic=0x49414754` | TG4 模型 CUDA 静默回退 CPU | `cuda/tgai_cuda_bridge.c:116-120` | 增加 `TG4_MAGIC` 分支；或读取 `tg_config` 前先判断 |
| b | CUDA load 只接受 version 1/2/3 | version=4 的 V2.7 `.tg` CUDA 静默回退 | `cuda/tgai_cuda.cu:867-870` | 放开 4（布局同 v3，`tgai_format.h:55-64`） |
| c | CUDA 不支持 V3 的 AttnRes/QK-Norm，也不拒绝 | V3 模型 CUDA 静默算错 | `cuda/tgai_cuda.cu:900-1090` 无相关权重；`cuda/` grep 无实现 | 在 `tg_engine_cuda_init` 检查 `m->v3_flags`，非 0 就明确回退/报错，不接管 |
| d | `d_head = d_model / n_heads` | Qwen3 等 `head_dim≠d_model/nh` 的模型算错 | `cuda/tgai_cuda.cu:874` vs `tgai_engine.c:2282` | 用 `m->head_dim`（>0 时） |
| e | 无 q/k/v bias；NTK 扩展缺 YaRN mscale | 带 bias 的 Llama/Qwen2、长上下文与 CPU 不一致 | `cuda/tgai_cuda.cu:1470-1483`；`:1503-1507` | 加 bias 指针+kernel 或明确拒绝；attention 乘 mscale |
- **收益**：消除"看起来在跑 GPU、其实是 CPU / 算错"的隐性风险；产线模型兼容面扩大。
- **风险**：低（以"显式拒绝 > 静默错"为原则，先加守卫再逐个补功能）。
- **工作量**：1–3 天 + 重编 DLL + 数值对拍。
- **验收**：① `tg_load` 日志必须打印 `GPU forward: TAKEN OVER`（现在 TG4/v4 会打印
  `CPU fallback (failed to read model header)`）；② 同一 prompt、`temperature=0`，
  CUDA 与 CPU 的 token 序列**逐 token 一致**（V2.7 模型）；③ 构造一个 V3/Qwen3 权重文件，
  断言"拒绝接管并给出原因"，而不是静默错。

### 4.4 P1-1 采样下沉 C + seed 语义

- **改什么**：新增 `tg_sample(logits, vocab, params, recent_ids, out_tid)` C API（top-k/top-p/
  min-p/temp/penalty/DRY），Python 只传指针；修 `_sampling.py:243-246`：RNG 在会话/请求级
  创建一次，而不是每 token 重建。
- **收益**：去掉每 token 的 32k float numpy copy + argsort（GPU decode 时是固定开销）；
  为 batching 铺路（C 内采样才能和 batch decode 拼在一起）。
- **风险**：低–中（采样是"质量敏感"路径，必须与 Python 版逐位对拍；DRY 需要 token 文本，
  C 侧没有 sidecar tokenizer ⇒ 保留 Python 文本缓存或在 C 侧只做 penalty/top-k）。
- **工作量**：3–5 天。
- **验收**：同一 seed、同一 logits 序列，C 采样与 Python 采样**逐 token 相同**；
  固定 seed 跑两次输出完全一致；单 token 采样耗时的 p50 从 X 降到 Y（CUDA event 计时）。

### 4.5 P1-2 Batched decode（无分页，先吃"摊薄权重带宽"）

**为什么先做这个而不是直接上 PagedAttention**：GO 默认并发只有 4（`TGAI_KV_POOL_SIZE`，
引擎侧槽硬上限 16/64），且每条序列的 KV 是连续块；先用"多序列同一步 decode 拼成一次前向"
就能拿到最大头收益
（V2.7 权重 fp32 上卡约 11–12 GB，每 token 都要整份读一遍；B=4 时一次读权重算 4 个 token），
而改动面只有 attention kernel + 一个 C API，不动 KV 分配器。

- **改什么**：
  1. 新 C API `tg_forward_batch(model, ids[], n_seqs, caches[], cache_pos[], out_logits*)`；
  2. `cuda/tgai_cuda.cu` 新 kernel：`cuda_block_batch` —— QKV/FFN 用 `M=n_seqs` 的 GEMM
     （行 = 各序列当前 token），attention 用"每序列自己的 kv_ptr/kv_len/stride"的
     ragged kernel（`k_cache` 指针数组 + `kv_len` 数组由 host 侧 prepack 成 device 数组）；
  3. MoE：top-k 仍可 per-token，但把专家 GEMM 合成 `M=n_seqs` 或按专家分组（见 4.6）；
  4. Python：`server.py` 增加一个"batch 调度线程"（收集最多 B 个就绪请求 → 一次 forward_batch
     → 分发 logits → 各自采样）。
- **收益**：decode 阶段权重带宽被 B 摊薄；**预期**吞吐随 B 提升（V100 上 B=4 时 2–3×
  量级是合理预期，必须实测）。这也是 DeepInfer/vLLM 的第一性收益来源。
- **风险**：中（kernel 正确性、CUDA 流/同步、MoE 路由的分组实现）；对 CPU 路径不适用
  （CPU 已走多线程 + 单序列，先不改）。
- **工作量**：1–2 周。
- **验收**：B=1/2/4 的 decode tok/s 曲线（应单调上升）；**逐 token 对拍**：同 prompt 下
  batch 路径与单序列路径在 `temperature=0` 时 token 序列完全一致；`nvidia-smi` 显存
  增量 = B × 每槽 KV/工作区；P95 延迟不高于单序列 1.2×。

### 4.6 P1-3 Paged KV + continuous batching（结构性升级）

- **改什么**：
  1. 三处 KV 实现统一换成 **block allocator**（固定 `block_size=16`，
     `block_table[seq_id] = int32[]`）：CPU 的 `TGKVCache`（`src/tgai_engine.c:2864`）、
     CUDA 的 `CudaSlot`（`cuda/tgai_cuda.cu:81-90`）、Vulkan 的 `src/tgai_kv_cache.c:11-20`；
  2. attention kernel 按 block table gather K/V（`paged_attention_kernel`，每 block 16 token）；
  3. 调度器：Python 侧 `Scheduler`（或 C 侧）维护 running/waiting 队列，每 step：
     完成序列释放块 → 新请求预填（chunked，见 4.8）→ 凑 batch → forward_batch；
  4. `generate()` 从"自己跑完"退化为"向调度器提交请求 + 收流"。
- **收益**：显存碎片/浪费消除（长短期混跑）、并发上限从 4 提升到几十、
  多轮/多请求前缀可共享块（配合 4.8 的 prefix cache）。
- **风险**：**高**（改 KV 生命周期、跨请求共享、错误会静默污染上下文；项目历史上
  "跨请求复用 KV 读到脏数据"踩过坑，`server.py:185-197`）。必须配"块分配器单测 +
  attention 对拍 + 端到端 greedy 对拍"三道闸。
- **工作量**：3–6 周。
- **验收**：① 块分配器单测（分配/释放/复用/碎片，随机 10 万次操作后无重叠）；
  ② paged attention vs 朴素实现对拍（随机 Q/K/V、变长、跨 block，fp32 相对误差 ≤1e-5）；
  ③ 端到端：同一 prompt greedy 输出与单序列路径逐 token 一致；
  ④ 压测：N=16/32 并发、长短混跑的吞吐与 P95，显存不随上下文线性浪费。

### 4.7 P1-4 CUDA Graph（依赖 4.5/4.6）

- **改什么**：把"一次 decode step（B 条序列）"捕获成 graph；前提：
  ① 路由 D2H 必须消除（当前每层一次 `cudaMemcpyAsync + slot_sync`，`cuda/tgai_cuda.cu:1553-1559`
  在捕获窗口内非法）；② 所有 buffer 地址固定（复用槽内预分配）；③ 形状固定
  （batch size × 1 token）；④ 采样留在 Python 或 C 的图外。
- **收益**：去掉每层 `cudaStreamSynchronize`（28 层/step）与 ~300 次发射；
  **预期** decode 延迟显著下降，但**必须实测**（训练侧 CUDA Graph 在 V100 只有 4%，
  见 `docs/analysis/audit_cpu.md:69`；推理侧同步/发射占比更高，收益应更大，但不要预设倍数）。
- **风险**：中–高（图安全：无 D2H、无 cudaMalloc、无动态 shape；一旦捕获失败要有回退）。
- **工作量**：1–2 周（在 4.5 完成后）。
- **验收**：capture 成功/重放成功计数；重放 vs 非重放 greedy token 完全一致；
  CUDA event 计时 per-token 延迟下降；`TG_LAUNCH_*` 类统计（训练侧已有同类开关，推理侧需自建）
  显示发射数下降。

### 4.8 P2-1 chunked prefill + 跨请求 prefix cache

- **改什么**：prefill 按 `chunk_size`（如 512 token）切片，切片之间可插入其他序列的 decode
  （需要 4.6 的调度器）；prefix cache 用 block 哈希（vLLM 语义），命中即复用物理块。
- **收益**：长 prompt 的 TTFT 从"全量 prefill"降到"首 chunk"；多轮对话/共享系统提示
  跨请求命中，省掉重复 prefill（项目自己实测过 LCP 复用能把首 token 从 16–18 s 降到 0.6–1 s，
  见 `_session.py:626-631`，说明前缀复用的收益是真实的）。
- **风险**：中（块哈希正确性、与 paged KV 的引用计数）。
- **工作量**：2–3 周（含 4.6）。
- **验收**：2048/4096 长 prompt 的 TTFT 曲线；同系统提示 N 个请求的第 2..N 个
  prefill token 数应≈0（可用现有 `TGAI_STOP_TRACE`/自建统计）；greedy 输出不变。

### 4.9 P2-2 KV 量化（int8 / fp8）

- **改什么**：KV 存 int8（per-head per-token scale）或 fp8(e4m3)，attention kernel 反量化；
  CUDA 侧顺带把权重从 fp32 改为 bf16/fp16（或 W8A16），直接省 2× 带宽。
- **收益**：KV 显存 2–4×↓（8192 上下文从 1.88 GB 降到 ~0.5–0.9 GB）、
  decode 的权重/KV 带宽↓。
- **风险**：中–高（精度；项目已有 int8 训练优化器"有损"经验，必须用对拍闸门）。
- **工作量**：2–4 周。
- **验收**：KV 量化前后 logits 相对误差、greedy 输出 token 一致率（目标 ≥99%）、
  长上下文 PPL 退化 ≤0.5%；显存实测；`docs/` 里写清"有损/无损边界"（项目规范要求）。

### 4.10 P3-1 Multi-LoRA（新功能）

- **改什么**：
  1. 推理侧权重的"基座 + 适配器"间接层：`TGWeightEntry` 旁挂 adapter slot（rank r、alpha），
     Linear kernel 支持 `y = xW + (x A) B * scale`（或预合并到临时 delta 权重）；
  2. 多适配器并发：per-request adapter id，kernel 内按 token 分派（Punica 风格 batched）；
  3. 加载/切换 API：`tg_lora_load(path)` / `tg_set_lora(seq_id, adapter_id)`；
     Python `Model.load_lora()`/`ChatSession.set_lora()`。
- **可行性依据**：TG4 的 `NAM` 名字表已经能"按名枚举参数"（`read_tg.py:328,371-404`；
  `tgai_engine.c:2301-2359`），这是 LoRA 挂载的前置条件；v3 家族只有 FNV 哈希（不可枚举）。
- **收益**：一套基座服务多个定制模型（业务价值，不是吞吐）。
- **风险**：高（kernel 改动 + 显存 + 多租户正确性）。
- **工作量**：3–4 周。
- **验收**：单适配器：合并权重 vs 旁路增量，logits 相对误差 ≤1e-5；
  多适配器并发：A 请求 adapter1、B 请求 adapter2 的输出与各自单独跑**逐 token 一致**；
  显存 = 基座 + Σ adapter。

### 4.11 P3-2 LoopCD / 循环深度推理（新功能，给出精确落点）

> **定义假设**（仓库无 LoopCD 代码，按"推理期深度循环（looped depth / recurrent depth）"理解：
> 同一组层在推理时被重复执行 N 次，用额外深度换推理质量。若 LoopCD 的定义不同，
> 落点仍是下面这 5 个位置，语义按定义调整。）

**必须改的 5 个落点（全部给函数名 + 行号）**：

| # | 落点 | 现状 | 要做什么 |
|---|---|---|---|
| 1 | **CPU 层循环**：`src/tgai_engine.c::tg_forward()` 的 `:4671-4682` `for (i=0; i<nl; i++) transformer_block(...)` | 固定层序 | 改成 `for (iter=0; iter<loop_n; iter++) for (i=loop_start; i<loop_end; i++) transformer_block(..., iter)`；`ensure_work`（`:2810`）无需改（复用工作区） |
| 2 | **CPU 层函数**：`src/tgai_engine.c::transformer_block()`（`:4036`） | 每层写 KV（`:4140-4153`） | 增加参数 `int iter`（或 `int write_kv`）；**iter>0 时必须跳过 `cache->k/v` 写入**（否则同一位置被反复覆盖），或按 iter 分配独立 KV 区（见下"KV 语义"） |
| 3 | **CUDA 层循环**：`cuda/tgai_cuda.cu::tg_cuda_forward()` 的 `:1720-1721` `for (i=0; i<n_layers; i++) cuda_block(...)` | 固定层序 | 同上循环结构；注意 `slot_sync`（`:1629`）的同步点会随迭代次数线性增加，需评估 |
| 4 | **CUDA 层函数**：`cuda/tgai_cuda.cu::cuda_block()`（`:1459`） | KV store 在 `:1489-1496` | 增加 `iter/write_kv` 参数；iter>0 跳过 `kv_store_kernel`（只读 attention 复用已写入的 K/V） |
| 5 | **配置/API 贯通** | ① `TGHeader` 128 B 已满（`tgai_format.h:172-203`）；② v3 有 TLV extension 段（`tgai_engine.c:1834-1860` 的 `TG_EXT_TYPE_V3CFG`）；③ TG4 头有 `flags` 字段（`tg4.py:93-99`，引擎 `tg4_attach` 当前忽略） | 建议：**持久配置写 TLV extension（新 type）**，同时提供运行时 API `tg_set_loop_depth(model, start, end, n)`（仿 `tg_set_extend`，`tgai_engine.h:230`）+ Python `Params` 项（`params.py:42-77`）+ `_engine.py` ctypes 绑定 + `tg4.py/pack.py` 导出字段 |

**KV 语义必须先定（决定显存与正确性）**，三种方案：
- **A. 单次写 KV（推荐先做）**：循环只改 hidden state，K/V 只在第一遍写。
  语义 = "同一层权重复用 N 次，但上下文表示固定"；显存不变；对 decode 最省。
  风险：与训练时定义不一致时会掉质量。
- **B. 每迭代独立 KV**：layer 段 KV 显存 ×N。语义最接近"真的把网络做深"。
  实现：`slot_kv_reserve`（`cuda/tgai_cuda.cu:615`）按 `n_layers*N` 分配，
  layer_off 计算加 `iter` 维（`cuda:1491`、`:4141`）。
- **C. 只在 prefill/训练时循环，decode 不循环**：折中，实现最简单。

**其它必须一起处理的点**：
- **AttnRes 交互**：`attn_res_active/res_n_blocks` 是 per-forward 状态
  （`tgai_engine.c:4660-4669`, `:4300-4307`）。循环会让"收块"次数 ×N，
  `res_n_blocks < n_layers` 的上限（`:4302`）会挡住后续块 ⇒ 循环时必须
  **每个 iter 重置 `res_n_blocks`** 或把 block 上限改成 `n_layers*N`。
- **训练配合**：V2.7 权重不是按"循环深度"训练的，推理期硬加循环**大概率掉质量**。
  要么（a）对目标块做 loop-aware 微调；要么（b）只在 AttnRes/深度注意力块上循环
  （与 `docs/能力差距与优化路线图_20261009.md:403-407` 的 V3 前瞻一致）。
- **服务层**：`server.py` 需要把 loop 参数放进请求体/服务端默认；
  `_stream` 路径与 `finish_reason` 不受影响。

**验收**：① `loop_n=1` 时与现有实现 logits **逐位一致**（保证零回归）；
② `loop_n=2` 时 CPU 与 CUDA 输出一致（token 一致率 100%，greedy）；
③ 显存随 N 的增长符合所选 KV 方案（A: 不变；B: ×N）；
④ 质量：固定 20 条评测 prompt 的 PPL/人工评分随 N 的曲线（先确认不退化再加）；
⑤ 性能：per-token 延迟随 N 的变化曲线（应≈线性）。

---

## 5. 验收与基准协议（统一口径）

**所有升级共用一套测量协议**（项目已有"基准纪律"，见 `docs/ENGINEERING_STANDARD.md:116-120`、
`docs/BENCH_METHODOLOGY_2026_11_19.md`）：

### 5.1 环境与基线

- 硬件：**V100-PCIE-32GB**（产线同款）；模型：`TGAI_NB_V2.7_v4.tg`（6.06 GB，28L/1024/16 头/32779 词表/8192）。
- 软件：固定驱动/`tgai-orv` 版本；**每次升级先记录 `python -m tgai_go version` + DLL sha256**。
- 计时：**CUDA event**（Windows `time.time()` 粒度 15.6 ms 不可用，项目已踩过）；
  Python 侧用 `time.perf_counter()` 仅作交叉验证。
- 统计：每个配置 **3 次预热 + 20 次测量**，报 p50/p95；并发实验每档 60 s 稳态。

### 5.2 必测指标（每个升级都要报全）

| 指标 | 定义 | 测法 |
|---|---|---|
| TTFT | 请求发出 → 首个 token | `stream=true` 客户端记录首字节；非流式不能代表 TTFT |
| TPOT | 首 token 之后每 token 平均耗时 | `(总时间-TTFT)/(n_tokens-1)` |
| decode tok/s | 生成阶段吞吐 | `n_tokens/TPOT`，N=1 与 N=4/8 并发分别报 |
| prefill tok/s | prompt token 数 / prefill 时间 | 用 512/2048/4096 三档 prompt |
| 峰值显存 | `cudaMemGetInfo` 前后差 + `nvidia-smi` 采样 | 单序列/并发两档 |
| 正确性 | greedy 输出 token 序列 | 与"基线版本/CPU 参考"逐 token 比 |
| 稳定性 | 连续 500 请求无 5xx/无泄漏 | KV 池 `busy` 回 0、显存不单调上涨 |

### 5.3 各升级的专项验收（对照 §4）

| 升级 | 专项闸门 |
|---|---|
| P0-1 版本 | `pytest tests/test_sampling_temperature.py tests/test_kv_capacity_guard.py tests/test_server_overload.py`；importable `tgai_go.__version__` 记录 |
| P0-2 真流式 | 首字节时间 ≤ TPOT×2；`stream`/非 stream 文本逐字一致；kill 客户端后 2 s 内日志显示取消且池归还 |
| P0-3 CUDA 收口 | `tg_load` 日志判定；CUDA vs CPU greedy 逐 token 一致；TG4/v4/V3/Qwen3 四个样例的"接管/拒绝"矩阵 |
| P1-1 采样 | C vs Python 逐 token 一致；固定 seed 两次一致；采样耗时 p50 |
| P1-2 batched decode | B=1/2/4 吞吐曲线；batch vs 单序列 greedy 一致；显存增量=B×槽 |
| P1-3 paged KV | 块分配器单测；paged attention 对拍（≤1e-5）；端到端 greedy 一致；N=16/32 压测 |
| P1-4 CUDA Graph | capture/replay 计数；重放 vs 非重放 greedy 一致；延迟下降（CUDA event） |
| P2-1 chunk/prefix | 长 prompt TTFT；第 2..N 请求 prefill token 数≈0；greedy 不变 |
| P2-2 KV 量化 | logits 误差；greedy 一致率；PPL 退化；显存实测 |
| P3-1 LoRA | 合并 vs 旁路误差；多适配器并发隔离；显存 |
| P3-2 LoopCD | `loop_n=1` 逐位一致；`loop_n=2` CPU/CUDA 一致；质量/延迟曲线 |

### 5.4 回归门（每次提交）

- 全量 Python 测试（仓库自报 1.0.21 时 **1219 passed / 66 skipped**，`CHANGELOG.md:406`）：
  `pytest tests/ -q`。
- 引擎侧 C 测试：`tests/test_gpu_dispatch.c`、`tests/test_gpu_bridge.c`、
  `tests/test_kv_cache_gpu.c`、`tests/test_vk_kernels.c`（Vulkan 路径可作 CPU 替代验证）。
- **新增门槛建议**：任何"CUDA 接管/回退"的判定必须在日志里出现一行可 grep 的结论
  （项目原则"不许静默回落"，`tgai_engine.h:134-140`），并用脚本断言。

---

## 6. 不应声称 / 未验证（务必保留在对外口径里）

1. **没有实测过 CUDA 路径的推理吞吐**：本报告未运行 GPU；仓库里唯一相关的
   "N=8 吞吐 90.2 tok/s" 是 `server.py:163-166` 的**注释**，没有独立文档/脚本。
   任何"提升 X 倍"都必须先按 §5 实测。
2. **V100 产线实际形态未直接审计**：`run_tgaigo_server.py` 不在快照内；
   其使用的 `.so` 版本/模型文件 magic/version 未知。**上线前必须先用
   `python -m tgai_go info` + `tg_load` 日志确认 "GPU forward: TAKEN OVER"**；
   同时确认环境变量 `TGAI_USE_GPU=1` 已设置（否则 CUDA 桥直接走 CPU：
   `cuda/tgai_cuda_bridge.c:84-102`）。若日志是 `CPU fallback`，则当前实际的
   decode 速度就是 CPU 档（项目文档实测 V2.7 3B 约 11–15 tok/s，
   `docs/硬件支持矩阵_20261010.md`、`docs/交接文档_TGAI_GO与V2.7_20261009.md:247-293`）。
3. **`_native/*.dll` 是否含 1.0.31 的 C 侧 KV 守卫存疑**：源码注释自承
   "本机没有 cl/gcc/nvcc，_native/*.dll 仍是旧二进制"（`src/tgai_engine.c:4606-4607`）；
   1.0.31 CHANGELOG 又说已在 V100 重编（`CHANGELOG.md:90-93`）。以现场 sha256 为准。
4. **V3（AttnRes/QK-Norm）在 CUDA 上的行为是"未定义"**：代码既未实现也未拒绝，
   本报告按"会静默算错"处理；修复前不要在 CUDA 上跑 V3 模型。
5. **Gemma/ChatGLM/Mistral 滑窗只是枚举**，不要对外宣称支持。
6. **无 MLA/MTP/多 LoRA/EP/PD 分离**：不要按 vLLM/DeepInfer 的能力清单对外描述。
7. **训练侧 CUDA Graph 的负结果**（`docs/CUDA_GRAPH_FINDINGS.md:1-17`）不能直接套到
   推理侧；推理侧是否值得做必须实测。
8. **V100 的 flash attention 不可用**：V100 只有 `wmma.m16n16k16`/`mma.m8n8k4`，
   没有 fp16 的 `m16n8k8/m16n8k16`；本项目已核实"FlashAttention 至今不支持 Volta"
   （`CHANGELOG.md:389-392`）。因此"上 FlashAttention 提吞吐"在 V100 上**不成立**，
   应把力气放在 batching/减少同步/量化。

---

## 附录 A：关键证据索引（可逐条复核）

**Python 层**
- 版本/加载：`python/tgai_go/__init__.py:42, 69-90, 200-248`
- KV 句柄/槽/容量：`_engine.py:157-211, 227, 446-451, 653-698, 700-830`
- 生成循环/LCP/守卫：`_session.py:64-97, 112-166, 218-255, 337-495, 522-558, 717-730`
- 采样：`_sampling.py:28-66, 71-128, 133-246`；参数表 `params.py:42-77`
- 服务：`server.py:31-36, 42, 58-79, 96-156, 161-197, 199-314, 396-472, 528-615, 619-684, 678-683`
- 会话包装：`chat.py:47-103, 125-177`；训练入口 `api.py:1-27`
- 格式：`read_tg.py:20-35, 319-404`；`tg4.py:38-130`；`pack.py:49-150`

**CPU/C 引擎**
- `src/tgai_engine.h:82-101`（KV/forward API）、`:117-157`（preload）、`:230`（set_extend）
- `src/tgai_format.h:52-70`（magic/version/TG4）、`:82-130`（arch）、`:136-156`（dtype）、`:172-216`（头/权重表）、`:229-248`（命名）
- `src/tgai_engine.c:1791-2004`（block cache/v3 探测/head_dim）、`:2231-2376`（TG4）、`:2378-2736`（load）、`:2723-2734`（CUDA init）、`:2805-2926`（工作区/KV）、`:3585-3705`（RoPE/NTK/YaRN）、`:4036-4573`（transformer_block）、`:4140-4153`（KV 写）、`:4158-4227`（attention）、`:4310-4360`（稠密 FFN）、`:4362-4555`（MoE top-k）、`:4576-4744`（tg_forward/守卫/LM head）
- `src/tgai_kv_cache.c:11-116`（Vulkan 路径的连续 KV，不是 CUDA）

**CUDA**
- `cuda/tgai_cuda_bridge.c:84-139`（init/环境变量/magic 检查）、`:141-182`（forward，无锁）、`:237-241`（backend hooks）
- `cuda/tgai_cuda.cu:79-203`（槽/模型结构）、`:315-343`（moe_route）、`:349-418`（attention）、`:422-470`（kv store/relayout）、`:473-479`（gemm_f32）、`:615-679`（KV 扩容/清零）、`:790-836`（slots_init）、`:845-870`（fp32 权重/version 检查/`d_head`）、`:900-1131`（load）、`:1193-1318`（NTK 表）、`:1459-1631`（cuda_block）、`:1634-1744`（tg_cuda_forward）

**文档/证据**
- `CHANGELOG.md:63-93`（1.0.31 修复清单）、`:389-392`（V100 无 fp16 mma/FlashAttention）、`:406`（测试数）
- `docs/ENGINEERING_STANDARD.md:97-99`（产线边界）、`:116-120`（基准纪律）
- `docs/能力差距与优化路线图_20261009.md:397-414`（V3 前瞻：MLA/MTP）、`:466-504`（项目自己的优先级）
- `docs/analysis/audit_cpu.md:69`（训练侧 CUDA Graph V100 仅 4%）
- `docs/CUDA_GRAPH_FINDINGS.md:1-17`（训练侧 graph 负结果）
- `docs/交接文档_TGAI_GO与V2.7_20261009.md:397-420`（LoRA 不可交付记录）
- `cuda/tgai_cuda.cu:1092-1104`（V2.7 KV/工作区显存自述）

## 附录 B：复核命令（只读，可复现）

```powershell
# 1) 版本与安装态
python -c "import tgai_go; print(tgai_go.__version__, tgai_go.native_dir())"

# 2) 校验"无分页/无 graph"
Get-ChildItem .\src,.\cuda -Recurse -Include *.c,*.h,*.cu |
  Select-String -Pattern 'paged|block_table|cudaGraph'

# 3) 校验 CUDA 头限制
Select-String -Path .\cuda\tgai_cuda_bridge.c -Pattern '0x49414754'
Select-String -Path .\cuda\tgai_cuda.cu -Pattern 'unsupported format version'

# 4) 校验无 LoRA / 无 MTP
Get-ChildItem .\src,.\cuda,.\python\tgai_go -Recurse -Include *.c,*.h,*.cu,*.py |
  Select-String -Pattern 'lora|adapter|speculative|mtp'

# 5) 安装版与仓库 diff（本机已有 1.0.20）
python <临时脚本> site-packages\tgai_go .\python\tgai_go
```
