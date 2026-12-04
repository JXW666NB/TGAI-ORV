# micro-batch 与 GPU 利用率实测（RTX 4090 48GB，2026-12-04）

问题：seq512/batch1 时 ORV 与 PyT 的 GPU 利用率都只有 ~44%，如何"不让 GPU 空转"。
方法：`nvidia-smi dmon` 每秒采样 SM 利用率；`TG_LAUNCH_STATS=1` 统计每步 kernel 发射；
`TG_LAUNCH_TRACE=1` 按 Python 调用栈归因；吞吐用 `6·P·tokens/step_time` 折算 TFLOPS。

## 1. 每步 kernel 发射与归因（1.71B / 24L，batch=1）

每步 **6,833** 次发射。按调用点归因（2 步 13,666 次，`<-` 为调用栈）：

| 次数 | 调用点 | 说明 |
|---:|---|---|
| 1,348 | `add_ <- _acc <- bw` | **梯度累加：每个参数张量一次发射**（≈674/步）|
| 1,108 | `mul_bcast <- bw` | AttnRes 残差反向的广播乘 |
| 668 | `cat_place <- cat <- block_attn_res_cat` | AttnRes 每层两次拼 block |
| 526 | `cat_extract <- bw` | cat 反向切片 |
| 384×2 | `transpose2d/permute <- _matmul_cuda` | GEMM 前 materialize 转置 |
| 384 | `mul_bcast <- v3_rope` | RoPE |
| 384×3 | `index_gather / situ_glu / cat_place <- moe_dispatch_orv` | MoE 每专家 3 次发射 |

**6.8k 次发射 ≈ 20–30 ms（3–4 µs/次），占 b1 步时 414 ms 的 <7%** ⇒ 发射不是主瓶颈，
空转主因是每步工作量太小（512 token）。

## 2. 修掉一个 batch 相关的真实低效（本次改动）

**现象**：B>1 时每步发射数涨到 12,819（1.88×），吞吐却不随 batch 上升
（3.32B b2 只有 507 tok/s = b1 的 1.04×）。

**根因**：`block_attn_res_cat`（AttnRes 打分向量化版）当时为保守对 **B>1 回退到逐 block
Python 路径**（`block_attn_res_fast` + list-comp），每层两次调用 × 13 blocks × 7 算子。

**修复**：cat 后把 `[NB*B, Tn, D]` 当作「块主序」的 `[NB, B*Tn, D]` 整批运算
（softmax 沿块维归一 → 加权求和 → reshape 回 `[B,Tn,D]`），并加**工作集内存预算**：
整批临时量 >128 MiB 时仍走逐块路径（3.32B/b8 实测整批反而更慢，标准的 chunk 策略）。
**B=1 操作序列不变**：1.71B step0 loss = 11.627409 与修改前 sweep 完全一致。

效果（24L=1.71B）：

| batch | 修复前 | 修复后 | 变化 | 每步发射 |
|---:|---:|---:|---:|---:|
| 1 | 0.414 s / 1,237 tok/s | 0.418 s / 1,226 | — | 6,833 |
| 2 | 0.646 s / 1,586 | **0.522 s / 1,960** | **+24%** | 6,929（原 12,819）|
| 4 | 0.886 s / 2,312 | **0.808 s / 2,536** | +10% | 6,929 |
| 8 | 1.453 s / 2,818 | 1.432 s / 2,860 | +1.5% | 6,929 |

## 3. micro-batch 放大 = 提高利用率最直接的手段

### 1.71B（24L，修复后）

| batch | 步时 | 吞吐 | TFLOPS | 峰值显存 |
|---:|---:|---:|---:|---:|
| 1 | 0.418 s | 1,226 tok/s | 5.0 | 19.01 GiB |
| 2 | 0.522 s | 1,960 tok/s | 8.0 | 19.34 GiB |
| 4 | 0.808 s | 2,536 tok/s | 10.4 | 20.14 GiB |
| 8 | 1.432 s | **2,860 tok/s** | 11.7 | 22.02 GiB |

### 3.32B（48L，修复后）

| batch | 步时 | 吞吐 | TFLOPS | 峰值显存 | fwd / bwd |
|---:|---:|---:|---:|---:|---|
| 1 | 1.046 s | 490 tok/s | 10.0 | 35.74 GiB | 0.558 / 0.397 s |
| 2 | 1.396 s | 733 tok/s | 15.0 | 36.22 GiB | 0.853 / 0.452 s |
| **4** | **2.259 s** | **906 tok/s** | **18.6** | **37.30 GiB** | 1.450 / 0.715 s |
| 8 | 4.31–4.57 s | 896–950 tok/s | 18.4–19.4 | 39.74 GiB | 2.87 / 1.60 s |
| 16 | 12.29 s | 667 tok/s | 13.4 | 44.65 GiB | 8.98 / 3.19 s |

- **b1→b4：吞吐 1.85×，TFLOPS 10.0→18.6**，显存只 +1.6 GiB。
- b16 断崖（fwd 8.98 s）**与分配器无关**：`TG_POOL_GB=45 TG_ALLOC_GUARD_GIB=2` 放宽后仍 12.66 s
  ⇒ 是更大 batch 下内核/调度效率问题；实践上限取「峰值 ≤40 GiB」。

## 4. 与 PyT 的同尺寸对照（PyT harness 已加 `--batch`）

| 3.32B | ORV 步时 | ORV 吞吐 | ORV 峰值 | PyT 步时 | PyT 吞吐 | PyT 峰值 |
|---|---:|---:|---:|---:|---:|---:|
| b1 | 1.046 s | 490 tok/s | 35.74 GiB | 1.04 s | 492 tok/s | 35 GiB |
| b2 | 1.396 s | **733 tok/s** | 36.22 GiB | 1.20 s | 853 tok/s | 40 GiB |
| b4 | 2.259 s | **906 tok/s** | 37.30 GiB | **OOM** | — | — |
| b8 | 4.31–4.57 s | 896–950 tok/s | 39.74 GiB | **OOM** | — | — |

- **PyT 在 b4 就 OOM，ORV 能到 b8**；
  取各自可行最优：ORV b4 = **906 tok/s / 37.3 GiB** vs PyT b2 = **853 tok/s / 40 GiB**
  ⇒ ORV **吞吐 +6%、显存 -2.7 GiB**（"又快又省"）。
- 1.71B 上 ORV b8 = 2,860 tok/s（22 GiB），PyT 同尺寸未测 batch>1（趋势相同：batch 越大越省显存越占优）。

## 5. 建议（容量规则，不写死路径）

1. **micro-batch 取「峰值 ≤ ~40 GiB」的最大值**：3.3B → **b4**（37.3 GiB，906 tok/s）；
   1.7B → b8（22 GiB，2,860 tok/s）；5.07B（38.6 GiB @b1）→ b1，显存允许再试 b2。
2. **不要让峰值逼近 44 GiB**：b16 到 44.65 GiB 时前向慢 3.1×，且不是分配器能救的。
3. 下一步通用融合（按发射量排序，全部与尺寸无关）：
   ① 梯度累加批量化（674 发/步）② MoE dispatch 三连（576 发/步）
   ③ AttnRes cat/切片（~600 发/步）④ RoPE 融合（192 发/步）⑤ GEMM 转置融合（384 发/步）。
4. CUDA Graph 不考虑：`docs/CUDA_GRAPH_FINDINGS.md` 已实测判定不可行（arena 只增不减）。
