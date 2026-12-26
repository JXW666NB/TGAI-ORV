# R140 — V100 AMP 速度 / 显存测量（ORV fp32 vs ORV autocast fp16 vs torch fp32 vs torch amp16）

> 补 R139 端到端之后 AMP 的第三块：「与 PyT amp16 对拍质量、显存、速度」里的**显存 + 速度**。
> 配置同 R139：B=1024, D=H=V=512（M*K*N=2²⁸）；`h=relu(x@W1); logits=h@W2; CE; AdamW lr=1e-3`；
> 3 步 warmup + 20 步计时（整步：zero_grad+fwd+CE+backward+opt.step）。V100-PCIE-32GB。

## 1. 默认设置（TG_CE_FAST 未开 = 精确 numpy 分块 CE）

| | ms/step | peak live / alloc | 备注 |
|---|---:|---:|---|
| ORV fp32 | **4.18** | **19.0 MiB** peak_live（+cached 20.0） | |
| ORV autocast fp16 | **4.68** | **21.5 MiB** peak_live（+cached 22.5） | **0.89×（反而慢）** |
| torch fp32 | 0.67 | 34.3 MiB peak_alloc（reserved 52.0） | |
| torch amp16 | 0.74 | 30.8 MiB peak_alloc（reserved 54.0） | 0.91×（也慢） |

### 分阶段（ms，10 步均值，每阶段 sync）

| | fwd | CE | bwd | opt | total |
|---|---:|---:|---:|---:|---:|
| ORV fp32 | 0.17 | **1.57** | **2.36** | 0.13 | 4.23 |
| ORV autocast fp16 | 0.14 | **1.89** | **2.67** | 0.13 | 4.82 |
| torch fp32 | 0.18 | 0.06 | 0.33 | 0.31 | 0.88 |
| torch amp16 | 0.14 | 0.06 | 0.28 | 0.28 | 0.76 |

**结论（默认路径）**：ORV 的 step 时间被默认的**精确 numpy 分块 CE**（前向 1.57 + 反向大幅）吃掉；GEMM 本身 fwd 0.17 与
torch 0.18 基本持平。autocast 后 CE+bwd 反而更慢（1.89/2.67），整体 0.89×。

## 2. TG_CE_FAST=1（可选快速 CE：CUDA ce_fwd_terms/ce_bwd 分块，默认关）

| 运行 | ms/step（bench 一次） | ms/step（breakdown 一次） |
|---|---:|---:|
| ORV fp32 | 1.15 | 1.24 |
| ORV autocast fp16 | 1.09 | 1.13 |
| torch fp32 | 0.68 | 0.83 |
| torch amp16 | 0.74 | 0.76 |

- ORV autocast 相对 ORV fp32：**1.05×**（bench）/ **1.10×**（breakdown）。
- 打开 fast CE 后 ORV 从 4.2 → ~1.1–1.2 ms/step；剩下的大头是 CE 0.62ms（仍是 torch 0.06 的 ~10×）与 Python/launch 开销。
- ORV 仍比 torch 慢（本小配置 ~1.5×：0.67–0.83 vs 1.1–1.2 ms）。
- **测量噪声**：两次独立运行同配置差 ~5–8%（1.15 vs 1.24）；小配置下不算精确。
- torch autocast 在这小配置也没提速（0.91–0.92×）——小矩阵下 cast/调度开销占比大。

## 3. 显存

- ORV autocast 的峰值 **21.5 MiB > fp32 19.0 MiB（+13%）**：当前 autocast 只是把 GEMM 输入舍入 fp16，
  **没有低精激活存储**，fp16 scratch（`_fp16_scratch`）反而多占内存。**「激活低精存储省显存」尚未实现**（bf16_act_store 是另一条开关）。
- torch amp16 的 peak_alloc 34.3 → 30.8 MiB（−10%）。
- 口径：ORV `pool_stats().peak_live_bytes`（本进程池账本，不含 CUDA context）；torch `max_memory_allocated()`
  （不含 allocator cache；reserved 52–54 MiB）。两者相近但非同一把尺。

## 4. 边界 / 不声称

- 这是**小 MLP**（B1024, 512²）基准，不是 LLM / 全模型；不可外推到大模型的 AMP 加速比。
- 只测了 1 组配置、每项 1 次（加 breakdown 1 次）；方差 5–8%。
- 内存只测了"峰值"，没测长序列激活/梯度生命周期。
- 「与 PyT amp16 质量对拍」见 R94（logits rel 6.6e-4 vs torch ac 8.8e-4；全参数梯度误差均小于 torch ac）。
- 本轮无代码改动，纯测量 + 文档。
