# Round 26：CE/RMSNorm 对齐后 CSA 6 步生产对拍复测 + RMSNorm backward 差距（2026-12-21）

> 本轮**不改代码**：复测 Round 24/25 之后（分块 32-thread CE + vector_norm RMSNorm 前向）
> 的 CSA 6 步生产对拍，并与最新旧基线（`r20_csa_multistep_prod_parity_summary.json`）比较；
> 同时补测 RMSNorm backward 对拍，明确下一步。
> 证据：`docs/measurements/parity_20261221/r26_*`；脚本：`csa_multistep_prod_parity.py`（复用）、
> `rmsnorm_backward_probe.py`（新）。

## 1. CSA 6 步生产对拍（d128 / 3CSA+1global / MQA / hetero RoPE / SWA32 /
## attn_res / quantile MoE / aux+z / MixedMuon+AdamW / cosine LR；seq64 B2）

运行结果（`r26_csa_multistep_after_ce_rmsnorm_raw.txt`）：

### A) 生产精度 `ns_dtype=fp16, state_dtype=fp16`

| step | loss_rel 旧 r20 → 新 r26 | gnorm_rel 旧 → 新 |
|---:|---:|---:|
| 0 | 1.024e-7 → **3.369e-8** | 4.33e-8 → 2.25e-8 |
| 1 | 2.556e-7 → 6.107e-6 | 6.75e-5 → 3.10e-5 |
| 2 | 1.534e-5 → 8.675e-6 | 4.41e-4 → 5.88e-5 |
| 3 | 5.170e-5 → 3.802e-5 | 8.73e-4 → 4.24e-4 |
| 4 | 2.459e-5 → 1.856e-5 | 5.39e-4 → 1.40e-3 |
| 5 | **1.116e-4 → 1.452e-5** | 7.03e-4 → 1.11e-3 |

| 指标（step5） | 旧 r20 | 新 r26 |
|---|---:|---:|
| weights max_abs | 2.430e-3 | **2.205e-3** |
| weights max_rel | 2.535e-2 | **2.194e-2** |
| muon_state max_abs | 2.899e-3 | **1.465e-3** |

- final loss_rel 改善约 **7.7×**；weights / muon state 也改善；但 gnorm 末步略差（同量级），
  且 step1 loss 反而变大；这是 **fp16 NS 归一化边界翻转** 导致的高步进非单调（仍不可作为
  “严格验收通过”）。生产 fp16 路径要继续攻。

### B) 严格路径 `ns_dtype=fp32, state_dtype=fp32`

| step | loss_rel 旧 r20 → 新 r26 | gnorm_rel 旧 → 新 |
|---:|---:|---:|
| 0 | 1.024e-7 → **3.369e-8** | 4.33e-8 → 5.54e-8 |
| 1 | 4.58e-8 → **2.30e-8** | 6.94e-8 → 2.64e-8 |
| 2 | 3.91e-8 → 3.91e-8 | 3.20e-7 → 1.09e-8 |
| 3 | 2.452e-7 → **3.72e-8** | 1.91e-7 → 8.14e-7 |
| 4 | 1.565e-7 → **5.07e-8** | 6.25e-7 → 7.49e-7 |
| 5 | 1.137e-7 → 1.666e-7 | 1.97e-6 → 2.24e-6 |

| 指标（step5） | 旧 r20 | 新 r26 |
|---|---:|---:|
| weights max_abs | 2.290e-6 | **1.876e-6** |
| weights max_rel | 2.179e-5 | **1.785e-5** |
| muon_state max_abs | 1.434e-6 | **1.090e-6** |

- 严格路径仍保持 **loss ~1e-8~1e-7、gnorm ~1e-8~2e-6、weights max_rel ~1.8e-5**；
  step0/1/3/4 改善；weights/muon state 改善；gnorm 末步仍在 2e-6 量级（6 步 fp32 NS/GEMM
  舍入累积，和旧版同一量级，非系统性翻转）。

> 说明：两个路径的步进非单调，原因仍是 fp16/边界与 1e-7 级梯度差；本表只陈述新旧
> 同脚本复测结果，**不会**用单一好 step 作为通过结论。

## 2. RMSNorm backward 对拍（仍走旧 `rmsnorm_bwd`，未对齐 vector_norm autograd）

`rmsnorm_backward_probe.py`（新；`r26_rmsnorm_bwd_raw.txt`）：
前向 `V.rmsnorm_orv` 已是新 vector_norm 内核；反向仍调用旧 `rt.rmsnorm_bwd`。

| rows×d | dx max_rel | dx eq_frac | dw max_rel | dw eq_frac |
|---|---:|---:|---:|---:|
| 128×1024 | 1.65e-7 | 0.450 | 3.17e-7 | 0.137 |
| 2048×64 | 1.51e-7 | 0.407 | 5.03e-7 | 0.047 |
| 128×256 | 1.76e-7 | 0.429 | 4.40e-7 | 0.078 |
| 128×128 | 2.22e-7 | 0.404 | 2.71e-7 | 0.078 |

- 反向与 PyTorch vector_norm RMSNorm autograd 还差 **1.5–2.2e-7 (dx)**、**2.7–5.0e-7 (dw)**；
  旧 `rmsnorm_bwd` 的 `rstd` 仍是 pow.mean 路径，且公式/归约顺序不是 PyTorch 的组合反向。
- 这是“绝对对齐”剩下的明确算子级缺口：**Round 27 先做**。

## 3. 本轮结论 / 下一步

1. Round 24/25 的 CE/RMSNorm 前向对齐确实传递到多步：严格 fp32 路径 weights 最大相对
   差 2.18e-5 → **1.78e-5**；生产 fp16 路径 final loss_rel 1.12e-4 → **1.45e-5**、
   weights 2.54e-2 → **2.19e-2**、muon state 2.90e-3 → **1.46e-3**。
2. 仍未达“绝对对齐”的部分：
   - **RMSNorm backward**（2e-7 / 5e-7，本轮已量化）；
   - **fp16 NS 归一化边界翻转**（生产 fp16 路径）；需要让 `ns_dtype=fp16` 的 L2 归一化
     逐位对齐 PyTorch `torch.norm` 的 ReduceConfig（Round 16 部分做过，仍有边界差）或按
     生产验收改用 fp32 NS；本轮未改。
   - 6 步 fp32 的 gnorm 末步 ~2e-6（可继续追）；
   - 1.5B 生产配置多步 / 满负荷（WHEA）、AMP/sorted/ce_chunk512/grad_ckpt 严格对拍。
3. 本轮无代码改动；只新增探测脚本与数据、文档。

命令（V100，cwd=repo）：
```
C:\Python311\python.exe -u D:\orv_work\orv_1036\lab\rent\parity_remote\csa_multistep_prod_parity.py
C:\Python311\python.exe -u D:\orv_work\orv_1036\lab\rent\parity_remote\rmsnorm_backward_probe.py
```
