# R181 — V100 真 AMP A/B：ORV `--amp gemm` 70.6–71.4 s/步（比 fp32 的 96.8s 快 1.36×）

> 接 R180 的 V100 同精度基线（ORV fp32 96.83s ≈ PyT fp32 95.69s）。
> 本轮：**ORV `--amp gemm`（T.amp_on fp16，fp16 权重影子缓存，登记 1090 个参数）** 同配置 3 步；
> 同时后台启动 **V100 PyT amp16** 3 步（同配置，公平的 amp 对 amp 比较，结果下一轮补）。

## ORV `--amp gemm`（seed42 默认初值，其余同 R180）

| step | loss | gnorm | sec | tok/s | peak_live |
|---:|---:|---:|---:|---:|---:|
| 0 | 11.700650 | 0.827 | 70.631 | 2783.6 | 21.00 GiB |
| 1 | 11.702381 | 0.853 | 70.841 | 2775.3 | 21.00 GiB |
| 2 | 11.697658 | 0.850 | 71.396 | 2753.8 | 21.00 GiB |

- 对照 R180 ORV fp32：90.034 / 99.139 / 101.323（mean 96.832；tok/s 2035.8；peak_live 18.05 GiB）
- **速度**：mean 70.958s vs 96.832s → **1.365× 提速**；tok/s mean 2770.9 vs 2035.8 → 1.361×
- **显存**：peak_live 21.00 vs 18.05 GiB（+2.95 GiB：fp16 权重影子缓存），V100 31.9GB 可容纳（nvidia-smi 峰值 31.4/32.8 GB）
- **质量（同 seed 同初值，step 0–2）**：
  - loss：+2.97e-4 / +3.46e-4 / +7.76e-4（rel 2.5e-5 / 3.0e-5 / 6.6e-5）
  - gnorm：0.827/0.853/0.850 vs 0.820/0.834/0.836 → +0.85% / +2.3% / +1.7%
  - 与 step1 漂移的量级（loss 1.3e-4 / gnorm 1.07%）相同 → **不能用「gnorm 差」直接判 AMP 质量坏**；
    需要 PyT amp16 的同配置对照（本轮已启动 `_r180_pyt_amp16`，下一轮比）与更长程 loss 轨迹。
- 与 PyT amp16 生产日志 56.22s/步 相比：ORV amp gemm 仍 1.26× 慢 → 待本轮 PyT amp16 自测确认后定靶。

## PyT amp16 V100 同配置 3 步（本轮补测，公平 amp 对 amp）

| step | loss | gnorm | sec | tok/s |
|---:|---:|---:|---:|---:|
| 1 | 11.6705 | 0.782 | 60.596 | 3240 |
| 2 | 11.6711 | 0.811 | 55.682 | 3379 |
| 3 | 11.6678 | 0.833 | 55.354 | 3435 |

- mean **57.21s/步**；平均 tok/s 3280.4；peak 25.93 GB；fwd_ms ~1.1s、opt_ms ~1.2s（PyT 口径）
- **ORV amp gemm 70.96s vs PyT amp16 57.21s → ORV 仍慢 1.240×**
- PyT fp32 95.69 → amp16 57.21 = **1.67× 提速**；ORV fp32 96.83 → amp gemm 70.96 = **1.365×**
  → ORV 的 AMP 收益只有 PyT 的 ~一半，还剩 ~24% 的差距要追
- 质量（各自同 init 对各自 fp32）：PyT amp16 gnorm 0.782/0.811/0.833 vs fp32 0.777/0.809/0.838（+0.64%/+0.25%/−0.6%），
  loss rel ~3.4e-5 → 与 ORV amp 的扰动幅度（+0.85%/2.3%/1.7%，loss 2.5e-5–6.6e-5）**同量级**；
  **AMP 质量差异目前看属正常 fp16 舍入级**，但需更长程（10 步）loss 轨迹确认。

## `--amp both`（gemm+mlp）没有额外收益

| | step0 | step1 | step2 | mean | loss 轨迹 | gnorm |
|---|---:|---:|---:|---:|---|---|
| amp gemm | 70.631 | 70.841 | 71.396 | 70.96 | 11.700650/11.702381/11.697658 | 0.827/0.853/0.850 |
| amp both | 70.782 | 71.307 | 71.606 | 71.23 | 11.700650/11.702442/11.697742 | 0.827/0.842/0.829 |

→ 与 gemm 同速（差 0.3s≈噪声），loss 第 1/2 步略不同（~2e-5 rel）。**结论：用 `--amp gemm` 即可；`--amp both` 不必开。**

## 阶段拆解（`TG_DP_TIMING=1`，amp gemm 1-step，`_r182_orv_amp_gemm_timing`）

`[phase] fwd=15.9548s bwd=52.3676s opt=2.2366s total=70.6736s rest=0.1147s`

| 阶段 | ORV fp32 (R51) | ORV amp gemm | 变化 |
|---|---:|---:|---:|
| fwd | 24.53s | **15.95s** | 1.54× 快 |
| bwd | 67.82s | **52.37s** | 1.30× 快 |
| opt | 2.27s | **2.24s** | 持平 |
| total | 94.7s | **70.67s** | 1.34× |

- 与 PyT amp16 (57.21s) 的 13.5s 差距：主要在 bwd（52.37s = 74% 的总时间，含 grad-ckpt 重算）。
  PyT 日志的 fwd_ms=1.1s / opt_ms=1.2s 是其 Trainer 自己的口径（非完整 fwd），不可直接比 — 需要读 PyT 源码确认其计时定义，
  或在 PyT 侧按同一口径（整 fwd / bwd / opt）插桩，才能说差距在哪个阶段。
- 观察：bwd 52.37s ≈ fwd 15.95s × 3.3 → grad_ckpt 重算 + backward 的占比很高；下一步可看 checkpoint 重算是否有明显冗余
  （如重算缓存 QKV/QK-norm/RoPE 的加速点）。

## 证据（V100）
- `D:\orv_r133\_r180_orv_amp_gemm\{run.log, result.json, train_log.jsonl}` — losses [11.70064992, 11.70238117, 11.69765755]
- `D:\orv_r133\_r180_pyt_amp16\{run.log, _history.json}` — step_sec 60.596/55.682/55.354，peak 25.93GB
- 对照 `_r180_orv_fp32/`、`_r180_pyt_fp32/`（R180）

## 下一步
1. 试 `--amp both`（gemm+mlp）/ `--amp-no-cache`，看还能不能靠近 57.2s。
2. 若不够 → 用分段 profile（fwd/bwd/opt）定位 ORV amp 慢在哪（PyT amp16 fwd_ms 1.1s vs ORV 的 R51 fp32 fwd 24.5s 口径待统一）。
3. AMP 质量长程确认（10 步 loss 轨迹）+ step1 漂移同初值对照。
