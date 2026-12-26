# R180 — V100 同精度基线：PyT fp32 满配置 91.7–103.3 s/步 vs ORV 90.0–101.3 s/步

> 新目标（goal round 1）第一件事：把「速度对齐 PyT」的参照物从**跨精度**换成 **V100 上 PyT fp32 同精度**。
> 之前只有 5090 的 PyT fp32（29.34s）与 V100 的 PyT amp16（56.22s）；**V100 PyT fp32 从未测过**。
> 本轮在 V100 实测 PyT fp32 满配置 3 步 + ORV 同配置 3 步（全新跑，当前 HEAD `32e3f2b`）。

## 配置（两边一致）

`save_v3_1_5b`（1.5267B 参 / 16L 16E top2 / d1024）、seq 1024、B4×48（=192 seq = 196608 tok/opt-step）、
Muon（lr 0.042, match_rms_adamw, ns=5, ns_dtype=fp16, state=fp16）+ AdamW（lr 5.2e-4）、wd 0.1、momentum 0.95、
clip 1.0、warmup 2000、min_lr_ratio 0.02、grad_ckpt、ce_chunk 512、qk_telemetry 4、seed 42、
数据 `D:\TGAI-V3-1.5B\01_corpus\packed_1024\train`（1328 分片 / 5,311,451 窗口，真实全量生产集）。

## 结果

| | step0 | step1 | step2 | mean | median | 备注 |
|---|---:|---:|---:|---:|---:|---|
| **PyT fp32** | 91.707s | 92.012s | 103.342s | **95.69s** | 92.01s | 平均 tok/s 1998.8；peak 25.91 GB |
| **ORV fp32** | 90.034s | 99.139s | 101.323s | **96.83s** | 99.14s | tok/s 2183.7/1983.2/1940.4；peak_live 18.05 GiB |

- **V100 同精度下 ORV ≈ PyT fp32**：mean 比 **1.012×**（ORV 慢 1.2%），median 比 1.077×，tok/s 比 2035.8/1998.8 = 1.019（ORV 略快）。
  **差异在 3 步 run 的噪声范围内**（两边都有一步 ~10% 的抖动：PyT step2 103.3s，ORV step1/2 99.1/101.3s）。
- 结论替换旧口径：**V100 上「ORV 比 PyT 慢 1.68×」是跨精度比（vs PyT amp16 56.22s）**；同 fp32 下 **V100 基本打平**。
  5090 的同精度 1.34× 差距（39.3 vs 29.3s）仍在（5090 已失效，无法复测）；V100 上目前**没有 1.34× 的落后**。
- 下一步的速度大头不在 fp32 路径：**PyT amp16 V100 生产日志 56.22s/步 ≈ fp32 的 1.64×** → 真 AMP 才是 V100 的主要杠杆（同时是目标 ③）。
- 内存口径不可直接比：ORV 的 `peak_live=18.05 GiB` 是自有统计，PyT `peak_gb=25.91 GB` 是 torch allocator；不做比较。

## 附：V100 PyT `--amp fp32` 的 aux bug（已修）
V100 的 `D:\TGAI-V3-1.5B\03_src\train_v3.py` fp32 分支 `total=(loss+self.model.aux_loss())*scale` 之后
`return float(loss.item()), float(aux.item())` 但 fp32 分支没给 `aux` 赋值 → `UnboundLocalError`（5090 上 R52 已知，未回传到 V100）。
已修：`aux = self.model.aux_loss(); total = (loss + aux) * scale`；备份 `train_v3.py.bak_r180_auxfix`。

## 证据路径（V100）
- `D:\orv_r133\_r180_pyt_fp32\{run.log, _history.json}` — PyT fp32：step_sec 91.707/92.012/103.342，fwd_ms 1918/2069/2057，opt_ms 1240/1362/1368，peak_gb 25.905
- `D:\orv_r133\_r180_orv_fp32\{run.log, result.json, train_log.jsonl}` — ORV：loss 11.700353/11.702035/11.696882，gnorm 0.820/0.834/0.836，90.034/99.139/101.323s
  （默认随机初值 seed 42；**不是**同 PyT-init 的漂移对拍照，仅速度基线）

## 下一步（快）
1. **V100 ORV `--amp gemm` / `--amp both` 的 A/B**（真 AMP：autocast fp16）：先测速度/显存/质量（loss、gnorm、step 轨迹）。
2. 若 AMP 有效 → 以 PyT amp16 56.22s 为靶子；再定位 autocast 在 V100 上「0.89× / 不省显存」的坑（R140 小 MLP 的结论，需在真模型重测）。
3. step1 漂移：同 PyT-init 的 V100 2–3 步对照（先大后小）+ 离线 gdump 归因。
