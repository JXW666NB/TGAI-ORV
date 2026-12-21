# Round 44：满配置 step0 exact vs `TG_CE_FAST=1` vs PyT 生产日志参照

> 接 Round43（zero-row RMSNorm bwd 修复后 V100 空闲、推理停止）。本轮补测满配置 fast CE 端到端，
> 并对照 PyT 生产日志首步。证据：`r44_full_fast_result.json`、`r44_full_fast_train_log.jsonl`
> （exact 为 `r43_full_*`；PyT 日志 `D:\TGAI-V3-1.5B\04_runs\_v3_main_20261018\_train.log`）。

## 1. 满配置 B4×48 / seq1024 step0（192 seq, 196608 tok/step）

| 项目 | exact（R43） | `TG_CE_FAST=1`（本轮） | 旧 R17（2026-12-16） | PyT 生产日志 step1 |
|---|---:|---:|---:|---:|
| status | ok | ok | step0 后 WHEA | — |
| loss | 11.70033038 | 11.70034726 | 11.700383 | 11.6707* |
| CE | 11.67328623 | 11.67330312 | 11.673339 | — |
| aux | 0.02704414 | 0.02704414 | 0.027044 | — |
| gnorm | 1.01943075 | 1.01943069 | 0.8199 | 0.781* |
| lr | 2.6e-7 | 2.6e-7 | 0.0 | 2.6e-7 |
| QKmax / clipped / n_valid | 41.331 / 0 / 4085 | 41.331 / 0 / 4085 | 41.331 / 0 / 4085 | 41.3 / - / - |
| step 时间 | **594.49 s** | **313.78 s** | 241.75 s | 56.22 s（均值） |
| 吞吐 | 330.72 tok/s | **626.58 tok/s** | 813.3 tok/s | ~3131–3470 tok/s |
| ORV pool 峰值 live | 18.047 GiB | 18.047 GiB | 23.55 GiB | — |
| nvidia peak | 32555 MiB | **32625 MiB** | 32529 MiB | 25.92 GB（参考） |
| 主机 MCE | 无 | 无 | 2 次 | — |

\* PyT 日志首步与 ORV 不是同 seed/同初始化/同数据游标（仅作量级参照；loss 差 0.03、gnorm 0.78 vs 1.02
不能直接当数值差）。ORV 自身新旧 loss/QKmax/n_valid/aux 一致；**gnorm 1.019 vs 旧 0.8199 的差异仍
需同 seed PyT full step0 才能定论**（旧 R17 的 RMSNorm 反向是修正前版本，R28 后首次满配置）。

补充（PyT 生产日志上下文）：`_train.log` 打印 `bytes/token=4.7363`（BPB 常数 K=3.282953）；
ORV bench 未传 `--bytes-per-token`，用默认 3.5035（只影响 BPB 日志换算，不影响 loss/梯度）。
生产等价 BPB 需显式 `--bytes-per-token 4.7363`。PyT 日志未打印 seed，故 gnorm 0.781 只能作量级参照。

## 2. exact vs fast（同批数据/同 seed/同配置）

- loss diff **1.69e-5**（rel **1.44e-6**）；CE diff 1.69e-5；aux 逐位相同；gnorm 相对差 5.8e-8；
  QKmax、n_valid、peak_live 完全相同。
- 时间：313.78s vs 594.49s（**1.89× 加速**）；吞吐 626.6 vs 330.7 tok/s；nvidia peak 32625 vs 32555 MiB
  （仍在 32GB 内，余 143 MiB）。
- 结论：按「允许数学/硬件物理误差，但不影响训练质量」：fast 的 loss 误差 1.4e-6 远低于 PyT fp16
  run-to-run 噪声（~1e-2 级），gnorm/QKmax/aux 与 exact 同值；可选 fast 可将满配置步时从 594→314s。
  但 fast 仍**默认关闭**（strict 验收用 exact）；建议正式训练前先短跑 loss 曲线确认。
- 速度仍有差距：exact 594s 是旧 R17 的 2.46×、是 PyT 生产 56s 的 ~10.6×；fast 313.8s 仍是 PyT ~5.6×；
  PyT 为 amp16 autocast+GradScaler，ORV amp off。待 profile 单算子/调度热点与 AMP 口径。

## 3. V100 状态与下一步

- 推理保持停止（用户要求）；本轮结束后 V100 空闲；未启动训练、未改生产输出；未 push/发版。
- 待办：同 seed PyT full step0 gnorm 对拍；速度 profile；满配置多步（余量 143–213 MiB，需谨慎）；
  `amp=fp16` 验收口径。
