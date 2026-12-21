# Round 48：控制变量消融（B4 accum1 seq1024 真实数据，6+1 次独立运行）

> 用户要求「多轮实验，控制变量，确保没有差错」。本轮在 V100 空闲（推理保持停止）下，用**同一份
> 代码/同一份真实 batch/同 seed42/同配置**做单变量消融：每次只改一个开关；所有运行 `--no-final-save`、
> `--steps 1 --stop-at 1`、B=4、accum=1、seq1024、真实 train 前 4 窗口、grad_ckpt、ce_chunk=512、
> amp off、Muon NS/state fp16（除 `ns_fp32` 变体）、`qk-telemetry-every 4`。
> 脚本：`lab/rent/parity_remote/ablate_b4acc1_r48.py`；原始：`r48_ablation_summary_raw.txt`、
> `r48_ablation_wrapper.txt`、`r48_auxoff_raw.txt`。
> （注：B4 accum1 的目的只是**变量隔离**；它包含首步 warmup/编译，不能当作稳态 tok/s 基准。）

## 1. 消融矩阵（同 batch，单变量）

| tag | 改动 | loss | gnorm | ce_loss | aux | QKmax | sec | tok/s | nvidia peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base_vec1 | 当前默认（vecnorm RMSNorm, exact CE, NS fp16） | 11.690665245056152 | 4.679166583329854 | 11.663626223802567 | 0.027039021253585815 | 42.10674285888672 | 15.465 | 264.85 | 29965 |
| vec0 | `TG_RMSNORM_VECNORM=0`（旧 pow/mean RMSNorm） | **同 base（逐位）** | **4.679166583329854** | 11.663626221939921 | 0.027039023116230965 | 42.10676956176758 | 15.334 | 267.11 | 29965 |
| fastce | `TG_CE_FAST=1` | 11.690680503845215（rel 1.31e-6） | **同 base（逐位）** | 11.663641482591629 | 同 base | 同 base | **10.118** | 404.83 | 30157 |
| ns_fp32 | `--ns-dtype fp32` | 同 base（逐位） | 同 base（逐位） | 同 base | 同 base | 同 base | **17.595** | 232.79 | 29971 |
| base_repeat | 重复 base | **逐位同 base** | **逐位同 base** | 逐位同 base | 逐位同 base | 逐位同 base | 15.377 | 266.36 | 29965 |
| vec0_repeat | 重复 vec0 | 逐位同 vec0 | 4.6791669909555536（+4.08e-7） | 逐位同 vec0 | 逐位同 vec0 | 逐位同 vec0 | 15.389 | 266.17 | 29965 |
| aux_off* | CLI `--z-loss 0 --aux-alpha 0` | 同 base | 同 base | 同 base | **0.02703902（未生效）** | 同 base | 15.423 | 265.57 | — |

\* 第一版 `aux_off` 无效：`v3_pretrain` 在 parse 后 `apply_preset` 把 CLI 的 z-loss/aux-alpha 覆盖回 1e-4
（aux 仍是 0.02703902）。已修 **CLI 显式参数优先于 preset**（`_explicit_cli_dests`，Round49）并复测：
**aux_off 有效**：loss 11.663626670837402（=CE，无 aux）、gnorm **4.6787387605817985**、aux 0.0、
sec 15.364、QKmax 同 base；见 §5。

## 2. 结论（控制变量得到）

1. **可重复性**：`base_vec1` 两次运行 loss/gnorm/ce/aux/QKmax **全部逐位相同**（sec 15.465 vs 15.377，
   ±0.6% 计时噪声）。说明当前默认路径在固定数据/seed 下是确定性的，实验没有隐藏随机源。
2. **RMSNorm vecnorm vs 旧 pow/mean**：loss/gnorm **逐位相同**（vec0_repeat gnorm 仅 +4.1e-7，且 vec0
   自身重复也不完全 bitwise，而 vec1 完全 bitwise）；QKmax 差 2.7e-5。
   ⇒ **gnorm 1.019 vs 旧 R17 0.8199 的差异不是 RMSNorm vecnorm 开关造成的**（至少在 B4 accum1 上）。
   候选只剩 R34 之前的 grad_ckpt aux 梯度丢失修复（旧 R17 基准早于 R34；修复会让 gnorm 变大）、
   R17 时的数据窗口顺序/其他更早版本差异；待旧 commit 或同 seed PyT full step0 对拍。
3. **fast CE**：loss 变化 +1.53e-5（rel 1.31e-6），**gnorm 逐位不变**，aux/QKmax/n_valid 不变；
   sec 15.465→10.118（**1.53×**），nvidia peak 29965→30157 MiB（+192）。
   ⇒ fast 在 B4 单微步上数值只改 loss（~1e-6），不改 gnorm；速度收益来自 CE。
4. **NS dtype fp16 vs fp32**：全部数值逐位相同；fp32 NS 更慢（17.595 vs 15.465s，+13.8%）。
   ⇒ fp16 NS 不是速度回退来源；旧 R17 `ns fp32` 反而更慢，排除“NS fp16 导致 594s”猜测。
5. **速度回退仍未完全归因**：旧 R17 full 241.75s（≈5.04s/micro）比当前 exact 12.4s/micro 快 2.46×，
   比当前 fast 6.54s/micro 也快 1.3×；B4 accum1 单变量切换（vecnorm/fastCE/NS）不能解释旧值，
   需要旧 commit 对照或 profile；本轮不下结论、不宣称已解决。
6. **aux_off 未生效**：提醒以后要改 preset 后的 cfg，不能只加 CLI 参数。

## 3. 本轮没有做的事（避免误读）
- 没改代码（只新增消融脚本与证据）；没跑满配置多步（R45 主机重启后未重试）；
- 没有杀/改开机自启项；V100 当前空闲、推理保持停止；未 push/发版。

## 4. 旧 R17 commit 对照（控制代码版本）

把 git 历史 `c3ce7ae`（2026-12-16 的 R17 代码，`git archive` 到 `D:\orv_work\orv_r17`）
用**完全相同的命令/数据/seed/配置**在 V100 上跑 B4 accum1（旧代码尚无 fp16 NS，故旧跑用
`--ns-dtype fp32`；对照当前 `ns_fp32` 变体，以及当前 fp16 默认/fast）：

| 代码 | ns | loss | gnorm | ce_loss | QKmax | sec | tok/s | pool live | nvidia peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 旧 R17 `c3ce7ae` | fp32 | 11.690688133239746 | 4.678739983570609 | 11.66364911198616 | 42.106754302978516 | **9.299** | 440.49 | 22.284 GiB | 32167 |
| 当前 | fp32 | 11.690665245056152 | 4.679166583329854 | 11.663626223802567 | 42.10674285888672 | 17.595 | 232.79 | 16.583 GiB | 29971 |
| 当前 | fp16 | 11.690665245056152 | 4.679166583329854 | 11.663626223802567 | 42.10674285888672 | 15.465 | 264.85 | 16.583 GiB | 29965 |
| 当前 fast | fp16 | 11.690680503845215 | 4.679166583329854 | 11.663641482591629 | 42.10674285888672 | 10.118 | 404.83 | 16.583 GiB | 30157 |

- **gnorm 旧/新只差 4.27e-4（rel 9.1e-5）**：B4 accum1 上旧 R17 与当前代码的 gnorm 基本一致
  ⇒ 当前不是“grad 变大了”；R17 满配置 0.8199 vs 当前 1.019 的差异不能归因于当前代码路径
  （更可能旧 R17 full 的 batch/数据顺序或 accum=48 时的旧实现/记录差异；旧代码 full 未重跑，避免硬件重启）。
- **速度回退主因定位到 exact CE 路径**：旧 R17 B4 accum1 9.30s（旧的 CUDA CE）；当前 exact
  17.60s（fp32 NS）= 1.89× 慢，当前 fast 10.12s ≈ 旧 1.09×。即 R24/R36 为 PyTorch bitwise
  引入的 numpy 32-thread exact CE 是主要变慢来源；当前 fast CE 可恢复旧速度且 loss 差 ~1e-6。
  其它开关（vecnorm/NS）不是主因。
- 旧代码 loss/ce 比当前高 2.29e-5（rel ~2e-6）、QKmax 差 1.1e-5、nvidia peak 32167 vs 29965–30157MiB、
  pool live 22.284 vs 16.583GiB：旧 CUDA CE/旧内存管理与当前 exact 的差异量级与 fast CE 一致。
- 证据：`r48_oldr17_raw.txt`（旧 R17 B4 accum1 train_log/result 摘要）。

## 5. aux/z-loss 梯度贡献与 R34 修复的闭环（Round49 追加）

修好 CLI 覆盖优先级后，`--z-loss 0 --aux-alpha 0` 生效（`r48_auxoff_refixed_raw.txt`）：

| 变体（B4 accum1，同一 batch） | loss | aux | gnorm | 与 base gnorm 差 |
|---|---:|---:|---:|---:|
| base（aux/z-loss 1e-4 开） | 11.690665245056152 | 0.0270390213 | **4.679166583329854** | — |
| aux_off（`--z-loss 0 --aux-alpha 0`） | 11.663626670837402 | 0.0 | **4.6787387605817985** | −4.278e-4（rel −9.14e-5） |
| 旧 R17 `c3ce7ae`（R34 修复前，aux 值有但 ckpt 上游梯度丢失） | 11.690688133239746 | 0.0270390213 | **4.678739983570609** | −4.266e-4（rel −9.12e-5） |

- **旧 R17 的 gnorm 4.67873998 与 aux_off 4.67873876 相对差仅 2.6e-7，而不是与 base 相同**。
  ⇒ 旧 R17（2026-12-16，早于 Round34）的梯度等于“aux 梯度被 checkpoint detach 丢掉”的状态；
  当前 base 的 gnorm 多出的 4.28e-4 正是 **R34 修复后恢复的 aux/z-loss 上游梯度**。
  这解释了 R17 full gnorm 0.8199 vs 当前 1.019 的方向（旧值缺 aux 梯度；accum48 下相干累积使；
  具体 full 数值未用旧代码重跑，避免硬件重启；B4 accum1 控制变量已闭环）。
- aux_off 的 loss 11.66362667 比 base 少 0.02703858（即 aux 本身），旧 R17 loss 11.690688 与 base
  一致（aux 值当时有、只是梯度丢了）——完全符合 R34 的机制。
- **CLI-preset 优先级修复**（Round49）：`apply_preset` 现在跳过 argv 中显式给出的 dest
  （`_explicit_cli_dests(parser, argv)`）；修复前 `--z-loss 0`/`--aux-alpha 0`/`--pad-id` 被 preset 覆盖回
  1e-4/256（实验曾因此得到无效 aux_off）。新回归 `tests/test_preset_cli_override.py` 2 passed；
  `test_v3_pretrain.py` 25 passed；V100 同测 2 passed。V100 备份 `v3_pretrain.py.bak_r49_cli_override`。
