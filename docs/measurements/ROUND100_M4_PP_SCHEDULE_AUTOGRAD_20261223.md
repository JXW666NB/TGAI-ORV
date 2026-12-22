# R100 — M4：PP（pipeline parallel）调度协议 + ORV autograd same-math 对拍

> 环境：本机 Windows CPU。
> 背景：M4 已做 ZeRO-1/FSDP（R98）、TP（R99）；**PP 之前完全没有实现**。本轮加一份
> **单进程** PP 调度协议参考（GPipe / 1F1B）并用 ORV autograd 验证「分阶段 + detached
> 边界 + 激活/梯度消息」的流水线训练与单进程 full-batch 梯度**同一数学**。

## 1. 改动（新文件 `pp_schedule.py` + `__init__.py` 导出）

- `pp_stage_sequences(num_stages, num_microbatches, policy="gpipe"|"1f1b")` → 每 stage 的事件序列
  `[("F"|"B", microbatch), ...]`：
  - `gpipe`：每 stage 先 F 全 M 个 microbatch，再 B 全 M 个。
  - `1f1b`：每 stage warmup `W = min(M, P-1-s)` 个 F，然后 (F,B) 交替，最后 cooldown B。
- `validate_pp_schedule(seqs, P, M)`：建 DAG（stage 序列顺序；`F(s,m)→F(s+1,m)`；
  `B(s+1,m)→B(s,m)`；`F(s,m)→B(s,m)`），Kahn 拓扑排序 → 全局 order；有环/缺事件/重复事件报
  ValueError；计算每 stage 的 max in-flight（F 未配对的 microbatch 数）。
- `make_pp_schedule(P, M, policy)`：返回 `stage_sequences / order / max_inflight / …`。
- `run_pp_same_math_selftest(P=3, M=4, policy, steps=2, lr=0.01)`：
  - 3-stage toy MLP：`tanh(x@W1.T+b1) → tanh(h@W2.T+b2) → h2@W3.T+b3`；D=8,H=16,O=4；
    batch 8 切 M=4 个 microbatch（各 2 行）。
  - 按 `schedule["order"]` 逐事件执行：F 时把上一 stage 的激活 numpy 复制成**新的 detached
    leaf Tensor**（stage 边界断图，跨 stage 只有激活/梯度消息）；B 时对最后 stage 算 loss
    并 `backward()`，对其它 stage 用 `(out * g).sum().backward()`（g 来自下游 stage 的
    `inp.grad`），再把 `inp.grad` 作为上一 stage 的 gmsg 传出。
  - 对拍 baseline：单进程 full-batch 一次 backward + 同一个 `T.optim.AdamW`（lr=0.01,
    betas=(0.9,0.95), weight_decay=0）2 步。

## 2. 调度验证（`make_pp_schedule`）

| (P, M) | gpipe max inflight | 1f1b max inflight |
|---|---|---|
| (2,4) | 4 | [2,1] → 2 |
| (3,6) | 6 | [3,2,1] → 3 |
| (4,8) | 8 | [4,3,2,1] → 4 |
| (3,1) | 1 | [1,1,1] → 1 |
| (3,2) | 2 | [2,2,1] → 2 |

- 1F1B 在 M≥P 时 max in-flight == P（标准 1F1B 界）；GPipe == M。
- 全部 `(P,M)` 的 order 长度 == 2·P·M 且事件集合恰好是全部 (F/B, stage, mb) 一次。
- 坏顺序（B 先于 F / 缺事件）报 ValueError（测试覆盖）。

## 3. Same-math 结果（P=3, M=4, batch=8, 2 步 AdamW）

| 指标 | gpipe | 1f1b |
|---|---:|---:|
| step-1 梯度 rel（拼回全梯度 vs full-batch 梯度） | **2.98e-07** | **2.98e-07** |
| loss rel（每步 mean(microbatch loss) vs full-batch loss） | **2.11e-08** | **2.11e-08** |
| 2 步后参数 rel | **1.02e-06** | **1.02e-06** |
| step losses（pp） | 1.41125217 → 1.04948780 | 同 |
| step losses（baseline） | 1.41125214 → 1.04948783 | 同 |

- 调试中抓到一个真 bug：最初 microbatch loss 直接用 `(d*d).mean()` 求和而没除 M ⇒ 梯度是
  full-batch 的 **4 倍**（grad_rel = 3.0 = |4g-g|/|g|）。由于 Adam 对梯度整体缩放近似不变，
  param_rel 只有 5.8e-6，**只看 param 会漏掉**。改成 `raw * (1/M)` 后 grad_rel 2.98e-7。
  （这也是「必须做 grad parity 而不只看 loss/param」的实证。）
- gpipe 与 1f1b 的 losses/params 一致（同一数学；微批求和顺序带来的差异在 1e-7 级）。

## 4. 测试

- 新增 `tests/test_pipeline_parallel.py`：**5 passed**
  （schedule 合法性/in-flight 界、坏顺序拒绝、gpipe & 1f1b same-math、两策略一致）
- M4 套件（process_group / zero1 / fsdp / tp / pp）合跑：**34 passed**。

## 5. 边界（未做）

- **单进程**协议/调度模拟：stage 之间用 numpy 消息 + detached leaf，**没有多进程 p2p / NCCL /
  通信重叠**；不是“分布式 PP 已可训练”。
- toy 3-stage MLP（6 参数）、M=4、2 步；没有真实模型接入、没有 1F1B 的真实时间线/气泡估算。
- 没有 interleaved 1F1B（virtual stages）、没有 activation checkpoint 与 PP 的组合。
- 与 `pipeline.py` 无关（那是数据流水线）。
