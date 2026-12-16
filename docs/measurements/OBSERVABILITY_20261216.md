# 训练可观测性：val/BPB、QKmax 日志、6σ 尖峰告警 + 数据顺序/seg 路径对拍修复（2026-12-16，V100）

## 实现

### 1) 通用模块 `python/tgai_go/train/observability.py`
- `SpikeDetector(window=128, sigma=6.0, min_window=20)`：对齐 PyTorch
  `train_v3.py::Trainer.check_spike`（OLMo-core 口径）：
  - 维护长度 `window` 的滚动 loss 窗口；`len < 20` 不检测；
  - 用**当前值之前**的 `window[:-1]` 算总体均值/总体标准差（`np.float64`，`ddof=0`）；
  - `sd <= 1e-9` 不判尖峰；`z=(loss-mean)/sd`；严格 `z > sigma` 判尖峰；
  - 返回 `{spike, z, mean, std, n}`。
- `bpb_from_loss(loss, bytes_per_token)`：`BPB = loss_nat / (bytes_per_token * ln2)`；
  `ppl_from_loss` = `exp(loss)`；`val_metrics` 返回 `val/ppl/bpb/bpb_k/bytes_per_token`
  （字段名与 PyT history 对齐）。

### 2) V3 训练器接线（`v3_pretrain.py`）
- 验证（对齐 PyTorch `Trainer.validate`）：
  - 新 CLI：`--val-data`（验证集分片，`--val-every>0` 时必填）、`--val-every`（默认 0；
    触发点 `(step+1) % val_every == 0`）、`--val-batches`（默认 32）、
    `--bytes-per-token`（默认 3.5035；生产 4.7363）。
  - 验证集 `PackedCorpus(paths, seq, seed=seed+1)`，顺序用 **PyT `order(epoch=999)`**
    （新增 `PackedCorpus.rewind(epoch=...)`；见下数据顺序对齐）；
    取前 `min(val_batches × micro_batch, 总窗口数)` 个窗口，batch 大小=训练 micro-batch；
    每个 batch 单独算 `token-mean CE`（`forward_loss(..., include_aux=False)`，不含
    aux/z-loss），最后对 batch 取**算术平均**（非 token 加权）——与 PyT 完全一致。
  - 指标：`val / ppl=exp(val) / bpb=val/(bytes_per_token·ln2)`；
    写入 JSONL（`val_loss/val_bpb/val_ppl/val_batches`）、日志行
    `val=... ppl=... bpb=... [best]`，并累积 `val_history`、`best_val`、`best_val_step`。
  - 续训：`val_history / best_val / best_val_step / spikes` 随 checkpoint 的
    `state_extra` 保存并恢复（旧 checkpoint 兼容默认值）。
  - ORV 明确拒绝 `--val-every>0` 但未给 `--val-data`（PyT 会回退训练集并打警告；
    ORV 不允许拿训练集当验证集，避免虚报）。
- 尖峰告警（6σ）：
  - 新 CLI：`--spike-window`(128)、`--spike-sigma`(6.0)、
    `--on-spike warn|abort`（默认 warn；生产用 warn）。
  - 检测输入 = **CE-only** 的 logged loss：每个 micro 的
    `ce_i = total_i - fmeta["aux"]`，取 micro 平均 `ce_loss`（PyT 的 logged loss /
    `check_spike` 输入是 mean CE；ORV `loss` 仍保留 CE+aux 兼容旧记录）。
  - 命中时：打印 `[spike] step=... ce_loss=... mean=... std=... z=... (>sigma) action=...`；
    JSONL `spike=true/spike_z`；`spikes` 列表记录
    `{step(1-based 完成步), loss, mean, std, z}`；结果 JSON 增加 `spikes`/`spike` 配置；
    `warn` 继续训练（`status=ok`）；`abort` 记录后中止并落盘
    `out/spike/spike_step_%06d/`（含 batch/params/opt/train_state），退出码 2，
    `RESULT={"status":"aborted","kind":"spike",...}`。
- 日志字段：
  - JSONL 每步新增 `ce_loss`、`aux`、`spike`（命中时 `spike_z`）；验证步新增
    `val_loss/val_bpb/val_ppl/val_batches`；`qk_clip_tau>0` 时每步继续记录
    `qk_max/qk_clipped`（采样步及沿用值同 PyT），日志行带 `qkmax=... clip=...`。
  - 结果 JSON 新增 `ce_losses/aux_losses/val_history/best_val/best_val_step/
    val_every/val_batches/val_data/bytes_per_token/bpb_k/spikes/spike`；
    原 `losses`（CE+aux 总 loss）保持不变以兼容既有脚本。

### 3) 数据顺序对齐 PyTorch `PackedDataset.order(epoch)`（生产对拍前置修复）
- 旧 ORV `PackedCorpus.window_order` 用 `mix=seed*1000003+epoch*100003+si*7919`
  为每个分片单独起 RNG；PyT 是**同一个 RNG**：
  `rng=default_rng(seed+epoch*100003)` → `permutation(n_shards)` →
  按该顺序依次 `permutation(n_windows[si])`。同 seed/数据/epoch 下两边 batch 内容不同。
- 已改为 PyT 公式（`PackedCorpus._orders_for_epoch`），新增 `rewind(epoch, rank, offset)`；
  训练 epoch=0 与验证 epoch=999 的数据顺序均与 PyT 逐窗口一致。
- 说明：PyT `PackedDataset` 把 npz 的每一行当一条样本（生产 packed1024 行宽=seq）；
  ORV 额外支持行宽>seq 时切成多个窗口。生产数据行宽=seq 时两边窗口/顺序完全一致。

### 4) 验证对拍暴露并修复的两个 seg 路径 bug（影响生产打包训练）
1. `v3_csa._mask_local_seg` 多叠加了无 seg 分支的「右对齐」条件
   `j <= i - (lq-lk)`；PyT seg 分支局部掩码只有 `key_chunk <= tok_chunk`
   （`model_v3.py:929-943`）。旧实现让前 `T-lk` 个 token 的局部输出恒 0。
   修复后两文档 seg 的 CSA 层输出误差 7.45e-8；无 seg 分支仍保持 PyT 的右对齐语义。
2. `v3_csa._chunk_layout.slot_pos` 在 batch 边界不复位：相邻 batch 文档号相同
   （典型：每样本单文档 seg 全 0）时，batch1 的 `slot_pos` 变成 `Tc..2Tc-1`
   （应为 `0..Tc-1`），分段卷积取错源行；实测 B=2 seg 全 0 时 CSA 层输出
   最大差 **0.0352**（batch0 差 5.2e-8，仅 batch1 错；两文档 seg 因 batch 边界
   文档号 1→0 变化而偶然掩盖）。修复：`new_doc[np.arange(B)*Tc] = True`。
   `tests/test_v3_csa.py` 已加两条回归。

## V100 实测（`lab/rent/parity_remote/observability_parity.py`）

### A) 6σ 尖峰检测 vs PyTorch `Trainer.check_spike`
41 步 loss 序列（第 25 步人为尖峰、第 30 步下降、末尾 9.5）：
`flags_equal=true`；ORV 与 PyT 均在 **step 25** 命中；共 41 步完全一致。

### B) 验证 CE / BPB / PPL vs PyTorch（d128/L2/nq4/E2/csa=2/faithful；3 batches × B=2 × seq64；fp32 同权重）
| 模式 | val ORV | val PyT | 相对差 | BPB 相对差 |
|---|---|---|---|---|
| seg 全 0 | 6.96053648 | 6.96053759 | **1.60e-7** | 1.60e-7 |
| seg 两文档（前半 0 / 后半 1） | 6.95542018 | 6.95542049 | **4.57e-8** | 4.57e-8 |
| 无 seg（use_seg=False / seg_id=None） | 6.96507072 | 6.96507215 | **2.05e-7** | 2.05e-7 |

BPB 常数 `4.7363·ln2`；ORV/PyT 的 `bpb` 相对差与 val 相对差一致；PPL 差异按
`exp` 敏感度同量级（如 seg 全 0：1054.19896 vs 1054.19997，相对 9.6e-7）。

（修复前对照：obs_run1 seg 全 0 ORV 6.966726 vs PyT 6.960537，相对 8.89e-4；
仅修本地掩码后 seg 两文档 4.57e-8，seg 全 0 仍 4.00e-4；再修 `slot_pos` 后为 1.60e-7。）

### C) 数据顺序 vs PyTorch `PackedDataset.order`
3 个合成分片（分别 3/2/4 行，行宽=seq=64，token 编码全局窗口号）：
- epoch 0：ORV `take` 序列 == PyT `order(0)`（前 8：`[3,4,7,6,5,8,2,1]`）；
- epoch 999：ORV `take` 序列 == PyT `order(999)`（前 8：`[5,6,8,7,1,2,0,3]`）；
- `window_order(epoch, rank)` 与 PyT 同 rank local permutation 逐项相等；
  `match_pyt_order=true / match_global_order=true`（两个 epoch）。

### D) CLI 集成（tiny d64/L2/E2/csa2，4 步，val-every=2，val-batches=2，
bytes/token=4.7363，qk-clip-tau=100，qk-telemetry-every=1）
- JSONL 4 行：0-based step 1、3 带 `val_loss/val_bpb/val_ppl/val_batches`
  （即完成步 2、4）；`val_history` 2 条：step 2 val=6.24295187、step 4 val=6.24238467；
  `best_val=6.24238467 best_val_step=4`；BPB/PPL 公式复算误差 <1e-8；
  `loss - aux - ce_loss` 每步 <1e-8（`ces_aux_ok=true`）。
- 4/4 步 JSONL 含 `qk_max`（非空，首值 13.0138）；日志含 `val=... bpb=...` 与
  `qkmax=...`；结果含 `val_history/best_val/spikes/spike/bytes_per_token/bpb_k/
  ce_losses/aux_losses/qk_clip`。
- 尖峰告警：25 步数据（按 `window_order(0,0)` 排布：前 19 个被取窗口全 0 →
  loss 降到 ~1.7；后 6 个随机 → 跳升 ~8.0）：`--spike-sigma 0.0 --on-spike warn`
  命中 6 次（第 20/21/22... 完成步，首个 z=3.589），stdout 含 `[spike]`，
  `status=ok` 继续跑完 25 步。
- `--on-spike abort`：退出码 2；`RESULT={"status":"aborted","kind":"spike",
  "value":3.589..., "step":19, "dump":".../spike/spike_step_000019"}`，
  现场目录存在。

## CPU 单测

- 新 `tests/test_observability.py`：SpikeDetector 与 PyT `check_spike` 逐行复刻逐项一致
  （含 min_window=20、总体 std、sd=0、窗口滚动）；BPB/PPL/val_metrics；
  CLI 默认值/别名与非法参数拒绝（缺 `--val-data`、bytes<=0、spike-window<=0、
  spike-sigma<0）；`PackedCorpus` 顺序与 PyT `order(epoch)` 公式逐项一致。
- `tests/test_v3_csa.py` 新增两条 seg 回归（局部掩码无右对齐、batch 边界 slot_pos 复位）。
- 全量选测（12 个测试文件）本轮运行 **86 passed**。

## 剩余限制 / 差异（诚实列出）

1. PyT `--on-spike rollback` 未实现；ORV 只实现 `warn`（生产用法）与 `abort`。
2. ORV `--val-every>0` 必须显式 `--val-data`；PyT 缺省会回退训练集（带警告）。
3. 验证顺序与 PyT 逐窗口一致的前提：分片行宽 == `seq`（生产 packed1024 满足）；
   ORV 额外支持行宽>seq 的多窗口行，PyT 则把整行当一条样本。
4. DP（`--dp>1`）时 ORV 仅 rank0 做验证/写日志，未跨 rank 汇总；与 PyT 单卡口径不同。
5. ORV JSONL 的 `loss` 是 CE+aux 总 loss（兼容旧记录），PyT 日志的 loss 是 CE；
   JSONL 已新增 `ce_loss`/`aux` 供逐项对照；尖峰检测用 `ce_loss`。
6. PyT 的 `spike` 时间戳/`history` 字段未逐字复制；ORV 记录 step/mean/std/z/loss。
7. 1.5B/16E/seq1024 显存速度实测（第 7 项）与生产全配置多步对拍（第 8 项）仍未做；
   本轮修复的两个 seg bug 与数据顺序对齐是第 8 项的必要前置。
