# 梯度累积 `--accum`：实现与 V100 对拍（2026-12-16）

## 实现（`v3_pretrain.py`，对齐 PyTorch `train_v3.py::Trainer`）

- 新参数 `--accum N`（默认 1，保持旧行为）；`--steps` 仍表示 **optimizer steps**
  （LR horizon / 调度器步数不变），每 optimizer step 消耗 `batch × accum` 条序列。
- 每个 optimizer step：
  1. `opt.zero_grad()` **一次**；清空 `moe_state.scores/usage` **一次**；
  2. 循环 `_mi in range(accum)`：
     - 取一个 micro-batch（DP 时按 rank 选样）；
     - `forward_loss(...)`（CE + aux/z-loss 总和）；
     - `(loss * (1/accum)).backward()`（`accum==1` 保持原 `loss.backward()` 路径）；
     - QKmax 采样（若本步采样）每个 micro 都返回 `qk_max`，`_qk_max` 被最后一次 micro
       覆盖（与 PyTorch `model._qk_max` 在 micro_step 中被覆盖一致）；
     - MoE quantile/sign 的 `scores/usage` 同理由最后一次 micro 覆盖（与 PyT 一致）；
  3. 累积后：`clip_grad_norm_`（按 1/accum 缩放后的总和梯度）→ `opt.step()` →
     `update_moe_bias()`（每 optimizer step 一次）→ `QK-Clip`（每 optimizer step 一次）→
     AMP 影子失效。
- 日志：`loss = mean(每个 micro 的 loss)`（ORV 的 loss 含 aux/z-loss；PyT trainer 日志列
  只含 CE、aux 单列）；`gnorm` 为累积后范数；`tok = batch*accum*seq`；result JSON 增加
  `accum` 且 `global_batch = batch*accum*world`。
- 续训：`state_extra` 记录 `accum`；若 checkpoint 有 `accum` 且与本次 `--accum` 不同则报错
  （有效 batch/数据位置口径必须一致；旧 checkpoint 无此键不受影响）。
- `accum` 不进模型 cfg（模型结构不变，见单测）。
- DP：`accum==1` 保留原反向重叠归约；`accum>1` 时每个 micro 结束后 all_reduce（数学等价，
  不做重叠；1.5B 单卡生产不涉及）。

## V100 对拍（`lab/rent/parity_remote/accum_parity.py`）

### A) ORV CLI 端到端：`--batch 1 --accum 2` vs `--batch 2 --accum 1`
小模型（d64/L2/E2/n_q4/d_ff128/vocab512/csa2，qk-norm/tie/post-norm/quantile/z+aux，
seq=64，AdamW lr=3e-4 clip=1.0，同种子 42，同合成 npz，2 optimizer steps）：

| 指标 | 结果 |
|---|---|
| losses（accum2 vs batch2） | [6.24160266, 6.24288702] vs [6.24160242, 6.24288797] |
| loss abs / rel | 2.40e-7 / 3.85e-8；9.50e-7 / 1.52e-7 |
| gnorm（accum2 vs batch2） | [2.99183258, 3.03518249] vs [2.99183258, 3.03518264] |
| gnorm abs / rel | 0.0；1.57e-7 / 5.18e-8 |
| tok / global_batch | 128/步 两侧一致；global_batch=2 两侧一致 |
| 最终参数（45 个 npy） | max_abs **1.42e-6**（max_rel 3.74e-4 由接近 0 的小权重条目放大） |

⇒ CLI 真实累积路径与等价单 batch 数学一致（差异为 GEMM/reduction 分组带来的机器精度级）。

### B) 训练器语义 vs PyTorch（accum=2，2 optimizer steps，CSA+Global，quantile）
PyTorch 侧完全按 `train_v3.Trainer`：`micro_step: (loss_ce+aux)*(1/accum) → backward`，
`optim_step: clip_grad_norm → opt.step → update_moe_bias`；ORV 侧同语义
（`VP.forward_loss` 已含 aux/z-loss，乘 1/accum 后 backward）。

| 指标 | ORV | PyTorch | 相对差 |
|---|---|---|---|
| loss step0 | 6.2838320732 | 6.2838330548 | 1.56e-7 |
| loss step1 | 6.2626855373 | 6.2626853467 | 3.04e-8 |
| gnorm step0 | 4.1611299477 | 4.1611304283 | 1.16e-7 |
| gnorm step1 | 4.0304458171 | 4.0304460526 | 5.84e-8 |

最终权重 `max_abs / ref_max`：emb 7.32e-7 / **8.12e-6**；l0 CSA wq 3.07e-7 / **4.07e-6**；
l1 Global wq 1.32e-6 / **1.56e-5**。`tie_preserved=True`。

## 单测

`tests/test_accum.py`（CPU）：`--accum` 默认/解析、`<1` 报错、不写入模型 cfg。
加上既有选测共 **49 passed**。

## 边界

- 本轮未单独对拍「accum>1 时的 QKmax 采样 / QK-Clip 每步时机」「MoE bias 用最后 micro 的
  scores」；代码路径已按 PyT Trainer 逐条对齐，后续 1.5B 生产配置对拍会带
  `--accum` / `--qk-clip-tau 100` 一起验证。
- DP + accum 走非重叠 all_reduce（正确性同 MHA 路径；`accum==1` 保持原重叠路径）。
