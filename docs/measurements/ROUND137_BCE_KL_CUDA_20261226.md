# R137 — `bce_with_logits` / `binary_cross_entropy` / `kl_div` 的 CUDA 路径 ＋ **bce pos_weight 语义修正（CPU 旧 bug）**

> R135 给 4 个回归损失补了 CUDA、其余 loss 用 `_cuda_guard` 报错。R136 补 CUDA `where`。本轮把
> `binary_cross_entropy_with_logits / binary_cross_entropy / kl_div` 也 CUDA 化（tensor-op 组合），
> 过程中**意外抓到 CPU 旧实现的 pos_weight 语义 bug**（soft target 时与 torch 不一致）。

## 1. CUDA 路径（`losses_extra.py`）

- `_bce_with_logits_cuda(a, b, weight, reduction, pos_weight)`
  `neg_abs = |x|·(−1)`; `log_term = log(exp(neg_abs)+1) + clamp(−x, min=0)`；
  `v = (1−b)·a + lw·log_term`（lw=1+(pw−1)·b）；weight 可乘；mean/sum/none。
  （数值稳定式；与 CPU 的 `max(x,0) − x·t + log1p(exp(−|x|))` 等价）
- `_bce_cuda(a, b, weight, reduction)`：`−(b·log a + (1−b)·log(1−a))`（weight → 乘）；mean/sum/none
- `_kl_div_cuda(a, b, reduction, log_target)`：
  - log_target=False：`cond = b.to_numpy()>0`；`safe = where(cond, b, 1.0)`；`v = where(cond, b·(log safe − a), 0.0)`
  - log_target=True：`v = exp(b)·(b−a)`
  - reduction：batchmean（`sum/N`）/sum/mean/none
- 三者入口 `_is_cuda(a) or _is_cuda(b)` → CUDA 函数；CPU 路径不变
- `_cuda_guard` 覆盖剩下：`nll_loss`、`normalize`、`one_hot`（`test_losses_cuda_r135.py` 的 guard 用例已收窄到这三个）

## 2. 抓到的 CPU 旧 bug：`bce_with_logits` 的 `pos_weight` 语义（soft target）

V100 CUDA 对拍失败（0.705372 vs torch 0.670997）→ 回看 CPU：**ORV CPU 也一样 0.705372**。
根因：R128 的实现 `v = base · lw`（`base = max(x,0)−x·t+log1p(exp(−|x|))`, `lw=1+(pw−1)t`）只在 **t∈{0,1}** 时与 torch 等价；
torch 实际是 **pos_weight 乘在正类那一项**：
```
loss = (1−t)·x + lw·( log1p(exp(−|x|)) + max(−x, 0) ),      lw = 1 + (pw−1)·t
dL/dx = (1−t) + lw·(sigmoid(x) − 1)
```
R128 的测试只用了 0/1 target → 没抓到。**已修 CPU 与 CUDA 两边的公式**（CUDA 用 `log(exp(−|x|)+1)+clamp(−x,min=0)` 组合）。
修复后 ORV CPU 与 torch：value 0.670997 == 0.670997；grad maxdiff **7.5e-9**。
新增 CPU 回归 `test_cpu_bce_with_logits_pos_weight_soft_targets`（w + pos_weight + soft target 0.5/0.25）。

## 3. V100 验证（torch 2.6.0+cu124）

`tests/test_losses_cuda_r137.py`（5 CUDA + 1 CPU test） + R135 CUDA 4 + CPU R128 7 → **17 passed**。

- `test_cuda_bce_with_logits_values_and_grads`: mean/sum 值+x.grad 对拍 torch.cuda；none 值+shape
- `test_cuda_bce_with_logits_weight_pos_weight`: weight (3,) + pos_weight (3,) 广播 + mean → 值+grad 对拍（修公式后）
- `test_cuda_binary_cross_entropy_values_and_grads`: mean 值+grad；weight + sum 值+grad
- `test_cuda_kl_div_reductions_and_grads`: batchmean/sum/mean/none 值对拍；前三个（标量）x.grad 对拍
- `test_cuda_kl_div_zero_target_and_log_target`: target 含 0 → loss 无 nan、对拍；grad 对拍；log_target=True batchmean 值+grad 对拍
- `test_cpu_bce_with_logits_pos_weight_soft_targets`: CPU 公式回归

**本地**（无 CUDA）：`test_losses_extra_r128.py + test_losses_cuda_r135/r137.py` → 8 passed, 9 skipped。
**全量**：见 CHANGELOG R137 行。

## 4. 边界

- CUDA 均为 tensor-op 组合（无 fused kernel）；kl_div 的 `b.to_numpy()>0` 会 D2H 一次（mask 用）。
- `nll_loss` / `normalize` / `one_hot` 仍 CUDA 报错（`_cuda_guard`）。
- `bce_with_logits` 的 target 梯度：CPU path 仍 `dy=None`（不给 target 梯度）；CUDA 组合式会自动给 target 梯度（torch 语义）。
- soft-target pos_weight 修正改变了 CPU 旧行为（旧值对 0<t<1 是错的）；现有 7 个 CPU loss 测试仍全过（它们用 0/1 target）。
