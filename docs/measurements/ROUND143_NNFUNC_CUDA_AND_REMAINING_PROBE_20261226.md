# R143 — `dropout` / `gumbel_softmax` 的 CUDA 设备混用修复 + 剩余 host-numpy 模块 CUDA 探针

> R142 之后 V100 探针扫了还剩的 5 个 host-numpy 模块（vector_ops / shape_extra / misc_ops /
> linalg_ops / nn_functional_extra）→ 找到 `dropout`、`gumbel_softmax` 在 CUDA 上直接报「混用设备」
> → 本轮修；embedding/linear CUDA 验证 OK；其余 device-drop 清单记账（未修）。

## 1. 修的问题：nn_functional_extra 的 CUDA 混用

V100 探针（`T.dropout(cuda)`）→ `RuntimeError: mul 不能混用 CPU 和 CUDA 张量`；`T.gumbel_softmax(cuda)` →
`add 不能混用 CPU 和 CUDA 张量`。原因：mask / Gumbel 噪声 G / hard one-hot 都是 CPU Tensor。

- `dropout`：`mt = Tensor(mask); if x cuda: mt = mt.cuda()` → `x * mt`
- `gumbel_softmax`：`G = Tensor(g); if x cuda: G = G.cuda()`；hard 分支 `oh_t` / `yd_t` 也 `.cuda()`
- `embedding`（`w[flat]` 的 CUDA 索引路径）**V100 实测可用**（前向+梯度对拍）；`linear` 本来就 cuda。

## 2. V100 验证（`tests/test_nn_functional_extra_cuda_r143.py`，3 CUDA tests）

V100：`test_nn_functional_extra_cuda_r143.py` 3 + `test_nn_functional_extra_r130.py` 6（CPU）+
`test_activation_extra_cuda_r142.py` 6 + `test_cuda_grad_alias_r142.py` 2 → **17 passed**。

- `test_cuda_dropout_values_scale_and_grad`：200×200 cuda 上 dropout p=0.5 → 零比例 0.45–0.55、非零=2.0；
  eval/p=0 原样；`y.sum().backward()` 的 grad = mask（{0,2}）。
- `test_cuda_gumbel_softmax_soft_and_hard`：soft 行和 1、>0、grad 有限；hard one-hot、grad 有限。
- `test_cuda_embedding_forward_and_grad`：`T.embedding(idx, w_cuda)` 值==w[idx]、梯度=count（np.add.at 对拍）。

## 3. 剩余模块 CUDA 探针（V100，本轮实测）

**CUDA 可用（组合实现，已 OK）**：`vector_norm` `norm` `cosine_similarity` `swapaxes` `broadcast_to`
`unflatten` `select` `tensor_split` `clip` `linear` `embedding` `tanhshrink` `softmin`
（`dot` 需 1-D 输入——探针用 2-D 报错属正常校验）。

**仍 device-drop（CUDA 输入 → 静默返回 CPU 张量）**：
`trace` `signbit` `block_diag` `trapezoid` `lgamma` `digamma` `erfinv` `sinc` `i0` `histc`
`linalg.det` `linalg.inv` `linalg.solve` `linalg.cholesky`（同 linalg 族）
→ 下一步：能组合的补 CUDA（trace/trapezoid/block_diag…），特函数/linalg 先加 `_cuda_guard` 明确报错（不静默回 CPU）。

**明确报错（可接受）**：`bucketize` → NotImplementedError（host 参考实现）。

## 4. 本地全量（含 R142 `_acc` out-of-place 改动后）

**1773 passed, 150 skipped, 24 failed**（同 R139/R141 基线、同失败列表 → `_acc` 改动无 CPU 回归；
skip +8 = R142 activation 6 + alias 2）。

## 5. 边界

- dropout 的随机 mask 用 numpy `np.random`（不是 CUDA RNG）；与 torch 的 RNG 流无关（同 CPU 实现）。
- gumbel_softmax 同（numpy 采样 → h2d）。hard 分支语义照旧（y_hard + y − y.detach 的 ORV 等效实现）。
- 上面列出的 device-drop 算子**本轮未修**（只记录）；`_cuda_guard` 尚未加到 misc_ops/linalg_ops。
