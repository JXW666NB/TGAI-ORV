# R135 — 回归损失 CUDA 路径（mse/l1/smooth_l1/huber）＋ 其余 host-numpy loss 的 CUDA 明确报错

> 续 R133 冒烟发现的「host-numpy 新算子 CUDA 输入 → 静默返回 CPU 张量（device drop）」。
> 本轮用 R134 的 ntfy 通道在 V100 上探针 → 实现 → V100 对拍。

## 0. V100 探针（R135，channel: ntfy ops agent）

- CUDA 可用：`mean()` `mean(axis=1, keepdims=True)` `sum()/sum(axis=0)` `exp/log/sqrt` `x**2` `clamp(min=2)`
  `sigmoid/tanh` `softmax/log_softmax` `max(axis=1)` `zeros_like` 均 **dev=cuda**。
- **CUDA `where` 未实现**（NotImplementedError）；**比较算子 `c>0.5` 返回 CPU 张量**（device drop，未修）。
- CUDA autograd 可用：`x = T.tensor(A, requires_grad=True).cuda()` → `y.backward()` → `x.grad` 是 CUDA Tensor。
  实测 `((x-b)**2).mean()` 前向 2.4375（=ref），梯度正常。
- 之前 `mse_loss(cuda, cuda)` → dev=cpu；`l1_loss` / `bce_with_logits` 同。

## 1. 实现（`losses_extra.py`）

`_elementwise_loss_cuda(a, b, kind, reduction, param=None)`：
- `mse` → `d*d`；`l1` → `d.abs()`
- `smooth_l1`: CUDA 没有 where → 用 clamp 恒等式：`u = |d|.clamp(max=beta)`，`v = (0.5/beta)*u² + (|d| − u)`
  （|d|<β: 0.5d²/β；≥β: |d|−0.5β）
- `huber`: `u = |d|.clamp(max=delta)`，`v = 0.5*u² + delta*(|d| − u)`
- reduction: mean → `v.mean()`；sum → `v.sum()`；none → `v`（其它值 ValueError）
- `mse_loss/l1_loss/smooth_l1_loss/huber_loss`：`a=_as_tensor(input); b=_as_tensor(target)`；
  `_is_cuda(a) or _is_cuda(b)` → CUDA 组合路径，否则原 CPU numpy 路径（不变）。

**其余 host-numpy loss 加 `_cuda_guard`**（此前静默回 CPU 张量）：
`nll_loss`, `kl_div`, `binary_cross_entropy`, `binary_cross_entropy_with_logits`, `normalize`, `one_hot`
→ CUDA 输入 `raise NotImplementedError("… CUDA 输入尚未实现（当前为 numpy host 实现…）修法：先 .cpu() 再算，或改用 CUDA 可用的组合…")`。

## 2. 验证（`tests/test_losses_cuda_r135.py`，无 GPU 时 4 skipped）

V100（torch 2.6.0+cu124）：`11 passed`（= 4 CUDA + 7 CPU `test_losses_extra_r128.py`），5.5s。
本地（无 CUDA）：`7 passed, 4 skipped`（CPU loss 7 + 离线 skip）。

- `test_cuda_mse_l1_values_and_grads`：mse reduction mean/sum 的 loss 与 x.grad、y.grad 对拍 torch.cuda
  （rtol 1e-5/1e-6）；none 值/形状；l1 mean 值+grad 对拍。
- `test_cuda_smooth_l1_and_huber_values_and_grads`：smooth_l1 beta=1.0/0.5/2.0 值+grad 对拍；
  huber delta=1.0/0.3 reduction=sum 对拍。
- `test_cuda_reduction_none_shape_and_broadcast`：none 形状 (2,3) 对拍；**CUDA broadcast**（target 形状 (3,) 广播到
  (2,3)）对拍 torch —— 通过（ORV CUDA 广播算术支持）。
- `test_cuda_guards_for_host_numpy_losses`：6 个 host-numpy loss 的 CUDA 输入都抛 NotImplementedError（不乱回 CPU）。

## 3. 边界

- CUDA 路径是 tensor-op 组合（无专用 fused kernel），性能一般但数学/梯度对齐 torch。
- `reduction="none"` 的 CUDA 梯度未测（torch 非标量 backward 需要 grad 参数，ORV 语义不同）—— 值对拍通过。
- `_cuda_guard` 覆盖的 loss 仍不能 CUDA 训练（只报错，不静默）；`where`/比较算子 CUDA 未实现是下一批。
- `smooth_l1/huber` CUDA 用 clamp 恒等式；在 |d|=beta 边界梯度取 0.5（torch 边界约定一致）。
- 未在 V100 上跑全套回归（只跑了 losses 相关 + 之前 R133 的 CUDA 测试）。
