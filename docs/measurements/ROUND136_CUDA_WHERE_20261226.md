# R136 — CUDA `T.where(condition, x, y)`：mask 组合实现（`x·m + y·(1−m)`），带 autograd

> R135 探针发现 CUDA `where` 未实现（NotImplementedError）。本轮补上：CUDA 上用算术组合实现，V100 对拍 torch.cuda。

## 1. 实现（`__init__.py`）

```python
def _where_cuda(cond, xt, yt):
    # cond: numpy bool 数组（bool Tensor 在 where 入口已 to_numpy）
    # x/y: CUDA 张量（0-d 非 grad 的 CPU 张量自动 .cuda()，等价 torch 标量语义；其它 CPU 张量报错）
    shape = broadcast(cond.shape, xt.shape, yt.shape)
    mt = Tensor(broadcast(cond, shape).astype(float32)).cuda()   # float mask
    z  = T.zeros(*shape, device="cuda")
    xb = xt + z; yb = yt + z                                     # 广播到公共 shape（CUDA broadcast add）
    return xb * mt + yb * (1.0 - mt)                             # 1.0-mt 走 R133 的 CUDA 标量减
```

- `where()` 里 CUDA 分支：原来是 `raise NotImplementedError("CUDA where 尚未实现…")` → 改 `return _where_cuda(cond, xt, yt)`。
- 梯度：`d/dx = m`，`d/dy = 1−m`，经 `mul/add` 的 CUDA 反传自动得到（与 torch.where 一致）。
- `where(cond)`（只给 condition）不变：仍返回 CPU int64 索引元组（np.nonzero）。

## 2. V100 验证（`tests/test_where_cuda_r136.py`，无 CUDA 时 3 skipped）

V100（torch 2.6.0+cu124）：**7 passed**（= 3 CUDA where + 4 CUDA losses `test_losses_cuda_r135.py`），5.1s。
本地（无 CUDA）：`tests/test_where_cuda_r136.py tests/test_dpo.py` → 8 passed, 3 skipped（CPU where 路径不变）。

- `test_cuda_where_values_and_grads`：cond 为 numpy bool（`A>0.3`）、x/y CUDA requires_grad；值对拍 `torch.where`；
  `out.sum().backward()` → x.grad/y.grad 对拍 torch（select 梯度的 mask）。
- `test_cuda_where_bool_tensor_condition_and_broadcast`：cond 为 `T.gt(x, 0.3)`（CUDA bool Tensor）对拍；
  cond (2,1) + x (2,3) + 标量 0.0 → 广播后对拍。
- `test_cuda_where_scalar_operands_and_grad`：`T.where(cond, x, -1.0)` 标量 y + x 的梯度对拍。

## 3. 边界

- mask 走 CPU→CUDA h2d（cond 先 numpy）；CUDA 上无原生 where 内核 → 性能一般。
- `where` 的 condition 若为 CUDA bool Tensor，`to_numpy()` 会 D2H（R111 的 bool 支持）。
- 未实现：`masked_select` 等索引类 CUDA；`where` 的 int/dtype 分支（同 CPU 版：float 之外直接返回无 grad）。
- 下一步：用 CUDA where 去做 `binary_cross_entropy_with_logits` / `kl_div` 的 CUDA 化（当前仍 `_cuda_guard` 报错）。
