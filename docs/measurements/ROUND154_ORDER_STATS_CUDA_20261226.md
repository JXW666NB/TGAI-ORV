# R154 — 顺序统计量 CUDA：`kthvalue` / `median` / `quantile` / `nanquantile`（+ 修 quantile 0-d 形状 CPU bug）

> V100 探针：这 4 个都抛 `NotImplementedError("该统计/比较算子目前只支持 CPU 张量")`。
> 本轮 host-fallback：numpy 值 + CUDA 壳；kthvalue/median 的 values 梯度按位置 scatter 回。

## 实现（`stats_ops.py`）

- `_cuda_kthvalue(t, k, dim, keepdim)`：`a=t.to_numpy()` → `_kth_indices`（stable argsort）→ `take_along_axis`
  → `y = Tensor._from_gpu(rt.h2d(vals), requires_grad=need, _parents=(t,))`；
  bw: `gg=g.to_numpy()` → `put_along_axis(dx, idx_keep, gg)` → `_acc(grads, t, rt.h2d(dx))`；
  indices → `Tensor._from_gpu(..., dtype=int64)`（namedtuple `KthvalueResult(values, indices)`）。
- `_cuda_median(t, dim, keepdim)`：
  - `dim=None`：全张量中位数（lower-middle），grad 给 lower-middle 位置（同 CPU 语义）
  - `dim` 指定：`_cuda_kthvalue(t, (n+1)//2, d, keepdim)`
- `quantile` / `nanquantile`：CUDA 输入 → 转 CPU Tensor 递归 CPU 路径 → `.cuda()`（前向无梯度，同 CPU）。
- 函数入口：`if t.device=='cuda': return ...` 放在 `_require_cpu(t)` 之前。

## ★ 顺带抓到并修的 CPU bug：quantile 标量返回 shape (1,) 而非 0-d

V100 首跑 1 failed：`float(q.to_numpy())` → `TypeError: only 0-dimensional arrays can be converted to Python scalars`。
根因：`quantile` / `nanquantile` 结尾
`Tensor(np.ascontiguousarray(np.asarray(y, dtype=np.float32)))` —— `np.ascontiguousarray(0-d)` 会变成 shape (1,)，
与 R139 的 0-d CUDA bug 同源。torch.quantile(x, 0.5) 返回 0-d。
→ R154b 改为：`arr = np.asarray(y, np.float32); if arr.ndim>0: arr=np.ascontiguousarray(arr)`（两处）。
CPU `test_stats_ops_batch8.py` 仍 10 passed（之前是 (1,) 对 0-d 靠 assert_allclose 广播通过）。

## V100 验证（`tests/test_stats_order_cuda_r154.py`，3 CUDA tests）

- `test_cuda_kthvalue_values_indices_and_grad`：k=1,2,3 × keepdim False/True → values/indices 对拍 `torch.kthvalue`；
  加权 loss → grad 对拍 torch
- `test_cuda_median_global_and_dim`：dim=None 标量 + grad 对拍 torch.median；dim=1 → (values, indices) 对拍 torch.median(dim=1) + grad
- `test_cuda_quantile_and_nanquantile`：标量 q=0.5（0-d）、dim=1 q=0.25、q 为 1-D Tensor [0.25,0.75] 对拍 torch；nanquantile 对拍 torch

**V100：11 passed**（3 新 + 8 `test_stats_ops_cuda.py`）。本地：`test_stats_ops_batch8.py` 10 passed。
（R154 期间 GitHub 不可达 → ntfy 分块上传 stats_ops.py 16 块 + 测试 2 块，sha 一致；0-d 修复用小 py 脚本就地改。
之后 GitHub 恢复 → push 成功。）

## 边界

- host numpy（D2H/H2D）；kthvalue/median values 可微（grad scatter），indices int64 CUDA via `_from_gpu`；
  quantile/nanquantile 无梯度（同 CPU）。
- tie 语义 = CPU 的 stable argsort（`_kth_indices`）；`nanmedian(dim=...)` 等仍未 CUDA/未实现。
- 余下 CUDA gap：`gather` / `masked_select` 等。
