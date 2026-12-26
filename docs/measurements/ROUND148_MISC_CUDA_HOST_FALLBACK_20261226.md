# R148 — misc_ops 余下全部 CUDA：host-numpy 值 + CUDA 结果壳（lgamma/digamma/erfinv/sinc/i0/histc/cummax/cummin）

> R144 guard 后，misc_ops 只剩这 8 个还抛 NotImplementedError。本轮全部解除：
> **值用 CPU 同一套 numpy 代码算，结果装回 CUDA Tensor**（device 正确；语义=CPU：常量、无 autograd）。

## 实现（`misc_ops.py`）

- 5 个特函数 (`lgamma` `digamma` `erfinv` `sinc` `i0`) 与 `histc`：
  ```python
  t = _as_tensor(input)
  if getattr(t, "device", "cpu") == "cuda":
      return lgamma(Tensor(np.ascontiguousarray(t.to_numpy()))).cuda()   # 递归回 CPU 路径 → 结果 .cuda()
  ```
  （CPU 路径原样不动；CUDA 输入 → to_numpy → CPU Tensor → 原函数 → `.cuda()`）
- `cummax` / `cummin`（`_cum_impl`）：CUDA 分支 → CPU `_cum_impl` → `values` h2d 回 CUDA float32；
  `indices` 走 `Tensor._from_gpu(rt.h2d(idx.astype(np.float32)), dtype=_wrap_dtype(np.dtype("int64")))`
  （与 R147 argwhere 同法）→ `_CumResult(values, indices)`，indices int64 CUDA。
- R144 guard：`misc_ops` 段全部移除（`test_cuda_guard_misc_linalg_r144.py` 只留 linalg guards + capable 检查）。

## V100 验证（`tests/test_misc_ops_cuda_r148.py`，3 CUDA tests）

- `test_cuda_special_functions_match_cpu`：lgamma / digamma / erfinv / sinc / i0 → device cuda；值对拍 CPU 同函数（rtol 1e-6）
- `test_cuda_histc_matches_cpu`：bins=5 [0,4] → device cuda，计数对拍 CPU
- `test_cuda_cummax_cummin_match_cpu`：values/indices 都 cuda；值对拍 CPU；indices dtype int64；对拍 CPU indices

**V100：16 passed**（3 新 + 2 R147 + 3 R145 + 6 CPU misc + 2 余下 guard/capable）。
（V100 仓库同步：`git checkout -- . && git pull` dc0dbdc→fba8230，把 R147 ntfy 上传的本地改动换回 git 历史。）

## 边界（诚实说明）

- **不是 GPU kernel**：值在 host numpy 算（D2H to_numpy + H2D 结果），大张量有往返开销；只解决「CUDA 输入 device 正确」。
- 语义=CPU 实现：这些算子本来就不返回 autograd 图（CPU 也如此）→ 对拍的是 CPU 值，不是 torch 梯度。
- `cummax/cummin` indices 经 fp32 传输 → ≤2^24 精确（同 argwhere）。
- **misc_ops 现已无 CUDA guard**；linalg_ops 的 det/inv/solve/cholesky/qr/svd/eigvalsh/slogdet/matrix_rank 等仍 guard
  （它们的 CPU 反向是 numpy 实现，接 CUDA 需要 GpuBuf 梯度路径，未做）。
