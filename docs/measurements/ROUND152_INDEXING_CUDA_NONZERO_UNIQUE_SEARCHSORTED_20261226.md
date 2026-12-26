# R152 — CUDA host-fallback：`nonzero` / `unique` / `searchsorted`（+ `bucketize` 随之可用）

> V100 探针（R152 起）：`T.nonzero(cuda)` → 静默返回 **CPU** 张量（device drop）；
> `T.unique(cuda)` / `T.searchsorted(cuda)` → NotImplementedError（`bucketize` 走 searchsorted 同样报错）。
> 本轮三个都接 CUDA host-fallback（值 numpy 算 + CUDA int64/float 结果壳）。

## 实现

- **indexing.py**
  - 新 helper `_cuda_int64_result(cpu_t)`：CPU int64 Tensor → CUDA int64 Tensor（h2d fp32 + `_from_gpu(dtype=int64)`，同 R147/R149 法）
  - 新 helper `_cuda_result_tensor(cpu_t)`：float → `.cuda()`；int64/bool → `_from_gpu` 保 dtype
  - `nonzero`：CUDA 输入 → 转 CPU Tensor 递归调 CPU 路径 → 结果转回 CUDA int64（`as_tuple=True` 时 tuple 逐个转）
  - `unique`：CUDA 输入 → 递归 CPU 路径 → 返回值（可能 tuple：values/inverse/counts）逐个 `_cuda_result_tensor`
- **numeric_ops.py**
  - `searchsorted`：只要 s 或 v 是 CUDA → 转 CPU Tensor 递归调用 → 结果 int64 → CUDA int64 壳
  - 因此 `T.bucketize(values_cuda, seq_cuda)` 也通了（它内部调 searchsorted）

## V100 验证（`tests/test_indexing_cuda_r152.py`，3 CUDA tests）

- `test_cuda_nonzero_and_as_tuple`：`[[0,1,2],[3,0,0]]` → CUDA int64 值与 np.argwhere / torch.nonzero 对拍；as_tuple=True → 2 个 CUDA int64 1-D 张量对拍 torch
- `test_cuda_unique_with_inverse_and_counts`：values/inverse/counts 均 CUDA；对拍 `np.unique(..., return_inverse, return_counts)`
- `test_cuda_searchsorted_and_bucketize`：1-D 对拍 np/torch.searchsorted；right=True；2-D batched (seq (2,3), val (2,1))；bucketize 对拍 np.searchsorted

**V100：8 passed**（3 新 + 5 `test_indexing_cuda.py`）；本地 CPU：`test_indexing*.py / test_numeric_ops_batch5.py` → 67 passed, 8 skipped。

## 边界

- host numpy（D2H/H2D）；**不可微**（与 CPU 语义一致：indices 等本来无梯度）
- int64 结果经 fp32 h2d 传输 → ≤2^24 精确（与 argwhere/cummax 相同限制）
- `unique(dim=...)` 仍 NotImplementedError（CPU 也未实现）；`searchsorted(out_int32=True)` 仍 NotImplementedError
- 其它 CUDA gap（V100 探针）：sort / argsort / topk / median / kthvalue / quantile / masked_select / gather（CPU index）等仍未接 CUDA
