# R153 — CUDA host-fallback：`sort` / `argsort` / `topk`

> V100 探针：`sort`/`argsort` 报「该索引算子暂不支持 CUDA 张量」；`topk` 显式 NotImplementedError。
> 本轮三个接 CUDA host-fallback（numpy 排序/argpartition；values 可微，梯度 scatter 回；indices int64 CUDA）。

## 实现

### `indexing.py`
- `argsort`：CUDA 输入 → `a = input.to_numpy()` → `_argsort_index(a, d, descending, stable)`（CPU int64 Tensor）
  → `_cuda_int64_result(idx)` 转 CUDA int64。
- `sort`：CUDA → `_sort_cuda(t, dim, descending, stable)`：
  - `order = _argsort_index(...).to_numpy()` → `np.take_along_axis(a, order, axis=d)` 得 vals
  - `out = Tensor._from_gpu(rt.h2d(vals.float32), requires_grad=need, _parents=(t,))`
  - 反向：`gg = g.to_numpy()` → `np.put_along_axis(dx, order, gg, axis=d)` → `_acc(grads, t, rt.h2d(dx))`
  - 返回 `(out, _cuda_int64_result(idx_cpu))`

### `__init__.py` — `topk`
- CUDA 分支（替换 NotImplementedError）：与 CPU 同一套 numpy `argpartition` 逻辑（largest/k sorted/k=0 边缘都一样）
  → `values` 走 `Tensor._from_gpu(rt.h2d(...), requires_grad=t.requires_grad, _parents=(t,))`
  → 反向 `np.put_along_axis(full, saved_idx, g.to_numpy(), axis)` → `_acc(grads, t, rt.h2d(full))`
  → `indices` 走 `Tensor._from_gpu(..., dtype=_wrap_dtype(int64))`
- 并列（tie）顺序：同 CPU 说明「不保证和 PyTorch 的稳定排序一致」（numpy argpartition 语义）。

## V100 验证（`tests/test_sort_topk_cuda_r153.py`，3 CUDA tests）

- `test_cuda_sort_values_indices_and_grad`：dim=1 升/降序、dim=0 → values/indices 对拍 torch.sort；
  随机权重 `(v*w).sum().backward()` → grad 对拍 torch
- `test_cuda_argsort`：dim 0/1 × 升/降 → 对拍 torch.argsort（int64 CUDA）
- `test_cuda_topk_values_indices_and_grad`：largest=True/False, k=2 → values/indices 对拍 torch.topk；grad 对拍 torch；
  k=0 → shape (2,0) CUDA

**V100：11 passed**（3 新 + 5 `test_indexing_cuda.py` + 3 `test_indexing_cuda_r152.py`）；
本地 CPU indexing/sort/topk 相关：46 passed / 9 skipped。
（V100 pull 首试 `Recv failure: Connection was reset`，用 `git -c http.version=HTTP/1.1 pull` 重试成功。）

## 边界

- host numpy（D2H/H2D）；values/indices 的 CUDA 壳与梯度只做 scatter（真算在 numpy）。
- tie 顺序 = CPU 的 numpy 语义（说明文档原有）；不声称与 torch 稳定排序逐位相同。
- `gather` / `masked_select` / `median` / `kthvalue` / `quantile` 等仍未接 CUDA（下轮候选）。
