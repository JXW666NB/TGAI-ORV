# R158 — indexing CUDA：`prod` / `amax` / `amin` / `cumprod`（host-fallback，值 + 梯度）

> V100 探针（R157 后）：indexing 里这 4 个还是 `_require_not_cuda`；另 `any/all` 探针报 ValueError，追查后是探针用法问题（见末尾）。

## 实现（`indexing.py`）

- `_prod_cuda(t, dim, keepdim)`：numpy prod（float64 内部）；bw 同 CPU 的「排除自身前缀/后缀积」——dim=None 用一维 pre/suf，
  dim 给定时沿轴 pre/suf；`_acc(grads, t, h2d(dx))`。零元素场景同 CPU 公式。
- `_extreme_cuda(t, dim, keepdim, is_max)`：numpy max/min；grad 到**第一个极值位置**（`np.argmax`/`argmin` + `put_along_axis`，同 CPU）；
  `_from_gpu`/`_acc`。
- `_cumprod_cuda(t, dim, dtype)`：numpy cumprod(float64)；bw 同 CPU 的 O(n) 零前缀计数公式
  （非零 x：`rev_c/x`；第一个 0：前缀积贡献；后续 0：0）；`_floating_dtype_ok(dtype)` 同 CPU。
- 入口 `if _is_cuda(t): return _xxx_cuda(...)` 放在 `_require_not_cuda` 前。

## V100 验证（`tests/test_prod_extreme_cuda_r158.py`，3 CUDA tests）→ **V100 3 passed**

- `test_cuda_prod_values_and_grad`：dim=None / 1 / 1+keepdim / 0 → 值+grad 对拍 torch.prod；
  含零数组 `[[0,2,3],[1,0,0]]` dim=None/1 → 值+grad 对拍 torch
- `test_cuda_amax_amin_values_and_grad`：amax/amin × (None/1/1+keepdim/0) → 值+grad 对拍 torch
- `test_cuda_cumprod_values_and_grad`：普通数组 + 含零数组 × dim 0/1 → 值+grad 对拍 torch

本地：`test_indexing_ops_batch3/4 + test_indexing_cuda + 新测试` → 19 passed / 8 skipped。

## `any/all` ValueError 追查（非 CUDA bug，未改代码）

`T.any(x > 1.0)` 报 `ValueError: truth value of an array ... ambiguous`。追查：`Tensor.__gt__` 是**文档化**的
「返回 numpy bool 数组」实现（`_cmp` 里 `op(self.to_numpy(), rhs)`）——CUDA 张量同样 D2H 返回 ndarray。
`stats_ops.any/all` 只接受 Tensor，`not isinstance(input, Tensor)` → 走 builtin `any(ndarray)` → ValueError。
→ 该报错 **CPU 上也一样**，不是 CUDA 回归；`any/all` 的 CUDA 路径只接受 Tensor 输入（`dim` 路径用 `cmp_ts` + `_bool_cuda_tensor`）。
未在本轮改（保持范围）；若要改，可让 `any/all` 接受 bool ndarray 输入。

## 边界

- host numpy（float64 内部计算 → float32 输出）；prod/cumprod 溢出口径同 CPU（float64 中间值）。
- 仍未 CUDA：`bincount`；其它模块另有 host fallback（misc/linalg/einsum…）。
