# R149 — `linalg_ops` 全量接 CUDA（host numpy 值 + CUDA Tensor；det/inv/solve/cholesky 可微）

> R144 给 linalg 加了 CUDA guard（NotImplementedError）。本轮把全部 linalg 函数接上 CUDA：
> 值用同一套 numpy float64 代码算；输出装 CUDA Tensor；**可微的 4 个**把 CUDA 反向的 GpuBuf 梯度
> `g.to_numpy()` 转成 numpy → 算解析 dx → `rt.h2d` 回 GpuBuf 给 `_acc`。

## 实现（`linalg_ops.py`）

- 模块级 CUDA helpers：`_det_cuda` / `_inv_cuda` / `_solve_cuda` / `_cholesky_cuda`（前向 numpy；反向同 CPU 公式，
  `gg = np.asarray(g.to_numpy(), np.float64)`；`_acc(grads, a, rt.h2d(dx))`）。
  - det: `d=det(an)`；grad = `gg*d*inv(an).T`
  - inv: `ai=inv(an)`；grad = `−ai.T @ gg @ ai.T`
  - solve: x=solve(an,bn)（1-D/2-D rhs）；grad A = `−inv(an).T @ gx`，grad B = `inv(an).T @ gg`
  - cholesky: `L=chol(an)`；grad `0.5(c+c.T)`，`c=Li.T @ Φ(L.T gg) @ Li`；`upper=True` 同 CPU 语义返回 `L.T`（不可微）
- 非可微（qr / svd / eigvalsh / eigh / eigvals / lstsq / pinv / matrix_rank / slogdet）：
  `if A.device=='cuda': 用 _cuda_of(A)（CPU float32 Tensor）递归调 CPU 路径 → 结果 .cuda()`；
  - `matrix_rank` 的 int64 标量：`Tensor._from_gpu(rt.h2d(rv), dtype=_wrap_dtype(int64))`（同 R147 argwhere）；
  - `lstsq` 的 `_LstsqResult` 三个 Tensor 字段 .cuda()。
- `linalg.norm` 的 2-D 矩阵范数分支：CUDA → 用 CPU Tensor 递归算 → `.cuda()` 标量；
  1-D / dim= 的 vector norm 仍走 vector_ops（本已 CUDA）。
- `_np` 的 guard 保留（兜底；目前没有路径会撞上）。
- **删掉** `tests/test_cuda_guard_misc_linalg_r144.py`（guard 体系已全部解除：misc R145–R148，linalg R149）。

## V100 验证（`tests/test_linalg_cuda_r149.py`，5 CUDA tests）

**V100：11 passed**（5 新 CUDA + 6 `test_linalg_r129.py` CPU）

- `test_cuda_det_values_and_grads`：2×2 / 3×3 → value 与 grad 对拍 `torch.linalg.det` autograd
- `test_cuda_inv_values_and_grads`：值对拍；加权 loss → grad 对拍 torch
- `test_cuda_solve_values_and_grads`：B 2-D 与 1-D → 值 + A/B 梯度对拍 torch
- `test_cuda_cholesky_values_and_grads`：值 + grad 对拍 torch（下三角）；upper=True → CUDA、=L.T
- `test_cuda_linalg_non_diff_matches_cpu`：qr/svd/eigvalsh/eigh/eigvals/pinv/matrix_rank(int64)/slogdet/lstsq 值对拍 CPU；
  2-D norm（None/fro/1/-1/inf/2）对拍 CPU；device 全 cuda

## 边界

- 都是 **host numpy** 算（to_numpy → numpy → h2d）：不是 GPU kernel；大矩阵有 D2H/H2D 往返。
- 可微仅 det / inv / solve / cholesky(lower)；其余同 CPU 语义（不可微、requires_grad=False）。
- 返回值 dtypes：float32（同 CPU）；matrix_rank int64。
- torch 的 cholesky upper 等语义未对齐（CPU 本来就如此）；只保证与 CPU 同一套语义 + torch 对拍了下三角 4 个可微算子的 grad。
- linalg 现在**没有 CUDA guard**；再没有 host-numpy 的 CUDA device-drop 模块（misc/linalg 均已接）。
