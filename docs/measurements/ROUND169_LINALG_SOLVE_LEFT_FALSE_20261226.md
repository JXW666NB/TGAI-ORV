# R169 — `linalg.solve(left=False)`（X A = B）实现 —— CPU + CUDA host-fallback

> V100 仍被 ntfy 每日配额阻塞 → 本地 CPU 语义补齐。
> 原 `linalg.solve(A, B, left=False)` 在 CPU 与 `_solve_cuda` 都 `NotImplementedError`。torch: `left=False` 解 `X A = B`。

## 语义（torch 实测确认）

- `X = solve(A^T, B^T)^T`；`B` 必须是 2-D `(k, n)`（n=A.shape[0]），返回 `(k, n)`；`X = B @ inv(A)` ✓
- 梯度（与 torch 数值对比确认）：`dB = G @ A^{-T}`；`dA = -(X^T @ G @ A^{-T})`

## 实现（`linalg_ops.py`）

- CPU `_LinalgNamespace.solve`：`left=False` 分支 → 校验 `bn.ndim==2 and bn.shape[1]==an.shape[0]` →
  `np.linalg.solve(an.T, bn.T).T` → Tensor（requires_grad=need，_parents=(a,b)）；bw 用上面两式 → `_acc(grads, …, dx.astype(f32))`
- CUDA `_solve_cuda`：同样公式 + `Tensor._from_gpu(rt.h2d(...))` / `_acc(grads, …, rt.h2d(...))`（V100 待验证）
- 形状不合法 → 明确 RuntimeError；奇异 → 原有报错文案

## 测试（`tests/test_linalg_solve_left_false_r169.py`）

- CPU：`A=[[2,1],[0.5,1.5]]`, `B (3,2)` → x 对拍 `torch.linalg.solve(..., left=False)` 与 `B@inv(A)`；
  加权 loss → dA、dB 对拍 torch → 通过
- 形状错误 → RuntimeError
- CUDA：`test_solve_left_false_cuda_values_and_grads`（值 + dA/dB 对拍 torch CUDA）→ 本地 skip，**待 V100**
- 本地：`test_linalg_r129.py`、`test_linalg_cuda_r149.py` 不回归 → 8 passed / 6 skipped

## 状态

V100 待补队列：R162 nanmedian(dim=None) CUDA、R163 isclose CUDA、R165 unique(dim) CUDA、R166 searchsorted out_int32 CUDA、
R169 solve(left=False) CUDA。
