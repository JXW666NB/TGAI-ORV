# R144 — misc_ops / linalg_ops 的 CUDA device-drop 守卫（不再静默返回 CPU 张量）

> R143 探针：misc_ops / linalg_ops 里一批 host-numpy 算子在 CUDA 输入时会 `to_numpy()` 后**静默返回 CPU 张量**
> （device drop，结果数值对但设备错 → 后续运算会混设备报错，或悄悄在 CPU 上继续）。本轮按 R135 对 loss 的做法加守卫。

## 1. 实现：在模块级 `_np()` 处集中 guard

两个模块的所有 host-numpy 数值路径都先走 `_np(t)`（= `t.to_numpy()`）。在 `_np` 开头加：

```python
if getattr(t, "device", "cpu") == "cuda":
    raise NotImplementedError("misc_ops: CUDA 输入尚未实现（host numpy 参考实现，以前会静默返回 CPU 张量）"
                              "。修法：先 .cpu() 再算；clip 已支持 CUDA")
```
`linalg_ops._np` 同款（消息前缀 `linalg:`，提示 vector_norm/norm(dim=…) 已支持 CUDA）。

覆盖（CUDA 输入 → NotImplementedError）：
- misc_ops: `trace` `signbit` `block_diag` `trapezoid` `lgamma` `digamma` `erfinv` `sinc` `i0` `histc` `cummax` `cummin` `argwhere`
- linalg: `det` `inv` `solve` `cholesky` `qr` `svd` `eigvalsh` `eigh` `eigvals` `lstsq` `pinv` `matrix_rank` `slogdet`、`norm`（2-D / ord 走 numpy 的分支）

不触发 guard（CUDA 可用，保持不变）：`clip`、`linalg.vector_norm`、`linalg.norm(dim=…)`/1-D norm、`triu_indices`/`tril_indices`
（无张量输入）、`bucketize`（本来就抛 NotImplementedError）。

## 2. V100 验证（`tests/test_cuda_guard_misc_linalg_r144.py`，3 CUDA tests）

V100：3 新 + 12（`test_misc_ops_r131.py` + `test_linalg_r129.py` CPU）→ **15 passed**。

- `test_cuda_misc_ops_guards`：13 个 misc_ops 算子 CUDA 输入 → NotImplementedError（断言消息含 CUDA + misc_ops）
- `test_cuda_linalg_guards`：det/inv/solve/cholesky/qr/svd/eigvalsh/slogdet/matrix_rank → NotImplementedError
- `test_cuda_capable_ops_still_work`：clip、linalg.vector_norm、linalg.norm(dim=1)、vector_norm(x,2)、T.norm(x) 仍返回 CUDA 张量

本地：`test_misc_ops_r131.py + test_linalg_r129.py + test_cuda_guard_misc_linalg_r144.py` → 12 passed, 3 skipped。

## 3. 全量

本地全量：**1773 passed, 156 skipped, 24 failed**（同 R139 基线；skip 156 = 150 + R143 3 + R144 3）。

## 4. 边界

- 这些算子**还没 CUDA 实现**（只是不再静默错设备）；真要用 CUDA 得先 `.cpu()`，或等后续补组合实现（trace/trapezoid 等）。
- 守卫在 `_np` 这一层 → 若将来某算子内部把中间 CUDA 张量传进 `_np` 也会报错（合理）。
- `linalg.norm` 的 2-D 矩阵范数（fro/1/inf/2/nuc…）是 numpy 实现 → CUDA 仍报错；1-D / 带 dim 的 vector norm 是 CUDA 的。
