# R165 — `unique(dim=...)` CPU 实现（原 NotImplementedError）+ CUDA 走 R152 递归自动覆盖

> V100 仍被 ntfy 每日配额阻塞 → 本轮做**不需要 V100 的 CPU 语义补齐**：`torch.unique(input, dim=...)`。
> 原实现 `raise NotImplementedError("unique(dim=...) 暂未实现")`；CUDA 分支（R152）递归调 CPU 路径 → dim 版实现后 CUDA 也通（待跑）。

## 实现（`indexing.py` → `unique` 的 dim 分支）

- `d = _norm_dim(dim, a.ndim)`；`n = a.shape[d]`；`am = np.moveaxis(a, d, 0)`；`rows = am.reshape(n, -1)`
- `sorted=True`：`np.unique(rows, axis=0, return_inverse, return_counts)` → 字典序升序唯一行（与 torch 一致）
- `sorted=False`：不用 numpy 排序 —— 按 **first-occurrence** 顺序（tobytes 键）构造 uniq_rows 与 inverse；counts=`bincount(inv)`
  （torch 的 sorted=False 顺序未定义；ORV 沿用 dim=None 版 `sorted=False` 的 first-occurrence 约定）
- 值：`uniq_rows.reshape((u,)+am.shape[1:])` → `moveaxis(..., 0, d)` 还原形状；float → float32，整型保原 dtype
- 可选 `inverse`（shape (n,)，int64）、`counts`（shape (u,)，int64）；都不要求时返回单个 Tensor
- **CUDA**：R152 的 CUDA 分支 `unique(Tensor(to_numpy), ..., dim=dim)` → 递归命中新 CPU dim 路径 →
  `_cuda_result_tensor` 逐个转（float `.cuda()` / int64 `_from_gpu`）；**待 V100 验证**（`test_cuda_unique_dim_matches_torch`）。

## 测试（`tests/test_unique_dim_r165.py`）— 本地 4 passed / 1 skipped（CUDA）

- dim=0：values / inverse / counts 对拍 torch.unique(dim=0) （`[[3,1],[1,2],[3,1],[0,5]]`）
- dim=1：values / inverse / counts 对拍 torch（返回列向 slices，shape (4,2)）
- 3-D + 负 dim（1 与 −2）：重复 slice 存在时 对拍 torch
- sorted=False：验证 first-occurrence 顺序（`[[3,1],[1,2],[0,5]]`，inv `[0,1,0,2]`，cnt `[2,1,1]`）
- CUDA：`test_cuda_unique_dim_matches_torch`（dim 0/1 values+inverse+counts vs torch）→ 本地 skip

## 状态

- 本地：`tests/test_unique_dim_r165.py` 4 passed, 1 skipped；`test_indexing.py` 等不回归。
- V100 排队：R162 nanmedian、R163 isclose、**R165 unique(dim) CUDA**（配额恢复后一起跑）。
- 相关：`unique(dim=None)` 与 `unique(dim=...)` 的 `sorted=False` 都走 first-occurrence（CPU 约定）。
