# R167 — `nanmedian(dim=..., keepdim=...)` CPU 实现（原 NotImplementedError）

> V100 仍被 ntfy 每日配额阻塞 → 继续做本地可验证的 CPU 语义补齐。
> `torch.nanmedian(input, dim)` → namedtuple `(values, indices)`：沿 dim 忽略 NaN 取中位数（偶数取 lower），
> indices 是中位数元素在原张量里的下标；全 NaN slice → value NaN, index 0（torch 实测）；反向：grad 散到中位数元素。

## 实现（`stats_ops.py`）

- 新 helper `_nanmedian_dim_np(a, d, keepdim)`：
  `am = moveaxis(a, d, -1)`；`valid=~isnan(am)`；`key=where(valid, am, inf)`；`argsort(key, stable)`；
  `cnt=valid.sum(-1)`；`kk=max((cnt-1)//2, 0)` → `idx = order[k-th]` → `vals = am[idx]`；cnt==0 → nan, idx 0；
  `keepdim` → expand_dims(idx/vals, d)
- `nanmedian` 的 dim 分支（原 `raise NotImplementedError`）：返回 `namedtuple("NanmedianResult", ["values","indices"])`
  （indices int64）
- 反向（need 时）：`gg=g`；keepdim → squeeze gg 与 idx；`dxm=moveaxis(dx,d,-1)`；
  `np.put_along_axis(dxm, idx[...,None], gg[...,None])`；回 `_acc`（与 torch.nanmedian(dim) 的 grad 约定一致）
- CUDA：dim 版仍 `NotImplementedError`（只有 dim=None 有 R162 CUDA host-fallback；dim 版待接）。

## 测试（`tests/test_nanmedian_dim_r167.py`）

- `test_nanmedian_dim_values_indices_vs_torch`（parametrize dim,keepdim：1/F、1/T、0/F、0/T、−1/F）：
  含 NaN 的 2×4 → values（equal_nan）+ indices 对拍 torch.nanmedian(tx, dim=…, keepdim=…)
- `test_nanmedian_dim_grad_vs_torch`：dim 1 F/T、dim 0 → 加权 loss → grad 对拍 torch
- `test_nanmedian_dim_all_nan_slice`：全 NaN 行 → value NaN、index 0（对拍 torch）

**本地：17 passed, 3 skipped**（含 stats batch8 及 R154 order CUDA skip）。

## 过程中修的两处
- 测试里 CPU grad 是 numpy ndarray（不是 Tensor）→ 用 `np.asarray(x.grad)` 访问。
- bw 的 keepdim 分支：`idx` 已经被 expand_dims 过 → 需 `squeeze(idx, d)` 后再 `idx[..., None]` 做 `put_along_axis`
  （首跑报 indices/arr 维度不一致）→ 修后通过。

## 状态

V100 待补队列：R162 nanmedian(dim=None) CUDA、R163 isclose CUDA、R165 unique(dim) CUDA、R166 searchsorted out_int32 CUDA
（另可加 R167 nanmedian(dim) CUDA — 尚未实现 CUDA dim 版本）。
