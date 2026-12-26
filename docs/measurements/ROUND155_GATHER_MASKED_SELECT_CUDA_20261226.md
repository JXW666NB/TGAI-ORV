# R155 — CUDA host-fallback：`gather` / `masked_select`；修 `index_select` CUDA outer>1 的 device drop

> V100 探针：`gather` / `masked_select` 抛 NotImplementedError（《该索引算子暂不支持 CUDA 张量》）；
> `index_select` 在 outer==1 有 CUDA 路径，但 **outer>1** 走 `_out_tensor(...)` 返回 **CPU** 张量（device drop，
> 之前探针因为把 CUDA Tensor 当 index 传入而先报 TypeError 掩盖了这一点）。

## 实现（`indexing.py`）

- **gather**：CUDA 输入 → `_gather_cuda(t, dim, index)`：
  - `a=t.to_numpy()`；index 可 CPU/CUDA Tensor 或 ndarray（`index.to_numpy()`）
  - 同 CPU 校验（ndim/非 dim 轴大小/越界）→ 必要时截取 src 前缀 → `np.take_along_axis`
  - `ot = Tensor._from_gpu(rt.h2d(out), requires_grad=need, _parents=(t,))`
  - bw 与 CPU 同一数学（same-shape 时 `np.add.at(dx2[o,:,k], i2[o,:,k], g2[o,:,k])`；否则 general loop）→
    `gg = g.to_numpy()` → dx → `_acc(grads, t, rt.h2d(dx))`
- **masked_select**：CUDA → `_masked_select_cuda(t, mask)`：
  - mask 可 CPU bool ndarray 或 CUDA bool Tensor（`.to_numpy()`），broadcast 到 a.shape
  - out = `a[mm]` → `_from_gpu(h2d, requires_grad=need, _parents=(t,))`
  - bw: `dx[mm] = gg` → `_acc(grads, t, rt.h2d(dx))`
- **index_select**：
  - 允许 `index` 为 Tensor（`to_numpy()`）→ 之前 CUDA Tensor 索引直接 TypeError
  - outer>1 的 CUDA 分支：原来 `_out_tensor`（CPU）→ 现在 `_from_gpu(h2d(gathered), requires_grad=need, _parents=(x,))`，
    bw `np.add.at` → `_acc(grads, x, rt.h2d(dx.reshape(shape)))`；CPU 路径不变

## V100 验证（`tests/test_gather_indexing_cuda_r155.py`，3 CUDA tests）

- `test_cuda_gather_values_and_grad`：idx ndarray 与 idx CUDA Tensor 两种；dim=1 → 值对拍 torch.gather；
  加权 loss → grad 对拍 torch；index 形状比 input 小（非 dim 截取）也测
- `test_cuda_masked_select_values_and_grad`：mask= X>1（CPU bool ndarray）→ 值/grad 对拍 torch.masked_select；
  CUDA bool mask Tensor 也测
- `test_cuda_index_select_outer_gt1`：x (2,3) dim=1 idx [0,2] → device cuda、值/grad 对拍 torch.index_select；
  CUDA Tensor index 也接受

**V100：3 passed**；连同 `test_indexing_cuda`, `test_indexing_cuda_r152`, `test_stats_order_cuda_r154`,
`test_stats_ops_cuda` 一起跑 → **22 passed**（5.7s）。本地 CPU indexing 相关 43 passed / 11 skipped。

V100 同步：`git checkout -- . && git pull`（cbab95d → 997ae81），把 ntfy 上传的 R154 文件换回 git 历史（内容一致）。

## 边界

- host numpy（D2H/H2D）；值/grad 的 CUDA 壳与 scatter（真算在 numpy）。
- `index_select` 的 outer==1 真 CUDA 路径（`rt.gather_rows`）不变；outer>1 是 host fallback。
- 仍未 CUDA：`scatter_add` / `scatter` / `index_put` 等（host-only）；
- 此前记的 CUDA gap（sort/argsort/topk/median/kthvalue/quantile）已在 R153/R154 接上。
