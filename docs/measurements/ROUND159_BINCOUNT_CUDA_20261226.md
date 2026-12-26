# R159 — `numeric_ops.bincount` CUDA（numeric_ops 最后一个 host-only op）

> V100 探针（R157/R158 后）：numeric_ops 里只剩 `bincount` 是 `_require_not_cuda`。
> 本轮 host-fallback：numpy bincount；int64 CUDA 输出 / weighted → float CUDA + 对 weights 的梯度。

## 实现（`numeric_ops.py` → `_bincount_cuda`）

- 输入：int64 CUDA Tensor（float32 位存储 + dtype wrapper；`to_numpy()` 还原 int64）；校验同 CPU
  （1-D、整数 dtype、非负、minlength ≥ 0）
- 无 weights：`np.bincount(iv, minlength=ml)` → int64 → CUDA int64
  （`Tensor._from_gpu(rt.h2d(cnt.astype(np.float32)), dtype=_wrap_dtype(np.dtype("int64")))`）；空输入 → `zeros(max(ml,0))`
- 有 weights：`wv = w.to_numpy().reshape(-1)`；`np.bincount(iv, weights=wv.astype(float64), minlength=ml)` → float32 CUDA；
  对 weights 可微：`bw: gg=g.to_numpy(); dw = gg[iv]; _acc(grads, w, rt.h2d(dw))`
- 入口：`if _is_cuda(t): return _bincount_cuda(t, weights, minlength)` 放在 `_require_not_cuda(t)` 前

## 注意：`.cuda()` 是 float32 叶子搬家（不保 dtype）

`Tensor.to("cuda")` 走 `rt.h2d(np.asarray(self.data, np.float32))`，int64/bool 会被变 float32。
所以测试里 int64 CUDA 张量用 `Tensor._from_gpu(rt.h2d(vals.astype(np.float32)), dtype=_wrap_dtype(np.dtype("int64")))` 构造
（同 argwhere/cummax/unique 的既有做法）。**这本身是个已知边界**（`.cuda()` 不保 dtype），未在本轮改核心 `to()`。

## V100 验证（`tests/test_bincount_cuda_r159.py`，2 CUDA tests）→ **V100 2 passed**

- `test_cuda_bincount_unweighted`：`[0,1,1,3,1]` → 值对拍 torch.bincount（int64）；minlength=6；空输入 minlength=3
- `test_cuda_bincount_weighted_and_grad`：weights CUDA requires_grad → 前值对拍 torch；**grad 用解析式** `dL/dw_i = g[input_i]` 校验；
  minlength+weights 前值对拍 torch

### 首跑 1 failed（torch 限制，不是引擎）
`(tout * g).sum().backward()` → `RuntimeError: derivative for aten::bincount is not implemented`
（torch.bincount 对 weights 没有 autograd）。→ 测试改为解析式校验（R159b）→ 2 passed。

### 传输
V100 `git pull` 两次 `Recv failure: Connection was reset` → ntfy 分块上传 numeric_ops.py 14 块 + 测试 2 块（sha 一致），
join 成功；R159b 测试修复用小 py 脚本 V100 就地改。本地 push 正常。

## 边界

- host numpy；CUDA 无 weights → int64 CUDA（fp32 传输 ≤2^24 精确，计数超 2^24 会不精 — 与既有 int64 壳相同）
- `bincount` 的 `weights` 若为 CPU Tensor 且 input 为 CUDA：grad 走 CPU `_accum_grad`（混合设备边界，不推荐）
- numeric_ops 至此 CUDA 全覆盖（searchsorted R152；nan_to_num/isnan/isinf/isfinite/logcumsumexp/diff + addmm/outer/tensordot R157；
  bincount R159）
