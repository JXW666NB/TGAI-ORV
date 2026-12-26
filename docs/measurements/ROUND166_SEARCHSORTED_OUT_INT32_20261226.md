# R166 — `searchsorted(out_int32=True)` 实现（原 NotImplementedError）+ CUDA host-fallback 的 int32 输出

> V100 仍被 ntfy 每日配额阻塞 → 继续做本地可验证的 CPU 语义补齐。
> ORV 已有 `int32` DType（`__init__.py`: `int32 = DType("int32", np.int32, False)`），所以 out_int32 可以直接产出 int32 张量。

## 实现（`numeric_ops.py` → `searchsorted`）

- 删除 `if out_int32: raise NotImplementedError(...)`；CPU 末尾：
  `if out_int32: Tensor(np.ascontiguousarray(np.asarray(res, np.int32)), dtype="int32")`；否则原 int64 返回。
- CUDA 分支（R152 递归 → CPU searchsorted 已可产 int32）：转回 CUDA 时按 `out_int32` 选
  `_wrap_dtype(np.dtype("int32"))` 或 int64（`_from_gpu(rt.h2d(arr.astype(float32)))`）。
- 1-D / ND batched / `right=True` / `side` / `sorter` 与原来一致；`out_int32=False` 不变（int64）。

## 测试（`tests/test_searchsorted_out_int32_r166.py`）

- CPU：`out_int32=True` → `to_numpy().dtype == np.int32`，值对拍 `torch.searchsorted(..., out_int32=True)`（默认/right=True）；
  默认仍 int64；ND batched (2,2) 对拍 torch → **本地通过**
- CUDA：`test_searchsorted_out_int32_cuda`（device cuda、dtype int32、值对拍 torch CUDA）→ 本地 skip，**待 V100**
- 本地回归：`test_numeric_ops_batch5.py` + `test_numeric_ops_cuda_r157.py` + 新测试 → **25 passed, 5 skipped**

## 状态

V100 待补清单：R162 nanmedian、R163 isclose、R165 unique(dim) CUDA、**R166 searchsorted out_int32 CUDA**（ntfy daily quota 约 14:57 恢复）。
