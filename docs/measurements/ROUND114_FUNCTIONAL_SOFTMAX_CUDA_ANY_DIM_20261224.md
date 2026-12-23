# R114 — `T.functional.softmax / log_softmax` CUDA 任意 dim（非 lastdim 走组合回退）

> 承接 R113：`T.softmax` / `T.log_softmax`（`indexing.py`）在 R113 已支持任意 dim 的 CUDA 组合路径，
> 但**另一份实现** `T.functional.softmax` / `T.functional.log_softmax`（`__init__.py` 的 `_Functional` 静态方法）
> 走的是原生 `_softmax_cuda` / `_log_softmax_cuda`，**只支持最后一维**（其它 dim 在 CUDA 上抛 NotImplementedError）。
> 两套入口行为不一致 → 本轮修。

## 1. 改动（`__init__.py` — `_Functional.softmax` / `_Functional.log_softmax`）

```python
if getattr(x, "device", "cpu") == "cuda":
    nd = len(tuple(x.shape))
    if nd >= 1 and int(axis) % nd == nd - 1:
        return _softmax_cuda(x, axis)          # 原生 lastdim 内核（保持最快的既有路径）
    from . import indexing as _ix114
    return _ix114.softmax(x, dim=int(axis))    # 非 lastdim → R113 的组合路径（max-shift→exp→sum→div）
```
- lastdim（`axis == ndim-1` 或 `-1`、包括 `ndim=1` 的任意整数等价写法 `% nd`）→ 走原来的原生内核，**行为不变**；
- 其它 dim → 走 `indexing.softmax` 的 CUDA 组合路径（R113 已 V100 验证）。
- 支持 `dim=` 与 `axis=` 两种关键字；CPU 路径未改。

## 2. V100 实测（vs torch.cuda 2.6.0+cu124）

- `T.functional.softmax` / `T.functional.log_softmax` dim 0/1/2/-1（3-D 输入）、`dim=` 与 `axis=` 两种写法：
  前向 + 随机 g 反向全部通过：**ferr ≤ 2.38e-7，gerr ≤ 3.58e-7**。
- `T.softmax(dim=)` 同 dim 同结果（与 functional 一致）。
- **V100 pytest**：`tests/test_softmax_cuda.py` **5 passed**（原 4 项 + 新增 `test_cuda_functional_softmax_any_dim`）。

## 3. 回归

- 本机：`test_softmax_logsumexp_ops.py` + `test_softmax_cuda.py`（CUDA skip）+ `test_autocast_sim/policy` → 23 passed, 5 skipped。
- 本机全量：**1663 passed, 112 skipped, 23 failed**（23 = 同一批 pre-existing；skipped 111→112 = 新增 1 个 CUDA 用例本机 skip）。
- `tests/test_softmax_cuda.py` 曾因 PowerShell `Add-Content` 引入 CRLF，已归一为 LF。

## 4. 边界

- 非 lastdim 的 functional 路径就是 R113 的组合实现（多次发射，非 fused）；lastdim 仍是原生内核。
- 其它仍 CPU-only 不变：`argmax/argmin/amax/amin/prod/cumprod/nonzero/unique/masked_select/sort/argsort/topk/gather/scatter`、
  排序统计 `kthvalue/median/nanmedian/quantile/nanquantile`。
- 仅 float32。
