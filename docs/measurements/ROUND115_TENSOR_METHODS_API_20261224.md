# R115 — 把索引/归约算子挂成 Tensor 方法（torch 风格 `x.argmax()` / `x.softmax()` …）

> 背景：R111–R114 让一批算子有了 CUDA 路径，但其中不少只有**顶层函数**（`T.argmax(x)`），
> 按 PyTorch 习惯写 `x.argmax()` / `x.softmax()` / `x.sort()` 会 `AttributeError`。
> 本轮把 23 个顶层算子暴露为 `Tensor` 方法（薄代理 `_elem_method`，与顶层同一实现/同一 CPU/CUDA 行为）。

## 1. 新增 Tensor 方法（23 个）

`argmax, argmin, amax, amin, prod, cumsum, cumprod, nonzero, sort, topk, unique, gather,
scatter, scatter_add, index_select, masked_select, roll, triu, tril, diagonal,
logsumexp, softmax, log_softmax`

- 实现：`__init__.py` 末尾 `for _n in (...): setattr(Tensor, _n, _elem_method(globals()[_n]))`（`_elem_method` 保留 `__doc__`，`T.help(tag="算子")` 可见说明；无同名冲突才挂）。
- `x.<op>(...)` 与 `T.<op>(x, ...)` 完全等价（同一函数，只是 self 作为第一个参数）。
- 之前 R105/R106 的 elementwise/shape 方法已有（erf/gt/squeeze/tile…）；本轮补齐 indexing/reduction 这一块。

## 2. 验证

- 本机 `tests/test_tensor_methods_r115.py`：**3 passed, 1 skipped**（CUDA 用例本机 skip）
  - 23 个方法存在且可调用
  - `x.argmax()` / `x.amax()` / `x.prod()` / `x.cumsum(1)` / `x.softmax(1)` / `x.log_softmax(1)` /
    `x.logsumexp(1)` / `x.triu()` / `x.tril(1)` / `x.diagonal()` / `x.roll(1,1)` 与顶层函数结果逐元素相同；
    `x.argmax(dim=1)` / `x.amax(dim=1)` 与 torch 一致
  - `x.softmax(1)` 前向+梯度与 torch 对拍；`x.sort(dim=1)` 的 values/indices 与 torch 一致
- V100：**4 passed**（含 CUDA 用例：`x.softmax(1)`/`x.cumsum(1)`/`x.triu()`/`x.diagonal()` 在 CUDA 张量上
  走已实现的 CUDA 路径与 torch.cuda 对拍）
- 注意：CUDA 上仍 CPU-only 的算子（`amax/argmax/prod/sort/topk/gather/scatter/...`）通过方法调用时同样抛
  NotImplementedError —— 方法只是转发，没有偷偷换 CPU 路径。

## 3. 回归

- 本机相关（softmax/api_completeness/nn_ops/help L0+r108–r111）**52 passed**。
- 全量首次跑出现 **20 errors**（`test_contrib_ops`）：新挂的 `Tensor.roll` 与 contrib 插件同名 → `contrib.autoload()`
  报「算子 'roll' 与核心算子重名」。修（R115b）：
  - `functional.roll` / `functional.flip` 也挂上 core 实现（`T.functional.roll(x,[2],[0])` 此前只有 contrib 才有；
    挂上后 contrib 的同名插件冗余、被跳过）；
  - **仅**对与 contrib `_SPECS` 真正撞名的 `roll`（及 `flip`）预登记进 `ops_plugin._REGISTRY`；
    不预登记 `softmax` 等（否则破坏 `test_core_name_requires_explicit_replace` 的「核心重名」契约）。
  - 修后：`tests/test_contrib_ops.py` 等 108 passed / 1 skipped。
- **全量（修后）：23 failed, 1666 passed, 113 skipped** —— 23 = 同一批 pre-existing；
  较 R114（1663 / 112 / 23）passed +3（`tests/test_tensor_methods_r115.py` 本机 3 passed）、skipped +1（其 CUDA 用例本机 skip）。

## 4. 边界

- 纯 API 补齐，不改任何算子数值语义；没有新增内核/CUDA 路径。
- 仍 CPU-only 的算子（`argmax/argmin/amax/amin/prod/cumprod/nonzero/unique/masked_select/sort/argsort/topk/gather/scatter`、
  排序统计 `kthvalue/median/nanmedian/quantile/nanquantile`）本轮未 CUDA 化。
