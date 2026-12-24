# R122 — Tensor 基础 API 补齐（torch 风格 `item()` / `tolist()` / `len()` / `iter()` / `bool()` / `is_leaf` / `is_floating_point()` / `mT`）

> 用户重审要求：对齐 PyT 通用 API + 严格语义。审计发现 `Tensor.item()` / `tolist()` / `len(x)` / `for row in x:` / `bool(x)` /
> `is_leaf` / `is_floating_point()` / `mT` 都缺（`item()` 直接 AttributeError，`len(x)` → `TypeError: object of type 'Tensor' has no len()`）。
> torch 2.13 CPU oracle 逐项对拍。

## 1. 新增（`__init__.py` 末尾 R122 块）

| API | 行为（对齐 torch） |
|---|---|
| `x.item()` | numel==1 → Python 标量（float / int / bool，按 dtype）；≠1 → `RuntimeError("a Tensor with N elements cannot be converted to Scalar")`（同 torch） |
| `x.tolist()` | 嵌套 Python list（按 dtype） |
| `len(x)` | 第 0 维长度；0-d → `TypeError("len() of a 0-d tensor")`（同 torch） |
| `iter(x)` / `for row in x` | 沿第 0 维逐行 yield `x[i]`（0-d → `TypeError("iteration over a 0-d tensor")`）；带 requires_grad 时切片连在计算图里（`sum(r.sum() for r in y).backward()` 梯度全 1 ✓） |
| `bool(x)` | numel==1 → `bool(value)`（**任意** ndim 的单元素都允许，同 torch）；>1 → `RuntimeError("Boolean value of Tensor with more than one value is ambiguous")` |
| `x.is_leaf` | 无 `_parents` → True；算子产出的中间量 → False（同 torch） |
| `x.is_floating_point()` | dtype 是否浮点（float16/bfloat16/float32/float64 → True；int/bool → False） |
| `x.mT` | 交换最后两维（矩阵 / 矩阵批次）；ndim<2 → `RuntimeError("tensor.mT is only supported on matrices or batches of matrices...")`（同 torch）；可微（反向再 mT） |

## 2. 验证（`tests/test_tensor_basic_api_r122.py` **7 passed**；torch 2.13）

- `item()`：float / int32 / int64 / bool，返回类型正确；sum 后标量 `.item() == 5.0`；多元素与空张量抛 RuntimeError
- `tolist()`：与 torch 相同嵌套结构；0-d 与 int dtype
- `len`/`iter`：与 torch 一致；0-d 抛 TypeError；requires_grad 行迭代梯度连通（全 1）
- `bool`：单元素任意 ndim（含 2-D `[[1.0]]`）与 torch 一样允许；多元素 RuntimeError
- `is_leaf` / `is_floating_point()`：`tx=y*2` 类对拍 torch；int/bool 张量 False
- `mT`：3-D `(2,3,4)→(2,4,3)` 与 torch 一致、值 = swapaxes、**梯度** = swapaxes(g)；2-D 同 `.T`；1-D/0-D 抛 RuntimeError

## 3. 回归

- 本机全量：**1711 passed, 113 skipped, 23 failed**（23 = 同一批 pre-existing；较 R121 的 1704 +7 = 新测试）。

## 4. 边界

- `item()`/`tolist()` 依赖 `to_numpy()`（CUDA 会 d2h，同步）。
- `is_leaf` 只按 `_parents` 判定（ORV 的 autograd 是闭包式，无 `.grad_fn` 对象；不提供 `grad_fn`）。
- `mT` 走 ORV `transpose`（CUDA 上是真拷贝，同既有语义）。
- `__bool__` 现在会让 `if tensor:` 对多元素张量抛 RuntimeError（torch 同）——ORV 自身代码无此用法（已 grep 核对）。
