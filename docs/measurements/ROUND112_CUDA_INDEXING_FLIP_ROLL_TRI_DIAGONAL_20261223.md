# R112 — 索引/形状原语 CUDA 化：flip / roll / triu / tril / diagonal / stack（纯组合，无新内核）

> 承接「CUDA 优先」：V100 探测发现 `flip / roll / triu / tril / diagonal / stack` 等常用原语仍 CPU-only
> （`indexing._as_np` 对 CUDA 抛 NotImplementedError、`T.stack` 直接抛）。本轮全部用已有 CUDA 原语
> **组合**实现（负步长切片 / cat / permute / mask 乘法），不新增内核。
> 环境：V100-PCIE-32GB（192.168.0.99，torch 2.6.0+cu124）；ORV 代码在 `D:\orv_r108\python`。

## 1. 改动

### `indexing.py`

| op | CUDA 实现 | 备注 |
|---|---|---|
| `flip(x, dims)` | `x[tuple(idx)]`，dim 处 `slice(None, None, -1)` | getitem 负步长切片前向+反向都支持 CUDA（梯度自动 = 再 flip 一次） |
| `roll(x, shifts, dims=None)` | 每轴：`cat([x[..., n-k:n], x[..., 0:n-k]], dim=d)`；`dims=None` 先 `reshape(-1)` 滚再 reshape 回；多轴按顺序逐轴滚 | 支持负 shift、shift > n（取模）、多 dims；反向由 cat/slice 自动求导 |
| `triu(x, diagonal=0)` / `tril(...)` | 生成同形 0/1 mask（numpy 计算 mask 再 `T.tensor(...).cuda()`）→ `x * mask` | mask 乘法在 CUDA 上可微（梯度自动只留在三角区）；前导 batch 维不变 |
| `diagonal(x, offset, dim1, dim2)` | `permute(rest + [d1,d2])` 把两轴移到最后 → 对每个前导指标 `block[i, j]`（标量 Tensor）→ `T.stack(rows)` → 前导维 `T.stack(parts).reshape(lead + (L,))` | 支持任意 dim1/dim2、offset 正负；反向经 getitem 自动聚合（scatter 回原位置） |

### `__init__.py`：`T.stack` 加 CUDA 路径
`T.stack(tensors, dim=0)` 原对 CUDA 抛 NotImplementedError → 现在 CUDA 时：
把每个 `t` `reshape(shape[:dim] + (1,) + shape[dim:])` 再 `T.cat(parts, dim=ax)`（`ax` 支持负 dim、越界 IndexError；
形状不一致/混设备报错）。CPU 路径不变。这也是 `diagonal` 的 CUDA 实现依赖的拼接原语。

## 2. V100 实测（vs torch.cuda 2.6.0+cu124）

- **flip**（dim0 / dim1 / 多 dims (0,2) / 负 dim）：ferr 0.0 / gerr 0.0
- **roll**（dim1、-1、shift 5 > n、扁平、多 dims (1,2)@(0,2) 3-D、2-D (1,-1)@(0,1)）：ferr 0.0 / gerr 0.0
- **triu/tril**（k=0/±1、3-D、4×4 k=2）：ferr 0.0 / gerr 0.0
- **diagonal**（2-D k=0/±1、4×4、3-D dim(0,1)/(1,2)/(0,2)、offset 1）：ferr 0.0 / gerr 0.0
- **stack**（dim 0/1/2/-1，梯度也验）：`tests/test_indexing_cuda.py` 5 项中 `test_cuda_stack` 含
  与 torch.cuda 的前向+梯度逐元素对拍。
- **V100 pytest**：`tests/test_indexing_cuda.py` → **5 passed**。

## 3. 回归

- 本机相关子集 **87 passed, 35 skipped**（`test_indexing_cuda.py` 5 项无 CUDA 自动 skip）。
- 本机全量：**1663 passed, 107 skipped, 23 failed**（23 = 同一批 pre-existing；`test_indexing_cuda.py` 5 项本机 skip → skipped 102→107）。
- CHANGELOG / ROADMAP / OP_PARITY_MATRIX 加 R112 行。

## 4. 边界与说明

- 全部是**组合实现**（非 fused 内核）：`flip` 用负步长切片、`roll` 用 cat、`triu/tril` 用 mask 乘、
  `diagonal` 用 getitem + stack；性能未测（`diagonal` 对前导维逐个标量取再 stack，较慢，仅参考）。
- 仍 **CPU-only**（R107 剩余）：`kthvalue / median / nanmedian / quantile / nanquantile`（需排序）；
  以及 `argmax/argmin/amax/amin/prod/logsumexp/softmax/log_softmax/nonzero/unique/masked_select/sort/argsort/topk/gather/scatter*`
  （探测确认仍 CPU-only，其中 `T.narrow` 已 CUDA）。
- 仅 float32；`roll(shifts>n)` 取模同 torch；`diagonal` 越界 → 空（同 CPU 路径）。
