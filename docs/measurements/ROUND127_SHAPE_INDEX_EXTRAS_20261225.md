# R127 — 形状/索引补充（`shape_extra.py`：`swapaxes / broadcast_to / broadcast_tensors / expand_as / view_as / unflatten / select / tensor_split / hsplit / vsplit`）

> 续 op parity 补齐：审计发现这些常用形状/索引 API 缺失（特别是 `broadcast_to`、`select`、`unflatten`、`tensor_split/hsplit/vsplit`、
> `expand_as`、`view_as`、顶层 `swapaxes`）。torch 2.13 CPU oracle 对拍。

## 1. 新增 `shape_extra.py`（全部组合在 ORV Tensor 上，自动可微）

| API | 语义（torch 对齐） |
|---|---|
| `swapaxes(x, d0, d1)` | = transpose（顶层补；Tensor.swapaxes 已有 R123） |
| `broadcast_to(x, shape)` | 目标维数可多于输入（前导补 1 再 expand）；目标维少于输入 → RuntimeError；size-1 维可扩 |
| `broadcast_tensors(*ts)` | 全部广播到共同形状（`np.broadcast_shapes`）→ list；不可广播 → RuntimeError |
| `expand_as(x, other)` / `view_as(x, other)` | = broadcast_to(x, other.shape) / reshape 到 other.shape |
| `unflatten(x, dim, sizes)` | 把 dim 拆成 sizes（支持**一个** −1 自动推断；多个 −1 → RuntimeError；乘积须等于该维长） |
| `select(x, dim, index)` | 沿 dim 取第 index 个切片并去掉该维（负 index 支持；越界 → IndexError）；可微（选定行 grad=1） |
| `tensor_split(x, sections_or_indices, dim=0)` | 份数：q,r=divmod(n,k) → 前 r 份 q+1 其余 q（torch 同）；索引列表 → 按边界切（含空段）；返回 tuple |
| `hsplit(x, sections)` | torch 语义：1-D 沿 0，否则沿 1 |
| `vsplit(x, sections)` | 沿 0 切；ndim<2 → RuntimeError（torch 对 1-D 报错） |

导出：`T.*` 顶层 + `T.functional.*` + `Tensor.*`（`broadcast_tensors` 是 variadic，不挂 Tensor；`swapaxes` 保留 R123 方法）。

## 2. 验证（`tests/test_shape_extra_r127.py` **6 passed**，torch 2.13）

- swapaxes (2,3,4) 轴 0/2、1/2 对拍 torch（值与形）
- broadcast_to：(2,1,3)→(2,4,3) 对拍 torch；1-D (3,)→(4,3) 前导补维；非法 (2,3)→(2,4,3) 抛 RuntimeError（torch 同样报错）
- broadcast_tensors 形状 [(2,4,3),(2,4,3)]；expand_as 值对拍；view_as 值 = reshape
- unflatten：dim=1 (2,3)、(-1, (2,-1))、dim=0 (1,2)、单 −1 `(2,3,-1)` → (2,2,3,1)（同 torch）；非法乘积 / 两个 −1 抛 RuntimeError
- select：dim=0/1 与负 index（-1, -2）值/形对拍；越界 IndexError；选定行梯度 = ones
- tensor_split：份数 4/3、索引 [2,4]、[0,3,6] 的 shape 与值对拍 torch；hsplit 3-D → (2,1,4)×3 对拍；vsplit 对拍；1-D vsplit 抛 RuntimeError
- 导出名检查；Tensor.swapaxes 仍为 R123 方法
- 全量：**1743 passed, 114 skipped, 23 failed**（23 = 同一批 pre-existing；较 R126 的 1737 +6 = 新测试）。

## 3. 边界

- 组合实现（`select` 经 getitem 切片 + squeeze；`tensor_split` 经切片）——ORV CUDA 支持取决于 getitem/slice 的 CUDA 路径（未在 V100 系统测）。
- `broadcast_to` 的 `-1` 占位（torch 的 broadcast_to 不支持 -1？torch.broadcast_to 要求显式 shape）→ 本实现不解析 -1（按 expand 语义可传 -1 保持原维）。
- `unflatten` sizes 支持 tuple/list；torch 的 named dims 不支持。
- `tensor_split` 的索引列表按 torch 语义（索引可为 >n 或乱序 → 空段）。
- `hsplit` 1-D 沿 0；`vsplit` 1-D 抛 RuntimeError（torch 同）。
