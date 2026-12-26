# R145 — misc_ops 的 CUDA 组合实现：`trace` / `trapezoid` / `block_diag`

> R144 给 misc_ops/linalg 的 device-drop 加了 guard（CUDA 输入报 NotImplementedError）。
> 本轮把其中能用 CUDA 算子组合实现的三个补上：trace、trapezoid、block_diag。

## 0. V100 探针：CUDA 切片 / cat 可用

V100 实测：`x[:, :-1]`、`x[:, 1:]`、`x[0]`、`x[0:2]`、`x[..., -1]`、`x[:, -1]`、`T.cat(dim=0)`、`T.stack(dim=0)` 都返 CUDA；
`(y[:, :-1] * 2).sum().backward()` 梯度正常。eye 可 `T.tensor(np.eye(n)).cuda()`。

## 1. 实现（`misc_ops.py`，均为 tensor-op 组合）

- **trace**：`(x * eye_mask).sum()`，eye 用 numpy 造→cuda；**可微**（torch.trace 也可微；CPU 旧实现不可微）。
  非方阵也按 min 对角（同 CPU 的 np.trace 语义）。
- **trapezoid**：
  - `x is None`：权重 `w=[0.5,1,…,1,0.5]`（长度 n，reshape 成广播形状）→ `(y*w).sum(axis=d)*dx`
  - 给 x：区间式 `(y[lo]+y[hi])/2 * dxs` 求和；x 为 1-D → `dxs = x[1:]-x[:-1]`；x 与 y 同形 → `dxs = x[hi]-x[lo]`
  - n<2 → 全零（同 CPU）；d 为负 dim 归一化
- **block_diag**：每块行 = `[zeros(h,c), block, zeros(h,right)]`，再 `cat(dim=0)`；0-D/1-D 转 (1,1)/(1,N)（同 CPU 语义）
- 全部走 `cat`/切片/`sum`，autograd 自然流回（`(out*out).sum().backward()` 对拍 torch）

## 2. V100 验证（`tests/test_misc_ops_cuda_r145.py`，3 CUDA tests）

- `test_cuda_trace_value_and_grad`：4×4 trace 值对拍 numpy；`t.backward()` 梯度 = eye（对拍 torch.trace）
- `test_cuda_trapezoid_values_and_grads`：1-D dx → 值+grad 对拍 `torch.trapezoid`；2-D dim=1 值+grad；x 1-D 坐标 → 值+grad
- `test_cuda_block_diag_values_and_grads`：(2,3)+(2,)+(1,1) 块 diag 值对拍 torch.block_diag；`(out*out).sum().backward()` 三块梯度对拍

**V100：12 passed**（3 新 + 6 CPU `test_misc_ops_r131.py` + 3 `test_cuda_guard_misc_linalg_r144.py`）。
R144 的 guard 测试已同步：trace/block_diag/trapezoid 从「应报错」列表移除（它们现在 CUDA 可用了）。

**首跑失败并修**：`Tensor.sum(dim=d)` → `TypeError: Tensor.sum() got an unexpected keyword argument 'dim'`
→ ORV 的 sum 用 `axis=`，改 `sum(axis=d)`（R145b）。修后全过。

## 3. 全量

本地全量：**1773 passed, 159 skipped, 24 failed**（同基线；skip 159 = 156 + R145 3）。

## 4. 边界

- trace CUDA 可微（CPU 旧实现不可微）——比 CPU 更接近 torch；CPU 行为未改。
- trapezoid x 同-shape 分支未单独测（1-D x 分支已测）；x 必须能 .cuda()（CPU tensor 会被转上去）。
- block_diag 只支持 0/1/2-D（同 CPU）；numpy 输入走 CPU。
- 其余 misc_ops 仍是 R144 的 guard（signbit/lgamma/digamma/erfinv/sinc/i0/histc/cummax/cummin/argwhere）。
