# R109 — R106 shape/view 原语 CUDA 化（19 个 op 全覆盖；diag 族 6 个新内核）+ V100 对拍

> 承接用户策略「算子优先在 CUDA 上实现」与 R108 的 CUDA-first elementwise。
> 环境：V100-PCIE-32GB（192.168.0.99，torch 2.6.0+cu124）；ORV 代码在 `D:\orv_r108\python`。

## 1. 思路：先探「已有 CUDA 原语够不够」

在 V100 上用 CUDA 张量探测 ORV 现有原语的支持情况：

| 原语 | CUDA | 备注 |
|---|---|---|
| `reshape / permute / transpose` | ✅ | 形状视图 |
| `getitem`（slice / int / 负步长 `x[..., ::-1]`）| ✅ | 前向 + 反向都通（梯度回填已验证）|
| `cat / split / chunk` | ✅ | |
| broadcast add（`(2,1,3,1)+zeros(2,2,3,3)`）| ✅ | 用 `T.zeros(..., device="cuda")` |
| `sum / mean / + / *` | ✅ | |
| `flip` | ❌ CPU-only | → 用负步长切片替代 |
| `stack` | ❌ | → 用 cat 等组合 |

**结论**：19 个 shape op 里 16 个可用已有 CUDA 原语**组合**实现（不加内核）；只有 `diag / diag_embed /
diagflat` 需要新内核（下标写对角，无法用既有原语拼）。

## 2. 改动

### 2.1 `shape_view.py`：去掉 CPU-only 限制 + 设备感知辅助
- 新增 `_is_cuda(x)`、`_zeros_for(x, shape)`（CUDA 用 `T.zeros(..., device="cuda")`）、
  `_flip_dims(x, dims)`（CPU 用 `T.flip`；CUDA 用负步长切片 `x[..., ::-1]`，getitem 反向已支持 CUDA）。
- `squeeze/unsqueeze/flatten/ravel/movedim/expand/tile/repeat/unbind/meshgrid/rot90/fliplr/flipud/
  vstack/hstack/column_stack` 不再 `_require_cpu`；`expand/tile/repeat` 的 0 占位改 `_zeros_for(x, …)`。
- `diag/diag_embed/diagflat` 加 **CUDA 分支**（调 R109 内核 + `Tensor._from_gpu`，自定义 backward）；
  CPU 分支原样保留。`_require_cpu` 现只剩 CPU 分支里的防御性调用（CUDA 已先返回）。

### 2.2 `cuda.py`：6 个 diag 内核（`_R109_DIAG_KERNELS`，挂进 `_device_source()`）+ `CudaRuntime` 方法
`diag_1d_fwd/bwd`（1-D→对角矩阵，支持 offset k 正负）、`diag_2d_fwd/bwd`（2-D→第 k 条对角线，
矩形矩阵）、`diag_embed_fwd/bwd`（最后两维按 offset 嵌入，前导维任意）。`diagflat` = flatten + diag。
反向：对角 gather / scatter（其余位置 0，与 torch 一致）。

### 2.3 `apilist.py`：6 个 diag 内核登记中英双语说明 → `T.help(tag="内核", s="diag_")` 可见。

## 3. V100 实测（vs torch.cuda 2.6.0+cu124）

- 19 个 op 前向 + 随机 g 反向（CUDA 张量）全部通过：**ferr 0.0，gerr ≤2.4e-7**
  （tile/repeat/expand 2.4e-7 来自 broadcast add 的 fp32 舍入；其余 0.0）。
  覆盖：squeeze(dim)、unsqueeze(±)、flatten(range)、ravel、tile(1-D dims/3-D)、repeat(extra)、
  movedim(int/多 dim 元组)、expand(-1/前导维)、unbind 梯度、rot90 k∈{1,2,3}、fliplr/flipud(2-D/3-D)、
  vstack/hstack/column_stack 梯度、meshgrid(ij/xy/3 输入 + 梯度)。
- diag 族 15 组：`diag`（1-D k=±1/0；2-D 3×3/3×4 k=±1/0/2）、`diag_embed`(3-D、k=±1/0)、`diagflat`
  —— **ferr 0.0 / gerr 0.0** 全部通过。
- V100 pytest：`test_shape_view_cuda.py`(5) + `test_shape_view_batch7.py`(14) +
  `test_elementwise_math_cuda.py`(17) + `test_elementwise_math_batch6.py`(11) → **47 passed**。
- 本机（无 CUDA）：shape cuda 测试 5 skipped，CPU batch7 14 passed（CPU 路径无回归）。

## 4. 回归与文档

- 本机全量：**1660 passed, 94 skipped, 23 failed** —— 23 个为同一批 pre-existing；较 R108b
  （1659 / 89）passed +1（`test_help_ops_r109.py`）、skipped +5（`test_shape_view_cuda.py` 本机无 CUDA skip）。
  相关子集合跑 **85 passed, 22 skipped**。
- CHANGELOG / ROADMAP / OP_PARITY_MATRIX 加 R109；R106 文档加「R109 已补 CUDA」注记。
- `tests/test_help_ops_r109.py`：T.help 里 diag 内核说明的回归守卫。

## 5. 边界

- 仅 **float32**；这些 op 的 CUDA 路径用 ORV 已有 CUDA 原语组合（`_flip_dims` 负步长切片、
  broadcast add），**不是**原生 fused kernel（性能未测）。
- `expand/tile/repeat` 仍**物化**结果（CPU/CUDA 一样），非零拷贝视图。
- `diag_embed` 忽略 `dim1/dim2` 参数（与 CPU 实现同，仅最后两维）。
- 仍然 CPU-only 的：R107 统计/比较（gt/logical/nansum/kthvalue/median/quantile/… 需 bool 张量或排序）。
- R108 的 29 个 elementwise 内核不变；R109 再加 6 个 → 本轮新内核共 35 个（29+6）。
