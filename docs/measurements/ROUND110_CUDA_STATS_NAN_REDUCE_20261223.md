# R110 — R107 统计原语 CUDA 化第一批：nansum / nanmean / `*_like` / equal + 全 NaN 梯度对齐 torch

> 承接 R108→R109 的「CUDA 优先」路线：R106 shape 已全量 CUDA 化；本轮把 R107 里**不需要 bool dtype / 排序**
> 的那部分接上 CUDA：`nansum / nanmean`（dim/keepdim）、`zeros_like / ones_like / full_like / empty_like`、`equal`。
> 环境：V100-PCIE-32GB（192.168.0.99，torch 2.6.0+cu124）；ORV 在 `D:\orv_r108\python`。

## 1. 做法：3 个 NaN 辅助内核 + ORV 已有 CUDA 原语组合

探明 CUDA 上已有：`T.zeros/ones/full(..., device="cuda")`、`x.sum(axis=d, keepdims=...)`（单轴）、
`x * mask`（可微）、`s / cnt`（张量除标量/CUDA tensor）、`to_numpy()`（d2h）。

`cuda.py` 新增 `_R110_NAN_KERNELS`（挂进 `_device_source()`）+ `CudaRuntime` 方法：

| 内核 | 语义 |
|---|---|
| `ewise_nan_to_zero` | `x == x ? x : 0`（前向：NaN 当 0） |
| `ewise_nan_to_zero_bwd` | `dx = isnan ? g*0 : g`（**g=inf 时 0*inf=nan** → 与 torch nanmean 全 NaN 梯度一致） |
| `ewise_notnan` | 1.0 非 NaN / 0.0 NaN（nanmean 计数） |

`stats_ops.py` 的 `_cuda_nan_reduce(x, dim, keepdim, mean)`：
- `z = nan_to_zero(x)`（自定义 backward → `nan_to_zero_bwd`）
- `nansum`: `z.sum(dim...)`；`nanmean`: `z.sum(dim...) / notnan(x).sum(dim...)`（0/0 → nan）
- 支持 `dim=None`、单轴 `dim`、`keepdim`；输出是 CUDA tensor、autograd 走 ORV 的 CUDA 反向。

`*_like`：CUDA 时走 `T.zeros/T.ones/T.full(..., device="cuda", requires_grad=…)`（`empty_like` 仍是 0 占位）。
`equal`：`_np` 对 CUDA 张量走 `to_numpy()`（d2h）再比较 → 已可用（无需改）。

## 2. 顺带修了一个 torch parity 偏差：nanmean 全 NaN 切片梯度

- 实测 torch：`nanmean([[nan,nan],[1,nan]], dim=1)` 的梯度是 `[[nan,nan],[2,0]]`（全 NaN 切片 **nan**，0/0）；
  我们 R107 的 CPU 实现给的是 **0**。
- 修：CPU nanmean backward 对 `cnt==0` 的切片写 `nan`（`np.where(cnt>0, 0, nan)`）；
  CUDA 组合路径靠 `nan_to_zero_bwd` 的 `g*0`（g=inf）自然得到 nan。
- 新增回归：CPU `test_nanmean_all_nan_slice_gradient_matches_torch`、CUDA `test_cuda_all_nan_gradient_is_nan_like_torch`。

## 3. 对拍（`tests/test_stats_ops_cuda.py` 4 项，无 CUDA 自动 skip）

- `nansum`：`X`（含 NaN）与 `X_allnan` 两种输入 × `{}` / `dim=1` / `dim=0` / `dim=1,keepdim` / `dim=0,keepdim`：
  前向 `allclose(equal_nan=True)` + **随机 g 反向**对拍 torch.cuda；形状/device=cuda。
- `nanmean`：同上（含全 NaN 切片值 nan、梯度 nan）。
- 全 NaN 梯度断言 nan（`assert np.isnan(gv[0]).all()`），第 2 行 [2,0] 与 torch 一致。
- `*_like`：zeros/ones/full/empty_like 值、shape(2,3)、device=cuda；`zeros_like(requires_grad=True)` 生效。
- `equal`：同值 True、不同值/不同形状 False（CUDA 张量）。

**V100 实测**：`tests/test_stats_ops_cuda.py`(4) + `tests/test_stats_ops_batch8.py`(10) → **14 passed**。
本机：`test_stats_ops_cuda.py` 4 skipped、batch8 10 passed。
`T.help(tag="内核", s="nan_to_zero")` 可见 3 个新内核的中英说明（apilist）。

## 4. 回归与文档

- 本机相关子集 71 passed / 26 skipped。
- 本机全量：**1662 passed, 98 skipped, 23 failed** —— 23 为同一批 pre-existing；较 R109（1660/94）：
  passed +2（batch8 全 NaN 梯度测试 + `test_help_ops_r110.py`）、skipped +4（`test_stats_ops_cuda.py` 本机 skip）。
- CHANGELOG / ROADMAP / OP_PARITY_MATRIX 加 R110 行；R107 文档注明 CUDA 已补部分。

## 5. 边界

- R110 把 **nansum / nanmean / `*_like` / equal** 上了 CUDA；**R111 又补了** `gt/ge/lt/le/eq/ne`、`logical_*`、
  `any/all`（CUDA bool dtype，见 `ROUND111_CUDA_BOOL_COMPARE_LOGICAL_20261223.md`）与 `masked_fill`。
- **仍 CPU-only**：`kthvalue/median/nanmedian/quantile/nanquantile`（需排序）。
- CUDA nanmean/nansum 是**组合实现**（nan_to_zero + sum + div，非单 fused reduction）；性能未测。
- `equal` 在 CUDA 上会 d2h 同步（一次拷贝）；`*_like` 忽略 dtype/device 参数（恒 float32/cuda 同输入）。
- 仅 float32。
