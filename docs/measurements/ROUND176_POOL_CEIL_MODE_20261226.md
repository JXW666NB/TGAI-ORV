# R176 — MaxPool / AvgPool `ceil_mode=True` 支持（torch 语义探测后实现）

> V100 仍被 ntfy 每日配额阻塞 → 本地 CPU 语义补齐。
> torch ceil_mode 语义（CPU 探测确认）：
> 1. `oh = ceil((H + 2p − k)/s) + 1`；**若 `(oh−1)*s >= H + p`（最后窗口起点落在右 padding 区）→ oh −= 1**
> 2. 窗口可越过 input 边界；`count_include_pad=True` 时 **分母 = 窗口落在 padded 区 `[-p, H+p)` 的位置数**
>    （floor 时 = kh·kw；ceil 边缘被裁 → 变小）；`count_include_pad=False` → 分母 = 落在 input 内的元素数；
>    `divisor_override` 优先
> 3. MaxPool：窗口外（或 padding）位置视为 −inf

## 实现（`layers_extra.py`）

- `_pool_plan(..., ceil_mode=False)`：ceil 输出尺寸 + 右 padding 裁窗口；新增第三个 mask `inpad`（在 padded 区内），
  返回 `(oh, ow, idx, valid, inpad)`
- `_pool2d(..., ceil_mode=False)`：avg 的 `count_include_pad=True` 分母从 `mean`（固定 kh·kw）改为
  `inpad.sum(axis=1)` 的 `sum/count`（floor 时等于 kh·kw，ceil 时被裁，与 torch 对齐）；其余分支不变
- `_pool1d(..., ceil_mode=False)` 透传；`MaxPool2d/AvgPool2d/MaxPool1d/AvgPool1d` 构造加 `ceil_mode=False`

## 测试（`tests/test_pool_ceil_mode_r176.py`）

- AvgPool2d：6 组 (k,s,p) × cip True/False → 值+grad 对拍 `torch.nn.AvgPool2d(..., ceil_mode=True, count_include_pad=cip)`
- MaxPool2d：3 组 → 值+grad 对拍 torch
- AvgPool1d：3 组 × cip → 值+grad；MaxPool1d：2 组 → 值+grad
- 本地：40 passed / 1 skipped（含 R170/R172/layers_extra 不回归）
- 全量回归（R176 后）：**1823 passed, 228 skipped, 24 failed**（130s；1809 → +14 = 本文件 14 个测试项；24 failed 同基线）

## 边界

- ceil_mode 只影响 pooling；`interpolate` 的 antialias 未做。
- `AvgPool` 的 inpad 分母改了 cip=True 路径，但 floor 模式下等价（回归测试通过）。
