# R173 — BatchNorm `momentum=None` → cumulative moving average（+ `num_batches_tracked`）

> V100 仍被 ntfy 每日配额阻塞 → 本地 CPU 语义补齐。
> torch：`momentum=None` → 用累积平均：每次训练 forward `num_batches_tracked += 1`，
> `factor = 1/num_batches_tracked`，`running = (1-factor)*running + factor*stat`。

## 实现（`layers_extra.py` → `_BatchNorm`）

- `__init__`：`self.momentum = None if momentum is None else float(momentum)`；`self.num_batches_tracked = 0`
- forward 训练分支（track_running_stats 时）：`num_batches_tracked += 1`；`mom = momentum if not None else 1.0/num_batches_tracked`；
  之后 running_mean/running_var 更新（unbiased var 同前）
- 默认 `momentum=0.1` 行为不变

## 测试（`tests/test_batchnorm_momentum_none_r173.py`）

- BatchNorm1d momentum=None：4 个 batch（幅度递增）→ 每个 batch 的 y 值 + running_mean/running_var + num_batches_tracked 对拍
  `torch.nn.BatchNorm1d(3, momentum=None)`
- BatchNorm2d momentum=None：2 batch，值 + running 对拍 torch
- 默认 momentum=0.1：running 对拍 torch（不变）

本地：19 passed / 1 skipped（含 R171/layers_extra 不回归）。

## 边界

- `num_batches_tracked` 是普通 int 属性（不是 buffer）；`reset_running_stats()` 未新增。
- `track_running_stats=False` 时不更新计数（R171 分支）。
