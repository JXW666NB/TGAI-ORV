# R171 — BatchNorm `track_running_stats=False` 支持（原 NotImplemented）

> V100 仍被 ntfy 每日配额阻塞 → 本地 CPU 语义补齐。
> torch：`track_running_stats=False` → 模块不跟踪 running 统计，**train/eval 都用 batch 统计**（eval 也归一化用 batch）。

## 实现（`layers_extra.py` → `_BatchNorm`）

- `__init__(..., track_running_stats=True)` 存 `self.track_running_stats`
- forward：`use_batch = training or not track_running_stats`
  - use_batch → 原训练分支的 batch 统计；只在 `track_running_stats` 为 True 时更新 running_mean/running_var
  - 否则 → 原 eval 分支（用 running 统计）
- `BatchNorm1d` / `BatchNorm2d` 继承 `_BatchNorm`（签名自动带新参数）

## 测试（`tests/test_batchnorm_track_stats_r171.py`）

- `test_batchnorm1d_track_running_stats_false_train_and_eval`：(4,3) 输入 → train 值+grad 对拍
  `torch.nn.BatchNorm1d(3, track_running_stats=False)`；`bn.eval()` 后再比 → 仍 batch 统计（torch 同）
- `test_batchnorm2d_track_running_stats_false`：(2,3,4,4) train + eval 值对拍 torch
- `test_batchnorm_track_running_stats_true_unchanged`：默认 True → 值与 running_mean 对拍 torch（不变）

本地：23 passed / 1 skipped（含 `test_layers_extra.py`、R170 avgpool 不回归）。

## 边界

- 默认 `track_running_stats=True` 行为不变。
- momentum=None（cumulative average）仍未支持（未动）。
