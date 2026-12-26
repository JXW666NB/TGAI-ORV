# R177 — BatchNorm `reset_running_stats()`（torch 同名方法）

> V100 仍被 ntfy 每日配额阻塞 → 本地 CPU 语义补齐。
> torch：`reset_running_stats()` → `running_mean=0`、`running_var=1`、`num_batches_tracked=0`。

## 实现（`layers_extra.py` → `_BatchNorm`）
```
def reset_running_stats(self):
    self.running_mean = np.zeros(self.num_features, np.float32)
    self.running_var = np.ones(self.num_features, np.float32)
    self.num_batches_tracked = 0
```
（BatchNorm1d/2d 继承）

## 测试（`tests/test_batchnorm_reset_stats_r177.py`）
- 前向 2 个 batch 后 running_mean 已非 0 → `reset_running_stats()` → 对拍 `torch.nn.BatchNorm1d.reset_running_stats()`：
  running_mean 0、running_var 1、num_batches_tracked == 0
- reset 后 `eval()` 前向（running 0/1）→ 值对拍 torch

本地：20 passed / 1 skipped（含 R171/R173/layers_extra 不回归）。
