# R170 — `AvgPool1d/2d(count_include_pad=False)` 实现（原 NotImplemented）

> V100 仍被 ntfy 每日配额阻塞 → 本地 CPU 语义补齐。
> torch 默认 `count_include_pad=True`：分母 = kh*kw（padded 位置的 0 也算进平均）。
> `count_include_pad=False`：分母 = 窗口内**有效（非 padded）元素个数**。

## 实现（`layers_extra.py`）

- `_pool2d(x, kernel, stride, padding, mode, count_include_pad=True)`：avg 分支
  - True：`win.reshape(P,k).mean(axis=1)`（原逻辑）
  - False：`cnt = max(valid.reshape(P,k).sum(axis=1), 1.0)`；`y = win.reshape(P,k).sum(axis=1) / _like(cnt, x)`
    （`win` 已在 padded 位置乘 0；`_like` 保 CUDA/CPU；全程 ORV Tensor 运算 → autograd 自动）
- `_pool1d(..., count_include_pad=True)` 透传
- `AvgPool2d` / `AvgPool1d` 构造加 `count_include_pad=True` 参数并传 forward

## 测试（`tests/test_avgpool_count_include_pad_r170.py`）

- AvgPool2d：`(k,s,p) ∈ {(3,2,1),(2,2,1),(4,1,2),(2,2,0)}` × cip False/True →
  值对拍 `torch.nn.AvgPool2d(..., count_include_pad=cip)`；随机权重 loss → grad 对拍 torch
- AvgPool1d：`(3,2,1),(2,2,1),(4,1,2)` × cip → 值+grad 对拍 `torch.nn.AvgPool1d`
- 过程中：`(3,1,2)` 被 torch 拒绝（pad ≤ kernel/2）→ 改 `(4,1,2)`

**本地：20 passed, 1 skipped**（含 `test_layers_extra.py` 不回归）。

## 边界

- 仍不支持 torch 的 `divisor_override` / `ceil_mode`（未实现，未在本轮动）。
- `MaxPool` 的 count_include_pad 无意义（不涉及）。
