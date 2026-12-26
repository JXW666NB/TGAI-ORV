# R172 — AvgPool1d/2d `divisor_override` 支持（torch F.avg_pool2d 同名 kwarg）

> V100 仍被 ntfy 每日配额阻塞 → 本地 CPU 语义补齐。
> torch：`divisor_override`（**int**）指定时，用该数作分母取代池化窗大小；`count_include_pad` 被它覆盖。

## 实现（`layers_extra.py`）

- `_pool2d(..., count_include_pad=True, divisor_override=None)`：avg 分支优先级
  `divisor_override is not None` → `win.reshape(P,k).sum(axis=1) / _like(np.float32(divisor_override), x)`；
  否则 cip=True → `mean`；cip=False → 有效元素均值（R170）
- `_pool1d(..., divisor_override=None)` 透传；`AvgPool2d` / `AvgPool1d` 构造加 `divisor_override=None`

## 测试（`tests/test_avgpool_divisor_override_r172.py`）

- AvgPool2d：(3,2,1,4)、(2,2,0,8)、(3,1,1,5) → 值+grad 对拍 `F.avg_pool2d(..., divisor_override=d)`
- AvgPool1d：torch 2.6 的 `avg_pool1d` **没有** divisor_override 参数 → 用等价 `F.avg_pool2d`（1×k 视窗）做 oracle
- divisor_override 优先于 count_include_pad=False → 对拍 F.avg_pool2d
- 教训：torch 的 divisor_override 必须是 **int**（float 报 TypeError）；1D 的 kwarg torch 不支持

本地：26 passed / 1 skipped（含 R170/R171/layers_extra 不回归）。

## 边界

- `ceil_mode` 仍未支持；`divisor_override` 必须是 int（torch 同）；1D 的 divisor_override 是 ORV 额外提供（torch1d 无此 kwarg）。
