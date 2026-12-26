# R175 — 交接快照（goal round 181）

> **R179 更新（V100 已验证）**：配额恢复后 V100 已跑通；本文件中的 pending / 429 说明为历史。结果与修复见 `ROUND179_V100_VERIFY_AND_FIXES_20261226.md`。

> 自 R162 起 V100 通道被 ntfy **每日消息配额**（HTTP 429 / code 42908）阻塞，一直未恢复（13:50 仍 429，Retry-After 曾 ≈ 5215s）。
> 这段窗口内做了 9 批**本地可验证的 CPU 语义补齐**（R165–R173）+ 一次全量回归（R174）。
> 本文件是此刻的权威状态快照，供下一轮 / 下一班衔接。

## 1. 仓库状态

- main HEAD：见 `git log -1`（R175 docs 之前为 `43ed4c3`）；工作区干净；已 push。
- 本地全量（R174 实测）：**1809 passed, 228 skipped, 24 failed**（129s；24 failed 为 R139 起同一批预存基线）。
- V100 仓库：HEAD **`2529919`**（= R161）。**R162–R175 从未在 V100 上跑过**（除 R162 的 torch grad 约定探针）。
- V100 上次全量 `-k cuda`：R160 审计 @`9feeaaf` → **157 passed, 1 skipped**（R151–R161 的新增测试在其后陆续跑过 local-only）。

## 2. ⚠ V100 待补队列（配额恢复后按序执行）

```powershell
# 1) V100 同步:  cd /d D:\orv_r133 && git checkout -- . && git pull
# 2) 跑 pending 的 5 个测试文件（最新 HEAD 含全部）:
pytest tests\test_nanmedian_cuda_r162.py tests\test_isclose_cuda_r163.py tests\test_unique_dim_r165.py tests\test_searchsorted_out_int32_r166.py tests\test_linalg_solve_left_false_r169.py -q --tb=short
# 3) 回归:  pytest tests -k cuda -q --tb=short   （R160 时 157 passed / 1 skipped；预计 +5~6 → ~162 passed）
```

5 项 pending：

| 轮 | 改动 | 测试（本地 skip 的 CUDA 用例） |
|---|---|---|
| R162 | `stats_ops.nanmedian(dim=None)` CUDA host-fallback | `tests/test_nanmedian_cuda_r162.py` (1) |
| R163 | `elementwise_math.isclose` CUDA host-fallback（allclose 随之） | `tests/test_isclose_cuda_r163.py` (1) |
| R165 | `unique(dim=...)` CPU 实现；CUDA 走 R152 递归自动覆盖 | `tests/test_unique_dim_r165.py::test_cuda_unique_dim_matches_torch` (1) |
| R166 | `searchsorted(out_int32=True)`（CPU + CUDA 选 int32 dtype） | `tests/test_searchsorted_out_int32_r166.py::test_searchsorted_out_int32_cuda` (1) |
| R169 | `linalg.solve(left=False)` CPU + CUDA host-fallback | `tests/test_linalg_solve_left_false_r169.py::test_solve_left_false_cuda_values_and_grads` (1) |

回填：对应 ROUND162/163/169 文档的 pending 标记 + 本快照；再跑 `-k cuda` 全量。

## 3. 本轮窗口的 CPU 语义补齐（R165–R173，全部本地对拍 torch）

| 轮 | 内容 | 状态 |
|---|---|---|
| R165 | `unique(dim=..., return_inverse/counts, sorted)` | 本地 4 passed（+1 CUDA skip） |
| R166 | `searchsorted(out_int32=True)` → int32 输出 | 本地 1 passed（+1 CUDA skip） |
| R167 | `nanmedian(dim=, keepdim=)` → (values, indices) + grad | 7 passed |
| R168 | `embedding(scale_grad_by_freq=True)`（grad/freq；CUDA+scale 拒绝） | 3 passed |
| R169 | `linalg.solve(left=False)`（X A = B；dB=G A^{-T}，dA=−X^T G A^{-T}） | 2 passed（+1 CUDA skip） |
| R170 | AvgPool `count_include_pad=False`（有效元素均值） | 7 passed |
| R171 | BatchNorm `track_running_stats=False`（恒 batch 统计） | 3 passed |
| R172 | AvgPool `divisor_override`（int；torch 1D 无该 kwarg） | 6 passed |
| R173 | BatchNorm `momentum=None` 累积平均 + `num_batches_tracked` | 3 passed |

## 4. 尚未做 / 剩余缺口

- CUDA 侧：`nanmedian(dim=)`（CUDA 仍 NotImplemented；CPU 已 R167）、`unique(dim)`/`searchsorted out_int32`/`solve left=False` 的 CUDA 待 V100 验证。
- CPU 侧仍未实现：`interpolate(antialias=True)`、pooling `ceil_mode`、`dropout/leaky_relu inplace=True`、
  `embedding sparse=True`、`BatchNorm.reset_running_stats()`。
- 其它主线（step1 漂移 / 速度 / 多卡）需要 5090 满配置或更多卡，当前未动。
