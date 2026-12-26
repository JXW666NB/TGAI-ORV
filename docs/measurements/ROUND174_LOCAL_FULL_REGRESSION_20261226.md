# R174 — 本地全量回归（goal round 180）：**1809 passed / 228 skipped / 24 failed**（同基线）

> V100 仍被 ntfy 每日配额阻塞（13:48 仍 429）。本轮无代码改动：跑本地全量，确认 R165–R173 的 CPU op 补齐无回归。

## 结果

- 本地 `pytest tests -q` → **1809 passed, 228 skipped, 24 failed**（129s）
  - 基线对比：R164 快照 1773 passed / 225 skipped → **+36 passed**（新增 CPU 测试），**+3 skipped**（新增 3 个 CUDA 用例）
  - 24 failed = 既有预存基线（tools 缺失/CRLF 等），未变
- main HEAD：`03072c1` + 本轮 docs

## R165–R173 新增测试（本地通过）

| 轮 | 内容 | 测试 |
|---|---|---|
| R165 | `unique(dim=...)` CPU | `test_unique_dim_r165.py` 4 + 1 skip |
| R166 | `searchsorted(out_int32=True)` | `test_searchsorted_out_int32_r166.py` 1 + 1 skip |
| R167 | `nanmedian(dim=, keepdim=)` CPU | `test_nanmedian_dim_r167.py` 7 |
| R168 | `embedding(scale_grad_by_freq=True)` CPU | `test_embedding_scale_grad_r168.py` 3 |
| R169 | `linalg.solve(left=False)` | `test_linalg_solve_left_false_r169.py` 2 + 1 skip |
| R170 | AvgPool `count_include_pad=False` | `test_avgpool_count_include_pad_r170.py` 7 |
| R171 | BatchNorm `track_running_stats=False` | `test_batchnorm_track_stats_r171.py` 3 |
| R172 | AvgPool `divisor_override` | `test_avgpool_divisor_override_r172.py` 6 + 1 prefix test |
| R173 | BatchNorm `momentum=None` | `test_batchnorm_momentum_none_r173.py` 3 |

## V100 待补队列（ntfy daily quota，Retry-After 约 14:57 后）

- R162 `nanmedian(dim=None)` CUDA → `tests/test_nanmedian_cuda_r162.py`
- R163 `isclose` CUDA → `tests/test_isclose_cuda_r163.py`
- R165 `unique(dim)` CUDA → `test_cuda_unique_dim_matches_torch` in `test_unique_dim_r165.py`
- R166 `searchsorted out_int32` CUDA → `test_searchsorted_out_int32_cuda` in `test_searchsorted_out_int32_r166.py`
- R169 `solve(left=False)` CUDA → `test_solve_left_false_cuda_values_and_grads` in `test_linalg_solve_left_false_r169.py`

（V100 仓库 HEAD 仍是 `2529919` = R161；恢复后 `git checkout -- . && git pull` → 到最新 HEAD。）
