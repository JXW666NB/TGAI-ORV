# R179 — V100 配额恢复 → 清空 pending 队列，抓出并修掉 2 个真 bug

> 15:24 ntfy 配额恢复（ping OK）。V100 (`D:\orv_r133`) `git -c http.version=HTTP/1.1 pull` → `7a51020`（R178）。
> 跑 R162–R169 待补的 5 个 CUDA 测试 → **2 failed, 10 passed** → 修 → 重跑 **19 passed** → 全量 `-k cuda`：**164 passed, 1 skipped**。

## 1. V100 首次验证抓到的 2 个 bug（均为已存在的 CPU 语义 bug，被 CUDA 测试暴露）

### (a) `nanmedian(dim=None)` 偶数 count 语义错：`np.nanmedian` 取两中值平均，torch 取 **lower median**

- 用例 `[2.0, 4.0]`：torch → **2.0**，我们 → 3.0（`np.nanmedian` 的平均）✗（V100 `test_nanmedian_cuda_r162.py` case 3 暴露）。
- 修：新增 `_nanmedian_lower_np(a)`（`np.partition(valid, (n−1)//2)[k]`，全 NaN → nan）；
  - CPU `nanmedian(dim=None)` 与 `_nanmedian_cuda` 都改用它（grad 原已按 lower median 位置 → 一致）。
- 该 bug 在 CPU 上也存在（旧 CPU 测试只有奇数 count 用例）。

### (b) `isclose` 的 inf 语义：finite vs ±inf 被算成 True

- 原式 `|a−b| ≤ atol + rtol·|b|`：`a=−inf, b=+inf` → `inf ≤ inf` → True ✗（V100 `test_isclose_cuda_r163.py` 暴露）；
  另 `a=1, b=−inf` → `inf ≤ inf` → True ✗（同一根因，CPU/CUDA 都有）。
- 修：numpy/torch 式分类 —— finite×finite 才用容差式；两边 inf 同号 True、异号 False；一边 finite 一边 inf → False；equal_nan 单独 OR。
  CPU 与 CUDA 走同一段代码。

## 2. 修复后 V100 结果

- pull `865a7aa` → `pytest tests\test_nanmedian_cuda_r162.py test_isclose_cuda_r163.py test_unique_dim_r165.py test_searchsorted_out_int32_r166.py test_linalg_solve_left_false_r169.py test_nanmedian_isclose_edge_r179.py -q` → **19 passed**（5 个 pending 文件全部通过 + 新 CPU 回归文件）
- 全量 `-k cuda` → **164 passed, 1 skipped, 675 deselected**（9.65s；R160 时 157 passed / 1 skipped）
- 新增 CPU 回归：`tests/test_nanmedian_isclose_edge_r179.py`（nanmedian 偶数 count × 5 组 + grad；isclose inf/nan × equal_nan T/F）→ 本地 35 passed（含 stats/elementwise/nanmedian_dim 不回归）

## 3. 状态更新：R162–R169 pending 全部清空

| 轮 | 内容 | V100 |
|---|---|---|
| R162 | nanmedian(dim=None) CUDA | ✅ 修后通过 |
| R163 | isclose CUDA | ✅ 修后通过 |
| R165 | unique(dim) CUDA | ✅ 通过 |
| R166 | searchsorted out_int32 CUDA | ✅ 通过 |
| R169 | solve(left=False) CUDA | ✅ 通过 |

## 4. 备注

- V100 pull 第一次 `git pull` 30 万 ms 超时（GitHub 连接抖动）→ 用 `git -c http.version=HTTP/1.1 pull` 成功（惯例）。
- 教训：CPU 测试集里缺偶数 count / inf 边界的对拍；这类边界只有真 oracle 用例才抓得出来 → 以后新 op 对拍用例先覆盖边界再上 GPU。
