# R160 — CUDA 覆盖率回归审计 #2（R151–R159 收口）：V100 `-k cuda` **157 passed / 1 skipped**

> R150 审计时 V100 `-k cuda` = 105 passed / 1 skipped；R151–R159 又补齐了 9 批 CUDA gap（einsum / indexing / sort-topk /
> 顺序统计量 / gather-masked_select / scatter / numeric_ops / prod-extreme-cumprod / bincount）。
> 本轮不写新功能：全量回归 + 记档。

## 1. 回归结果（2026-12-26）

| 位置 | 命令 | 结果 |
|---|---|---|
| V100（torch 2.6.0+cu124，Tesla V100-PCIE-32GB） | `pytest tests -k cuda -q` | **157 passed, 1 skipped, 617 deselected**（9.59s） |
| 本地（CPU） | `pytest tests -q` | **1773 passed, 221 skipped, 24 failed**（106.7s；24 failed = R139 起的同一批预存基线） |

对比 R150：V100 105 → **157 passed**（+52）；本地 skipped 169 → **221**（+52 个 CUDA 测试本地 skip）。passed 数不变（1773）。
V100 已 pull 到 `9feeaaf`（= 本地 main HEAD）。36 个 CUDA 测试文件（R150 时 27 个）。

## 2. R151–R159 新增（9 个 CUDA 测试文件 / +52 tests）

| 轮 | CUDA 补齐 | V100 测试 |
|---|---|---|
| R151 | `T.einsum` CUDA host-fallback（numpy 值 + CUDA Tensor；GpuBuf grad → numpy VJP → h2d）；28 cases（省略号/重复下标/广播/多操作数/0-d） | `test_einsum_cuda_r151.py` 28 |
| R152 | `nonzero`（修 device drop）/ `unique` / `searchsorted`（+ `bucketize` 随之可用） | `test_indexing_cuda_r152.py` 3 |
| R153 | `sort` / `argsort` / `topk`（values 可微 scatter；indices int64 CUDA；tie 同 CPU numpy 语义） | `test_sort_topk_cuda_r153.py` 3 |
| R154 | `kthvalue` / `median` / `quantile` / `nanquantile`；★ 顺带修 quantile 标量形状 (1,)→0-d（R154b） | `test_stats_order_cuda_r154.py` 3 |
| R155 | `gather` / `masked_select`；修 `index_select` CUDA outer>1 device drop + Tensor index | `test_gather_indexing_cuda_r155.py` 3 |
| R156 | `scatter_add` / `scatter` / `index_put`；★ 修 index_put `accumulate=False` 梯度语义（CPU+CUDA，被写位置 0，R156c） | `test_scatter_cuda_r156.py` 3 |
| R157 | numeric_ops：`nan_to_num`/`isnan`/`isinf`/`isfinite`/`logcumsumexp`/`diff` host-fallback；`addmm`/`outer`/`tensordot` 解 guard 走组合 | `test_numeric_ops_cuda_r157.py` 4 |
| R158 | indexing：`prod` / `amax` / `amin` / `cumprod` host-fallback | `test_prod_extreme_cuda_r158.py` 3 |
| R159 | `bincount`（numeric_ops 最后 host-only；weighted 对 weights 可微） | `test_bincount_cuda_r159.py` 2 |

合计 52 个新 CUDA tests 全部在 V100 通过；`-k cuda` 全量 157 passed / 1 skipped（skip 为环境相关单个用例）。

## 3. 期间抓到并修的**语义 bug**（不只是「接上 CUDA」）

- **R154b**：`quantile`/`nanquantile` 标量返回 shape (1,)（`np.ascontiguousarray(0-d)`）；torch 给 0-d → 保留 0-d（CPU+CUDA）。
- **R156c**：`index_put(accumulate=False)` 对 input 的梯度在被写位置应为 0（torch 语义）；ORV CPU 旧实现返回 gg 全量 → CPU+CUDA 都改。
- **R155**：`index_select` CUDA outer>1 走 `_out_tensor` 返回 CPU 张量（device drop）→ 改 CUDA 输出 + grad h2d；另允许 Tensor index。
- **R152**：`nonzero` CUDA 返回 CPU（device drop）→ CUDA int64。
- **R153/R154/R156**：给出可微 values 的 CUDA 梯度 scatter（sort/kthvalue/median/scatter/index_put 等）。
- **R157b / R159b**：两处测试自身（torch 参考非叶子 / torch.bincount 无 autograd）→ 改 leaf 比较 / 解析式 `dL/dw_i=g[input_i]`。

## 4. 当前 CUDA 状态（R160）

- numeric_ops **CUDA 全覆盖**（searchsorted R152；R157 六件 + 三组合；bincount R159）。
- indexing 大面：sort/argsort/topk、kthvalue/median/quantile、nonzero/unique/searchsorted、gather/masked_select、
  scatter_add/scatter/index_put、prod/amax/amin/cumprod 均 CUDA（host numpy 或组合）。
- einsum CUDA（host numpy 值/VJP）。
- 仍 host-only / 未接 CUDA（已知）：`bincount` 已接；`unique(dim=...)`、`searchsorted(out_int32=True)` 未实现（CPU 也未实现）；
  `functional_extra` 等其它模块的 host 参考（未系统审计）；`nanmedian`、`scatter reduce='multiply'` 无梯度（CPU 同）。
- 已知边界：host numpy（D2H/H2D）；int64 壳经 fp32 传输 ≤2^24；`.cuda()` 是 float32 叶子搬家不保 int64/bool dtype；
  `Tensor.__gt__` 返回 numpy bool 数组（文档化，非 bug）。

## 5. 说明

本轮无代码改动（只跑回归 + 记档）；V100 与本地 HEAD 一致（9feeaaf）。
