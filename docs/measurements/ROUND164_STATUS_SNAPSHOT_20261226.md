# R164 — 状态快照（2026-12-26，goal round 170）：CUDA 补齐收口 + V100 验证排队待补

> **R179 更新（V100 已验证）**：配额恢复后 V100 已跑通；本文件中的 pending / 429 说明为历史。结果与修复见 `ROUND179_V100_VERIFY_AND_FIXES_20261226.md`。

> 本轮没有新功能：V100 通道被 ntfy **每日消息配额**（42908 daily message quota）挡住，无法跑新测试；
> 本轮做本地全量回归 + 记录当前状态 / 待办，方便下一轮衔接。

## 1. 当前代码状态

- main HEAD：`d7ea37f`（R163 docs）；`git status` 干净。
- 本地全量：`pytest tests -q` → **1773 passed, 225 skipped, 24 failed**（128s；24 failed = 既有基线）。
  R160 审计时 221 skipped → +4（R161 functional_extra 2 tests、R162 nanmedian 1、R163 isclose 1）。
- V100：上次成功同步/验证到 **R161**（HEAD `2529919` 时 `test_functional_extra_cuda_r161.py` → 2 passed）；
  更早一次完整 `-k cuda` 是在 R160 审计（`9feeaaf`）→ **157 passed, 1 skipped**。
- **V100 未验证（pending）**：R162 `nanmedian(dim=None)`、R163 `isclose`（连同 R162 的测试）。
  - 原因：ntfy POST → `HTTP 429`，body: `limit reached: daily message quota reached`，
    `Retry-After` ≈ 5215s（~14:56 后）。
  - 恢复后第一条命令：
    `pytest tests\test_nanmedian_cuda_r162.py tests\test_isclose_cuda_r163.py -q --tb=short`
    （V100 需先 `git checkout -- . && git pull` → 到 `d7ea37f`）。
  - 回填：`ROUND162_...md` / `ROUND163_...md` 的 pending 标记 + 本快照。

## 2. CUDA 覆盖（R151–R163，最近 13 轮）

| 轮 | 内容 | V100 |
|---|---|---|
| R151 | `T.einsum` CUDA host-fallback（28 cases） | 28 ✓ |
| R152 | nonzero（修 device drop）/unique/searchsorted(+bucketize) | 3 ✓ |
| R153 | sort/argsort/topk | 3 ✓ |
| R154 | kthvalue/median/quantile/nanquantile + quantile 0-d 修复 | 3 ✓ |
| R155 | gather/masked_select + index_select outer>1 修复 | 3 ✓ |
| R156 | scatter_add/scatter/index_put + index_put 梯度语义修复 | 3 ✓ |
| R157 | numeric_ops 六件 + addmm/outer/tensordot 解 guard | 4 ✓ |
| R158 | prod/amax/amin/cumprod | 3 ✓ |
| R159 | bincount（numeric_ops CUDA 全覆盖） | 2 ✓ |
| R160 | 全量回归审计 #2（V100 `-k cuda` 157 passed / 1 skipped） | — |
| R161 | functional_extra：elu/selu/mish/softplus/logaddexp + copysign 修 + heaviside 修（含标量 values） | 2 ✓ |
| R162 | `nanmedian(dim=None)` host-fallback | **pending（ntfy 429）** |
| R163 | `isclose` host-fallback（`allclose` 随之可用） | **pending（ntfy 429）** |

## 3. 剩余已知 CUDA gap（静态扫描 + 探针）

- `nanmedian(dim=...)`、`unique(dim=...)`、`searchsorted(out_int32=True)`：CPU 亦未实现，报错明确。
- `scatter reduce='multiply'` 无梯度、`index_put` 的 values 无梯度：CPU 同。
- 其它模块的 host 参考（如 `functional_extra` 已补；`nn_ops.einsum` 已补）——是否还有遗漏需再跑一次 V100 探针。
- 已知机制性边界：host numpy（D2H/H2D）；int64 壳经 fp32 传输 ≤2^24；`.cuda()` 是 float32 叶子搬家不保 dtype；
  `Tensor.__gt__` 返回 numpy bool 数组（文档化）。

## 4. 下一步（建议）

1. ntfy 配额恢复 → V100 同步 `d7ea37f` → 跑 R162/R163 测试 → 回填。
2. 再跑一次 V100 `-k cuda` 全量（预计 157 + 3 = 160 passed / 1 skipped）作为 R165 收口。
3. 若继续补 CUDA：对 `stats_ops` / `indexing` 里剩余 guard 做 V100 探针确认是否还有真 gap（静态扫描里的 guard 多数在分派之后不可达）。
4. 其它主线（AMP 细化 / 速度 / step1 漂移）— 需要 5090 满配置或其它资源，当前仅 V100。
