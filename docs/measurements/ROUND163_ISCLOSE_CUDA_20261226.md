# R163 — `elementwise_math.isclose` CUDA host-fallback（`allclose` 随之可用）

> **R179 更新（V100 已验证）**：配额恢复后 V100 已跑通；本文件中的 pending / 429 说明为历史。结果与修复见 `ROUND179_V100_VERIFY_AND_FIXES_20261226.md`。

> R162 之后的 CUDA gap 静态盘点：elementwise_math 的 erf/erfc/sigmoid/gelu_exact 已有 `_cuda_unary` 内核路径；
> shape_view 的 diag/diag_embed 已有 R109 CUDA 内核；剩下的显式 host-only 是 `isclose` / `allclose`。

## 实现（`elementwise_math.py`）

- `isclose`：`is_cuda = _is_cuda(a) or _is_cuda(b)` → 跳过 `_require_cpu`；同一 numpy 比较（`|a−b| <= atol + rtol|b|`、
  同号 ±inf 视 close、可 equal_nan）→ `stats_ops._bool_cuda_tensor(_cuda().h2d(close.astype(float32)))` 返回 bool CUDA。
- `allclose`：`bool(np.all(isclose(...).to_numpy()))` —— CUDA bool 张量 `to_numpy()` R111 已返回 bool 数组 → 自动可用。
- CPU 路径不变（先 `_require_cpu`）。

## 测试（`tests/test_isclose_cuda_r163.py`，1 CUDA test）— **V100 待跑**

`test_cuda_isclose_and_allclose`：含 NaN / ±inf / 近似相等的 2×4 数组 →
`T.isclose(cuda, cuda, equal_nan=False/True)` 对拍 torch.isclose；`T.allclose` Python bool 对拍 torch.allclose；
标量 other + atol 对拍。本地 CPU：`test_elementwise_math_batch6.py` 11 passed（含新测试 skip）。

## ⚠ V100 验证未执行（ntfy daily quota）

`v100_ops_client` POST → `HTTP 429`：`limit reached: daily message quota reached`，`Retry-After` ≈ 5293s。
本轮开始时仍 429（连 R162 的 nanmedian 验证也一起 pending）。→ R162 / R163 两批 V100 验证排队，限流恢复后补跑：
```
pytest tests\test_nanmedian_cuda_r162.py tests\test_isclose_cuda_r163.py -q --tb=short
```
并在 `ROUND162_...md` / 本文件回填结果。

## 边界

- host numpy 比较 → bool CUDA 壳（D2H 值拷贝）；无梯度（isclose 返回 bool）。
- 静态盘点（grep `_require_cpu`/`_require_not_cuda`）：elementwise_math 其余 host 分支都在 `_cuda_unary` 之后（CUDA 已覆盖）；
  indexing/stats/numeric 的 guard 多数在 CUDA 分派之后（不可达），是否仍有真 gap 需 V100 探针确认。
