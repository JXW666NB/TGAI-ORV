# R157 — numeric_ops CUDA：`nan_to_num` / `isnan` / `isinf` / `isfinite` / `logcumsumexp` / `diff` + `addmm` / `outer` / `tensordot`

> V100 探针（R157 前）：numeric_ops 里除 searchsorted 外全部 `_require_not_cuda` → CUDA 输入 NotImplementedError。
> 本轮：6 个走 host-fallback，3 个组合型直接解除 guard 走既有 CUDA 算子。

## 实现（`numeric_ops.py`）

- `_nan_to_num_cuda(t, nan, posinf, neginf)`：numpy 替换 → CUDA；bw: `g * isfinite(a)` → `_acc`
- `_pred_cuda(t, fn)`：`isnan` / `isinf` / `isfinite` → numpy 判定 → float 0/1 h2d → `stats_ops._bool_cuda_tensor`（bool CUDA）
- `_logcumsumexp_cuda`：numpy `logaddexp.accumulate` → CUDA；bw 同 CPU O(n²) 公式（`exp(x_j−y_i)` 上三角）→ h2d → `_acc`
- `_diff_cuda`：numpy `diff`（prepend/append 常数同 CPU）；bw 同 CPU 的 ± 差分累积 → h2d → `_acc`
- **组合型解除 guard**：`addmm`、`outer`、`tensordot` 删掉 `_require_not_cuda(...)` —— 它们本来就是 `@`/broadcast mul/permute/reshape 的组合，
  这些 op 已 CUDA 化 → 直接可用（autograd 自动）。

## V100 验证（`tests/test_numeric_ops_cuda_r157.py`，4 CUDA tests）

- `test_cuda_nan_to_num_and_predicates`：nan_to_num 值 + grad 对拍 torch（finite 位置 grad=2，被替换位置 0）；
  isnan/isinf/isfinite → bool CUDA 对拍 torch
- `test_cuda_logcumsumexp`：值 + grad 对拍 torch.logcumsumexp
- `test_cuda_diff`：n=1,2 dim=1 值+grad；prepend 常数
- `test_cuda_addmm_outer_tensordot`：三者值 + 所有操作数 grad 对拍 torch

**V100：4 passed**；再跑 `test_scatter_cuda_r156.py` → 合计 7 passed。

### 首跑 1 failed（测试自身）
`ty = torch.nan_to_num(torch.tensor(a, requires_grad=True, device="cuda"))` 的 `ty` 是**非叶子**（torch 警告 `.grad` 不在 leaf）
→ `ty.grad` None。改 `tx = torch.tensor(...); ty = torch.nan_to_num(tx)` 比 `tx.grad`（R157b）→ 通过。

### 传输
GitHub 抖动 + ntfy 429：本轮 numeric_ops 12 块 + 测试 4 块 → join 成功；`indexing.py` 34 块上传时 429 中断（未成功）→
之后 V100 `git checkout -- . && git pull` 成功（0b88ac0 → 5d33de3），把 R156b/c + R157 从 git 历史拿到；
R157b 测试修复用小 py 脚本在 V100 就地重放（pull 覆盖后）。本地 push R157b（b5aec24）当时 FAIL，后续补推。

## 边界

- host numpy（D2H/H2D）除组合三件；`isnan/isinf/isfinite` 返回 bool CUDA Tensor
- `_logcumsumexp_cuda` 反向同 CPU O(n²)（长序列请分块）
- numeric_ops 里仍 host-only：`bincount`（未接 CUDA）；`searchsorted` 已 R152
- indexing 里仍 host-only：`prod` / `amax` / `amin` / `cumprod`（下轮候选）；`any`/`all` CUDA 探针有 bug（ValueError）
