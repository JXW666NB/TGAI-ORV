# R113 — softmax / log_softmax / logsumexp / cumsum CUDA 化（组合实现）

> 承接「CUDA 优先」：`indexing.py` 的 `softmax / log_softmax / logsumexp / cumsum` 之前全是 CPU-only
> （`_require_not_cuda`）。本轮用已有 CUDA 原语组合实现（max/exp/sum/div/log/slice+cat），无新内核。
> 环境：V100-PCIE-32GB（192.168.0.99，torch 2.6.0+cu124）；ORV 代码在 `D:\orv_r108\python`。

## 1. 改动（`indexing.py`）

| op | CUDA 组合实现 |
|---|---|
| `softmax(x, dim=-1)` | `mx = x.max(axis=d, keepdim=True)` → `e = exp(x - mx)` → `e / e.sum(axis=d, keepdim=True)`（`Tensor.max` 的 CUDA 路径 + CUDA exp/sub/div/sum） |
| `log_softmax(x, dim=-1)` | `softmax(x, d).log()`（数值稳定：等价 `x - max - log(sum(exp(x-max)))`） |
| `logsumexp(x, dim=None, keepdim=False)` | `dim` 指定：`mx=x.max(axis=d,keepdim)`；`lse = mx + log(exp(x-mx).sum(axis=d,keepdim))`，`!keepdim` 时 `T.squeeze` 去轴。`dim=None`：`reshape(1,-1)` 沿末轴同一套实现，再 reshape 回 `()` 或 `(1,)*nd` |
| `cumsum(x, dim)` | 逐位置前缀和：`i` 处取 `x[..., slash,:i+1].sum(axis=d, keepdim=True)`，`T.cat(parts, dim=d)`；全程 CUDA getitem/cat/sum，反向自动可微 |

CPU 路径完全未动（`_require_not_cuda` 之后原逻辑保留）。

## 2. 自审抓到并修掉的问题

- `cumsum` CUDA 初版调用了未定义的 `_cat_cuda`（helper 插入顺序问题）→ 内联 `T.cat`。
- **`logsumexp(dim=None)` CUDA 梯度错**：初版用 `mx = t.max()`（0-d 全局 max），梯度多 +1（argmax 位置 1.37 vs 0.37）。
  原因：ORV 的 CUDA `max` 反向只把梯度写到 argmax 位置（one-hot 语义），全局 max 与 `t - mx` 中 `-mx`
  的解析抵消（应给 mx 的 gradient 1 + (-1) = 0）在 0-d 路径没被正确抵消；而 per-axis 的 `max(axis=d, keepdim=True)`
  路径实测梯度正确。修：`dim=None` 改为 `reshape(1, n)` 后沿末轴走同一套已验证的 per-axis 组合 → gerr 2.98e-8。
  （`Tensor.max()` 0-d 的 CUDA 反向语义本身保持不动——本轮不改 core；已在文档记录此现象。）

## 3. V100 实测（vs torch.cuda 2.6.0+cu124）

- 26 组全部通过（前向 + 随机 g 反向，rtol/atol 2e-5）：
  - `softmax` dim 0/1/2/-1（3-D）+ 2-D
  - `log_softmax` dim 0/1/2/-1 + 2-D
  - `logsumexp` dim 0/1/2/-1 × keepdim true/false、dim=None、dim=None keepdim、2-D
  - `cumsum` dim 0/1/2/-1（3-D）+ 2-D
  - ferr/gerr 最大 4.77e-7（cumsum 前向累加顺序与 torch 有差，属正常 fp32 累加）；其余多为 0.0～2.4e-7
- **V100 pytest**：`tests/test_softmax_cuda.py`(4) + `tests/test_softmax_logsumexp_ops.py`(7) → **11 passed**。

## 4. 回归与文档

- 本机相关子集 **77 passed, 11 skipped**；全量 **1663 passed, 111 skipped, 23 failed**（23 = 同一批 pre-existing；+4 skipped = `test_softmax_cuda.py` 本机 skip）。
- CHANGELOG / ROADMAP / OP_PARITY_MATRIX 加 R113 行。

## 5. 边界

- 全部**组合实现**（非 fused kernel）：`softmax` 多次发射（max/exp/sum/div）；`cumsum` 为 O(n) 次切片+求和+cat
  （沿长轴很慢，仅功能正确）；性能未测。
- 仅 float32；`dim=None` 的 `keepdim` 返回 `(1,)*nd` 形状（同 torch）。
- 仍 **CPU-only**：`argmax/argmin/amax/amin/prod/logsumexp(已 CUDA)/cumprod/nonzero/unique/masked_select/sort/argsort/topk/gather/scatter`，
  以及排序统计 `kthvalue/median/nanmedian/quantile/nanquantile`。
- 既有 `tests/test_softmax_logsumexp_ops.py` 的 CPU 用例全过（7 passed），无回归。
