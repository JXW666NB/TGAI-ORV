# R156 — CUDA host-fallback：`scatter_add` / `scatter` / `index_put`（+ 修 index_put 梯度语义 CPU bug）

> V100 探针：这三个都是 `_require_not_cuda` host-only（CUDA 输入抛 NotImplementedError）。
> 本轮 host-fallback：numpy 值 + CUDA 壳；反向同 CPU 数学（`_acc` h2d 回 GpuBuf）。

## 实现（`indexing.py`）

- `_scatter_add_cuda(t, dim, index, src)`：numpy 逐坐标 `out[coords] += sv[ctr]`；
  bw: `_acc(grads, t, h2d(gg))`；`_acc(grads, s, h2d(gs))`（gs 按 coords 收集 gg）。
- `_scatter_cuda(t, dim, index, src, reduce)`：reduce None（覆盖，last write wins 同 CPU 循环）/ 'add' / 'multiply'；
  bw 同 CPU：'add' → t grad = gg、s grad = gather；None → s grad = gather、t grad = gg 且被写位置置 0；multiply → 无梯度。
- `_index_put_cuda(t, indices, values, accumulate)`：numpy 索引写/累加（indices 可 Tensor/ndarray，broadcast）；
  bw：`_acc(grads, t, h2d(gg))` + **accumulate=False 时把被写位置梯度置 0**（见 R156c）；values 无梯度（CPU 同）。
- 入口：`if _is_cuda(t) or _is_cuda(src): return _xxx_cuda(...)`。

## V100 首跑 2 failed → 都是测试问题 + 1 个 CPU 语义 bug

1. `scatter(reduce=None)` 的 index 有重复目标（row1 = [1,1,0]）→ ORV numpy 循环 last-write-wins 得 5.0，
   torch 给 4.0。**torch 文档：reduce=None 时重复 index 的结果不确定** → 测试改用无重复的 `IDX_ND`（deterministic）。
   语义本身没错（重复目标本来就不确定）。
2. 测试里 `torch.index_put(tx, (torch.from_numpy(rows), ...), ...)` 的 indices 在 CPU → 需要 `.cuda()`（测试 bug）。
3. **index_put 梯度语义 CPU bug**（修后测试通过）：`accumulate=False` 时 torch 对被写位置的 input 梯度是 **0**
   （输出不依赖该位置的 input）；ORV CPU 旧实现返回 `gg` 全量（不对）；CUDA helper 照抄了 CPU。
   → **R156c**：CPU + CUDA 的 bw 在 `not accumulate` 时 `gg[target_coords] = 0`。CPU 原有 `test_indexing_ops_batch3` 仍过。
   （`accumulate=True` 不变：grad=gg 全量。）

## V100 验证（`tests/test_scatter_cuda_r156.py`，3 CUDA tests）

- `test_cuda_scatter_add_values_and_grads`：值 + x/src 梯度对拍 torch.scatter_add
- `test_cuda_scatter_none_and_add`：reduce=None（IDX_ND 无重复）值 + x/src 梯度对拍 torch.scatter；
  reduce='add' 值对拍 torch.scatter_add（+ 梯度存在）
- `test_cuda_index_put_values_and_grad`：accumulate False/True → 值 + input 梯度对拍 torch.index_put

**V100：20 passed**（3 R156 + 3 R155 + 5 `test_indexing_cuda` + 9 `test_indexing_ops_batch3`）。
期间 GitHub 抖动：R156 测试修复用 ntfy 分块（2 块）上传到 V100；index_put 修复用小 py 脚本就地跑；
之后 push 成功（`0b88ac0` / `c04b9d5` / `20e9fb8`）。

## 边界

- host numpy（D2H/H2D）；`scatter reduce=None` 重复 index = last-write-wins（torch 称不确定）；
- index_put 的 values 梯度 CPU 也未实现（只支持 input 梯度）；scatter reduce='multiply' 无梯度（CPU 同）。
