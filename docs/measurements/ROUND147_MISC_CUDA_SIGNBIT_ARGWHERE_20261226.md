# R147 — misc_ops CUDA：`signbit` / `argwhere`

> R144 guard 后，misc_ops 还剩 signbit / lgamma / digamma / erfinv / sinc / i0 / histc / cummax / cummin
> 未 CUDA 化。本轮把 `signbit`、`argwhere` 两个补上（value 走 host numpy 算，结果装进 CUDA 的 bool / int64 Tensor 壳）。

## 0. V100 探针：CUDA int64 / bool Tensor 壳可行

- `Tensor._from_gpu(rt.h2d(np.array([1.,2.,3.],np.float32)), dtype=_wrap_dtype(np.dtype("int64")))`
  → dtype=torch.int64、device=cuda、`to_numpy()`=[1 2 3] ✓
- `stats_ops._bool_cuda_tensor(rt.h2d(np.asarray(np.signbit(x),np.float32)))` → dtype=torch.bool、cuda ✓
- `x.to_numpy()` 对 CUDA float32 张量正常（读回 host）。

## 1. 实现（`misc_ops.py`）

- **signbit**：CUDA 分支 → `sb = np.signbit(x.to_numpy())`（**含 -0.0 → True**）→ float 0/1 `rt.h2d` →
  `stats_ops._bool_cuda_tensor(buf)` → CUDA bool Tensor。CPU 分支不变。
- **argwhere**：CUDA 分支 → `a = x.to_numpy()` → `np.argwhere(a != 0).astype(int64)` →（空 → shape (0,ndim)）
  → `idx.astype(np.float32)` h2d → `Tensor._from_gpu(buf, dtype=_wrap_dtype(np.dtype("int64")))`。
  **索引经 fp32 传输 → 仅 ≤ 2^24 (16,777,216) 精确**（更大张量的 argwhere 会丢索引精度，注释已写明）。

## 2. V100 验证（`tests/test_misc_ops_cuda_r147.py`，2 CUDA tests）

- `test_cuda_signbit_including_negative_zero`：`[-1,-0.0,0.0,2,-3.5]` → device cuda、bool、`np.signbit` 完全一致；
  -0.0 True / +0.0 False；对拍 `torch.signbit`。
- `test_cuda_argwhere_values_and_dtype`：2×3 混合零 → 值= np.argwhere；对拍 `torch.argwhere(...).cpu()`；
  dtype int64；全零 → device cuda、shape (0,2)。

**V100：14 passed**（2 新 + 3 R145 + 6 CPU misc + 3 guard tests；R144 guard 列表已去掉 signbit/argwhere）。

## 3. 传输

GitHub 在 R147 又不可达（`Recv failure: Connection was reset` × 多次）→ 再次用 ntfy 分块上传：
misc_ops.py 18421B → 10 块；guard 测试 2787B → 2 块；新测试 1635B → 1 块；拼回后 sha256 与本地一致
（21feb77d… / 1ef5057a… / 2e2dcfb2…）。V100 上直接跑 pytest 通过。push 等 GitHub 恢复后再补。

## 4. 边界

- 两个算子**值在 host numpy 算**（一次 `to_numpy`，一次 h2d）→ 不是真 GPU kernel；大张量会有 D2H/H2D 往返。
- argwhere 结果索引精度限于 2^24；`signbit` 结果 bool 无 autograd。
- 剩余 misc_ops guard：lgamma / digamma / erfinv / sinc / i0 / histc / cummax / cummin。
