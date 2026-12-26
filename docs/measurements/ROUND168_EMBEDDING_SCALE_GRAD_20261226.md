# R168 — `embedding(scale_grad_by_freq=True)` CPU 实现（原 NotImplementedError）

> V100 仍被 ntfy 每日配额阻塞 → 继续本地可验证的 CPU 语义补齐。
> torch 语义（本地 CPU 实测确认）：梯度按 index 出现频率缩放 —— 每个出现位置的 grad 先除以 `freq[idx_i]`
> （`freq = bincount(idx)`，**含 padding 出现**）；padding 行仍为 0；`sum` loss 下各出现行梯度总和仍为 1。
> `sparse=True` 仍 NotImplementedError（本轮不做）。

## 实现（`nn_functional_extra.py`）

- 入口：`if sparse: raise ...`；`if scale_grad_by_freq and cuda weight: raise NotImplementedError("CUDA 的 scale_grad_by_freq 未实现")`
  （CUDA 路径是 `w[flat]` indexing，未做 scaling）。
- CPU bw：
  ```
  if scale_grad_by_freq:
      freq = np.bincount(flat, minlength=vocab)
      gg = gg / freq[flat][:, None]
  ```
  之后照旧（padding_idx 的 keep mask → `np.add.at` → `_acc`）。

## 测试（`tests/test_embedding_scale_grad_r168.py`）→ 本地通过

- `test_embedding_scale_grad_by_freq_matches_torch`：idx `[0,0,1,2,2,2]`、随机 g → 前向 + grad 对拍 torch；
  另手算校验 row0=`sum(g[0:2])/2`、row2=`sum(g[3:6])/3`
- `test_embedding_scale_grad_by_freq_with_padding_idx`：padding_idx=0 + scale → grad 对拍 torch（row0=0）
- `test_embedding_default_unchanged_and_sparse_still_rejected`：默认 scale=False 不变；sparse=True 仍拒绝

本地回归：`test_nn_functional_extra_r130.py` + CUDA r143（skip）+ 新测试 → 9 passed / 3 skipped。

## 边界

- scale 版仅 CPU；CUDA weight + scale_grad_by_freq → 明确 NotImplementedError。
- sparse=True 仍 NotImplementedError。
- V100 待补队列不变（R162/R163/R165/R166）。
