# R188 — 负结果：激活 fp16 影子缓存（TG_AMP_ACT_CACHE）只快 0.5% 且数值漂 → 已回滚

## 假设
R187 的 launch 计数：cast 家族 = 53% 的 launch（cast_f16_to_f32 35,408 + cast_f32_to_f16 32,475 …）。
`_sgemm_f16` 只缓存**权重** fp16 影子（pinned）；**激活每次现 cast**。若把激活也按 ptr+count 缓存
（地址归还池子时 `_f16_cache_drop_ptr` 失效），应能砍掉大量 cast launch。

## 实现（实验开关 TG_AMP_ACT_CACHE=1，默认关）
- `f16_cache_enable()` 读 env → `self._f16_cache_any`；
- `_cast_f16_cached`：非 pinned 指针在 `_f16_cache_any` 时也走缓存；
- `_sgemm_f16`：`a_cached/b_cached = cache_on and (int(A) in pinned or _any)`。

## 结果（V100，满配置 B4×48 seq1024，amp gemm，seed42，3 步）

| | step0 | step1 | step2 | mean sec |
|---|---:|---:|---:|---:|
| baseline（R181 amp gemm） | 70.631s / 11.700650 / g 0.827 | 70.841s / 11.702381 / g 0.853 | 71.396s / 11.697658 / g 0.850 | **70.956** |
| **TG_AMP_ACT_CACHE=1** | 70.139s / 11.700650 / g 0.827 | 70.823s / 11.702498 / g 0.852 | 70.798s / 11.697328 / g 0.851 | **70.587** |

- 速度：**−0.52%**（几乎没省）→ 激活大多只用一次（cast 本来就没重复命中）。
- 数值：step0 完全一致；**step1/2 的 loss/gnorm 有微小变化**（11.702381→11.702498、11.697658→11.697328；gnorm 0.853→0.852、0.850→0.851）。
  可能来源：陈旧缓存命中（in-place 改写/生命周期漏洞）或 分配布局变化引起 cuBLAS 选不同算法。
- **结论：不值得 → 已回滚**（local commit `fd95a89` → revert `699d1eb`；V100 `cuda.py` 从 `.bak_r188_actcache` 还原）。
- 推论：cast 数量要降，得靠**真融合**（把 cast 并进别的 kernel）或**结构合并**（同 A 多 GEMM 合并成一次 N 更大的 GEMM），
  不是加缓存能解决；下一步候选：attention 的 q/kv/k/v 投影共享 A（x）→ 合并权重做一次 GEMM（需改模型/权重布局，改动大）。

## 证据（V100）
- `D:\orv_r133\_r188_actcache\{run.log,result.json,train_log.jsonl}`（TG_AMP_ACT_CACHE=1）
- 对照 `_r180_orv_amp_gemm/`（R181 baseline）
- 本机：`_r52_5090/r188_patch_v100_actcache.py`、`r188_launch_actcache.py`、`r188_restore_v100_cuda.py`
