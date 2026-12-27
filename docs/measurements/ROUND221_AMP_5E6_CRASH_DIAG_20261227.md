# R221 — 5e6 AMP 崩溃：拿到 R209 完整 traceback + 复跑（blocking 配置这次跑过了 3 步）

## 1. R209 traceback（`_r209_orv_amp_5e6_10_blk/run.log`，30 行）

```
[data] 1328 shards {'npz': 1328} seq=1024 windows=5311451 ...
[model] d=1024 layers=16 E=16 d_ff=1664 vocab=96000 n_q=16 top_k=2 csa=4 ... tensors=1090 params=1526.726M build=22.79s seed=42
Traceback (most recent call last):
  ...
  File "...\v3_pretrain.py", line 2287, in main
    opt = OM.MixedMuonAdamW(
  File "...\optim_muon.py", line 109, in __init__
    self.adamw = T.optim.AdamW(
  File "...\__init__.py", line 5762, in __init__
    self.m.append(rt.zeros(tuple(int(s) for s in p.shape)))
  File "...\cuda.py", line 10890, in zeros
    return self.full(shape, 0, dtype=dtype)
  File "...\cuda.py", line 7217, in full
    self._memset32(buf, word)
  File "...\cuda.py", line 7098, in _memset32
    self._chk(self.cu.cuMemsetD32Async(
tgai_go.train.cuda.CudaError: cuMemsetD32Async 失败 rc=700 an illegal memory access was encountered
```

**崩溃点在优化器构造**（build 之后、任何训练步之前）：
`MixedMuonAdamW.__init__` → 先建完 `T.optim.Muon` → 再 `T.optim.AdamW(...)` → `rt.zeros(shape)` → `full` → `_memset32`
→ 某一次 **cuMemsetD32Async 返回 700**。之前所有步内崩溃（step0/1/3/6 的 cuMemcpyHtoDAsync / cuMemcpyDtoHAsync）都不是这第一次。

## 2. 复跑（R221，同一 launcher 配置，blocking=1 + TG_FP16_MIN_OUTPUT=5e6）

工具：`tools/v100_amp_diag_r221.py repro`（= R209 参数逐字 + 输出 `_r221_diag/repro/run.log`）。
V100 GPU 当时干净（nvidia-smi: 10 MiB used / 32768 MiB）。

**结果：这次没有在优化器构造崩，直接进训练并跑完 3 步（第 4 步被我 Ctrl+C 打断）**

| step | loss | gnorm | 秒 | peak_live |
|---|---|---|---|---|
| 0 | 11.700404 | 0.823 | 112.161 | 18.48 GiB |
| 1 | 11.701940 | 0.835 | 112.585 | 18.48 GiB |
| 2 | 11.697068 | 0.839 | 117.829 | 18.49 GiB |

- 与 R204 run3（非 blocking）几乎同轨：11.700404 / 11.701954 / 11.697163；gnorm 0.823 / 0.835 / 0.840。
  ⇒ **数值轨迹一致**（微小差为 blocking 改变归约/时序下的浮点非确定性）。
- blocking 下步时 112 / 112.6 / 117.8 s（非 blocking 同配置 79.9→81.4→91.9→92.4 s）——
  blocking 的额外同步开销约 +40%，属预期。
- 中断时 traceback 在 `main → (loss*_accum_scale).backward() → rt.sgemm → cublasSgemm_v2` → 打断（KeyboardInterrupt），
  不是 CUDA 错误；run.log 54 行。
- 中断后：`Get-Process python` 只剩旧的 `v100_ops_agent.py`（01:30 起，正常 daemon）；
  `nvidia-smi` 回到 10 MiB / 0% ⇒ 没有残留 context/显存。

## 3. 结论（更新后）

1. **不是"5e6 + blocking 必现在优化器构造崩"**：同一个 launcher 第二次跑（GPU 干净）顺利过了 init 并训了 3 步。
   → 崩溃**不确定**（前 4 次分别崩在 step0/1/3/6/init），像是**随机触发的内存事故**（pointer/lifetime/分配布局相关），
   而不是某个固定的构造缺陷。
2. 「step 时间渐增」（80→92s；112→118s）两次都出现；`peak_live` 基本不变（18.48→18.49 GiB），
   暂无"活张量泄漏"证据（更像池碎片或机器抖动）→ 待用 pool_stats 逐 step 记录验证。
3. 5e6 配置与默认 amp 的差别仍是：**4.19M 这条 GEMM 带从 fp16 变回 fp32**（R203）（其它 fp16 GEMM 集合是默认配置的子集）
   → 可疑仍是 fp16 路径里**与分配布局/生命周期**有关的 bug（`_f16_scratch`、`_f16_cache`、`cast2`、fp16/fp32 混跑）。

## 4. 下一步（下轮）

- 逐 step 打印 `pool_stats()`（hits/misses/trims/cached）与 `f16_cache_stats()`，看 step 时间增长/碎片是否相关。
- 给 `_chk` rc=700 时加现场 dump（该 ptr 的 `_pool_live` 记录、所在 bucket、`_pool_free` 里是否有重复 ptr）。
- 长跑复现（non-blocking 5e6）直到再抓一次 700，凭现场 dump 定位。
- 备选：回退到默认 amp 10 步能跑完的配置（质量差距 R195 已知）。
