# R101 — M4：context parallel（ring attention）blockwise online-softmax 参考 + `Tensor.max` -inf 修复

> 环境：本机 Windows CPU。M4 已做 ZeRO-1/FSDP（R98）、TP（R99）、PP（R100）。
> 本轮做 **CP / Ring Attention** 的算法参考（长上下文：序列分块 + 块间 KV 环序 +
> online softmax 不落 S×S 矩阵），并在过程中发现并修了 `Tensor.max` 的 **-inf → NaN** parity bug。

## 1. 新增 `context_parallel.py`（导出 `ring_kv_order` / `ring_blockwise_attention` /
`ring_attention_same_math_selftest`）

- **`ring_kv_order(rank, world)`** = `[(rank - t) % world for t in range(world)]`：rank 遍历
  KV 块的环序（rank0 对 world=4 → `[0,3,2,1]`；每个 rank 恰好访问所有块一次）。
- **`ring_blockwise_attention(q, k, v, world, causal=True, scale=None)`**（ORV autograd，CPU）：
  - 序列切成 `world` 块；对 query 块 r 依次用环序 KV 块做 online softmax：
    维护 running row-max `m`、running normaliser `l`、running weighted value `acc`；
    新块到：`m_new = max(m, rowmax(s))`，`alpha = exp(m - m_new)`，
    `l = l*alpha + sum(exp(s - m_new))`，`acc = acc*alpha + exp(s-m_new) @ v`；最后 `out = acc / l`。
  - 因果：`j > r` 的 KV 块**整块跳过**；`j == r` 的对角块用上三角 `masked_fill(-inf)`。
  - 工作内存 O(S·block)（不显式存 S×S）；前向/反向都由 ORV autograd 处理。
- **`ring_attention_same_math_selftest(world, seq, dim, causal, seed)`**：把 ring blockwise 的
  out 与 dq/dk/dv 对拍 full materialised attention（同一 `sum(out*g)` loss proxy）。

## 2. same-math 结果（S=16, D=8，seed=0；rel max）

| world | causal | out | dq | dk | dv |
|---:|---|---:|---:|---:|---:|
| 1 | False | 3.02e-7 | 1.90e-7 | 3.36e-7 | 8.30e-8 |
| 1 | True | 4.24e-8 | 1.55e-7 | 2.46e-7 | 1.19e-7 |
| 2 | False | 2.96e-7 | 1.90e-7 | 3.36e-7 | 1.66e-7 |
| 2 | True | 4.24e-8 | 1.86e-7 | 2.05e-7 | 1.79e-7 |
| 4 | False | 3.21e-7 | 9.50e-8 | 4.11e-7 | 1.66e-7 |
| 4 | True | 4.24e-8 | 1.86e-7 | 3.28e-7 | 1.19e-7 |
| 8 | False | 2.52e-7 | 1.27e-7 | 2.38e-7 | 1.24e-7 |
| 8 | True | 4.24e-8 | 1.55e-7 | 3.28e-7 | 1.04e-7 |

- block 因果性测试：把 v 的**后半块** +5，causal 时前半块输出**逐位不变**、后半块变；
  non-causal 时前半块也变（`test_ring_causal_is_block_causal`）。

## 3. 顺带修掉的 parity bug：`Tensor.max/min` 遇 `-inf` 变 NaN

- 现象：`s.masked_fill(mask, -inf).max(axis=1)` → NaN（`T.max(s, dim=1)` 的 numpy 路径正常，
  但 `Tensor.max` 是 `redux_extra._masked_reduce` 用 **one-hot mask 乘加** 实现：
  `(self * mask).sum(axis)` → `-inf * 0 = NaN`）。
  `masked_fill(-inf)` 做因果掩码是最常见写法 → 必须修。
- 修：**CPU 路径**改为 numpy 直接求值（`xn.max/min(...)`，正确处理 ±inf/NaN），
  backward 走已有 `_reduce_values_grad`（梯度只落 argmax/argmin 位置，无 `-inf*0`）。
  **CUDA 路径（`_rowwise_max_cuda` 及原 mask 路径）保持不动**。
- 验证：`tests/test_redux_neginf.py`：含 `-inf` 行 / 全 `-inf` 行 / NaN / +inf 的 max/min 与
  torch 逐位一致；梯度与 torch 逐位一致；keepdims/全归约；既有 `tests/test_reductions.py` 10 passed 2 skipped。
- 备注：`T.amax(x, dim=1)`（indexing.py 的 numpy 实现）对 -inf 一直正确且可导，可作替代。

## 4. 测试

- 新增 `tests/test_context_parallel.py`：**8 passed**
  （ring 环序覆盖、world∈{2,4,8}×causal∈{F,T} same-math、block 因果性）
- 新增 `tests/test_redux_neginf.py`：**1 passed**
- 联合回归（context_parallel + redux_neginf + reductions + moe_group_limited_routing +
  numpy_backend）：**36 passed, 2 skipped**
- 全量测试（1659 个）：**1564 passed, 72 skipped, 23 failed**。
  这 23 个失败是 **pre-existing**：`git stash` 回 HEAD 全量对照同样 23 个（另外 9 个失败 = 我们新加的
  测试文件在 baseline 下因代码被 stash 而失败；`tests/` 被 gitignore，stash -u 不会带走它们）。
  失败原因：缺 `tools/tg_check.py` 等文件（amp_readiness / sweep_report / tg_check / tg_version_bump /
  tgop_e2e）、旧文档 140 个 CRLF 文件（test_no_crlf）、旧模块 raise 消息缺「修法」（test_error_messages）、
  test_v3_export 全量顺序下失败（单跑 5 passed）。与本站改动无关 → 新测试 9 个全过（1555→1564），0 新增回归。

## 5. 边界（未做）

- **单进程算法参考**：没有多进程 KV ring 传输/p2p/通信重叠；ORV autograd 一次算完 fwd+bwd
  （真实分布式 CP 还需要 ring 传梯度 / all_reduce dK,dV）。
- 只支持单 head `[S, D]`；多头/多 batch 需外层循环。
- 无 FlashAttention 式分块重算、无 ZigZag/负载均衡、无 Ulysses all-to-all 变体。
- 小规模（S=16, D=8, world≤8）；没有性能/显存实测（working memory 论证是复杂度性质，未测）。
