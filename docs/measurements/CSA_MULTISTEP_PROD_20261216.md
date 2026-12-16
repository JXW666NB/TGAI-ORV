# CSA 路径多步（真实 seg）ORV↔PyTorch 对拍：生产特性小模型 + 生产优化器/LR 语义

> **Round 16 更新（2026-12-16）**：本文件是 Round 14 的结果；当时 fp16 NS/state
> 多步漂移（loss 6.43e-5、gnorm 1.03e-2、参数 max_rel 2.33e-2）的根因已定位并
> 修复（torch.norm 归约/half GEMM C=fp16/非连续转置布局/动量与更新 FMA）。
> 最新 6 步结果：A fp16 step5 loss_rel **7.94e-6**、gnorm_rel **2.60e-3**、
> weights max_rel **2.56e-2**；B fp32 step5 loss_rel **4.38e-8**、gnorm_rel
> **2.02e-7**、weights max_rel **1.59e-5**、muon_state 1.32e-6。
> 详见 `MUON_EXACT_20261216.md` 与 `parity_20261216/r16_csa_multistep_prod_parity_*`；
> 同梯度下 Muon 优化器已逐位一致，A 的剩余漂移由前向/反向 1e-7 梯度差触发
> fp16 边界翻转（0.51% 元素）解释。

本文件是第 8 项「CSA 路径多步及 1.5B 生产配置 ORV↔PyTorch 数学对拍」的
**小模型生产特性多步证据**；1.5B 生产配置多步对拍因 V100 主机 MCE 重启风险尚未进行
（见 `BENCH_V3_1_5B_V100_20261216.md`）。

脚本：`lab/rent/parity_remote/csa_multistep_prod_parity.py`
原始输出：`docs/measurements/parity_20261216/csa_multistep_prod_raw.txt` / `_summary.json`

## 1. 对拍配置

- **模型（faithful 全特性，小尺寸）**：d128 / 4 层（**3 CSA + 1 global**，`csa=4`）/
  E2 / n_q4 / **n_kv=1（MQA）** / d_ff 256 / vocab 1024 / top_k 2 /
  csa_compress 4 / csa_latent 32 / csa_local_window 32 / **sliding_window 32（SWA）** /
  **hetero RoPE**（local θ10000 partial 1.0，global θ160000 partial 0.25）/
  qk_norm / attn_res block2 / tie / quantile MoE / moe_post_norm /
  aux+z-loss 1e-4 / pad 256；`qk_clip_tau=0`（QK-Clip/QKmax 已在第 5 轮与
  `qkclip_parity.py` 单独对拍；本脚本聚焦 CSA/seg/MoE/优化器/LR 联动）。
- **数据**：seq64、B=2、6 步；偶数步每个样本前半 doc0 / 后半 doc1（样本内两文档）；
  奇数步整批同一 doc2（**batch 边界同文档**，覆盖 Round 11 修的 `slot_pos` 复位路径）；
  两侧用完全相同的 ids / seg；使用真实 seg 分支（`use_seg=True` / `seg_id=...`）。
- **优化器**：`MixedMuonAdamW` / PyT `build_optimizers` 同路由（**59 Muon 张量 /
  1,338,368 参数 + 47 AdamW / 135,427 参数**），lr_muon 0.042、lr_adamw 5.2e-4、
  wd 0.1、momentum 0.95、nesterov、match_rms_adamw、NS 5 步。
- **LR**：PyT `cosine_schedule(total=6, warmup=3, base=5.2e-4, min_ratio=0.02)`；
  ORV `CosineDecayLR` + `MixedMuonAdamW.lr` 同比例缩放；每步 lr 逐位相同：
  `1.7333333e-4, 3.4666667e-4, 5.2e-4, 5.2e-4, 3.926e-4, 1.378e-4`。
- 两种精度：
  - **B（严格）**：`ns_dtype=fp32, state_dtype=fp32`；
  - **A（生产）**：`ns_dtype=fp16, state_dtype=fp16`。

## 2. 结果 B：fp32 NS + fp32 动量（严格路径）

| step | lr | loss ORV | loss PyT | loss rel | gnorm ORV | gnorm PyT | gnorm rel |
|---|---|---|---|---|---|---|---|
| 0 | 1.7333e-4 | 6.94500399 | 6.94500517 | **1.71e-7** | 5.38406884 | 5.38406897 | 2.25e-8 |
| 1 | 3.4667e-4 | 6.92737532 | 6.92737516 | 2.30e-8 | 4.98031365 | 4.98031330 | 6.94e-8 |
| 2 | 5.2e-4 | 6.90472984 | 6.90473005 | 3.00e-8 | 4.36782794 | 4.36782742 | 1.20e-7 |
| 3 | 5.2e-4 | 6.87872076 | 6.87872102 | 3.72e-8 | 3.43486657 | 3.43486857 | 5.83e-7 |
| 4 | 3.926e-4 | 6.90069437 | 6.90069329 | 1.57e-7 | 2.10969778 | 2.10969520 | 1.23e-6 |
| 5 | 1.378e-4 | 6.80621815 | 6.80621749 | 9.65e-8 | 2.23325923 | 2.23324013 | 8.55e-6 |

- 逐 step loss 相对差 **2.3e-8 – 1.6e-7**；gnorm 相对差 **2.2e-8 – 8.6e-6**
  （最后一步 gnorm 约 2.2，绝对差 1.9e-5，来自 6 步 fp32 NS/GEMM 舍入差累积；
  与 Round 9 Muon 对拍同量级）。
- 最终参数（106 个，全部映射成功）：**max_abs 2.56e-6，max_rel 2.43e-5**
  （worst: k_down / embed / v_down，均为小权重 ~0.1 量级）；
  Muon 动量（59 个）**max_abs 1.30e-6**。
- 结论：**CSA + 真实 seg（含 batch 边界同文档）+ MQA/SWA/hetero RoPE + MoE aux/z +
  混合 Muon + PyT LR 计划** 在 6 步内严格对齐到 1e-7（loss）/ 1e-5（参数相对）级，
  无系统性偏差；Round 11 的两个 seg 修复在真实多步训练中成立。

## 3. 结果 A：fp16 NS + fp16 动量（PyTorch 生产精度组合）

| step | loss rel | gnorm rel |
|---|---|---|
| 0 | 1.71e-7 | 2.25e-8 |
| 1 | 3.74e-6 | 8.60e-6 |
| 2 | 1.15e-5 | 5.19e-4 |
| 3 | 4.04e-5 | 5.05e-4 |
| 4 | 2.41e-5 | 2.40e-4 |
| 5 | **6.43e-5** | **1.03e-2** |

- 最终参数 106 个：**max_abs 2.21e-3，max_rel 2.33e-2**（worst: `layers.0.attn.v_down.weight`
  rel 2.33%、`k_down.weight` 2.1%、global `q_proj` 1.6% 等）；Muon 动量 max_abs 2.11e-3。
- step0 与 B 完全一致（同一初始权重、同一 LR、fp16/fp32 首次更新在 step1 前尚未影响
  前向）；差异从 step1 起逐步累积：来源是 Round 13 定位的 **fp16 NS 的 fp32 L2 归一化
  归约差（ORV `sumsq_parallel` vs PyTorch `torch.norm` 1 ulp 边界翻转）**；
  fp16 动量本身逐位一致（buf_eq_frac=1.0），不是动量内核问题。
- 量级评估：这不是“混沌放大”（同一数据/同权重、误差方向与 worst 参数稳定集中在
  小权重 k_down/v_down），但**在 6 步训练轨迹上确实被放大到 1% 级 gnorm / 2.3% 参数**；
  对“数学绝对对齐”的硬指标不可接受为生产对拍通过。

## 4. 结论与下一步

1. **严格路径**（`--ns-dtype fp32 --muon-state-dtype fp32`）：CSA 多步 + seg + 生产特性
   对拍通过，loss ≤1.6e-7、gnorm ≤8.6e-6、参数 max_rel 2.4e-5。
2. **生产 fp16 NS 路径**：动量内核已逐位一致，但 fp16 NS 归一化点依赖 PyTorch L2
   归约顺序；6 步后偏差累积到 gnorm 1%、参数 2.3%。要实现生产配方的“绝对对齐”，
   必须二选一：
   - **在 ORV 逐位复刻 PyTorch `torch.norm` 的 ReduceConfig / 归约顺序**（已核对
     `pytorch-src/aten/src/ATen/native/cuda/Reduce.cuh`：MAX_NUM_THREADS=512、
     vt0=4、vectorize_input 条件、block_x_reduce 先 shared 后 warp 降序 shuffle、
     ctas_per_output 全局归约；GPU 模拟已能匹配多数形状/种子，但尚有约 1/3 情形差
     1 ulp，需继续定位 TensorIterator 的 ndim/vectorize 分支与 FMA/归约细节）；
   - 或对生产对拍/验收使用 `--ns-dtype fp32`（PyT 侧对应 `ns_dtype='fp32'`），
     把 fp16 NS 视为“生产速度模式”，接受 fp16 级漂移并记录回归阈值。
3. **1.5B 生产配置多步对拍**仍待做：V100 主机在满负载（1.5B B4×48，32.5GB）下两次
   WHEA MCE 重启，需先排查硬件；之后可先在低负载（如 seq128/B1×A1）做 1.5B 架构
   ORV↔PyT 对拍，再做满配置多步。
4. 本轮未新增 CPU 单测（复用 Round 13 的 `test_v3_lr_align.py` / `test_muon_fp16_semantics.py`）；
   选测 117 passed 保持通过。
