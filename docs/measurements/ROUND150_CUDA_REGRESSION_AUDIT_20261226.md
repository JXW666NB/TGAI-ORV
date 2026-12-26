# R150 — CUDA 覆盖率回归审计（R133–R149 收口）：V100 `-k cuda` 105 passed / 1 skipped

> 自 R133 起对 CUDA 路径做了连续 17 轮补齐（device-drop 清理、新算子 CUDA 化、AMP/conv/autograd bug 修复）。
> 本轮不写新功能：在 V100 与本地跑一遍全量回归，汇总 CUDA 覆盖面与已知边界，作为阶段收口证据。

## 1. 回归结果（2026-12-26）

| 位置 | 命令 | 结果 |
|---|---|---|
| V100（torch 2.6.0+cu124，Tesla V100-PCIE-32GB） | `pytest tests -k cuda -q` | **105 passed, 1 skipped, 617 deselected**（22.19s） |
| 本地（CPU） | `pytest tests -q` | **1773 passed, 169 skipped, 24 failed**（79s；24 failed 为 R139/R141 起的同基线：tools 缺失/CRLF 140 等预存问题） |

V100 仓库：`git pull` 到 `e57dd50`（= 本地 main HEAD）。

## 2. 27 个 CUDA 测试文件

`test_ops_cuda`、`test_cuda_selfcheck`、`test_checkpoint_cuda`、`test_conv_cuda`、`test_masked_fill_cuda`、
`test_adamw_cuda_exact`、`test_elementwise_math_cuda`、`test_indexing_cuda`、`test_shape_view_cuda`、
`test_softmax_cuda`、`test_stats_ops_cuda`、`test_cuda_scalar_arith_r133`、`test_losses_cuda_r135/r137/r138`、
`test_where_cuda_r136`、`test_cuda_0d_shape_r139`、`test_amp_cuda_e2e_r139`、`test_conv_autocast_cuda_r141`、
`test_activation_extra_cuda_r142`、`test_cuda_grad_alias_r142`、`test_nn_functional_extra_cuda_r143`、
`test_misc_ops_cuda_r145`、`test_bf16_act_store_cuda_r146`、`test_misc_ops_cuda_r147`、`test_misc_ops_cuda_r148`、
`test_linalg_cuda_r149`。

## 3. R133–R149 做了什么（速览）

| 轮 | 内容 |
|---|---|
| R133 | 标量算术 CUDA：`x±1`/`1−x`/`maximum|minimum(scalar)`/`cosine_similarity` 的混用修复；V100 torch 交叉 |
| R135 | `losses_extra` CUDA：mse/l1/smooth_l1/huber；其余 loss 加 `_cuda_guard` |
| R136 | `T.where` CUDA 组合（mask 乘法） |
| R137 | bce_with_logits / binary_cross_entropy / kl_div CUDA；**修 CPU `pos_weight` 语义**（旧式只对 t∈{0,1} 成立） |
| R138 | nll_loss（one-hot mask） / normalize CUDA |
| R139 | **0-d CUDA shape bug 修复**（ascontiguousarray 把 () 变 (1,)）+ V100 真 AMP e2e（autocast+GradScaler） |
| R140 | AMP 速度/显存测量：小 MLP 上 autocast 没更快（0.89×）；TG_CE_FAST=1 才 1.05–1.10× |
| R141 | conv2d CUDA **padding mask 设备 bug 修复** + autocast 接入（fp16/bf16 操作数舍入 + STE） |
| R142 | activation_extra 10 函数 CUDA；**修 CUDA autograd 梯度别名 bug**（`_acc` in-place → out-of-place；`a+b+\|a−b\|` 梯度常数 1）+ xlogy/xlog1py 梯度语义（CPU+CUDA） |
| R143 | dropout / gumbel_softmax CUDA 混用修复；embedding CUDA 验证 |
| R144 | misc_ops / linalg_ops CUDA device-drop guard（先报错，后逐轮接掉） |
| R145 | trace / trapezoid / block_diag CUDA 组合 |
| R146 | `bf16_act_store` A/B：mul −8.3% / 链 −15% 峰值；loss 0.5%/0.02%；3 CUDA tests |
| R147 | signbit / argwhere CUDA（numpy 值 + bool/int64 CUDA 壳） |
| R148 | misc_ops 余下 8 个（lgamma/digamma/erfinv/sinc/i0/histc/cummax/cummin）host fallback CUDA |
| R149 | linalg_ops 全量 CUDA（det/inv/solve/cholesky 可微 + GpuBuf 梯度；其余 host fallback）；guard 体系全解除 |

## 4. 现在的 CUDA 状态

- **device-drop（静默 CPU）**：已清零（misc_ops / linalg_ops / activation_extra / losses_extra / where / conv / dropout / gumbel / embedding / linear …）。
- **真 CUDA kernel / 组合路径**：conv、matmul GEMM（含 autocast fp16）、elementwise、softmax、stats、indexing、shape/view、losses、where、activation_extra (+10)、trace/trapezoid/block_diag、dropout/gumbel。
- **host fallback（值在 CPU numpy 算，结果 CUDA 壳）**：misc 特函数 (lgamma/digamma/erfinv/sinc/i0/histc/cummax/cummin)、signbit/argwhere、linalg 全部（det/inv/solve/cholesky 的**梯度在 numpy 里算**，非 GPU）。
- **guard**：全部解除（`tests/test_cuda_guard_misc_linalg_r144.py` 已删）。
- 已知边界/坑：bf16_act_store 默认关且只 add/mul 输出；autocast 小形状无收益；host fallback 有 D2H/H2D；argwhere/cummax indices 经 fp32 ≤2^24；`_acc` out-of-place 有分配开销；R52 step1 漂移仍未关。

## 5. 说明

本轮无代码改动（只跑回归 + 记档）；V100 与本地状态与上一轮一致（HEAD e57dd50）。
