# Round 30：ORV 真除法与 native sigmoid 逐位对齐 PyTorch（2026-12-21）

> 环境：V100 32GB / torch 2.6.0+cu124 / ORV 1.0.36。
> 本轮发现并修掉一个**通用算子级**1-ulp 来源：ORV 的 `Tensor.__truediv__` 一直是
> `self * (other ** -1.0)`（倒数相乘），不是 PyTorch 的 IEEE 真除法；顺带把
> `nn_ops.sigmoid` 的反向对齐 PyTorch native `sigmoid_backward`。
> **修复后：div（fwd/da/db）与 sigmoid（fwd/bwd）全部逐位 1.0；MoE 模块整条链路由
> 1.52e-7 降到全 0.0。**
>
> 证据：`docs/measurements/parity_20261221/r30_*`；
> 脚本：`lab/rent/parity_remote/div_sigmoid_parity_probe.py`。

## 1. 定位

- `Tensor.__truediv__`（`train/__init__.py`）原实现：`other = _as_tensor(other); return self * (other ** -1.0)`。
  PyTorch CUDA true division：`BinaryDivTrueKernel.cu::div_true_kernel_cuda` 走
  `DivFunctor = a / b`（非 fast-math，逐位 IEEE）；CPU scalar 除数走
  `a * float32(1 / double(scalar))` 特殊路径。ORV 的 `rt.div` 本来就是 `__fdiv_rn`（逐位 IEEE），
  但 Python `/` 没走它。
- 实测（random z, torch 2.6 V100）：
  - ORV `z.exp()` vs `torch.exp(z)`：**逐位 1.0**
  - ORV `1/(1+exp(-z))` / `nn_ops.sigmoid(z)` vs `torch.sigmoid(z)`：max_abs 5.96e-8，eq 92.6–95.7%
  - 根因是 `/`：`denom=1+exp(-z)` 逐位 1.0，但 ORV `one/denom` vs PyTorch `one/denom`
    eq 93.85%；`torch` 的 `1/(1+exp(-z))` 与 `torch.sigmoid` 逐位 1.0。
  - sigmoid 反向（旧组合式 autograd）vs PyTorch native：max_abs 4.84e-8，eq 29.7%。

## 2. 修复（通用 ORV 能力）

### 2.1 `Tensor.__truediv__` / `_div_cuda`
- `tensor / tensor`（CUDA）：`rt.broadcast_to` 对齐 shape → `rt.div`（`__fdiv_rn`，逐位 IEEE）→
  autograd 按 PyTorch `FunctionsManual.cpp`：
  - `da = grad / other`
  - `db = -grad * ((self / other) / other)`（`self/other` 用前向结果 `res`）
  - 广播梯度经 `rt.unbroadcast` 归约回原 shape。
- `tensor / scalar`：`inv = np.float32(1.0 / double(scalar))`，`self * inv`（PyTorch div.Scalar
  的 CPU scalar 特殊路径；fwd/bwd 都乘同一个 float32 倒数）。
- CPU 路径保持原组合实现（未改）。
- 实测（`r30_div_sigmoid_raw.txt`）：
  - same-shape `[128,64]`：fwd/da/db **max_abs=0, eq=1.0**
  - broadcast `[128,2] / [128,1]`：fwd/da/db **0 / 1.0**，db shape 正确 `[128,1]`
  - scalar `/3.0`：fwd/da **0 / 1.0**

### 2.2 `nn_ops.sigmoid`（CUDA native 化）
- 前向：`ex=exp(scale(x,-1)); den=1+ex; y=rt.div(ones,den)` → 逐位 `1/(1+exp(-x))`。
- 反向：PyTorch `BinaryMiscBackwardOpsKernels.cu::sigmoid_backward_kernel_cuda` float 分支
  `return a * (scalar_t(1.) - b) * b;` = `((grad * (1-y)) * y)`；ORV 用 raw kernels
  `mul(mul(g, 1-y), y)` 实现，不再依赖组合图（旧组合式反向 eq 仅 29.7%）。
- 实测 sigmoid fwd/bwd：**max_abs=0, eq=1.0**。

## 3. 效果

### 3.1 MoE 模块（`moe_module_probe.py`，d1024/L4/E2/seq128 B1）
| 项 | 修前 max_rel / eq | 修后 |
|---|---:|---:|
| s_all（sigmoid 亲和度） | 7.35e-8 / 0.957 | **0.0 / 1.0** |
| gates（topk + 选中内归一化） | 8.66e-8 / 0.742 | **0.0 / 1.0** |
| routed（expert gather+聚合） | 1.03e-7 / 0.739 | **0.0 / 1.0** |
| post_norm（RMSNorm） | 1.58e-7 / 0.724 | **0.0 / 1.0** |
| final_vs_pyt_module | 1.52e-7 / 0.748 | **0.0 / 1.0** |
| shared_expert / router_logits / eids | 0.0 / 1.0 | 0.0 / 1.0 |

### 3.2 逐层 hidden residual（`r30_layer_residual_raw.txt`）
loss 仍 7.056791305541992；各层 rel_rms（修前 → 修后）：
- layer0：a 2.669e-7 → **2.661e-7**；m 5.528e-7 → **5.470e-7**；xnew 5.495e-7 → **5.438e-7**
- layer1：a 4.489e-7 → **4.469e-7**；m 8.869e-7 → **8.796e-7**；xnew 7.402e-7 → **7.330e-7**
- layer2：a 5.210e-7 → **4.796e-7**；m 1.0236e-6 → **1.0203e-6**；xnew 8.417e-7 → **8.335e-7**
- layer3：a 5.784e-7 → **5.589e-7**；m 1.2105e-6 → **1.1911e-6**；xnew 9.432e-7 → **9.336e-7**

MoE 本身已逐位；剩余 hidden 误差主要来自 attention 内的 SDPA / RoPE 等。

### 3.3 1.5B 低负载 step0 backward（`r30_15b_bwd_after_div_sigmoid_raw.txt`）
同一 `parity_15b_backward.py`（seq128/B1/fp32），重跑：
- loss_total：PyT = ORV = **11.83348274230957，rel 0.0**（Round 29 那次 PyT 11.8334817886 → rel 8.06e-8；
  PyT 本身有 1 ulp 级 run-to-run 波动）；aux rel 6.705e-8；gnorm rel **9.158e-7**。
- 1075 个匹配梯度：**max_abs 9.5367e-7**（r29 1.0328e-6）；max_abs/gnorm **3.909e-8**
  （r29 4.233e-8）；mean_eq 1.568%（r29 1.502%）；显著梯度 1073 个里 worst max_rel 1.545e-5
  （`layers.6.attn.csa_gate`，ref_max 5.23e-5，max_abs 8.08e-10）、随后 `k_norm.weight` 3.78e-6、
  `attn_res.gn_mlp` 3.57e-6。最大绝对差 `layers.0.attn.v_down.weight` 9.54e-7。
- 15 个未匹配仍全为 `pyt_none`（未选中专家/未用 attn_res），ORV 梯度也全零。
- 耗时：PyT fwd 0.453s / bwd 0.406s（peak 12683 MB）；ORV fwd 0.328s / bwd 0.297s（peak 11858 MB）。

### 3.4 CSA 6 步（`r30_csa_multistep_*`，连续两次）
- Run1：B max_abs 1.531e-6 / max_rel 1.554e-5 / muon 1.216e-6；
  A max_abs 2.647e-3 / max_rel 2.519e-2 / muon 1.617e-3。
- Run2：B max_abs 1.162e-6 / max_rel **1.193e-5** / muon 1.192e-6；
  A max_abs 2.619e-3 / max_rel 2.753e-2 / muon 1.709e-3。
- Round 28（修前）B max_rel 1.268e-5 / A 2.368e-2，为单次值。
- **结论**：6 步轨迹对 1 ulp 级扰动敏感（同代码两次 run 的 B max_rel 1.19–1.55e-5 摆动，
  A 2.52–2.75e-2），不能把单次变化归因于本轮或宣称单调改善；单步算子和 MoE/sigmoid/div
  已逐位，这是多步非线性 + 两侧浮点实现差异的噪声，需多 seed/重复统计后才能下结论。

### 3.5 回归
- 13 个相关测试文件：**77 passed, 1 failed**（仍是无关 `test_schedule_cfg_and_resume_check`
  的 `_sched_cfg` 额外键）。
- 校验：V100/local `__init__.py`、`nn_ops.py` 同 md5；备份 V100 `__init__.py.bak_r30_div`、
  `nn_ops.py.bak_r30_sigmoid`。
- 改动文件：`python/tgai_go/train/__init__.py`（+48/-5）、`python/tgai_go/train/nn_ops.py`（+31/-1）。

## 4. 限制 / 下一步

1. `_div_cuda` 目前只测了 2D same-shape 与 `[N,k]/[N,1]` 广播；更高维广播逻辑沿用
   `rt.broadcast_to/unbroadcast`，未单独对拍；CPU `/` 仍为原组合实现。
2. 没有实现 `__rtruediv__`（`scalar / tensor`），ORV 代码未使用；保持原状。
3. sigmoid 反向只验证了 fwd/bwd 单算子；完整训练里的多步噪声见 §3.4。
4. 剩余 hidden 残差：attention SDPA ~2.2e-7、RoPE 表 1 ulp；fp16 NS 边界翻转仍是严格对拍主缺口；
   1.5B 多步/AMP/满配置验收待最终测试卡。
