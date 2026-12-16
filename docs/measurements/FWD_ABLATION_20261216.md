# d=1024 前向残差模块消融与 attention softmax 探针（2026-12-16，Round 21）

Round 20 之后，RMSNorm、fp32 GEMM、SiTU-GLU 前向均已逐位对齐；d=1024 的
前向残差（~1.5e-6）仍未消除。本轮做两项定位：

## 1. 模块消融（config B：d1024/L4/E2/v1024/seq128，forward-only）

脚本 `lab/rent/parity_remote/fwd_ablation_probe.py`，证据
`r21_fwd_ablation_{raw.txt,summary.json}`：

| 变体 | loss_rel | qk_max_rel |
|---|---|---|
| B_base（全特性） | 1.525e-6 | 1.116e-6 |
| B_no_attnres（关闭 AttnRes） | 1.381e-6 | 9.35e-7 |
| B_no_hetero（关闭 hetero RoPE，θ=10000/全旋转） | 2.290e-6 | 8.97e-7 |

结论：关闭 AttnRes 残差仅降 9%；关闭 hetero 反而升到 2.29e-6。
⇒ **AttnRes 与 hetero RoPE 不是 d=1024 残差主因**。

（注：`no_qknorm` 变体未跑通——ORV `v3_csa.weights_from_torch_state_dict`
在 qk_norm=False 时仍去取 `q_norm.weight`，是 mapping 层的一个通用性缺口；
生产 `save_v3_1_5b` 的 `attn_qk_norm=True`，不影响生产，但后续可修。）

## 2. attention softmax 对拍

脚本 `attn_softmax_parity.py`，证据 `r21_attn_softmax_parity_*`：
ORV `rt.attn_mask_softmax_(causal=False)` vs PyTorch `torch.softmax(s,-1)`：

| 形状 | max_abs | max_rel | eq_frac |
|---|---|---|---|
| 2048×128 | 2.98e-8 | 1.04e-7 | 0.560 |
| 16384×128 | 2.98e-8 | 6.97e-8 | 0.546 |
| 128×128 | 2.24e-8 | 8.72e-8 | 0.535 |
| 2048×32 | 1.49e-8 | 2.35e-8 | 0.750 |

⇒ ORV attention softmax 与 PyTorch softmax 存在 **1 ulp 级归约差**（仅 53–75%
元素逐位相同）。同时 PyTorch 注意力走 `scaled_dot_product_attention`（V100 上
可能为 mem-efficient/math 后端），其内部归约也未必等于独立 `torch.softmax`。
结合已排除项，剩余 d=1024 前向残差最可能来自：
1. **attention 路径**（softmax/SDPA 归约 + RoPE 表 1 ulp：PyTorch CPU SLEEF trig
   与 numpy cosf 只有 ~88% 逐位相同）；
2. 16 层累积与 CE 归约的二次放大。

## 3. 下一步

- 直接对拍 `attention` 模块输出（ORV `attention_orv` vs PyTorch
  `GlobalAttention`/SDPA），确认残差是否集中在 attention；
- 若确认，再决定：对齐注意力的 softmax/SDPA 归约（PyTorch SDPA 后端相关，成本较高），
  或把 RoPE 表改用与 PyTorch CPU SLEEF 等价实现（需逐位复刻 SLEEF trig）；
- 同步补齐 RMSNorm / SiTU-GLU **反向**对拍；
- 以上属于把 1.5B 前向从 1.6e-6 继续压到 1e-7 的工作；1.5B backward/多步与
  生产 AMP/sorted/ce_chunk 仍待后续轮次与硬件条件。

