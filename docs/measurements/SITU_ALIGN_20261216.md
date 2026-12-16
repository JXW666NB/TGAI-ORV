# SiTU-GLU 前向逐位对齐 PyTorch；d=1024 残差剩余源收敛（2026-12-16，Round 20）

## 1. 发现与修复

PyTorch `SiTUGLUFFN.forward`（`model_v3.py:383-388`）：

```python
gate = (b1 * torch.tanh(g / b1)) * torch.sigmoid(g)
up   = b2 * torch.tanh(u / b2)
```

V100 实测两个隐藏语义：
1. **`g / b`（scalar）走 `g * (1/b)`**：`x / 25.0` 与 `x * float32(1/25)` **逐位相同**
   （`div_vs_mul_b25.0 eq=1.0`）；ORV 旧内核用真除法 `gv / b2`，差 1 ulp。
2. **`torch.sigmoid(x)` == `1/(1+torch.exp(-x))` 逐位相同**（eq=1.0），
   而 `0.5*(1+tanh(x/2))` 只有 43.8% 相同；ORV 旧实现用精确 exp 形式但除法/乘法
   未按 PyTorch 分步 rn。

修复（`cuda.py::situ_glu_fwd`，并同步反向公式的运算顺序）：
`tanhf(__fmul_rn(g, 1.0f/b1))`、`s = __fdiv_rn(1, __fadd_rn(1, expf(-g)))`、
`up = __fmul_rn(b2, tanhf(__fmul_rn(u, 1.0f/b2)))`、
`gate = __fmul_rn(__fmul_rn(b1,t1), s)`、`out = __fmul_rn(gate, up)`。

### 实测（`r20_situ_parity`，5 个形状含 d=1024/d_ff=1664）

| 形状 | 修复前 max_abs / eq | 修复后 max_abs / eq |
|---|---|---|
| 128×1024×1664 | 4.77e-7 / 0.282 | **0.0 / 1.0** |
| 1×1024×1664 | 2.38e-7 / 0.301 | **0.0 / 1.0** |
| 128×128×256 | 1.49e-8 / 0.351 | **0.0 / 1.0** |
| 2048×64×256 | 1.12e-8 / 0.345 | **0.0 / 1.0** |
| 64×1024×1664 | — | **0.0 / 1.0** |

SiTU-GLU **前向已逐位对齐**；反向未单独做梯度对拍（公式项顺序已同步，但 PyTorch
autograd 的分步组合可能仍差 1–2 ulp，待后续验证）。

## 2. d=1024 前向残差收敛情况

修复后 `r20_fwd_residual_probe`（v3 全特性小模型，forward-only）：

| 配置 | loss_rel | qk_max_rel |
|---|---|---|
| A d128/L4/E2/v1024 | **2.62e-8** | 3.57e-7 |
| B d1024/L4/E2/v1024 | **1.457e-6**（Round 19 1.59e-6） | 9.40e-7 |
| C d128/L4/E2/v96000 | 1.60e-7 | 4.41e-7 |
| D d128/L4/E16/v1024 | 1.71e-7 | 3.69e-7 |
| E d1024/L4/E16/v1024 | **1.937e-6**（Round 19 2.07e-6） | 7.70e-7 |

同时 `r20_fp32_gemm_probe`：d=1024 的 7 个 GEMM 形状全部 `max_abs=0.0/eq=1.0`；
RMSNorm（128×1024）`max_abs=0.0/eq=1.0`。

结论：**RMSNorm、fp32 GEMM、SiTU-GLU 前向均已逐位对齐**，但 B/E 的 d=1024
残差仍 ~1.46e-6/1.94e-6（仅小幅下降），大词表/专家数仍非主因。剩余候选收敛到：
**attention（softmax 归约、RoPE 表 1 ulp、mask/scale）、attn_res、CE 归约、
16 层累积**。RoPE 表注入探针未见可观测变化（PyTorch CPU 表用 SLEEF/向量 trig，
与 numpy/CUDA cosf 均差 1 ulp；需进一步确认注入是否生效或影响是否被掩盖）。

## 3. 1.5B 生产配置前向复测（`r20_parity_15b_fwd`）

- PyT fp32：loss_ce 11.805703163 / aux 0.027778573334；
- ORV fp32：loss_ce 11.805722237 / total 11.833500862 / **aux 0.027778573334
  （与 PyT 逐位相同）**；
- ORV vs PyT fp32：loss_ce_rel **1.6156e-6**、loss_total_rel **1.6162e-6**、
  qk_max_rel 1.531e-6；与 Round 19 基本一致（SiTU 修复在 1.5B 总 loss 上未见
  可观测变化，残差仍由上述其他源主导）。

## 4. 回归（`r20_csa_multistep_prod_parity`，6 步）

| 路径 | Round 19 | Round 20 |
|---|---|---|
| A fp16 step0 loss_rel / gnorm_rel | 2.40e-7 / 2.25e-8 | **1.02e-7 / 4.33e-8** |
| A fp16 step5 loss_rel / gnorm_rel | 2.79e-5 / 4.94e-3 | 1.12e-4 / 7.03e-4 |
| A fp16 weights max_abs / max_rel | 2.29e-3 / 2.17e-2 | 2.43e-3 / 2.54e-2 |
| B fp32 step0 loss_rel / gnorm_rel | 2.40e-7 / 2.25e-8 | **1.02e-7 / 4.33e-8** |
| B fp32 step5 loss_rel / gnorm_rel | 2.65e-8 / 5.72e-7 | 1.14e-7 / 1.97e-6 |
| B fp32 weights max_abs / max_rel | 2.55e-6 / 2.43e-5 | 2.29e-6 / 2.18e-5 |

step0 前向差改善约 2.4×；多步 fp16 仍受边界翻转/反向未对齐影响（A step5 波动），
B 参数 max_rel 略改善；无功能回归。

## 5. 限制

- SiTU-GLU 仅验证前向；反向未做梯度逐位对拍。
- d=1024 前向残差 ~1.5e-6 尚未消除；attn/softmax/RoPE/attn_res/CE 待逐项排查。
- 1.5B 仍 forward-only B1 seq128；无 backward/优化器/多步；满负载 MCE 风险未解。
- 本地选测 125 passed；本轮无新增 CPU 测试（CUDA 内核由 V100 对拍证据覆盖）。

