# RMSNorm 前向逐位对齐 PyTorch；1.5B 前向残差定位与 amp16 非确定性（2026-12-16，Round 19）

本轮完成了三件事：
1. **RMSNorm 前向**按 PyTorch 2.6 wheel 的实际 `x.pow(2).mean(-1)` 归约逐位复刻，
   生产维度（d=1024 rows=128、d=64 rows=2048、d=128 rows=128）**逐位相同**；
2. 用配置缩放探针 + 算子探针定位 1.5B 前向残差：**fp32 GEMM 逐位相同，
   d=1024 残差不是 RMSNorm/GEMM/大词表/E16 单独造成**（仍需继续定位）；
3. **发现 PyTorch 生产 `amp=fp16` 前向本身非确定性**（同模型/同数据/同进程
   连续 3 次 loss_ce 11.81207 / 11.80432 / 11.81717，差异 ~1.1e-3 相对）。

证据（`docs/measurements/parity_20261216/`）：
- `r19_rmsnorm_parity_{raw.txt,summary.json}`（17 组 rows×d）；
- `r19_fwd_residual_probe_{raw.txt,summary.json}`（d/vocab/E 缩放探针，修复后）；
- `r19_parity_15b_fwd_{raw.txt,summary.json}`（1.5B 前向复测）；
- `r19_amp16_nondet_summary.json`（PyT amp16 重复前向）；
- `r19_csa_multistep_prod_parity_{raw.txt,summary.json}`（RMSNorm 修改后回归）；
- 脚本：`rmsnorm_parity.py`、`fp32_gemm_probe.py`、`fwd_residual_probe.py`。

## 1. PyTorch 2.6 RMSNorm 归约的实际行为

PyTorch 参考（`model_v3.py::RMSNorm.forward`）= `x * torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+eps) * w`，
即先做**独立 `pow` 内核**得到舍入后的 `q=x*x`，再做 `mean` 归约（`MeanOps`：纯 add，
**不是 FMA**），最后 `sum * (1/d)`。V100 wheel 2.6 实测（与 clone 源码有两处不同）：

1. **block_width 依赖 rows**：`set_block_dimension(dim0, dim1=rows)`：
   `bw0=min(last_pow2(dim0),32)`，`bh=min(last_pow2(rows),512//bw0)`，
   `bw=min(last_pow2(dim0),512//bh)`。因此 rows=128,d=1024 → **bw=32**（32 线程/行，
   每线程 4 个累加器跨 8 个 float4）；rows=1,d=1024 → bw=256；rows=8 → bw=64。
2. **向量化阈值**：V100 wheel 对 `d>128` 走 float4 向量化；**`d=128` 走非向量化**
   （scalar 归约）。clone `Reduce.cuh` 写 `dim0 >= 128`，与 wheel 行为差 1。
3. **warp 归约升序**（off=1,2,4,8,16），shared 归约降序（bw/2..32）；
   `d=64/32/16` 非向量化 + 升序与实测逐位一致。
4. 对齐尾部：`d%4 != 0` 时 PyTorch 有对齐 head shift + tail；ORV 实现 tail，
   但**未实现行首非 16 字节对齐的 head shift** → d=129/255 仍有 1 ulp 残差
   （生产 d=64/1024/128 均为对齐且 d%4=0，不受影响）。

实现（`cuda.py`）：新增 `_torch_rmsnorm_plan(rows,d)`；新 `rmsnorm_fwd` 内核
（float4 + 4 累加器，纯 add，shared 降序 + warp 升序，`sum*(1/d)`，`rsqrtf`，
`(x*inv)*w`）；旧内核保留为 `rmsnorm_fwd_legacy`（d>8192 回退）。
CPU 单测 `tests/test_torch_rmsnorm_plan.py`。

### 实测（`r19_rmsnorm_parity`，V100）

生产形状全部 `max_abs=0.0, eq=1.0`：
`128x1024`（ln1/ln2/post_norm/final_norm）、`2048x64`（QK-Norm）、`128x64`、
`128x128`；另 `8x128`、`1x128`、`128x256`、`128x512`、`64x1664`、`128x32`、
`128x16`、`100x100`、`1x1024`、`8x1024`、`128x132` 也全部逐位相同。
仅 `128x129`、`128x255`（行首非对齐）残留 1 ulp（见上）。

## 2. 1.5B 前向残差定位

### 2.1 配置缩放探针（修复后，`r19_fwd_residual_probe`）

| 配置 | loss_rel | qk_max_rel |
|---|---|---|
| A d128/L4/E2/v1024 | **2.62e-8**（修复前 9.5e-8） | 4.46e-7 |
| B d1024/L4/E2/v1024 | **1.59e-6**（修复前 1.52e-6） | 9.99e-7 |
| C d128/L4/E2/v96000 | **1.60e-7**（修复前 2.43e-7） | 4.41e-7 |
| D d128/L4/E16/v1024 | 1.71e-7 | 2.76e-7 |
| E d1024/L4/E16/v1024 | **2.07e-6**（修复前 1.94e-6） | 8.80e-7 |

结论：
- **d=1024 是主因**：d128→d1024 令 loss_rel 从 2.6e-8 升到 1.6e-6（~60×）；
  大词表（96000）仅到 1.6e-7、E16 仅到 1.7e-7，均非主因。
- **fp32 GEMM 已被排除**：`fp32_gemm_probe` 在 d=1024 的 7 个形状
  （含 128×1024×1024、×1664、×96000、注意力 2048×64×128 等）`gemm_nt` 与
  PyTorch **全部 max_abs=0.0/eq=1.0**。
- RMSNorm 修复使 A/C 明显改善，但 **B/E 的 d=1024 残差几乎不变** ⇒ 主导源不在
  RMSNorm/GEMM/词表/E 数。剩余候选：attention（softmax、RoPE 表 1 ulp、QK-Norm
  后的缩放/掩码）、MoE（SiTU-GLU 激活/路由顺序/合并分派）、attn_res、CE 归约
  与 16 层累积；需下一步逐子模块对拍定位。

### 2.2 1.5B 前向复测（`r19_parity_15b_fwd`）

ORV fp32 loss_ce/total 与 Round 18 **完全相同**（11.8057222366333 / 11.8335008621），
ORV vs PyT fp32 仍 `loss_total_rel=1.616e-6`、QKmax rel 1.417e-6；
说明 RMSNorm 修复在 1.5B 总 loss 上未产生可观测变化（该残差由上述其他源主导）。

## 3. 重要发现：PyTorch `amp=fp16` 前向非确定性

`r19_amp16_nondet`：1.5B 同一模型（seed 1234）、同一 batch（B1 seq128），
同进程重复前向：

| 重复 | PyT fp32 loss_ce / aux | PyT amp16（autocast）loss_ce / aux |
|---|---|---|
| #1 | 11.805703163 / 0.027778571 | **11.812068939** / 0.027789371 |
| #2 | 11.805703163 / 0.027778571 | **11.804318428** / 0.027799971 |
| #3 | — | **11.817174911** / 0.027795158 |

- fp32 两次**逐位相同**；amp16 三次 `loss_ce` 极差 **1.286e-2（相对 ~1.09e-3）**；
  aux 也有 1e-5 级波动。
- 这解释了 Round 18/19 两次 `pyt_amp16` 结果不同（11.803395 vs 11.815884），
  也说明 **PyTorch 生产 `amp=fp16` 本身并非逐位可复现**（候选原因：fp16 归约/原子
  累加或近 tie 的 MoE 路由翻转；未进一步定位）。
- 影响：以「ORV 与 PyTorch amp fp16 逐位对齐」作为验收标准在数学上不可行
  （PyTorch 自己都不可复现）；若要严格对拍，必须:
  ① 用 PyT fp32 路径 + fp16 NS/state 优化器（已逐位对齐），或
  ② 对 amp16 固定确定性算法/torch.use_deterministic_algorithms + 固定路由后比较，
     并接受 fp16 运算本身的近似性（loss 差异 ~1e-3 量级，而非 1e-7）。

## 4. RMSNorm 修改后的回归（`r19_csa_multistep_prod_parity`，6 步）

| 路径 | 修改前（Round 16） | 修改后（Round 19） |
|---|---|---|
| A fp16 step0 loss_rel | 1.71e-7 | 2.40e-7 |
| A fp16 step5 loss_rel / gnorm_rel | 7.94e-6 / 2.60e-3 | 2.79e-5 / 4.94e-3 |
| A fp16 weights max_abs / max_rel | 2.71e-3 / 2.56e-2 | 2.29e-3 / 2.17e-2 |
| B fp32 step5 loss_rel / gnorm_rel | 4.38e-8 / 2.02e-7 | 2.65e-8 / 5.72e-7 |
| B fp32 weights max_abs / max_rel | 1.61e-6 / 1.59e-5 | 2.55e-6 / 2.43e-5 |

说明：RMSNorm 逐算子已对齐，但小模型总 loss/参数残差并未单调下降（A step0 2.4e-7、
B 参数 2.43e-5）；其余前向/反向算子差异仍在，且 **RMSNorm 反向尚未对齐**
（仍走旧 `rmsnorm_bwd` 公式/归约），下一步需对齐反向并继续定位 d=1024 主残差。

## 5. 限制

- RMSNorm 只对齐了**前向**；反向 `rmsnorm_bwd` 公式/归约未对齐，训练梯度仍受影响。
- `rows` 极小时/`d` 非 4 倍数行首非对齐的 head-shift 未实现（d=129/255 残差）。
- 1.5B 仍为 forward-only、B1 seq128；无 backward/优化器/多步；满负载 MCE 风险未解。
- PyT amp16 非确定性来源未定位；生产 `amp=fp16` 的等价性需要新的验收定义。

