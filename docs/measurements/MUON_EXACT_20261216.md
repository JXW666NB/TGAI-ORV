# Muon / fp16 Newton-Schulz 与 PyTorch 逐位对齐（2026-12-16，Round 16）

本轮把上一轮遗留的「生产 fp16 NS/state 6 步漂移」根因全部定位到算子级并修复：
ORV 的 **torch.norm 归约、half matmul（C=fp16 直出）、非连续转置 NS 布局、
动量 Nesterov FMA、参数更新 FMA** 均按 PyTorch 2.6 实际执行语义复刻。
在**相同梯度**下，Muon（fp16/fp32 NS × fp16/fp32 state 四种组合）参数与动量
缓冲已与 PyTorch **逐位相同**；端到端 fp16 多步漂移被定量归因到「前向/反向
1e-7 级梯度差触发 fp16 归一化舍入边界翻转（0.51% 元素）」，同一梯度下无任何
优化器语义差。严格路径（fp32 NS/state）6 步参数 max_rel 1.59e-5。

证据（`docs/measurements/parity_20261216/`，全部 V100 实测）：

| 证据 | 文件 |
|---|---|
| norm 逐位对拍 76/76 | `r16_torch_norm_parity_{raw.txt,summary.json}` |
| NS/Muon 逐位对拍 | `r16_muon_fp16_parity_{raw.txt,summary.json}` |
| 小模型 2 步训练对拍 | `r16_muon_fp16_train_parity_{raw.txt,summary.json}` |
| CSA 生产特性 6 步对拍 | `r16_csa_multistep_prod_parity_{raw.txt,summary.json}` |
| 梯度差 + 同梯度优化器 + fp16 边界敏感性 | `r16_opt_exact_prod_parity_{raw.txt,summary.json}` |
| `muon_parity.py` 回归（含续训） | `r16_muon_parity_{raw.txt,summary.json}` |

## 1. 发现 1：PyTorch 2.6 CUDA `torch.norm` 的精确归约顺序

旧 ORV `sumsq_parallel` 与 `torch.norm` 在部分形状/样本上差 1 fp32 ulp；Muon
归一化 `X / (X.norm()+eps)` 随后转 fp16 时，1 ulp 的范数差会让少量归一化元素在
fp16 舍入边界翻转，从而让 NS 输出差 1–2 fp16 ulp。

逐项还原 `aten/src/ATen/native/cuda/Reduce.cuh::setReduceConfig` +
`ReduceNormKernel.cu`（PyTorch 2.6.0+cu124 wheel 实际行为，经 V100 对照验证）：

1. 仅当 `n >= 128` 走向量化输入路径：`float4` 向量化、每线程 4 个 FMA 累加器
   （`__fmaf_rn`），`block_width = last_pow2(min(n/4, 512))`；
2. `block_x_reduce`：shared 阶段 **降序**（bw/2..32），warp 阶段 **升序**
   （offset 1,2,4,8,16）——注意克隆的 `pytorch-src` 主分支注释写的是降序，
   wheel 实测为升序，40/40 随机样本仅升序与 `torch.norm` 逐位一致；
3. 大输入 `vpt>=256` 时按 `ctas = clamp(num_mp*(max_thr/bw), ceil(vpt/256), ceil(vpt/16))`
   切块；全局归约：每 lane 顺序累加 `partial[lane], partial[lane+bw], ...` 后做
   同一套块归约；
4. 输出 `sqrtf`；`n < 128` 走非向量化分支（ORV 仅保留旧回退，Muon 矩阵均 ≥496）。

实现（`cuda.py`）：
- `_torch_norm_plan(n, num_mp, max_thr)` 纯 Python 计划（CPU 单测
  `tests/test_torch_norm_plan.py`，已与参考实现交叉验证 17 形状 × 4 种设备参数）；
- CUDA 内核 `sumsq_torch_partial` / `sumsq_torch_final`；
- `CudaRuntime.device_props()` 经 driver API 查询 `multiProcessorCount` /
  `maxThreadsPerMultiProcessor`；
- `CudaRuntime.norm_l2_torch_host(buf)` 供 Muon 的 fp32/fp16 NS 归一化使用。

实测（`r16_torch_norm_parity`，V100 80 SM/2048 threads）：
- 19 种形状 × 4 seeds = **76/76 逐位相同**，`max_abs=0.0`（含 1024×1024、
  1664×1024 的 ctas 全局归约，以及 n%4≠0 的 13×13、17×31、33×31、101×41、
  13×1009、31×31 尾部路径）；
- PyTorch NS 中转置非连续视图 `G.T.norm()` vs 连续 `G.norm()`：6 形状 × 20 seeds
  = **120/120 相同**（因此 rows>cols 时 ORV 可用连续原始 `G` 的 norm）。

## 2. 发现 2：half matmul 的 C 输出类型与非连续转置布局

1. PyTorch `gemm_internal_cublas_half_helper` 调 `cublasGemmEx` 时
   **C 直接写 `CUDA_R_16F`**（fp16 输出，fp32 累加），不是 fp32 输出再 cast。
   ORV 旧 `gemm_f16_*_raw` 写 fp32 再转 half；在非连续/转置布局下 cuBLAS
   epilogue 选择不同，结果差 1 ulp。V100 对照：C=fp16 直出时与 PyTorch
   half matmul 逐位一致；且 ORV 全局 `CUBLAS_PEDANTIC_MATH` 下也一致
   （`allow_fp16_reduced_precision_reduction` 的差异只在 C=fp32 路径出现）。
2. `rows > cols` 时 PyTorch NS 中 `X = G.T.float()` 保持**非连续 strides**
   `[1, cols]`（logical `X = S^T`，`S` 即原 `G` 的 row-major 存储），并且
   `X = a*X + B@X` 仍保留该布局；ORV 旧实现先 `transpose2d` 成连续拷贝，
   cuBLAS 走不同布局 → 大转置形状（256×128、1024×256）差 ~1e-3。

实现（`cuda.py` 新增 fp16 输出 GEMM；`_newton_schulz5_gpu_fp16` 重写）：
- `gemm_f16_nt_f16_raw` / `gemm_f16_nn_f16_raw` / `gemm_f16_tn_f16_raw`
  （`cublasGemmEx` 输入/输出均 `CUDA_R_16F`，`CUBLAS_COMPUTE_32F`）；
- rows≤cols：连续 `X` 上 `A=nt(X,X)`、`AA=nn(A,A)`、`BX=nn(B,X)`；
- rows>cols：不做转置拷贝，在存储 `S (R,C)` 上迭代：
  `A=tn(S,S)=S^T S`，`AA=nn(A,A)`，`BX=nt(B,S)=B S^T (C,R)`，
  `S' = a*S + transpose(BX)`（fp16→fp32→转置→fp16 无损）。

实测（`r16_muon_fp16_parity`，8 形状）：

| 形状 | 旧 fp16 NS maxdiff | 新 fp16 NS maxdiff | 新 exact_frac |
|---|---|---|---|
| 32×32, 48×64, 64×128, 128×64, 128×128, 256×128, 1024×256, 1024×1024 | 0（小）/ 1.46e-3（256×128）/ 1.34e-3（1024×256） | **0.0（全部 8 个）** | **1.0** |

fp32 NS（`fast=True`）也改用 `norm_l2_torch_host`；4 个 Part B 小形状逐位 0，
大形状残留 2.2–4.2e-7（fp32 cuBLAS/算法差，见 §6）。

## 3. 发现 3：动量 Nesterov 与参数更新的 FMA 语义

逐位对照发现 PyTorch CUDA 的两个隐藏 FMA：
1. `upd = g.add(buf, alpha=mom)`（fp16 与 fp32 动量**都**如此）：
   实际为 `fmaf(mom, buf, g)`；ORV 旧实现分开 `mul+add`，差 1 ulp。已在
   `muon_momentum_f16` 与 `muon_momentum_pyt` 的 Nesterov 分支改
   `__fmaf_rn(mom, b, g)`；缓冲更新仍保持 half/fp32 分离舍入（与 PyTorch
   `buf.mul_(mom).add_(...)` 逐位一致，实测 buffer maxdiff=0）。
2. `p.add_(o, alpha=-lr*scale)`：CUDA add 内核为 FMA；旧 `ewise_sub_scale`
   `p - (scale*o)` 分开舍入，差 1 fp32 ulp。新增 `ewise_add_scale`
   (`p = __fmaf_rn(scale, o, p)`) 与 `add_scale_`，Muon step 改用
   `add_scale_(p, o, -lr*scale)`。旧 `sub_scale_` / `muon_momentum` 保持不动
   （不破坏其它优化器语义）。

实测（`r16_muon_fp16_parity` Part C，4 形状 × 2 步，lr=0.042 momentum=.95
nesterov wd=.1 match_rms_adamw；A 的 LR warmup 27,674 点仍 0 mismatch）：

| 组合 | 旧 param maxdiff | 新 param maxdiff | 新 param eq_frac | buffer maxdiff |
|---|---|---|---|---|
| ns_fp16 / state_fp16 | 1.39e-4 | **0.0** | **1.0** | 0.0 |
| ns_fp16 / state_fp32 | 2.09e-4 | **0.0** | **1.0** | 0.0 |
| ns_fp32 / state_fp16 | 4.5e-8 | **0.0** | **1.0** | 0.0 |
| ns_fp32 / state_fp32 | 4.5e-8 | **0.0** | **1.0** | 0.0 |

## 4. 端到端多步：严格路径与 fp16 路径

### 4.1 小模型 2 步训练（`r16_muon_fp16_train_parity`）

| | 旧 step1 loss_rel / gnorm_rel | 新 step1 loss_rel / gnorm_rel | 新 weights max_abs / max_rel | 新 muon_state |
|---|---|---|---|---|
| A fp16 NS/state | 2.22e-5 / 7.60e-6 | **7.48e-6 / 3.74e-5** | 8.57e-4 / 9.33e-3 | 1.05e-4 |
| B fp32 NS/state | 1.60e-7 / 1.15e-7 | **9.09e-8 / 1.15e-7** | 1.69e-6 / 1.80e-5 | 1.33e-7 |

### 4.2 CSA 生产特性小模型 6 步（`r16_csa_multistep_prod_parity`）

模型：d128/L4（3 CSA+1 global）/E2/MQA/hetero RoPE/partial/SWA32/attn_res/
tie/quantile/post_norm/aux+z + 混合 Muon/AdamW + PyT cosine LR warmup；
seq64 B2 6 步真实 seg。

| 路径 | 旧（Round 14） | 新（Round 16） |
|---|---|---|
| A fp16 step0 loss_rel / gnorm_rel | 1.71e-7 / 2.25e-8 | 1.71e-7 / 2.25e-8 |
| A fp16 step5 loss_rel / gnorm_rel | 6.43e-5* / 1.03e-2* | **7.94e-6 / 2.60e-3** |
| A fp16 weights max_abs / max_rel | 2.33e-2（rel）* | **2.71e-3 / 2.56e-2** |
| B fp32 step5 loss_rel / gnorm_rel | 1.6e-7 / 8.6e-6 | **4.38e-8 / 2.02e-7** |
| B fp32 weights max_abs / max_rel | 2.43e-5（rel） | **1.61e-6 / 1.59e-5** |
| B fp32 muon_state max_abs | — | 1.32e-6 |

（*旧 A 数值来自 Round 14 文档；旧 A 为旧 NS/Muon 实现。B 严格路径本轮
因 norm/FMA 对齐进一步下降。）

### 4.3 归因：梯度差 + fp16 边界敏感性 + 同梯度优化器（`r16_opt_exact_prod_parity`）

同一生产特性小模型、同初始化/数据：先算 ORV 与 PyTorch 的 step0 梯度，再用
**同一份 ORV 裁剪后梯度**分别驱动 ORV / PyTorch 优化器 step 一次：

- 前向/反向：loss_rel **1.71e-7**、gnorm_rel **2.25e-8**；
  逐张量梯度差 `max_abs=3.28e-7`、`mean_eq_frac=0.025`、最差相对 6.5e-4；
- fp16 NS 边界敏感性（59 个 Muon 矩阵，1,338,368 元素）：
  用 ORV/PyT 各自梯度做「norm→fp32 除→fp16」后，**6,825 个元素（0.51%）**
  在 fp16 舍入边界翻转；NS 输出 `max_abs=3.42e-3`、`max_rel=9.82e-3`；
  最差张量 e.g. `layers.1.ffn.shared_experts.w1.weight` 188/32768 翻转，
  `ns_max_abs=9.77e-4`；
- **同梯度优化器**（step 一次，106 参数，59 Muon + 47 AdamW）：

| 组合 | Muon params | Muon buffers | AdamW params |
|---|---|---|---|
| ns_fp16/state_fp16 | **max_abs 0.0, eq 1.0** | **0.0, eq 1.0** | max_abs 5.96e-8（1 fp32 ulp），mean eq 0.950 |
| ns_fp32/state_fp32 | max_abs 2.98e-8，eq 0.413 | **0.0, eq 1.0** | max_abs 5.96e-8，mean eq 0.950 |

结论（可复现、非「混沌放大」）：
1. **fp16 NS/state 优化器本身与 PyTorch 语义完全一致**：同梯度下 Muon 参数与
   动量缓冲逐位相同（0.0）。
2. A(fp16) 多步漂移的唯一来源是前向/反向 1e-7 级梯度差触发 fp16 归一化/舍入
   的**离散边界翻转**（step0 约 0.5% 元素，单个翻转造成 ~1e-3 输出差，再经
   后续 step 传播）；这是 fp16 量化的不连续性质，不是优化器公式/归约差。
3. 严格路径（fp32 NS/state）没有该离散翻转，6 步参数 max_rel 1.59e-5、
   loss_rel ≤1.6e-7，属机器精度量级（残差来源：前向/反向 1e-7 梯度差 +
   cuBLAS fp32 算法差 + AdamW 1 ulp）。
4. 若要求 **1e-7 级严格验收**：用 `ns_dtype=fp32, state_dtype=fp32`（当前
   `--ns-dtype fp32`）；若生产用 fp16 NS，则需接受 fp16 边界翻转带来的
   1e-3 级单步输出差（或未来把前向/反向也做到逐位一致）。

## 5. 回归 / 续训 / 测试

- `muon_parity.py`（`r16_muon_parity`，rc=0）：路由/2 步训练/state/续训全部
  通过；续训 `muon_fp16` loss_abs 全 0、param_max_abs **0.0**；
  `muon_fp32` param_max_abs 4.75e-8（与基线相同，非回归）；
  `adafactor` 0.0；opt_parity weights max_abs/ref 9.22e-5（embed，前向/反向差）。
- 本地 CPU 选测 17 文件 **122 passed** + 新增 `tests/test_torch_norm_plan.py`
  （2 项）→ 共 **124 passed**。
- 备份：`lab/backups/r16_20261216/{cuda.py,__init__.py}.before_r16.bak`。

## 6. 限制

1. 前向/反向仍非逐位：ORV vs PyT 梯度 step0 max_abs 3.3e-7（loss_rel 1.7e-7）；
   来源包括 RoPE 表 1 ulp（numpy vs torch trig）、attention/softmax/归约等；
   本轮未逐算子清零，因此 fp16 NS 多步仍受上述边界翻转影响。
2. fp32 NS（`fast=True`）对 (128,128)/(256,128)/(1024,256)/(1024,1024) 仍
   残留 2.2–4.2e-7（cuBLAS fp32 算法/布局差；小形状逐位 0），使同梯度 fp32 NS
   参数有 ≤2.98e-8 差。
3. AdamW 未逐位对齐：与 PyTorch foreach AdamW 的 `lerp`、`sqrt(v)/sqrt(bc2)`、
   `addcdiv` 舍入顺序差 ≤1 fp32 ulp（5.96e-8，mean eq 0.95）。
4. `norm_l2_torch_host` 对 `n<128` 回退旧归约（未复刻 PyTorch 非向量化分支）；
   Muon 矩阵均 ≥496，生产不受影响。本实现按 V100 + torch 2.6.0+cu124 验证；
   其它 GPU/版本需重跑 `torch_norm_parity.py`。
5. **1.5B 生产配置多步对拍与满负载多步 benchmark 仍被 V100 主机 WHEA MCE
   重启风险阻塞**（硬件排查前不跑满负载/不启动训练）；本轮的逐位结论来自
   小模型全特性与独立算子/优化器对拍。

## 7. 复现

```powershell
# V100 overlay: D:\orv_work\orv_1036\python （同步 python/tgai_go/train/{cuda.py,__init__.py}）
$env:PYTHONPATH = "D:\orv_work\orv_1036\python"
$env:PYT_DIR = "D:\TGAI-V3-1.5B\03_src"
python lab\rent\parity_remote\torch_norm_parity.py        # 76/76
python lab\rent\parity_remote\muon_fp16_parity.py         # NS 8/8 + Muon 4 组合逐位
python lab\rent\parity_remote\muon_fp16_train_parity.py   # 2 步训练
python lab\rent\parity_remote\csa_multistep_prod_parity.py# 6 步 CSA 生产特性
python lab\rent\parity_remote\opt_exact_prod_parity.py    # 梯度差/边界翻转/同梯度优化器
python lab\rent\parity_remote\muon_parity.py              # 回归+续训
```
