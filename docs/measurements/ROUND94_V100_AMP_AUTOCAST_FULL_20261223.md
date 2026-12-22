# R94 V100 — 全模型 autocast 对拍 + 反向捕获 + fp16 scratch 碰撞修复

> 环境：V100-PCIE-32GB（空闲），torch 2.6.0+cu124（仅作 oracle），ORV 代码 `D:\orv_r58\python`
> （commit 55df5ae + 本轮工作区改动），日期 2026-12-23。
> 范围：**tiny Qwen25 整模型**（随机权重、TIE=False）forward + cross_entropy + backward + AdamW；
> 对比 ORV fp32 / ORV `autocast_policy(dtype="fp16")` / torch fp32 / torch `autocast(cuda, fp16)`。
> **不是 V3 训练；不是全算子 PyT autocast；bf16 未接 CUDA。**

## 0. 本轮改了什么

1. **反向消费前向捕获的 autocast dtype**（`Tensor._matmul_cuda`）：PyTorch 的 autocast 会把某个 op
   的 dtype 决策缓存下来，即使 `.backward()` 在 `with autocast(...)` 块外执行，该 op 的反向仍按
   同一 dtype 计算。旧实现的反向 `bw` 闭包读取的是**运行时**的 `rt.fp16_gemm`——离开 scope 后它
   已恢复 False，所以 R93 的 autocast 只覆盖前向。现在在 forward 时捕获 `_ac_fp16 = (_ac_dt == "fp16")`，
   `bw` 用 `(_ac_fp16 or getattr(rt, "fp16_gemm", False))` 决定 `use16`。
   `rt.fp16_gemm` 旧全局开关语义保持不变（前向/反向读实时值）。
2. **修复隐藏 bug：`_fp16_scratch` 只按元素数做 key**。反向 `dW = g^T @ a` 需要 g16 与 a16 同时存在；
   当 `N == K`（D=512 的 q/k/v/out_proj 是方阵，M×N 与 M×K 元素数相同）时，`_fp16_scratch(a)`
   返回与 g16 **同一块 buffer**，cast 后 g16 被 a 覆盖 → dW 变成 `a^T @ a`。V100 实测：
   q/k_proj 的 dW 从 fp32 的 2.3e-3 爆到 **6.3e2**。改为 `(n, slot)` 双键：
   slot 0 = 前向激活 / 反向 g，slot 1 = 反向 a。修复后 dW 回到 1–2e-3（见 §2）。
   该 bug 在旧的全局 `rt.fp16_gemm=True` 路径也存在（方阵才触发）。
3. 新增 CPU 回归测试 `tests/test_fp16_scratch_slots.py`（stub runtime 检查 (n, slot) 缓存契约，不需 CUDA），
   本地 `test_fp16_scratch_slots.py + test_autocast_sim.py + test_autocast_policy.py + test_qwen_mlp_autocast_cpu.py`
   = **21 passed**。

## 1. 精度对拍（PAR 配置：V=1024,D=512,L=2,NH=8,KV=8,FF=1536,B=2,S=128；seed=0）

同初始权重、同 ids；loss = `F.cross_entropy(logits.reshape(N,V), ids.reshape(-1))`（predict-same-token）。

| 量 | ORV fp32 | ORV autocast fp16 | torch fp32 | torch autocast fp16 |
|---|---:|---:|---:|---:|
| loss | 7.021994591 | 7.021989346 | 7.021995068 | 7.022018433 |

logits max-rel：

| 对比 | rel |
|---|---:|
| ORV fp32 vs torch fp32 | **6.732e-07**（fp32 基线严格对齐） |
| ORV ac vs ORV fp32 | **6.614e-04** |
| torch ac vs torch fp32 | **8.820e-04** |
| ORV ac vs torch ac | 7.359e-04 |

全参数梯度 max-rel（相对该组最大梯度绝对值）：

| 组 | n | ORV fp32 vs torch fp32 | **ORV ac vs ORV fp32** | torch ac vs torch fp32 |
|---|---:|---:|---:|---:|
| attn | 14 | 1.090e-06 | **1.838e-03** | 3.082e-03 |
| mlp | 6 | 5.137e-06 | **4.474e-03** | 8.169e-03 |
| other | 7 | 2.423e-06 | **8.950e-03** | 1.516e-02 |
| all | 27 | 5.137e-06 | **8.950e-03** | 1.516e-02 |

ORV ac 的最大梯度误差来自 `blocks.*.ln2.weight`（8.95e-3）；attn 权重最大 1.84e-3（k_proj）。
**ORV autocast 的误差在所有组上都小于 torch autocast**——因为 ORV 只把 GEMM 操作数舍入到 fp16
（fp32 累加、fp32 输出、其余算子全 fp32，含 attention 的 `_attn_scores` 与 `p @ v`），
torch autocast 还会把 attention/matmul 输出和部分激活真的降为 fp16。

## 2. fp16 scratch 碰撞 bug（修复前/后）

PAR 配置、ORV autocast、反向 `use16` 刚被捕获后（修复前）实测 dW：

| 参数 | fp32 `max|g|` | ac 修复前 `max|g|` | 修复后 `max|g|` | 修复后 rel |
|---|---:|---:|---:|---:|
| blocks.1.attn.q_proj.weight | 2.272e-03 | **6.259e+02** | 2.273e-03 | 1.317e-03 |
| blocks.1.attn.k_proj.weight | 2.292e-03 | **6.259e+02** | 2.291e-03 | 1.292e-03 |
| blocks.0.attn.q_proj.weight | 3.435e-03 | 3.283e+02 | 3.435e-03 | 1.562e-03 |
| blocks.0.attn.k_proj.weight | 3.574e-03 | 3.283e+02 | 3.575e-03 | 1.838e-03 |

根因：`use16` 反向里 `g16 = _fp16_scratch(g)`（[256,512]→131072 元素）与 `a16 = _fp16_scratch(_a)`
（h 也是 [256,512]）同 key → a16 就是 g16，`cast_f32_to_f16_into(_a, a16)` 覆盖 g16。
修复：`_fp16_scratch(src_buf, slot=0)` 以 `(n, slot)` 为 key；反向 a16 用 slot=1。
修复后 grads 全参数 rel ≤ 8.95e-3（见 §1）。三处调用：前向激活 slot 0（默认）、反向 g slot 0、
反向 a slot 1。

## 3. 速度（BIG：V=4096,D=1024,L=4,NH=16,KV=8,DH=64,FF=4096,B=4,S=256 → 1024 token，71.3M 参数）

> ⚠ **修正（R96，见 §10）**：本节数字是在**默认 exact-CE（numpy 主机路径）**下测的 —— cProfile 显示
> `_cross_entropy_cuda_numpy` 前向 ~22ms + 反向 ~52ms ≈ **74ms/步**，主导了 0.0809s。
> 真实训练用 `TG_CE_FAST=1`：重测为 ORV ac **0.0219s** / ORV fp32 **0.0460s**（**2.10×**），
> 比 torch ac 0.0266s 快 1.21×。**本节旧数字仅作 exact-CE 配置记录，结论以 §10 为准。**

warm=1，3 次计时；ORV 用 `rt.sync()`，torch 用 `torch.cuda.synchronize()`；下表 **min of 3**（秒）。

| 路径 | 总 step min | avg | 相对本框架 fp32 |
|---|---:|---:|---:|
| ORV fp32 | 0.1038 | 0.1305（含一次 0.179 离群） | 1.00× |
| **ORV autocast fp16（fwd+bwd 都 fp16 GEMM）** | **0.0809** | **0.0811** | **1.28×** |
| torch fp32 | 0.0546 | 0.0550 | — |
| torch autocast fp16 | 0.0256 | 0.0257 | —（相对 torch fp32 2.13×） |

分段（同 BIG 配置，min of 3；独立一次测量）：

| 路径 | fwd | bwd | opt(AdamW) | 合计 |
|---|---:|---:|---:|---:|
| ORV fp32 | 0.0387 | 0.0647 | 0.0028 | 0.1062 |
| ORV autocast fp16 | 0.0295 | 0.0473 | 0.0028 | 0.0796 |
| torch fp32 | 0.0157 | 0.0281 | 0.0069 | 0.0507 |
| torch autocast fp16 | 0.0072 | 0.0113 | 0.0069 | 0.0254 |

- ORV autocast 在 fwd 1.31×、bwd 1.37× 提速；**1.28× 是当前上限**（不是 torch 的 2.1×）。
  fwd/bwd 的绝对时间仍比 torch ac 慢约 4×（ORV fp32 本身比 torch fp32 慢 ~1.9×），
  非 GEMM 部分（attention 的 `_attn_scores`+softmax+`p@v`、逐元素、Python dispatch）仍占大头。
- **小形状不赚**：PAR 配置（256 token，0.5M 参数）ORV fp32 min 0.01084s → ORV ac 0.0122s
  （更多是固定开销：fp16 影子/scratch；torch 也同向：0.00756→0.00876）。
- 未做：`linear`/`conv` 单独接 policy、3D bmm、注意力 autocast（torch 会把 attention 降 fp16 而
  ORV 保持 fp32 —— 这也是 ORV 精度更好的原因）。
- 相对 torch ac 的差距主要在 ORV 自身非 GEMM 开销（本轮未碰）；不把 1.28× 写成 2×。

## 4. 显存（BIG；ORV 用 `rt.pool_stats().peak_live_bytes`，torch 用 `max_memory_allocated`）

| 路径 | 峰值 | 备注 |
|---|---:|---|
| ORV fp32 | 1,894.5 MB | peak_live |
| ORV autocast fp16 | 2,082.7 MB | **+188.2 MB（+9.9%）** |
| torch fp32 | 1,472.6 MB | max_memory_allocated（device peak 1916.9 MB） |
| torch autocast fp16 | 1,459.0 MB | 略降 −13.6 MB（−0.9%）；device peak 1950.4 MB（+33.5 MB） |

**ORV 的 autocast 目前不省显存，反而多 ~10%**：ORV Tensor 全是 fp32，autocast 只把 GEMM 操作数
舍入到 fp16（用后即弃的 scratch）；峰值里多出的是 fp16 权重影子（71.3M 参数里 ~67M 走 fp16 路径
→ ~134 MB）与 scratch。**“激活低精存储省显存”仍未实现**（现有 `amp_mlp.MLP_FP16` 只覆盖 MLP 块，
且本轮未与 autocast 组合测）。torch autocast 会把激活也存 fp16，所以峰值略降。

## 5. 多步 loss 轨迹（BIG，AdamW lr=1e-3, betas=(0.9,0.95), wd=0；同 seed=1 权重，warm 后 3 行）

| 路径 | step1 | step2 | step3 |
|---|---:|---:|---:|
| ORV fp32 | 7.408941 | 6.396574 | 6.279774 |
| ORV autocast fp16 | 7.409091 | 6.395175 | 6.278650 |
| torch fp32 | 7.408943 | 6.396578 | 6.279772 |
| torch autocast fp16 | 7.408913 | 6.395523 | 6.283449 |

ORV ac 与 ORV fp32 的 loss 相差 ≤5e-3（3 步）；torch ac 与 torch fp32 相差 ≤6e-3。同量级。

## 6. GradScaler 整模型单步（PAR 配置；ORV autocast fwd + 捕获的 fp16 bwd）

`scaler = T.GradScaler(init_scale=...)` → `scaler.scale_loss(loss).backward()` →
`scaler.step(opt, params)` → `scaler.update()`。

| 设置 | loss | ok / skipped / scale | 反缩放后 grad vs fp32 rel_max | grad rel_L2 |
|---|---:|---|---:|---:|
| fp32 对照 | 7.0219946 | — | — | — |
| ac + scaler 65536 | 7.0219893 | True / 0 / 65536 | **1.218e-03** | 9.055e-04 |
| ac + scaler 4096 | 7.0219893 | True / 0 / 4096 | **1.218e-03** | 9.047e-04 |
| ac 无 scaler | 7.0219893 | — | **8.950e-03** | 1.200e-03 |

- 两种 scale 都 step 成功、无 skip；`scaled_grad / scale` 与 fp32 grad 的 rel_max 都是 1.218e-3。
- **loss scaling 确实帮到 fp16 反向**：无 scaler 时小梯度在 fp16 舍入里损失（rel 8.95e-3），
  scaler 后降到 1.22e-3（≈ 与 torch ac 的 1.5e-2 相比更好）。
- 一步后权重差：`|dw|` mean 6.4e-7、max 1.996e-3（= 2×lr；AdamW 首步 ≈ ±lr·sign(g)，梯度近零
  元素发生符号翻转，属预期）；无 scaler 时 mean 3.33e-6、frac(|dw|>1e-9) 32% vs scaler 20%。
- 边界：`GradScaler.unscale_` 走 host 往返（to_numpy 再重建 cuda 梯度）——只做了正确性验证，
  没测它的耗时；`scaler.step` 的 overflow-skip 路径在 CUDA 上未触发（两 scale 都是有限梯度）。

## 7. 结论 / 尚未做（老实边界）

**这轮把 M3 从“CUDA matmul 前向消费 policy”推进到“全模型 forward+backward 走 autocast fp16 GEMM +
GradScaler 可用”，并在 V100 上对拍了精度/速度/显存。**

仍不是“真 AMP 全算子 PyT autocast”：
- autocast 只在 2D×2D `X @ W^T`（lazy-T）且 K,N≥512 的 matmul 上生效；3D bmm、非转置 2D matmul、
  ND matmul、conv、attention（`_attn_scores`/`p@v`）都不消费 policy；`linear` 只在 Qwen25 的
  `x @ W.T` 形态下被间接覆盖。
- **bf16 CUDA 未接**；CPU 的 fp16/bf16 autocast 仍是 numpy host 参考（R87–R92）。
- **无激活 fp16 存储 / 无显存节省**（本轮实测 +9.9%）；`amp_mlp.MLP_FP16` 的 MLP 激活 fp16 路径
  没和 autocast 组合测。
- ~~**速度只有 1.28×**（torch ac 2.13×），ORV 整体仍比 torch fp32 慢 ~1.9×~~ → **作废，见 §10（R96）**：
  `TG_CE_FAST=1` 下 ORV ac **0.0219s** vs ORV fp32 0.0460s（**2.10×**），比 torch ac 0.0266s 快 1.21×；
  ORV fp32 0.0460s vs torch fp32 0.0505s 基本持平。§10 同时给出 fast-CE 下重算的精度表。
- **未接 V3 训练**（V3 主线的 `amp` 仍是 GEMM-cast / MLP_FP16 两条旧路径）。
- 测试用 random 权重、tiny Qwen25；seq ≤256。没有做 V3 满配 / 长上下文 / 真实模型权重。

## 8. 复现（V100 `192.168.0.99`，`D:\orv_r58`）

脚本（本机 `_r52_5090/` → 上传到 `D:\orv_r58\`）：
- `v100_r94_full_autocast.py`（4 模式：orv_fp32/orv_ac/torch_fp32/torch_ac；写 `D:\orv_r58\r94\<mode>.npz`，
  打印 `R94_RESULT`）
- `v100_r94_compare.py`（读 4 个 npz，输出 §1 表）
- `v100_r94_breakdown.py`（§3 分段）
- `v100_r94_scaler_check.py`（§6）
- 原始日志：`_r52_5090/r94_out/*.log`、`compare.txt`、`breakdown.log`、`scaler_check.log`

关键命令：
```
C:\Python311\python.exe -X utf8 -u D:\orv_r58\v100_r94_full_autocast.py orv_ac
C:\Python311\python.exe -X utf8 -u D:\orv_r58\v100_r94_breakdown.py orv_fp32
C:\Python311\python.exe -X utf8 -u D:\orv_r58\v100_r94_scaler_check.py
```

## 9. 追加（R94b）：autocast + MLP_FP16（MLP 激活 fp16 存储）组合

用法（都是既有 API，无新代码）：`cfg["MLP_FP16"]=True` + `amp_mlp.enable(True)` +
`with T.autocast_policy(dtype="fp16"): forward(...)`。MLP 块走 `amp_mlp.mlp`（fp16 激活存储 +
fp32 master），attention/lm_head 等 `x@W.T` 走 autocast fp16 GEMM（attention 仍 fp32）。

| 量（BIG 配置） | ORV fp32 | ORV ac（仅 autocast） | **ORV ac + MLP_FP16** |
|---|---:|---:|---:|
| step min | 0.1038s | 0.0809s | **0.0813s** |
| peak_live | 1894.5 MB | 2082.7 MB | **1873.5 MB** |
| peak_live vs fp32 | — | +188.2 MB (+9.9%) | **−21.0 MB (−1.1%)** |

- 组合把 ac-only 多出的 ~188 MB 全部抵消并略低于 fp32：MLP 激活 fp16 存储的节省 ≈ fp16 权重影子开销。
- 速度与 ac-only 持平（0.0813 vs 0.0809），没有更快（MLP_FP16 路径与 autocast GEMM 速度相当）。
- 精度（PAR 配置，vs ORV fp32）：logits rel **6.555e-04**（ac-only 6.614e-04）；
  全参数梯度 max rel **1.425e-03**（ac-only 8.950e-03）；attn 1.425e-3 / mlp 1.357e-3 / other 1.105e-3。
  梯度比 ac-only 更好 —— `amp_mlp.mlp` 反向内部按 `AMP_GRAD_SCALE=256` 放大再还原（R54），
  正好缓解了 fp16 反向的小梯度下溢；这也印证 §6 GradScaler 的结论。
- 3 步 loss（BIG，seed=1）：7.409071 → 6.395771 → 6.282105（fp32 7.408941→6.396574→6.279774）。

**边界**：组合仍需用户显式 `amp_mlp.enable(True)` + `cfg["MLP_FP16"]=True`（未做成一键 `T.amp()` 模式）；
`amp_mlp` 的内部 256× 缩放与 `T.GradScaler` 的 loss scale 是两套独立机制，未测二者叠加；
MLP_FP16 只覆盖 Qwen25 的 FFN 块，其他模型块不自动获得激活 fp16 存储。

## 10. 修正（R96）：R94 速度数字被默认 exact-CE 路径污染 → `TG_CE_FAST=1` 重测

### 10.1 发现

对 BIG 的 ORV ac step 做 cProfile（`v100_r96_profile.py`；3 步共 0.345s，含 profile 开销）：
- `_cross_entropy_cuda_numpy` cumtime 0.067s/3 = **22ms/步**（前向 numpy 分块 log_softmax）；
- 其 backward `bw`（`__init__.py:4099`）cumtime 0.157s/3 = **52ms/步**（numpy 算 dl 再 H2D）；
- 合计 **~74ms/步**，而整步才 0.081s。GEMM 相关（`_gemm_f16_raw` 等）只有 ~5ms 量级。
- 原因：`_cross_entropy_cuda` 默认走 **exact numpy 路径**（`TG_CE_FAST` 默认关；见 `__init__.py`
  R38 注释 "optional fast CE (default off = exact numpy path)"）。V3 真实训练用 `TG_CE_FAST=1`（R51/R52）。

微基准（`v100_r96_gemm_micro.py`，V100，min of 5，带 sync）：ORV fp16 GEMM 已与 torch half 同速、
ORV fp32 与 torch fp32 同速 → **GEMM 不是瓶颈**：

| (M,K,N) | ORV fp32 | ORV f16nt | 加速 | torch fp32 | torch half | f16 rel |
|---|---:|---:|---:|---:|---:|---:|
| (1024,1024,4096) | 0.898ms | 0.171ms | **5.26×** | 0.901ms | 0.171ms | 2.90e-4 |
| (1024,4096,1024) | 0.818ms | 0.159ms | 5.14× | 0.821ms | 0.164ms | 2.58e-4 |
| (1024,1024,1024) | 0.247ms | 0.063ms | 3.93× | 0.253ms | 0.070ms | 3.33e-4 |
| (1024,1024,512) | 0.135ms | 0.049ms | 2.75× | 0.141ms | 0.057ms | 3.23e-4 |
| (256,512,512) | 0.058ms | 0.043ms | 1.34× | 0.061ms | 0.060ms | 2.99e-4 |
| (1024,256,64) | 0.038ms | 0.026ms | 1.48× | 0.042ms | 0.041ms | 2.85e-4 |

### 10.2 `TG_CE_FAST=1` 重测（同配置同 seed，warm=1，3 步）

| 路径 | BIG step min | avg | 相对 ORV fp32 |
|---|---:|---:|---:|
| ORV fp32 | **0.0460** | 0.0462 | 1.00× |
| **ORV autocast fp16** | **0.0219** | 0.0220 | **2.10×** |
| torch fp32 | 0.0505 | 0.0508 | — |
| torch autocast fp16 | 0.0266 | 0.0267 | —（相对 torch fp32 1.90×） |
| ORV autocast + MLP_FP16 | 0.0219 | 0.0221 | 2.10× |

- **ORV ac 0.0219s 比 torch ac 0.0266s 快 1.21×**；ORV fp32 0.0460s vs torch fp32 0.0505s 基本持平（略快）。
- 分段（`TG_CE_FAST=1`，BIG，min of 3；`v100_r96_cefast_probe.py`）：

| 路径 | fwd | bwd | opt(AdamW) | 合计 |
|---|---:|---:|---:|---:|
| ORV fp32 | 0.0171 | 0.0299 | 0.0027 | 0.0497 |
| ORV ac | 0.0082 | 0.0105 | 0.0027 | 0.0214 |
| torch fp32 | 0.0157 | 0.0281 | 0.0069 | 0.0507 |
| torch ac | 0.0072 | 0.0113 | 0.0069 | 0.0254 |

- PAR 小配置（256 token）：ORV fp32 0.00721 → ac 0.00823；torch fp32 0.00756 → ac 0.00887
  （小形状 ac 仍略慢于 fp32 —— 固定开销，同 torch 方向）。
- 3 步 loss（fast CE）：ORV fp32 7.408962→6.396578→6.279780；ORV ac 7.409259→6.395272→6.278599；
  torch fp32 7.408943→6.396578→6.279772；torch ac 7.408913→6.395523→6.283449；
  ORV ac+MLP_FP16 7.408982→6.395706→6.282565。
- 精度（fast CE 下重算）：ORV fp32 vs torch fp32 logits 6.732e-7 / grad max 5.418e-6；
  **ORV ac vs fp32：logits 6.614e-4、grad max 9.276e-3**（attn 1.760e-3 / mlp 4.474e-3 / other 9.276e-3）；
  torch ac vs torch fp32：logits 8.820e-4、grad max 1.516e-2。
  ORV ac+MLP_FP16：logits 6.555e-4、grad 1.422e-3 / 1.430e-3 / 1.179e-3。
  （loss：orv32 7.021997929 / orv_ac 7.021990299 / torch32 7.021995068 / torch_ac 7.022018433。）
- peak_live 不变：fp32 1894.5MB / ac 2082.7MB / ac+MLP_FP16 1873.5MB。

### 10.3 结论改动

- R94 §3/§7 的 **1.28×**、**"ORV 慢 torch fp32 1.9×"**、**"torch ac 2.13× 更快"** 均作废 → 以本节为准：
  **ORV ac 2.10× vs ORV fp32，且比 torch ac 快 1.21×**（BIG 配置，`TG_CE_FAST=1`）。
- 默认 exact-CE 仍是逐位对 PyT 的路径（本轮不改默认）；做性能对比/实测必须 `TG_CE_FAST=1`。
  若要把默认切到 fast，需要用户决定（它 loss/grad 与 exact 的 rel ~1e-7~4e-7，见 R51）。
- 复现：`v100_r96_profile.py`、`v100_r96_gemm_micro.py`、`v100_r96_cefast_probe.py`、
  `v100_r96_run_cefast.py`；日志 `r94_out/{gemm_micro,profile_ac,*_cefast}.log`。
