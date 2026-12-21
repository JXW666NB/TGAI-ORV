# PyTorch 生产配方 vs ORV：实际差距审计（2026-12-16，Round 17）

> **Round 37 状态更新（2026-12-21）**：本文件是 Round17 快照；下列差距已在后续轮次闭合——
> - `moe_impl=sorted`：ORV merged top-k 结构对应 sorted；`_pad_to_multiple(8)` 补齐见
>   `MOE_SORTED_PAD8_ROUND31_20261221.md`（loss 逐位、ffn grads ~2.8e-8）；
> - `ce_chunk=512`：CE 动态 `nll_loss_threads` + `reduction='sum'`、per-chunk sum 语义见
>   `CE_DYNAMIC_THREADS_CHUNK512_ROUND36_20261221.md`（1.5B seq1024 2-step: total rel 8.1e-8/8.3e-8、
>   gnorm rel 9.5e-7/1.02e-7）；
> - `grad_ckpt=1`：`GRAD_CKPT_AUX_ROUND34_20261221.md`（aux/z-loss 上游梯度丢失修复：
>   max_abs 2.79e-4→1.23e-7）、`PARITY_15B_MULTISTEP_CKPT_ROUND35_20261221.md`；
> - AdamW 1-ulp：`ADAMW_EXACT_ROUND33_20261221.md`（p/m/v 3 步逐位 1.0）；
> - 1.5B 多步：`PARITY_15B_MULTISTEP_ROUND32_20261221.md` + R33/R35/R36；
> - **仍开放**：生产 `amp=fp16` autocast+GradScaler 等价（PyT amp16 自身 run-to-run 不确定，
>   见 Round19）；满 B4×48 最终验收；ORV chunked CE numpy 路径较慢（R36 §4）。
> 汇总见 `ACCEPTANCE_MATRIX_20261221.md`。

本文件审计「训练 TGAI V3 1.5B（`save_v3_1_5b`）与 PyTorch 生产配方等效」的
**真实生产设置**，并量化当前 ORV 与生产配方的剩余差距。此前 Round 4–16 的
ORV↔PyT 对拍默认是 `moe_impl=mask`、`ce_chunk=0`、**fp32 激活**（仅优化器 fp16 NS/
state 或严格 fp32）；生产日志实际使用 **amp=fp16（autocast+GradScaler）**、
**moe_impl=sorted**、**ce_chunk=512**、**NS=fp16 state=fp16**、grad_ckpt=1。

证据（`docs/measurements/parity_20261216/`）：
- `r17_prod_log_settings.txt`：生产日志 `04_runs/_v3_main_20261018/_train.log` 设置行；
- `r17_prod_recipe_audit_{raw.txt,summary.json}`：小模型 CSA 全特性 2 步审计；
- `r17_moe_ce_probe_{raw.txt,summary.json}`：PyT sorted/mask、ce_chunk 的
  前向/梯度/1 步 fp32 更新差异（避免 fp16 NS 放大，直接看数学差）；
- 脚本：`lab/rent/parity_remote/prod_recipe_audit.py`、`moe_ce_probe.py`。

## 1. 生产日志实际设置

```
preset=save_v3_1_5b；设备 Tesla V100-PCIE-32GB；精度: fp16（用 fp16+scaler）
Muon: 908 张量 / 1428.29M 参数 (lr=0.042, match_rms_adamw, NS=fp16, state=fp16)
AdamW: 182 张量 / 98.43M 参数 (lr=0.00052)
序列长度 1024；batch 4×48 = 192 序列 = 196608 token/优化器步；真累积 48 次 backward
QK 遥测: 每 4 步；NS 步数 5
其它开关: grad_ckpt=1  ce_chunk=512  moe_impl=sorted  amp=fp16  timing=0
```

对照 ORV：

| 生产项 | ORV 现状 | 结论 |
|---|---|---|
| `amp=fp16`：`torch.amp.autocast('cuda', float16)` + `GradScaler` + fp32 master weights | 只有 `--amp off/gemm/mlp/both/tf32`：**保守 GEMM/MLP fp16，激活与梯度 fp32**；`GradScaler` 仅迁移兼容 shim（`amp_api.py` 自述不是 autocast） | **缺口（最大）**；见 §2C/§2E |
| `NS=fp16 state=fp16` | Round 16 后与 PyT 逐位一致（同梯度、同输入）；bench 脚本旧版用 `--ns-dtype fp32` | 已补齐数值；`bench_v3_15b.py` 已改 fp16/state fp16 |
| `moe_impl=sorted` | ORV 仅 mask 语义，无 `sorted` 开关；PyT sorted 与 mask 前向相同但反向梯度不同 | **缺口**；见 §2A |
| `ce_chunk=512` | ORV 支持 `--ce-chunk` | 已有；但 PyT chunk 改变 loss/梯度舍入；见 §2B；生产 512 需严格对拍 |
| `grad_ckpt=1` | ORV 支持 `--grad-ckpt`（注释称梯度逐位等价） | 已有；未在小模型 parity 显式开启对拍 |
| batch 4×48、seq1024 | ORV 支持 `--batch 4 --accum 48`；满负载受 V100 MCE 阻塞 | 待硬件排查后实测 |

## 2. 小模型审计（d128/L4/3CSA+1global/E2/MQA/hetero/SWA/attn_res/tie/
quantile/aux+z；seq64 B2；2 步；生产优化器 NS=fp16/state=fp16；LR=cosine 2 步）

### A) `moe_impl=sorted` vs `mask`（PyT，均 fp32 激活）

- 前向：step0 loss `6.945005174027756`、gnorm `5.384068965911865` 二者**逐位相同**；
- 反向梯度（`moe_ce_probe`，fp32 NS/state 下直接比较）：**不同**
  `max_abs=1.32e-7`、`max_rel=1.41e-5`、`mean_eq_frac=0.09`（100 个有梯度张量）；
  1 步 fp32 更新后权重 `max_abs=7.45e-7`、`max_rel=8.39e-6`；
- 生产优化器（NS/state fp16）2 步后（`prod_recipe_audit`）：
  step1 loss_rel **4.30e-5**、gnorm_rel 2.46e-5、权重 `max_abs=8.74e-4`、
  `max_rel=4.55e-2`、`mean_eq_frac=0.13`。

结论：PyT 注释称「数学等价」只在连续数学/前向值上成立；**反向散射顺序不同**
（mask 布尔赋值 vs sorted `index_copy/index_select`）产生 ~1e-7 梯度差，
被 fp16 NS 的归一化边界翻转放大到 1e-3 级权重差。ORV mask 路径无法逐位匹配
生产 sorted；若要生产等价，需要 ORV 实现 sorted 前/反向或明确接受此差异。

### B) `ce_chunk=32` vs `0`（PyT，tokens=128 强制 4 块）

- step0 loss 绝对差 `4.77e-7`；梯度 `max_abs=1.62e-7`、`max_rel=3.79e-6`；
  1 步 fp32 权重差 `max_abs=3.73e-7`、`max_rel=4.20e-6`；
- 生产优化器 2 步后：step1 loss_rel 2.64e-5、权重 `max_abs=8.37e-4`、
  `max_rel=3.95e-2`。

结论：chunk 改变 CE 归约/反向累加顺序（~1e-7）；生产 `ce_chunk=512` 会与
未分块对拍不同；ORV 已实现 chunk 但小模型 `ce_chunk` 严格 fp32 对拍尚未单独做。

### C) PyT 生产 AMP fp16（autocast+GradScaler）vs PyT fp32（均 sorted+ce32）

- 生产式 run（`amp='fp16'`，`GradScaler` 2 步后 scale 保持 65536）：
  step0 loss `6.944892134342808` vs fp32 `6.945005650864914`，
  loss_rel **1.63e-5**、gnorm_rel **3.13e-4**；
  step1 loss_rel **9.39e-5**、gnorm_rel **8.56e-4**；
  2 步权重 `max_abs=1.93e-3`、`max_rel=2.22e-2`、`mean_eq_frac=0.088`。

### D) ORV fp32（mask/ce0）vs PyT fp32（mask/ce0）

- step0 loss_rel `1.71e-7`、gnorm_rel `2.2e-8`；
- step1 loss_rel `3.06e-5`、权重 `max_abs=6.82e-4`、`max_rel=2.23e-2`
  （生产优化器 NS/state fp16；与 Round 16 归因一致：1e-7 前向差触发边界翻转）。
- ORV fp32 `ce_chunk=32` vs PyT fp32 sorted `ce_chunk=32`：
  step0 loss_rel `1.02e-7`；step1 loss_rel `1.71e-6`；2 步权重 `max_abs=7.71e-4`。

### E) ORV `T.amp_on(fp16)`（GEMM-only）vs PyT amp fp16

- ORV amp_gemm vs PyT fp32：step0 loss_rel `1.02e-7`、gnorm_rel `2.2e-8`
  （与 ORV fp32 基本相同）→ ORV 当前 AMP **没有复现 PyT autocast 的数变**；
- ORV amp_gemm vs PyT amp16：step0 loss_rel **1.62e-5**、gnorm_rel **3.13e-4**；
  2 步权重 `max_abs=1.87e-3`、`max_rel=2.39e-2`。
- 因此 `--amp gemm` 只是「GEMM 输入 fp16、激活/梯度 fp32」的独立 AMP 方案，
  **不能作为 PyTorch 生产 `amp=fp16` 的等价替代**。

## 3. 对「目标是否完成」的影响

1. **第 8 项（数学对拍）当前已验证范围**：
   ORV vs PyTorch **`moe_impl=mask`、fp32 激活、ce_chunk=0（及小模型 ce32 初测）、
   NS/state fp16 优化器**；严格 fp32 NS/state 路径 6 步参数 max_rel 1.59e-5；
   1.5B 生产配置多步/前反向仍因 V100 MCE 未做。
2. **与生产日志的差距（新增确认）**：
   - 生产 `amp=fp16`（autocast+GradScaler）在 ORV 未实现；
   - 生产 `moe_impl=sorted` 在 ORV 未实现，且 PyT sorted/mask 反向差 1.3e-7，
     fp16 NS 下会放大到 1e-3–1e-2；
   - 生产 `ce_chunk=512` 的严格 fp32 对拍与 1.5B 分块 CE 未做；
   - 生产 `NS=fp16/state=fp16` 数值已对齐，但 1.5B 满负载/多步未跑（硬件 MCE）。
3. **第 7 项（1.5B benchmark）**：本文件 full_off 实为
   `amp off + NS fp32 + state fp16`（旧 bench 脚本），不是生产 `amp fp16 + NS fp16`；
   生产等价 AMP 未实现前，无法给出「生产配方等价」的显存/速度结论；
   ORV amp off 峰值 31.77 GiB 已逼近 32GB，PyT 生产 amp fp16 峰值 25.92GB，
   说明 AMP 是 32GB 余量与 Tensor Core 速度的关键。

## 4. 完成路径建议（后续轮次）

1. **实现 PyTorch 等价 AMP fp16**（通用 ORV 能力）：
   - autocast 策略：按 PyTorch CUDA autocast 列表决定 fp16/fp32 算子
     （matmul/linear/bmm 等 fp16；norm/softmax/loss/部分 elementwise fp32）；
   - fp32 master weights、fp16 临时权重/激活、fp32 梯度；
   - `GradScaler`：动态 loss scale（init 65536/growth 2/backoff .5/interval 2000）、
     unscale、inf/nan 跳过、状态存档/续训；
   - 小模型与 PyT `amp='fp16'` 逐 step 对拍；再评估 1.5B 显存/速度。
2. **ORV `moe_impl=sorted`**：实现与 PyT sorted 相同的排序/连续切片/散射及反向；
   逐 step 对拍 PyT sorted（前向 loss 已应相同；反向需对齐到 1e-7/逐位）。
3. **`ce_chunk=512` 严格对拍**：小模型 `ce_chunk` 在 fp32 NS 与生产 fp16 NS 下
   分别验证；1.5B 生产 196608 token 分块 CE。
4. **硬件排查后**：1.5B 生产配置（`amp fp16 + NS fp16/state fp16 + sorted +
   ce_chunk 512 + grad_ckpt + batch 4×48`）多步 ORV↔PyT 对拍 + 满配置 benchmark。
5. 若用户明确缩小验收口径（例如「fp32 激活 + mask + 不分块 CE + 严格 fp32 NS」），
   则现有证据可支撑该口径下的数学等价；但需在文档/目标中显式声明，不能称
   「PyTorch 生产配方等价」。

## 5. 限制

- 审计为小模型 CSA 全特性、2 步、单 seed；用于定位差距，不代表 1.5B 数值幅度。
- PyT amp fp16 的 autocast 仅用 `train_v3.py` 生产路径（`with autocast: model(...)`）；
  未逐算子枚举 autocast 策略（后续实现 AMP 时需逐项核对）。
- 生产日志来自 `_v3_main_20261018`；不同 batch 脚本若显式传参可能不同，以日志为准。

## 6. Round 18 补充：1.5B 前向实测（`PARITY_15B_FWD_20261216.md`）

- 低负载 1.5B（`save_v3_1_5b`, max_seq_len=1024, B=1, seq=128, forward-only）：
  **ORV fp32 vs PyT fp32**：loss_total rel **1.62e-6**、aux_rel 6.7e-8、
  QKmax rel **1.36e-6**；
  **PyT amp16 vs PyT fp32**：loss_total rel **1.93e-4**、QKmax rel **12.13%**；
  ORV fp32 vs PyT amp16：loss 1.95e-4、QKmax 11.86%。
- 即 1.5B 上 ORV 当前前向接近 **PyT fp32** 而非生产 `amp=fp16`；
  生产 AMP 前向差在 1.5B 被实证放大（QKmax ~12%）。1.5B 前向 fp32 残差 1.6e-6
  高于小模型 1.7e-7，尚未定位到具体算子；多步/反向/优化器未做（硬件 MCE 风险）。

## 7. Round 19 补充：PyTorch amp16 前向非确定（影响验收定义）

- 1.5B 同模型/同数据/同进程重复前向：fp32 两次完全一致；**amp16 三次 loss_ce =
  11.812069 / 11.804318 / 11.817175（极差 1.29e-2，相对 ~1.1e-3）**，aux 也有 1e-5 级波动，
  见 `r19_amp16_nondet_summary.json`。
- 结论：生产 `amp=fp16` 本身不可逐位复现；要求 ORV 与 PyT amp fp16 逐位一致不可行。
  严格数学验收应使用 **PyT fp32 + NS/state fp16 优化器**（Round 16 已逐位对齐）；
  若必须走 amp fp16，需要先固定 PyT 确定性算法/路由，并接受 ~1e-3 级近似差。
