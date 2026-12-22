# TGAI-ORV 「1.5B 生产配方等效」9 项验收矩阵（2026-12-21，Round 37）

> 范围：`docs/measurements/` 全量证据 + `lab/rent/parity_remote/` 可复现脚本 + `tests/` 回归。
> 环境：V100-PCIE-32GB（`192.168.0.99`，本文件写成时 V100 空着、推理服务停着），
> torch 2.6.0+cu124 / ORV 1.0.36。所有数字均可由所列脚本重跑。
> 尚未对完整生产满配置做最终验收：用户会抢卡做最终测试验收（主机曾有 WHEA MCE）。

## 1. 九项完成度总表

| # | 目标 | 代码/测试 | 关键证据（docs/measurements） | 状态 |
|---|---|---|---|---|
| 1 | QK-Clip + QKmax 遥测 | `v3_pretrain.py` qk_clip/qk_telemetry_every；`test_v3_pretrain.py` | `QKCLIP_PARITY_20261216.md`；QK-Clip 小模型逐项对拍；生产 τ=100/alpha=.5/every4 接入 | ✅ 代码+测试+小模型对拍；满配置实测未跑 |
| 2 | MoE 辅助损失 + router z-loss | `v3_moe.py`、`moe_balance.py`（quantile/sign）、aux/z-loss；`test_moe_balance.py` | `MOE_SORTED_PAD8_ROUND31_20261221.md`、`GRAD_CKPT_AUX_ROUND34_20261221.md`、`SITU_ALIGN_20261216.md` | ✅ 代码+测试；sorted 前向 loss 逐位、aux ckpt 修复 |
| 3 | Hetero RoPE/partial rotary、MQA、SWA128 接训练器/预设 | `v3_ops.py`/`v3_pretrain.py`/`v3_train_cli.py` preset `save_v3_1_5b`；`test_v3_pretrain.py` | `HETERO_MQA_PRESET_20261216.md`；1.5B seq1024 2-step R36 用异质 RoPE/MQA/SWA 配置 | ✅ 代码+测试+1.5B 对拍；RoPE 表 1 ulp 残差见 §2 |
| 4 | 梯度累积 `--accum` | `v3_train_cli.py` `--accum`；`test_v3_pretrain.py` etc | `ACCUM_PARITY_20261216.md`（累积语义/对拍） | ✅ 代码+测试+小模型对拍；满 B4×48 多步未跑 |
| 5 | Muon 等非 AdamW 优化器状态存档/续训 | `optim_muon.py`、`ckpt.py`；`test_muon_state_parity` 等 | `MUON_STATE_PARITY_20261216.md`、`MUON_EXACT_20261216.md`、`MUON_FP16_LR_20261216.md` | ✅ 存/续逐位；AdamW 逐位已于 R33 补齐（`ADAMW_EXACT_ROUND33_20261221.md`） |
| 6 | val/BPB、QKmax 日志、6σ 尖峰告警等可观测性 | `v3_train_cli.py` 日志/告警/val BPB；`test_v3_pretrain.py` | `OBSERVABILITY_20261216.md` | ✅ 代码+测试+实测日志样例 |
| 7 | 1.5B/16 专家/seq1024 在 V100 32GB 的显存与速度实测 | `bench_v3_15b.py` / `bench_15b` 记录 | `BENCH_V3_1_5B_V100_20261216.md` | ✅ 满配置 step0 241.75s、813 tok/s、ORV pool 23.55GiB；满配置多步被主机 WHEA MCE 打断；低负载多次实测（R29–R36） |
| 8 | CSA 多步 + 1.5B 生产配置 ORV↔PyT 数学对拍 | 各轮修复 `v3_ops/v3_moe/v3_pretrain/cuda/__init__`；`tests/*parity*` | `CSA_MULTISTEP_PROD_20261216.md`、`ROUND26_MULTISTEP_RECHECK_20261221.md`、`RMSNORM_EXACT_ROUND28`、`ATTN_GEMM_ROUND22`、`ADAMW_EXACT_ROUND33`、`GRAD_CKPT_AUX_ROUND34`、`CE_DYNAMIC_THREADS_CHUNK512_ROUND36`、`PARITY_15B_*` | ✅ 小模型多步 + 1.5B step0/2-step（seq128/1024、sorted/ce512/grad_ckpt、strict fp32）；残余见 §2 |
| 9 | ORV 权重→TGAI GO/生产推理导出/上线链路 | `export_v3.py` 等 | `EXPORT_V3_20261216.md` | ✅ 导出/一致性/可加载验证；**未发布 PyPI、未动推理服务** |

## 2. 数学对拍现状（硬指标）

### 2.1 已验证的精确对齐（阶段结论）
- RMSNorm fwd/dx/dw 47 形状全 eq 1.0（Round28）；true division / sigmoid fwd/bwd 0/1.0（Round30）；
- MoE sorted 结构 = PyT sorted；loss_total 逐位；`_pad_to_multiple(8)` 补齐（Round31）；
- **CUDA AdamW 与 PyTorch foreach AdamW 的 p/m/v 3 步逐位 1.0**（wd=0.1/0；Round33）；
- **grad_ckpt + aux 修复**：ORV ckpt vs no-ckpt grads max_abs 2.79e-4→1.23e-7，ckpt vs PyT ckpt 1.42e-7（Round34）；
- CE：动态 `nll_loss_threads` + `reduction='sum'`；`ce_chunk=512`（含 ignore）loss 逐位、grads ~1.2e-7（Round36）；
- 小模型 CSA 1.5B 等：`DIST_CKPT/ATTN GEMM` 等之前轮次见各文档。

### 2.2 1.5B 已做的逐 step 对拍（strict fp32 NS/state，PyT sorted，B=1）
| 试验 | seq / 关键设置 | step0 | step1 | 2 步权重 |
|---|---|---|---|---|
| R29/R30 | seq128，loss/gnorm | loss_rel 8.06e-8（R30: 0） | — | step0 grads max_abs 9.54e-7 |
| R32 | seq128，2-step no-ckpt | total 逐位 | total rel 1.6e-7；gnorm 1.42e-6 | max_abs 3.59e-4，max_rel 3.23e-3（embed） |
| R33 | seq128，2-step + exact AdamW | total 逐位 | total 逐位；gnorm 1.61e-6 | max_abs 1.81e-4，max_rel 1.63e-3（embed） |
| R35 | seq128，2-step + grad_ckpt=1 | total 逐位 | total rel 8.18e-8；gnorm 1.70e-6 | max_abs 1.74e-4，max_rel 1.57e-3（embed） |
| **R36** | **seq1024，ce_chunk512 + grad_ckpt1** | **total rel 8.14e-8**；gnorm 9.46e-7 | **total rel 8.26e-8**；gnorm **1.02e-7** | **max_abs 9.01e-5，max_rel 8.12e-4（embed）** |

- R36 权重分类：embed 8.12e-4 max_rel；norm 2.98e-6；ffn 6.55e-4 max_rel（max_abs 6.89e-5）;
  attn 3.57e-4；attn_res 5.65e-5。
- **残余来源定位**：1e-7 级上游梯度差（SDPA/RoPE/归约等，第 8 项前几轮已逐项消除到该量级），
  经优化器归一化（尤其 AdamW 对稀疏/近零梯度、touched token rows）放大到 embed 1e-3；
  不是某个已知公式错。`embed` 差分集中在 batch 抽到的 token 行（R32/R35/R36）。
  RoPE 表与 PyTorch CPU 表差 1 ulp 已量化（`r34_rope_negative_raw.txt`）；GPU 表虽与 CUDA torch
  逐位但生产 PyT 在 CPU 构表，**不采用**。

### 2.3 明确未闭合 / 限制（诚实记录）
1. **`amp=fp16` autocast+GradScaler 未在 ORV 实现等价路径**（`--amp gemm/mlp` 是保守 GEMM/MLP
   fp16，激活/梯度 fp32，不能当 PyT autocast 等价替代）。Round17/19 实测：PyT amp16 本身
   run-to-run 非确定（prod loss_ce 11.812/11.804/11.817，极差 ~1.3e-2）⇒ **amp16 逐位不可能**；
   严格数学验收建议以 PyT fp32 + NS fp16/state fp16 为准，AMP 作为非确定生产噪声单列。
2. **满配置 B=4×accum48/seq1024 多步**未跑：2026-12-16 V100 主机两次 WHEA MCE 重启；
   只得到满配置 ORV amp-off step0（241.75s / 813 tok/s / pool 23.55GiB）；最终验收需用户抢卡。
3. **ORV chunked CE 性能**：seq1024/ce_chunk512 的 numpy 32-thread 路径 fwd+bwd 3.1–3.3s，
   而 PyT 0.75–1.08s（另 optimizer 3.8–4.2s）；生产满配置 ORV 241.75s vs PyT 56.2s。CE 的
   CUDA 化是下一步性能项（数值已对齐，非正确性缺口）。
4. `fp16 NS/state` 的边界翻转：小模型 A 路径 2.5e-2 级权重差（R28/R30），不是数学错；
   strict fp32 NS/state 是硬指标验收路径。
5. 1.5B 只覆盖低负载 B=1（seq128/1024）、2 步；未覆盖长稳/满显存多步与数据并行。

## 3. 关键可复现脚本（`lab/rent/parity_remote/`）

- `parity_15b_seq1024_ckpt.py`（R36）、`parity_15b_multistep_ckpt.py`（R35）、
  `parity_15b_multistep.py`（R32）、`parity_15b_backward.py`（R29）
- `ce_reduction_probe.py`（R36）、`grad_ckpt_parity_probe.py`（R34）、
  `adamw_exact_probe.py`（R33）、`moe_sorted_parity_probe.py`/`situ_expert_pad8_probe.py`（R31）
- `csa_multistep_prod_parity.py`（6 步小模型 CSA，R28/R30）、`prod_recipe_audit.py`（R17）
- `bench_v3_15b.py` / `bench_15b` 记录（第 7 项）

## 4. 回归

- 本轮（Round37）继续跑既有回归：本地/ V100 测试见 `r37_regression_raw.txt`。
- 新增测试（本轮前已加）：`tests/test_adamw_cuda_exact.py`（2 passed）、
  `tests/test_v3_grad_ckpt_aux.py`（1 passed）；`tests/test_chunked_ce.py` 4 passed。
- 13 个 V3 相关文件：**77 passed, 1 failed**（`test_schedule_cfg_and_resume_check` 为早先
  已存在的无关失败：schedule max 55 vs 60，见各轮记录）。

## 5. Round 38/39 追加（2026-12-21）

- **Round38**：新增可选 `TG_CE_FAST=1` CUDA CE 路径（默认 off，R36 精确 numpy 路径不变）。
  V=96000 单算子：N=512 fast loss_rel 3.18e-7 / grad 5.96e-8 / fwd+bwd 0.00341s（numpy 0.7746s，×227）；
  N=1024 fast loss_rel 9.56e-7 / grad 5.96e-8 / 0.00499s（numpy 1.5228s，×305）。
  详见 `CE_FAST_OPTION_ROUND38_20261221.md`。fast 仅用于吞吐演练，不用于 strict math 验收。
- **V100 占用**：2026-12-21 20:51:22 起两个推理服务（`run_tgaigo_server.py`，端口 11450/11451，
  PID 9856/10964）占用 GPU 21.75 GiB / free 10.9 GiB；本代理未干预。1.5B fast 端到端复测
  因此未完成（PyT optimizer step0 OOM，`r38_15b_fast_oom_raw.txt`）；等待用户授权窗口。
- **Round39 可追溯性审计**：验收矩阵中 15 个 `.md` 引用全部存在；22 个 `.py` 名称中 8 个是
  源码模块（`ckpt.py`/`v3_moe.py` 等，不是脚本路径），其余脚本/测试均存在；
  5 个核心源码 `py_compile` 通过；`git status` clean；CPU 回归
  `test_adamw_parity.py + test_optimizer_parity.py + test_chunked_ce.py`: **8 passed, 1 skipped**。
  审计记录：`parity_20261221/r39_audit_raw.txt`、`r39_summary.json`。
- **Round40 CPU 回归**：新增 `tests/test_ce_reduction_cpu.py`（CPU `cross_entropy` 的
  `reduction='mean'|'sum'` × ignore × 3 shape：**13 passed**），覆盖 R36 新增的 PyTorch 风格
  reduction API 的 CPU 路径；V100 仍被推理 11450/11451 占用（只读确认，未动）。
- **Round41 CPU 验收回归**：`test_qk_clip.py`、`test_accum.py`、`test_observability.py`、
  `test_muon.py`、`test_muon_fp16_semantics.py`、`test_muon_ns_default.py`、`test_muon_ns_numerics.py`、
  `test_optim_muon.py`、`test_export_guard.py`、`test_clip_accum.py` 共 **65 passed, 3 skipped**（2.60s）。
  V100 第 4 次只读确认仍被推理 11450/11451 占用（21.75GiB used / 10.9GiB free）；未干预、未做 GPU 实验。
- **Round42 最终验收清单**：新增 `FINAL_VALIDATION_CHECKLIST_20261221.md`（V100 空闲后的
  复跑命令/期望数字/AMP 口径/回归清单/风险）；V100 第 5 次只读确认仍被推理 11450/11451 占用，
  未动服务，未做 GPU 实验。
## 6. Round 43（用户授权停推理后，V100 最终验证）

- 用户授权后已停止推理（ka_loop 6864、11450/11451、11440/11441），V100 空闲（10 MiB used）。
- **修复真实数据 pad 行 NaN**：pad id 256 嵌入行=0 → RMSNorm vector_norm 反向 `r[i]/n` n=0 → 0/0 NaN；
  `cuda.py rmsnorm_vecnorm_bwd_dx` 加 n>0 分支；`tests/test_rmsnorm_zero_row.py` 3 passed。
  详见 `RMSNORM_ZERO_PAD_ROUND43_20261221.md`。
- **满配置 B4×48/seq1024 step0 成功**（exact，amp off，ce_chunk512，grad_ckpt，NS/state fp16）：
  loss 11.700330，gnorm 1.01943，QKmax 41.331，n_valid 4085，**594.49s**，330.7 tok/s，
  pool live 18.047GiB，nvidia peak 32555MiB；本轮无 MCE。
  旧 R17：241.75s/813.3 tok/s/gnorm 0.8199/pool 23.55GiB（速度回退与 gnorm 差待 profile / PyT 对拍）。
- **seq1024 2-step 复核**：exact step1 total 逐位、gnorm rel 8.2e-7；2 步权重 max_rel 1.645e-3
  （PyT run-to-run 变化 8e-4~1.7e-3）；`TG_CE_FAST=1` 端到端成功：loss total rel 1.95e-6/1.74e-6，
  ORV fwd+bwd 1.31/1.17s（exact 3.28/3.14s，PyT 1.09/0.73s），权重 max_rel 6.34e-4。

- **Round44 满配置 fast CE 端到端**（zero-row 修复后）：`TG_CE_FAST=1` B4×48/seq1024 step0 status ok：
  loss 11.70034726（exact 11.70033038，rel 1.44e-6）、gnorm 1.019430689（exact 1.019430748，rel 5.8e-8）、
  QKmax/aux/n_valid/pool live 与 exact 相同；时间 **313.78s vs exact 594.49s（1.89×）**，
  tok/s 626.58 vs 330.72，nvidia peak 32625 vs 32555 MiB。PyT 生产日志首步 11.6707/0.781/41.3/3131 tok/s
  （不同 seed/init，仅量级参照）。详见 `ROUND44_FULL_FAST_20261221.md`。

- **Round45 满配置 2-step 尝试 → V100 主机意外重启**：`bench_v3_15b.py --mode full_off --stop-at 2`
  （`TG_CE_FAST=1`）启动于 22:23:35，主机 `LastBootUpTime=22:24:57`（~83s 后）意外重启，SSH reset；
  train_log 0 字节、无 result；`Kernel-Boot` 上次关机成功=false；本轮无新 WHEA 事件留存
  （旧 12/16、11/23 WHEA 仍在）。与 R17 满配置多步 MCE 同类，硬件间歇不稳定；未重试。
  重启后 V100 空闲（9MiB used），推理保持停止，diag 清理。满配置多步仍为硬件阻塞项；
  step0 exact+fast 均已成功。详见 `ROUND45_FULL_2STEP_HOST_REBOOT_20261221.md`。

- **Round46**：V100 重启后 `ka_loop` 于 22:26:04 自动拉起推理（再次占用 21.75GiB）；已按用户要求再次停止，GPU 10MiB free。
  zero-row 修复后 V100 回归：9 文件 43 passed；13 文件 77 passed/1 known unrelated failed。
  详见 `ROUND46_FINAL_TESTS_AND_AUTOSTART_20261221.md`。

- **Round48 控制变量消融**（B4 accum1 真实数据，6+1 次）：base 两次逐位一致（确定性）；RMSNorm vecnorm on/off loss/gnorm 相同 ⇒ 旧 R17 gnorm 0.8199→1.019 非 RMSNorm 造成；fast CE loss rel 1.31e-6、gnorm 逐位不变、15.465→10.118s；NS fp32 数值同但更慢 ⇒ fp16 NS 非速度回退源；旧 R17 241.75s 速度差仍未定位。详见 `CONTROLLED_ABLATION_ROUND48_20261221.md`。

  - 追加旧 R17 `c3ce7ae` 对照（同一 B4 accum1 命令/数据/seed）：旧 gnorm 4.67874 vs 当前 4.67917（rel 9.1e-5，基本一致）⇒ 当前代码没有把 gnorm 变大，R17 满配置 0.8199 vs 当前 1.019 非当前代码回退；速度回退主要定位到 exact CE：旧 9.30s vs 当前 exact 17.60s(ns32)/15.47s(fp16)，当前 fast 10.12s≈旧 1.09×（旧代码用 pre-R24 CUDA CE；当前 fast 可恢复）。详见 §4。

  - **R49 aux-off 闭环**：修 CLI/preset 优先级后 `--z-loss 0 --aux-alpha 0` 生效：gnorm **4.67873876**，与旧 R17 代码 4.67873998 相对差 2.6e-7，而 base 4.67916658；⇒ R17 full gnorm 0.8199 是 R34 修复前 aux/z-loss 上游梯度丢失所致，当前 1.019 含恢复后的 aux 梯度，**不是回退**；CLI override 修复 `_explicit_cli_dests` + `test_preset_cli_override.py` 2 passed。详见 `CONTROLLED_ABLATION_ROUND48_20261221.md` §5。

- **Round50 状态**：用户要求后推理已恢复（ka_loop 6460；11450/11451 5484/5696；11440/11441 5884/1564；四端口 UP，`/v1/models` tgai，冒烟 0.48s）；GPU 21757MiB used。V100 不再用于训练实验。本机全量 pytest 1303 passed/72 skipped/23 既有环境失败。Round48/49 控制变量已在 `CONTROLLED_ABLATION_ROUND48_20261221.md` 记录。

- **Round49 CLI 优先级影响审计**（`CLI_PRECEDENCE_AUDIT_ROUND49_20261221.md`）：preset 与 bench 显式参数只重叠 `max_seq`（预设2048 vs CLI1024，仅 seq 校验、无数值影响）和 `qk_telemetry_every`（同为4）⇒ R43/R44 full step0、R48 消融命令数值路径不受修复影响；`--z-loss/--aux-alpha/--pad-id/qk_clip_*` 显式优先已生效。本机全量 1303 passed。

- **2026-12-22 研究文献对照 + 四项扩展自审**：`RESEARCH_LITERATURE_AND_EXTENSION_AUDIT_20261222.md`。
  文献支持 QK-Clip(Kimi K2)、aux/z-loss(ST-MoE/DeepSeek-V3)、Muon(Moonlight/K2)、QK-Norm、partial RoPE(GPT-NeoX 0.25)、MQA/GQA/SWA、AttnRes(arXiv 2603.15031)等；**无 TGAI/ORV 独立第三方论文/评测（本次搜索）**。
  扩展结论：图像/音频/视频扩散=未验证（仅零散原语）；扩散语言模型=无内置（可 toy）；傻瓜式仅玩具级（1.5B需专用预设，5B/7B/100B 不可行，缺 TP/PP/FSDP/ZeRO）；科研=中小规模原型潜力，非前沿规模发现平台。

- **2026-12-22 Round 51 速度修复**（`ROUND51_SPEED_FIX_20261222.md`）：
  CUDA `Tensor.detach` 零拷贝（`_from_gpu(self._gpu)`），修掉 AttnRes checkpoint 每微步 152 次 D2H+H2D；fast CE 支持含 ignore chunk（in-place qk_scale_rows 清无效行）。
  满配置 fast step0 **313.78→94.73s（另次 95.09s；qkoff 90.05s）**，loss 11.70035277（exact rel 1.9e-6），gnorm 1.019430689，qkmax 41.331169，peak 32625MiB；exact 594.49s 未改。
  对 PyT 生产 56.22s（amp16；非同一精度）gap 由 5.6× 降到约 1.6–1.7×；仍未追平；同精度满配置对照未做；amp gemm 仅~3%且+~0.95GiB 满配置放不下。
  V100 回归 50 passed / 1 已知无关失败；本机全量 1303 passed / 74 skipped / 23 既有环境失败。
