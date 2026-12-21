# Round 32：1.5B `save_v3_1_5b` 低负载 **2-step 训练对拍**（strict fp32 NS/state，生产 `moe_impl=sorted`）

> 环境：V100 32GB / torch 2.6.0+cu124 / ORV 1.0.36。
> 目的：把 Round 29/30 的 1.5B step0 forward+backward 推进到 **带优化器更新、逐 step 记录
> loss/gnorm、并比较更新后参数** 的 2-step；用于验证「逐 step 记录 loss/gnorm/参数偏差」硬指标。
>
> 证据：`docs/measurements/parity_20261221/r32_15b_multistep_raw.txt`；
> 脚本：`lab/rent/parity_remote/parity_15b_multistep.py`。
> 配置：B=1, seq=128, fp32；PyT `tcfg.moe_impl='sorted'`（生产日志设置；此前 Round29/30 的
> 1.5B 低负载用 preset 默认 mask）；NS/state 均 **fp32**（strict，避免 fp16 边界翻转）。

## 1. 方法

- 数据：`np.random.default_rng(2026)` 生成 2 个 batch `ids[2,1,128]`，`seg=0`；两 step 用不同 batch。
- PyT：`preset("save_v3_1_5b")` + `max_seq_len=1024`，`torch.manual_seed(1234)`；2 步：
  forward（loss_ce + aux）→ backward → `clip_grad_norm_(1.0)` → optimizers step → `update_moe_bias()`。
  LR：`O.cosine_schedule(st, 2, 1, 5.2e-4, 0.02)`（两步均 5.2e-4）。
- ORV：fresh 同种子模型 → `CLI.build`/`FP.map_weights`/`set_orv` → `MixedMuonAdamW`
  （lr_muon .042/lr_adamw 5.2e-4, wd .1, betas (.9,.95), momentum .95, ns_steps 5,
  match_rms_adamw, ns_dtype=state_dtype=fp32）；同数据/同 LR；`forward_loss(include_aux=True)`
  → backward → `T.clip_grad_norm_(params,1.0)` → `opt.step()` → `CLI.update_moe_bias`。
- PyT 梯度/optimizer 清理后释放显存，再映射 ORV；两阶段分别运行（host RAM 32GB 限制）。
- 比较：每步 loss_ce/aux/loss_total/gnorm/lr；2 步后 1090 个参数逐 shape 对比（csa_conv 翻转 reshape、
  csa_gate/attn_res reshape，与之前一致）。

## 2. 逐 step loss / gnorm（最新 run，sorted）

| step | lr | PyT loss_ce | ORV loss_ce | PyT/ORV aux | PyT loss_total | ORV loss_total | total rel | PyT gnorm | ORV gnorm | gnorm rel |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5.2e-4 | 11.805704116821289 | 11.805704168975353 | 0.027778571471571922 / 0.02777857333421707 | **11.83348274230957** | **11.83348274230957** | **0.0** | 24.398197174072266 | 24.39817483047848 | **9.158e-7** |
| 1 | 5.2e-4 | 11.62388801574707 | 11.623886317014694 | 0.027687815949320793 / 0.027687817811965942 | 11.651576042175293 | 11.65157413482666 | **1.61e-7** | 23.126314163208008 | 23.126281372860593 | **1.418e-6** |

- step0 loss_total 逐位；step1 total rel 1.6e-7（loss_ce rel 1.46e-7、aux 6.7e-8）。
- 另一次同配置（第一次运行，默认 mask 或 sorted 前）step1 total 11.65157413 / 11.65157604，
  可见 **PyT 自身 run-to-run 有 ~1–2e-6 的 total 波动**（attention SDPA 等非确定），
  不能把单次 1e-7 级差异外推为固定偏差；gnorm rel 均在 9.2e-7~1.4e-6。

## 3. 2 步后参数偏差（1090 个参数全部匹配，无 missing）

| 类别（参数个数） | max_abs | max_rel | mean_eq |
|---|---:|---:|---:|
| **embed.weight（1）** | **3.585e-4** | **3.234e-3** | 22.34% |
| norm（33） | 2.98e-6 | 2.98e-6 | 94.8% |
| ffn（848，Muon 矩阵） | 3.755e-6 | 3.644e-5 | 4.51% |
| attn（144，Muon 矩阵） | 3.509e-6 | 3.588e-5 | 32.5% |
| attn_res（64，AdamW 小参数） | 5.160e-6 | 7.987e-5 | 59.5% |
| 全部 | **3.585e-4** | **3.234e-3** | 14.19% |

- worst：`embed.weight` 3.585e-4 / 3.234e-3；其次 `layers.12.attn_res.w_mlp`
  5.16e-6 / 7.99e-5、`layers.13.attn_res.w_attn` 4.41e-6 / 7.31e-5、
  `layers.15.ffn.shared_experts.w3.weight` 3.60e-6 / 3.64e-5、
  `layers.0.attn.q_proj.weight` 3.51e-6 / 3.59e-5、`layers.13.attn.csa_gate` 9.0e-9 / 3.26e-5。
- **embed 偏差定位**：shape [96000,1024]；96000 行有差异但最大项集中在 **被 batch 抽到的 token 行**
  （top rows 15,22,198,125,220,246,7,17；`touched_rows=159`，touched max_abs 3.585e-4），
  `pad_row_maxabs=2.79e-8`；未被选中的行仅 ~1e-8 级（weight decay 一致）。
  ⇒ 与 AdamW 对接近零/稀疏梯度的归一化放大一致（Round16 已知：AdamW 与 PyT foreach
  AdamW 在 `lerp`、`sqrt(v)/sqrt(bc2)`、`addcdiv` 舍入顺序差 ≤1 ulp，mean eq 0.95）。
  Muon 矩阵本体 2–4e-5 max_rel，norm 3e-6；**embed/attn_res 是 AdamW 1-ulp 来源，不是 Muon 或
  前向语义错误**。下一轮可把 AdamW 也做到逐位，减少此放大。

## 4. 耗时 / 显存（低负载）

- build PyT 14.3s；ORV 映射 25.6s；保存 PyT 终值 2.0s；总探针约 90s。
- PyT 每步 forward+backward 0.75s / 0.42s，optimizer step 3.75s / 3.64s；
  ORV 每步 forward+backward 0.91s / 0.56s，optimizer step 4.23s / 4.19s。
- PyT 峰值 allocated（含 optimizer 状态/梯度/激活）**18.86 GB**（`torch.cuda.max_memory_allocated`;
  从 12.68GB 的 bwd-only 增加 ~6.2GB optimizer 状态），低于 32GB。
- ORV 用自己的 cudaMalloc 池，`torch.cuda.max_memory_allocated` 不统计其峰值；本轮未读到
  可靠的 ORV 峰值（此前 bwd-only 11.86GB；按状态估计 ~18GB 级，满负荷仍需最终验收实测）。
- 首次运行在 `FP.set_orv` 时 OOM：PyT loop 变量 `out/total/o` 持有图/优化器引用导致显存未释放；
  已显式 `del` + `gc.collect()` + `empty_cache()` 修复（`FREED_AFTER_PYT allocated=0.02GB`）。

## 5. 结论 / 限制

1. 1.5B 低负载 **2-step**：step0 total 逐位；step1 total rel 1.6e-7；gnorm rel 9.2e-7 / 1.4e-6；
   2 步后 Muon 参数 ~1e-5–4e-5 max_rel，norm ~3e-6；**embed/attn_res 因 AdamW 1-ulp 被放大到
   7.99e-5–3.23e-3**（不是绝对逐位）。
2. 本试验为 strict **fp32 NS/state**；生产 `fp16 NS/state` 的边界翻转未在此覆盖（Round28 小模型 6 步）。
3. 仅 2 步、B=1/seq128 低负载、无梯度累积；生产 1.5B 满配置/多步仍需最终验收卡。
4. 未改 ORV 核心代码；仅新增探针/证据/文档。
