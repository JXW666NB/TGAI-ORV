# Round 35：1.5B `save_v3_1_5b` 2-step 训练对拍，**生产 `grad_ckpt=1` 路径**（strict fp32 NS/state，PyT sorted）

> 目的：验证 Round34 的 grad_ckpt+aux 修复在 **1.5B 生产配方**（`grad_ckpt=1`,
> `moe_aux_alpha=moe_router_z_loss=1e-4`, `moe_impl=sorted`, NS/state=fp32 strict）下成立；
> 逐 step 记录 loss/gnorm、2 步后参数对比。
> 证据：`docs/measurements/parity_20261221/r35_15b_multistep_ckpt_raw.txt`；
> 脚本：`lab/rent/parity_remote/parity_15b_multistep_ckpt.py`。

## 1. 配置与方法

- 同 Round32：B=1, seq=128, fp32；2 个 batch（rng default_rng(2026)）；lr 5.2e-4；PyT `moe_impl='sorted'`。
- **PyT `mod.gradient_checkpointing = True`**；**ORV `cfg["grad_ckpt"]=True, grad_ckpt_layers=0`**。
- strict `ns_dtype=state_dtype=fp32`（避免 fp16 NS 边界翻转）；MixedMuonAdamW + `update_moe_bias`；clip 1.0。
- 其它同 Round32：PyT phase 结束后 drop refs + gc + empty_cache（`FREED_AFTER_PYT 0.02GB`），fresh 同种子权重映射 ORV；
  1090 个参数全匹配（无 missing）。

## 2. 逐 step loss / gnorm

| step | lr | PyT loss_ce | ORV loss_ce | PyT/ORV aux | PyT loss_total | ORV loss_total | total rel | PyT gnorm | ORV gnorm | gnorm rel |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5.2e-4 | 11.805704116821289 | 11.805704168975353 | .027778571471571922 / .02777857333421707 | **11.83348274230957** | **11.83348274230957** | **0.0** | 24.398197174072266 | 24.39817483047848 | **9.158e-7** |
| 1 | 5.2e-4 | 11.623887062072754 | 11.62388631887734 | .027687815949320793 / **.027687815949320793** | 11.651575088500977 | 11.65157413482666 | **8.185e-8** | 23.126317977905273 | 23.126278733648572 | **1.697e-6** |

- step0 loss_total 逐位；step1 total rel 8.2e-8；step1 aux 逐位（0.027687815949320793）；
- gnorm rel 9.16e-7 / 1.70e-6；与 Round33 no-ckpt（1.61e-6）同量级。
- 对比 Round34 小模型修前 ckpt 错误（grads 2.79e-4 / gnorm 1.64e-5）：1.5B ckpt 路径表现正常，
  aux 修复在 1.5B + 生产顺序上生效。

## 3. 2 步后参数偏差（1090 个全匹配）

| 类别（参数数） | max_abs | max_rel | mean_eq |
|---|---:|---:|---:|
| embed.weight（1） | **1.736e-4** | **1.566e-3** | 32.5% |
| norm（33） | 1.466e-5 | 1.465e-5 | 94.4% |
| ffn（848） | 4.691e-6 | 4.746e-5 | 4.47% |
| attn（144） | 2.714e-6 | 3.840e-5 | 35.9% |
| attn_res（64） | 4.003e-6 | 6.203e-5 | 62.5% |
| 全部 | **1.736e-4** | **1.566e-3** | 14.78% |

- 与 Round33 no-ckpt 对照（max_abs 1.809e-4 / max_rel 1.631e-3）基本一致；ffn 4.69e-6 vs 7.21e-6、
  attn 2.71e-6 vs 4.29e-6、attn_res 4.00e-6 vs 1.37e-5 略小（非严格配对，PyT run-to-run ~1e-6）。
- embed 最大项仍集中在 touched token rows；pad_row_maxabs 5.31e-8；剩余为上游梯度差经 AdamW 放大，
  **ckpt 路径本身不再是额外误差源**（Round34 修复 + 小模型 1.2e-7）。

## 4. 耗时 / 显存

- 总探针 ~90.5s；build PyT 14.4s，ORV 映射 25.6s，存 PyT 终值 2.0s。
- PyT fwd+bwd：step0 **1.047s**（no-ckpt 0.750s），step1 **0.688s**（no-ckpt 0.422s）；optimizer 3.75/3.63s。
- ORV fwd+bwd：step0 0.891s（no-ckpt 0.891s），step1 **0.703s**（no-ckpt 0.563s）；optimizer 4.23/4.22s。
- PyT 峰值 allocated **18.88 GB**（`torch.cuda.max_memory_allocated`；与 no-ckpt 18.86GB 近同——
  低负载 seq128 下 optimizer 状态/梯度/参数 ~18GB 主导，checkpoint 只省 activation 峰值小头）。
- ORV 自管 cudaMalloc 池仍无法被 torch allocator 统计；未取到可靠 ORV 峰值（见 Round32/17 说明）。

## 5. 结论 / 限制

1. 生产 `grad_ckpt=1` 的 1.5B 2-step 路径：step0 total 逐位、step1 total rel 8.2e-8、gnorm rel 9.2e-7/1.7e-6；
   2 步权重偏差与 no-ckpt 同量级（embed 1.57e-3 为 AdamW 放大剩余）。
2. 仍未覆盖：满配置 1.5B/16 专家/seq1024 多步（硬件最终验收）、持续显存/速度、fp16 NS/state 生产噪声。
3. 本轮未改核心代码（仅新增探针/证据/文档；使用 Round34 ckpt 修复）。
