# Round 43：真实数据满配置 NaN 根因修复 —— RMSNorm `vector_norm` 反向零行 0/0；+ 停推理后的最终验证

> **关键发现（影响真实训练）**：`save_v3_1_5b` 真实 packed 数据的 pad token（id=256，
> 嵌入行恒 0）在 `RMSNorm(vector_norm)` 反向 `x/n`（n=0）产生 0/0=NaN，经残差传回所有层，
> 满配置 step0 `grad_norm=nan`。此前 1.5B 对拍都用合成数据（无 pad 行）未触发。
> 已修复并验证：pad_tail 复现→修复→B4 accum1→**满配置 B4×48 seq1024 step0 成功**。
>
> 证据：`r43_full_result.json`、`r43_full_train_log.jsonl`、`r43_full_run.log`、
> `r43_acc1_result.json`、`r43_pad_tail_result.json`、`r43_exact_out.txt`、`r43_fast_out.txt`；
> 新测试：`tests/test_rmsnorm_zero_row.py`（3 passed）；V100 备份 `cuda.py.bak_r43_zero_rmsnorm`。

## 0. 环境动作（用户授权）

- 用户明确要求「把推理停下」后，在 V100 只读确认后停止推理相关进程：
  `ka_loop.py --loop`(6864，watchdog；先停以免重启)、`run_tgaigo_server.py` 11450(9856)/11451(10964)、
  `tgai_lb.py` 11440(10896)/11441(7936)，对应 cmd 子进程随父退出。
- 停后：`nvidia-smi` **10 MiB used / 32617 MiB free**；11435/11440/11441/11450/11451 均无 LISTENING；
  无 `ka_loop|run_tgaigo_server|tgai_lb` 残留。
- 随后完成以下 V100 验证；**未启动训练任务、未动生产权重/输出**（全部 `--no-final-save` 只读语料）。

## 1. 复现与定位

1. 满配置 `bench_v3_15b.py --mode full_off --stop-at 1`（B4×accum48, seq1024, ce_chunk512,
   grad_ckpt, NS fp16/state fp16, amp off, seed42）：跑 352.7s 后 `[nan] ABORT step=0 grad_norm=nan`；
   `TG_DP_DUMP_GRADS` 显示 1090 个梯度中 1047 个 NaN（`ln_f` 与末尾 43 个仍有限）。
2. 逐层缩小（全部单 shard、B1、accum1、seq1024、真实数据副本、exact）：
   - 原 shard row0（label 仅 pos0=-100）：有限；`labels=input_ids`：有限；
   - `labels[:,100]=-100, labels[:,600]=-100`（seg 仍 0）：有限；
   - `seg[-2:]=-1` + `labels[-2:]=-100`（ids 不改）：有限；
   - **`ids[-2:]=256` + `labels[-2:]=-100` + `seg[-2:]=-1`（pad tail）→ NaN**；
   - 去掉 grad_ckpt / 去掉 ce_chunk / 去 aux / 改 pad_id，均仍 NaN → **与这些无关**。
3. 根因：`CLI.build` 把 pad_id=256 的 embedding 行置 0（PyTorch `padding_idx` 语义）；
   `v3_ops.rmsnorm_orv` 在 d%4==0 时走 **vector_norm 融合内核**（R25/R28）；
   `rmsnorm_vecnorm_bwd_dx` 写 `dxn = gn * (r[i] / n)`，其中 `n=sqrt(sum x^2)`。
   对 pad 的 **全零行**：n=0、gn=gnn*2n=0，`0*(0/0)=NaN`；NaN 经残差/attention/MoE 反向传播到所有层。
   （PyTorch `vector_norm` 反向对 n=0 有 `where` 保护，输出有限：`g1*rms`。）
4. 修复（cuda.py 一行分支，通用零行保护，不改变非零行 bitwise）：
   ```cpp
   float dxn = (n > 0.0f) ? __fmul_rn(gn, __fdiv_rn(r[i], n)) : 0.0f;
   ```
   n=0 行：x=0，导数的第二项为 0；第一项 `g1*rms` 有限（rms=1/sqrt(eps)）。
5. 修复后：`pad_tail` B1：loss 11.68702316、step 5.95s（原 NaN）；B4 accum1 exact：loss 11.69066525、
   step 14.85s、nvidia peak 29965MiB、pool live 16.58GiB（原 NaN）。
6. 新回归 `tests/test_rmsnorm_zero_row.py`（GPU；[5,64],[4,256],[2,3,128] 含全零行）：
   fwd/bwd 有限、零行梯度与 torch 参考一致：**3 passed**。

## 2. 停推理后的最终验证

### 2.1 1.5B seq1024 2-step strict（R36 复核，exact；B1, ce_chunk512, grad_ckpt1, sorted, fp32 NS/state）
| step | PyT total | ORV total | total rel | PyT gnorm | ORV gnorm | gnorm rel |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11.724628448486328 | 11.724627494812012 | 8.14e-8 | 8.685354232788086 | 8.685345499197467 | 1.006e-6 |
| 1 | 11.53909969329834 | 11.53909969329834 | **0.0（逐位）** | 7.291636943817139 | 7.291642921045785 | 8.20e-7 |

- 2 步权重：1090 全匹配；max_abs 1.8256e-4、max_rel **1.645e-3**（embed；norm 2.26e-6，
  ffn 1.326e-3，attn 7.229e-4，attn_res 4.30e-5）。
  注：同一 R36 代码上次得到 8.12e-4 —— **PyT 自身 run-to-run 非确定**（gnorm step1 也在
  7.291637~7.291643 间波动），故 2 步 embed 差在 8e-4~1.7e-3 间变化。属于物理/数值噪声，
  不是公式错；R36 已给出上游 1e-7 来源。
- ORV fwd+bwd 3.28/3.14s；PyT 1.09/0.734s；optimizer 4.25/4.08s vs 3.81/3.56s；PyT peak 18.68GB；总探针 98.6s。

### 2.2 1.5B seq1024 2-step **TG_CE_FAST=1**（同一脚本/env）
| step | PyT total | ORV total | total rel | gnorm rel | ORV fwd+bwd | PyT fwd+bwd |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11.724627494812012 | 11.724650382995605 | 1.95e-6 | 9.46e-7 | **1.313s**（exact 3.281s） | 1.094s |
| 1 | 11.53909969329834 | 11.539119720458984 | 1.74e-6 | 3.79e-7 | **1.172s**（exact 3.141s） | 0.734s |

- 2 步权重 max_abs 7.04e-5、max_rel 6.34e-4（与 exact 的 PyT run 变幅同量级）。
- 判读（按用户新口径「允许物理误差，但不能影响训练质量」）：
  - fast 的 loss 差异 ~2e-6、gnorm ~1e-6、2 步权重 ~6e-4，**远小于 PyT fp16 生产 run-to-run 噪声**
    （Round19 loss_ce 极差 ~1.3e-2），且 step 时间从 3.14s→1.17s（接近 PyT 0.734s）；
  - 但 fast 的误差来源是 CUDA logsumexp vs PyTorch log_softmax 几 ulp，仍**默认关闭**（strict 验收用 exact）；
    如需生产提速，可显式 `TG_CE_FAST=1`，并在上线前做 loss 曲线验证。

### 2.3 满配置 B4×48 / seq1024 / 196608 tok/step **step0 成功**（exact；`bench_v3_15b.py full_off --stop-at 1`）
| 指标 | 修复后本轮 | 旧 R17（2026-12-16） |
|---|---:|---:|
| status | **ok** | 仅 step0 后 WHEA 重启 |
| loss / CE / aux | 11.700330 / 11.673286 / 0.027044 | 11.700383 / 11.673339 / 0.027044 |
| gnorm / lr | **1.01943** / 2.6e-7 | 0.8199 / 0.0 |
| QKmax / clipped / n_valid | 41.331 / 0 / 4085 | 41.331 / 0 / 4085 |
| step 时间 | **594.49 s** | 241.75 s |
| 吞吐 | **330.72 tok/s** | 813.3 tok/s |
| ORV pool 峰值 live | **18.047 GiB** | 23.55 GiB |
| nvidia-smi 峰值 | **32555 MiB**（总 32768） | 32529 MiB |
| 主机 MCE | 本轮无（运行稳定完成 step0） | 2 次 WHEA 重启 |

- 配置：`--preset save_v3_1_5b --seq 1024 --max-seq 1024 --batch 4 --accum 48 --steps 27669 --stop-at 1 …
  --ns-steps 5 --ns-dtype fp16 --muon-state-dtype fp16 --wd 0.1 --momentum 0.95 --grad-clip 1.0
  --warmup-steps 2000 --min-lr-ratio 0.02 --amp off --grad-ckpt --ce-chunk 512 --qk-telemetry-every 4
  --log-every 1 --seed 42 --no-final-save`；真实语料 1328 shards 只读；consumed 192。
- **性能回退待查**：本轮 exact 594.49s vs 旧 241.75s（2.46×慢）；旧脚本当时 `--ns-dtype fp32`，
  本轮脚本已为 `--ns-dtype fp16`，且中间 R28–R36 改过 RMSNorm/CE/grad_ckpt 等；尚未分段 profile。
  **这不影响模型训练质量**，但影响生产速度；列为后续性能项（不是完成声明）。
- gnorm 1.019 vs 旧 0.8199 的差异也待与同 seed PyT full step0 对拍确认（旧 R17 的 RMSNorm 反向是
  修正前版本；R28 后尚未跑过满配置）。目前只能确认本轮数值有限、loss/ce/aux/QKmax 与旧一致
  （loss 5e-6 差、QKmax 逐位一致）。
- 峰值 32555/32768 MiB（余 213 MiB）：grad_ckpt + 现配置可完成 step0，但余量极小；多步与更长
  seq 需谨慎（本轮只跑 step0）。

## 3. 状态

- 新增/修改：`python/tgai_go/train/cuda.py`（零行保护）、`tests/test_rmsnorm_zero_row.py`。
- 提交：见 git log；不 push、不发版；未恢复推理；V100 目前空闲（用户授权停的）。
- 待办：满配置多步（WHEA/余量风险）、速度回退 profile、AMP 口径确认、PyT full step0 gnorm 对拍。
