# Round 49 补充：CLI 显式参数 > preset 的变更影响审计

> 背景：Round48 发现 `--z-loss 0/--aux-alpha 0/--pad-id` 被 `apply_preset` 覆盖；Round49 修复为
> `_explicit_cli_dests(parser, argv)` 后 preset 跳过 argv 显式给出的 dest（提交 `a126989`）。
> 需要确认：该修复是否会让此前的 full step0 / ablation 结果在**同一命令**下发生变化。

## 1. 影响面审计（本地静态）

`PRESETS["save_v3_1_5b"]` 共 33 个 key；与 `bench_v3_15b.py full_off` 显式参数**重叠**的只有：
| preset key | preset 值 | bench CLI 值 | 修复前实际 | 修复后实际 | 数值影响 |
|---|---:|---:|---:|---:|---|
| `max_seq` | 2048 | 1024 | 2048（被 preset 覆盖） | **1024** | **无**：`max_seq` 仅用于 `seq <= max_seq` 校验（v3_pretrain 2089–2093、2216–2218），不参与 RoPE/前向/显存/梯度 |
| `qk_telemetry_every` | 4 | 4 | 4 | 4 | 相同 |

- bench 未显式传 `z_loss / aux_alpha / pad_id / qk_clip_tau / qk_clip_alpha / attn_res / n_kv_heads /
  sliding_window / ...` ⇒ 仍由 preset 应用，与修复前一致。
- `--ns-dtype`、`--muon-state-dtype`、`--ce-chunk`、`--grad-ckpt`、`--amp`、`--seq`、`--steps` 等
  **不在 preset** 中，本来就由 CLI 控制（此前/现在一致）；ablation 的 `--ns-dtype fp32` 亦不受影响。
- 结论：修复只让显式 CLI 参数恢复应有优先级；对已跑的 R43/R44 full step0、R48 B4 accum1
  消融命令的**数值路径不变**（唯一变化 max_seq 2048→1024 仅校验）。R49 `aux_off` 的 gnorm 差
  （4.67873876 vs base 4.67916658）来自 aux 系数真正变成 0，不是 max_seq。

## 2. 测试
- `tests/test_preset_cli_override.py`：显式 `--z-loss 0 --aux-alpha 0 --pad-id 999 --qk-clip-tau 50`
  保留，其余 preset 字段仍生效；无显式时 preset 仍覆盖。本机 2 passed，V100 2 passed；
  `test_v3_pretrain.py` 25 passed；本机全量 1303 passed / 72 skipped / 23 既有环境失败。
- V100 实际 `aux_off` 跑通：loss 11.663626670837402、aux 0.0、gnorm 4.6787387605817985。
- 备份：`v3_pretrain.py.bak_r49_cli_override`（V100）。

## 3. 未做/边界
- 修复后未重跑 base B4 accum1：V100 已按用户要求恢复推理（GPU 21757MiB used），不再占卡；
  由上述静态审计确认数值路径不变。
- 旧 R17 full 0.8199/241.75s 的旧代码 full 实跑未做（硬件重启风险）；B4 accum1 控制变量已闭环
  （gnorm：旧 R17 = aux-off；speed：exact CE vs fast）。
