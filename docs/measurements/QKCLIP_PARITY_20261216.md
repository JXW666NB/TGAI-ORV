# QK-Clip + QKmax 遥测：实现与 ORV↔PyTorch 对拍（2026-12-16，V100）

## 实现（全部为通用模块，V3 只是使用方）

1. **通用 CUDA 原语**：`cuda.py` 新增 `qk_scale_rows` 内核 + `CudaRuntime.qk_scale_rows`，
   就地缩放任意 2D fp32 buffer 的 `[r0, r1)` 行（`__fmul_rn`，`s==1` 跳过）。
2. **通用模块** `python/tgai_go/train/qk_clip.py`：
   - `compute_gammas(row, tau, n_heads)`：`γ = min(1, τ / max(S_max, 1e-6))`（fp32 口径）；
   - `kv_gammas(g_q, n_q, n_kv)`：GQA/MQA 时每个 KV 头取覆盖 Q 头里**最小**的 γ；
   - `scale_rows(weight, r0, r1, factor)`：ORV CUDA/CPU Tensor 与 numpy 通用就地行缩放；
   - `apply_qk_clip(entries, qk_max, tau, alpha)`：entries 是与模型无关的
     `[{"q","k","n_q","n_kv","d_k"}]`；返回与 PyTorch 参考同键 stats
     （clipped_layers / clipped_heads / max_seen / gammas / per_layer）。
3. **attention head_max 遥测**（`v3_ops.attention_head_max`）：
   对齐 PyTorch `_sdpa_with_max` 语义 —— `q·kᵀ`（**raw，不乘 1/sqrt(d_k)**）+ 加性掩码（-inf 位置），
   对 key/query/batch 取 max → `(H,)`；分块计算只影响峰值内存，不影响 max 结果（max 精确）。
   - `v3_ops.attention_orv(..., return_attn_max=True)`、`v3_train_cli._attention_qk_norm(..., return_attn_max=True)`；
   - `v3_csa.csa_forward(..., return_attn_max=True)`：global 分支 `hm_g` 与 local 分支 `hm_l`
     取逐头 `max`（与 PyTorch CSA 一致）；输出 `(out, head_max)`。
   - `_attention_qk_norm` 新增 `attn_mask` 支持（修复 qk_norm 路径此前忽略 seg 掩码的隐患），
     并回传给 SDPA。
4. **训练器接入** `v3_pretrain.py`：
   - 新参数 `--qk-clip-tau`（默认 0=关闭，保持旧行为；生产 V3 传 100）、
     `--qk-clip-alpha`（0.5）、`--qk-telemetry-every`（1；生产 4）；
     `τ>0` 时写入 cfg `qk_clip_tau/qk_clip_alpha/qk_telemetry_every`（旧 checkpoint 续训不受影响）。
   - 采样步 `step % qk_telemetry_every == 0` 时 `forward_loss(..., return_qk_max=True)` 并更新
     `_qk_max`；非采样步沿用上次值（与 PyTorch `_qk_sample` 语义一致）。
   - 顺序与 PyTorch `Trainer.optim_step` 一致：`opt.step()` → `update_moe_bias()` →
     `apply_qk_clip()` → AMP 权重影子失效。
   - 每步日志追加 `qkmax=... clip=...`；JSONL per-step 记录 `qk_max/qk_clipped`；
     结果 JSON 增加 `qk_clip{tau,alpha,telemetry_every,max_seen,qk_max_last}`。
   - `_qk_max` 不写入 checkpoint（对应 PyTorch `register_buffer(..., persistent=False)`）。

## V100 对拍结果

脚本：`lab/rent/parity_remote/qkclip_parity.py`（csa=4 faithful, d512/L4/E4/nq8/d_ff2048/vocab96000,
seq256, attn_res+post_norm+tie, quantile；layer0-2 CSA + layer3 Global；B=2）。

| 项 | 结果 |
|---|---|
| qk_max 形状 | PyT `(4,8)` / ORV `(4,8)` |
| qk_max max_abs | **4.196e-5**（raw scores 量级 28–36） |
| qk_max max_rel | **1.350e-6**（逐层 max_abs：7.6e-6 / 1.34e-5 / 2.67e-5 / 4.20e-5） |
| QK-Clip 后权重（Global + CSA，Q 与 K） | **max_abs = 0.0；bitwise_eq = 1.0** |
| stats | 两侧一致：clipped_layers=4、clipped_heads=12、max_seen=300；每层 q=3/k=3 |
| 未裁剪行 | 每层 320/512 行逐位不变（clipped 3×64=192 行） |

qk_max 相对差 1.35e-6 属上游激活的 fp32 累计误差量级（见
`docs/measurements/OP_PRECISION_20261216.md`；max 本身无归约舍入）；QK-Clip 权重缩放逐位一致。

## 单测

`tests/test_qk_clip.py`（CPU）：
- γ 公式（含 clamp_min/上限 1）、GQA KV 头取最小 γ；
- CPU 行缩放与期望**逐位相等**、未裁剪行/其它头不变、stats 计数、τ≤0/None 不动作；
- `attention_head_max` 对 numpy 参考（causal / 显式 4D 掩码 / 分块 chunk=2）逐头一致。

本地：`test_qk_clip.py` + `test_moe_balance.py` + `test_v3_pretrain.py` +
`test_v3_attnres.py` + `test_v3_moe_route.py` ⇒ **43 passed**。

回归：改后 2 步 csa4 faithful parity 正常（step0 rel=1.57e-6，step1 rel=4.08e-4，loss≈11.575）；
默认 `τ=0` 时 `forward_loss` 不计算 head_max、不改变既有数值路径。

## 已知边界

- `qk_clip` 的 GQA/MQA 分支目前由 CPU 单测覆盖；真实 MQA（n_kv=1）与 Hetero RoPE 将一起做端到端对拍。
- 数据并行（`--dp`）下各 rank 用本 rank 的 qk_max 做裁剪会分叉；1.5B 单卡配方不涉及。
- `--qk-clip-tau` 默认 0；复现 V3 生产配方时必须显式传 `--qk-clip-tau 100 --qk-clip-alpha 0.5
  --qk-telemetry-every 4`。

