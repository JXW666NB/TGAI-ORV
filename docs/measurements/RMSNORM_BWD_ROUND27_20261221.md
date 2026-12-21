# Round 27：RMSNorm backward 对齐 PyTorch `vector_norm`-RMSNorm autograd（2026-12-21）

> 环境：V100 32GB / torch 2.6.0+cu124 / ORV 1.0.36。
> 证据：`docs/measurements/parity_20261221/r27_*`；脚本：`lab/rent/parity_remote/rmsnorm_backward_probe.py`、
> `rmsnorm_bwd_sumplan_probe.py`。

## 0. 上轮缺口

Round 26 实测：前向已走 vector_norm 内核，但反向仍走旧 `rt.rmsnorm_bwd`（`rstd` 是 pow.mean 路径 +
`blk_sum`/atomic 累加 + 简化公式）：

| 形状 | dx max_rel | dw max_rel |
|---|---:|---:|
| 128×1024 | 1.65e-7 | 3.17e-7 |
| 2048×64 | 1.51e-7 | 5.03e-7 |
| 128×256 | 1.76e-7 | 4.40e-7 |
| 128×128 | 2.22e-7 | 2.71e-7 |

本轮把它对齐到 PyTorch `RMSNorm.forward` 的 composition autograd（同一 `vector_norm` 路径）。

## 1. PyTorch autograd 的分解（前向是组合式）

前向：`n = linalg.vector_norm(x,2,-1)`；`rms = rsqrt(n*n/d+eps)`；`y = (x*rms)*w`。
反向按这些 op 反推（`dy` 给定）：

```
g1   = dy * w
dot  = sum_d(g1 * x)
gu   = dot * (-0.5 * rms * rms * rms)      # rsqrt 反向
gnn  = gu / d
gn   = gnn * (2 * n)
dxn  = gn * x / n                          # vector_norm 反向
dx   = g1 * rms + dxn
dw   = sum_rows(dy * (x * rms))
```

**公式验证**（用 torch ops 写候选 vs PyTorch autograd，`r27` 探针）：
- **dw 逐位相同（max_rel 0, eq 1.0）**
- dx 仅剩 1 ulp：max_rel 4.13e-8 / 5.02e-8 / 5.87e-8 / 5.54e-8（eq 93–97.5%）

### 归约顺序探针（`rmsnorm_bwd_sumplan_probe.py`，`r27_sumplan_raw.txt`）

- `sum(-1)`（dot）：按 tensor `AddOps` warp 计划（d>128 float4 + 4 累加器；d<=128 标量 4 累加器；
  `((a0+a1)+a2)+a3`；warp shfl 1,2,4,8,16 树；**无 FMA**）→ dx max_rel 4.1–5.9e-8，eq 90–96%。
- `sum(0)`（dw）：按“每输出列一个 warp、lane 按 row=stride32 分 4 个标量累加器、再 warp 树”的计划
  → dw max_rel 7.7e-8–1.13e-7，eq 25–27%（旧串行行序是 3.17–5.03e-7，eq 5–14%）。
- 结论：**公式已对齐；剩余 ~1 ulp 来自 PyTorch AddOps 的 reduce 配置未逐位复刻**（docs 中保留为已知残差）。

## 2. 实现

- 新 CUDA 内核（`cuda.py::_RMSNORM_VECNORM_BWD_KERNELS`）：
  - `rmsnorm_vecnorm_bwd_dx`：block=(32,bh)，一个 warp 一行；先算 `g1*x` 的 dot（AddOps 计划），
    并用与 forward 完全相同的 FMA vector_norm + `rsqrtf` 求 `rms`/`n`（写 `rstd[row]`）；
    lane0 算 `gu/gnn/gn`，广播；每个 lane 写 `dx = g1*rms + (gn*x)/n`，全部用 `__f*_rn` 固定顺序。
  - `rmsnorm_vecnorm_bwd_dw`：block=(32,bh_col)，一个 warp 一列；lane 按 row 的 4 累加器 + warp 树；
    每项 `dy * (x*rms)`（两次 `__fmul_rn`，顺序同 PyTorch）；**确定性**（无 atomicAdd）。
  - `rmsnorm_vecnorm_bwd` host：先 dx+rstd，再 dw；block/grid 按 `bh=min(last_pow2(seq),16)` /
    `bhc=min(last_pow2(d),16)`。
- `v3_ops.rmsnorm_orv_fused` 的 `bw`：`TG_RMSNORM_VECNORM` 默认开 & `d%4==0` → 新
  `rmsnorm_vecnorm_bwd`；否则旧 `rmsnorm_bwd`。
- 备份：V100 `*.bak_r27_vecnorm_bwd`；本地 `%TEMP%\orv_r27_backup_*`。
- 未改动旧 `rmsnorm_bwd` / 其他模块路径（`TG_RMSNORM_VECNORM=0` 完全回退旧行为）。

## 3. 修复后 backward 对拍（`r27_rmsnorm_bwd_raw.txt`）

同一随机输入（`x,w,dy`；前向同时是 vector_norm 内核）：

| 形状 | dx max_rel 旧→新 | dx eq 旧→新 | dw max_rel 旧→新 | dw eq 旧→新 |
|---|---:|---:|---:|---:|
| 128×1024 | 1.65e-7 → **4.13e-8** | 0.450 → **0.975** | 3.17e-7 → **1.13e-7** | 0.137 → **0.270** |
| 2048×64 | 1.51e-7 → **5.02e-8** | 0.407 → **0.931** | 5.03e-7 → **7.73e-8** | 0.047 → **0.266** |
| 128×256 | 1.76e-7 → **5.87e-8** | 0.429 → **0.958** | 4.40e-7 → **1.10e-7** | 0.078 → **0.270** |
| 128×128 | 2.22e-7 → **5.54e-8** | 0.404 → **0.945** | 2.71e-7 → **1.13e-7** | 0.078 → **0.250** |

- dx 改善 ~3–4×（已到 **4–6e-8，~1 ulp**，93–97.5% 逐位）；dw 改善 ~2.5–4.5×
  （**7.7–11.3e-8**，1 ulp 级，但只有 25–27% 逐位，主要是 sum(0) 归约计划仍非 PyTorch 精确顺序）。

## 4. CSA 6 步复测（`r27_csa_multistep_after_rmsnorm_bwd_raw.txt`）

同一 `csa_multistep_prod_parity.py`；上个 Round 26 是仅前向对齐：

### B) 严格 `fp32 NS + fp32 state`
| step | loss_rel | gnorm_rel |
|---:|---:|---:|
| 0 | 3.37e-8 | 5.54e-8 |
| 1 | 2.30e-8 | 1.46e-7 |
| 2 | 9.90e-8 | 2.61e-7 |
| 3 | 3.73e-8 | 3.44e-8 |
| 4 | 8.73e-8 | 2.61e-7 |
| 5 | 9.64e-8 | 2.15e-6 |

- 6 步 weights：max_abs 1.876e-6 → **1.512e-6**；max_rel 1.785e-5 → **1.438e-5**；
  muon_state max_abs 1.09e-6 → 1.36e-6（同量级波动）。
- 严格路径保持 loss ~1e-8~1e-7 / gnorm ≤2.2e-6 / weights ~1.4e-5。

### A) 生产 `fp16 NS + fp16 state`
- step5 loss_rel 1.45e-5 → 1.36e-5；但 weights max_rel 2.19e-2 → 2.45e-2、
  gnorm_rel 1.11e-3 → 3.49e-3（**变差**；fp16 NS 边界翻转仍主导，本轮没有解决）。
- 明确：**fp16 生产路径仍不可宣称严格对齐**；下一步继续攻 fp16 NS 归一化（PyTorch `torch.norm`
  ReduceConfig 的精确复刻）或与用户确认 fp32 NS 验收口径。

## 5. 测试

`pytest -q` 13 个相关测试文件（rmsnorm/pretrain/chunked_ce/attention/csa/layer/rope/situ/moe_route/
attrsres/moe_route_orv）→ **77 passed, 1 failed**（仍是 `test_schedule_cfg_and_resume_check`
的 `_sched_cfg` 额外键 `min_lr_ratio/total_steps`，与本轮无关）。

## 6. 剩下 / 下一步（Round 28）

1. **dw 的 `sum(0)` 归约**仍未逐位：剩 1 ulp（25–27% 逐位）；若要 100% 机器对齐，需要按 PyTorch
   `Reduce.cuh` 对 `sum(dim=0)` 的完整 `setReduceConfig`（output_vec_size / block 配置）复刻。
   dot 的 `sum(-1)` 同样只 90–96% 逐位。
2. **fp16 NS 归一化边界翻转**（生产路径根因）；`fp16 NS + fp16 state` 当前 6 步 loss ~1e-5、
   weights ~2.4e-2；需对齐 PyTorch `torch.norm` 的归约或改验收口径。
3. hidden residual（~9.4e-7 rel_rms / qk 9.07e-7）：RoPE 表 1 ulp、softmax/SDPA ~2.2e-7、
   sigmoid/gate 1 ulp 等；CE 分块 numpy 满配置 5.7s。
4. 1.5B 生产多步/满负荷（WHEA）、AMP/sorted/ce_chunk512/grad_ckpt 严格对拍仍未做。
5. 本地 commit，未 push、未发版；V100 空着，推理仍停着。
