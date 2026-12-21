# Round 28：RMSNorm forward/backward 全形状逐位对齐 PyTorch `vector_norm` + 精确 `sum(dim=0)` ReduceConfig（2026-12-21）

> 环境：V100 32GB / torch 2.6.0+cu124 / ORV 1.0.36。**本轮把 RMSNorm 的 forward、dx、dw
> 全部做到逐位（0.0 max_abs, eq=1.0）**，覆盖 47 个形状（含非 2 幂 d、小 rows、非整除 rows）。
> 证据：`docs/measurements/parity_20261221/r28_*`；脚本：
> `r28_sum0_config_probe.py`、`r28_sum0_global_probe.py`、`rmsnorm_bwd_shapes_probe.py`、
> `rmsnorm_bwd_shapes2_probe.py`；已有 `rmsnorm_backward_probe.py`。

## 0. 上轮残差（Round 27）

- dx max_rel 4.1–5.9e-8（93–98% 逐位）；dw max_rel 7.7e-8–1.13e-7（仅 25–27% 逐位）。
- 已定位到：`sum(-1)` / `sum(0)` 的 PyTorch AddOps reduce 计划未完全复刻；dx 公式还有 1 ulp。

## 1. dx 逐位（两处 1-ulp 来源）

### 1.1 `norm_backward` 的写法是 `grad * (self / norm)`
PyTorch `torch/csrc/autograd/FunctionsManual.cpp::norm_backward`（p=2）：

```cpp
return grad * (self / norm).masked_fill_(norm == 0, 0);
```

Round 27 用的是 `gn * x / n`（先乘后除）。改成 `gn * (x / n)` 后，在 torch 候选里
dx eq_frac 97.5% → **1.0**（`128×1024`）。CUDA 内核 `rmsnorm_vecnorm_bwd_dx` 改为
`__fmul_rn(gn, __fdiv_rn(r[i], n))`。

### 1.2 标量除以 d：PyTorch 是「乘以倒数」，不是 `fdiv`
实测（`u/d == u*(1/d)` 逐位 1.0，d=768/1664/132/1024）PyTorch CUDA 对 tensor/int 的除法
等价于 `u * float32(1/d)`。此前 `n*n/d`（forward 与 dx 的 rms）以及 `gu/d` 用 `__fdiv_rn`；
对非 2 幂 d（768/1664/132）就差 1 ulp。改为：

```
invd = __fdiv_rn(1.0f, (float)d);
me   = __fmul_rn(__fmul_rn(n, n), invd);
gnn  = __fmul_rn(gu, invd);
```

之后 d=768/1664/132 的 y/dx 也全部逐位（见 §4）。

## 2. dw 逐位：推导并复刻 PyTorch `sum(dim=0)` 的完整 ReduceConfig

`dw = sum_rows(dy * (x * rms))`。`torch.sum(dim=0)` 对 [R,D] 连续 fp32：

- `reduction_on_fastest_striding_dimension = false` → **`output_vec_size = 4`**（每线程处理连续 4 列）；
  `max_threads = 512/4 = 128`；`dim0 = D/4`；`dim1 = R`；
  `bw = min(last_pow2(dim0),32)`；`bh = min(last_pow2(dim1), 128/bw)`；`bw = min(last_pow2(dim0),128/bh)`；
- `output_mult[0]=split_output(bw)`（step_output=bw）；若 `R >= min(bh*16,256)` 则
  `input_mult[1]=split_input(bh)`（warp 沿行切分；否则 `output_mult[1]` 切分输出组）；
- 若 `input_mult[1]!=0 && ceil(R/step_input) >= 256 && grid.x <= target_grid_size`：
  `ctas_per_output`（按 PyTorch 的 `ctas1/2/3` 与 `num_mp` 夹取规则）→ `input_mult[2]=step_input`,
  `step_input *= ctas`；`grid.y=ctas`；
- 线程归约：`vt0=4` 个标量累加器（对每输出列；plain `__fadd_rn`，**无 FMA**），
  combine `((a0+a1)+a2)+a3`；block_y 树（`offset=bh/2..1`）；
- 全局归约：每个 CTA 把 `lane + (cta1*grid_y+cta2)*bw` 的 4 列 arg_vec 写入 staging；
  `__threadfence` + 原子计数；最后一个 CTA 按 `io=warp; io<grid_y; io+=bh` 读取 staging 并相加，
  再做 block_y 树；`warp==0 && valid` 写 `dw[4*group..+3]`。

### 2.1 计划仿真验证（`r28_sum0_config_probe.py` / `r28_sum0_global_probe.py`）

| 形状 R×D | 计划 | vs `torch.sum(0)` |
|---|---|---:|
| 128×1024 | ovs=4, bw=32, bh=4, input_mult1=1, ctas=1 | **max_abs 0, eq 1.0** |
| 128×256 | ovs=4, bw=32, bh=4, ctas=1 | **0 / 1.0** |
| 128×128 | ovs=4, bw=32, bh=4, ctas=1 | **0 / 1.0** |
| 2048×64 | ovs=4, bw=16, bh=8, ctas=16（global） | **0 / 1.0** |

对照：ovs=1/2 都不匹配（eq 0.12–0.37）；旧的“每列 warp 4 累加器+树”计划只有 0.25–0.32。

### 2.2 实现

- `cuda.py::rmsnorm_vecnorm_bwd_dw` 重写为通用 `sum(dim=0)` 计划（参数 `bw,bh,step_input,
  input_mult1,input_mult2,step_output,grid_y,group_count,stage,sema`）；动态 shared `bh*bw*4*4` 字节；
  全局归约用 `stage` + int32 `sema`（每次调用 `zeros`）。
- `_CudaAPI.rmsnorm_vecnorm_bwd` 主机端按 `device_props()` 推导完整配置（含 global ctas 夹取）；
  返回确定性 (dx,dw)，无 atomicAdd。
- 备份：V100 `cuda.py.bak_r28_sum0`、`.bak_r28_bw`；本地 `%TEMP%\orv_r28*_backup_cuda.py`。

## 3. Forward / dx 的通用 block 配置（小 rows、非 2 幂 d）

前向 / dx 的 `set_block_dimension`（reduction_on_fastest=True, ovs=1）：
`bw=min(last_pow2(d),32); bh=min(last_pow2(rows),512/bw); bw=min(last_pow2(d),512/bh)`。
Round 25 固定 `bw=32`，对 **rows<16**（如 rows=8,d=1024 → bw=64；rows=1 → bw=512）会差 1 ulp。
新增 `_CudaAPI._vecnorm_plan(seq,d)` 并实现 `block_x_reduce` 的跨 warp 段（shared 树），
forward 与 dx 都按 `(bw,bh)` 启动；partial rows 用 `active` 掩码保证 `__syncthreads` 安全。
`n*n/d` 与 dx 的 `gu/d` 改用 reciprocal multiply（§1.2）。

## 4. 对拍结果（全 0.0 / eq 1.0）

### 4.1 主形状（`r28_rmsnorm_bwd_raw.txt`）

| 形状 | dx max_rel | dw max_rel | eq |
|---|---:|---:|---:|
| 128×1024 | 0.0 | 0.0 | 1.0 / 1.0 |
| 2048×64 | 0.0 | 0.0 | 1.0 / 1.0 |
| 128×256 | 0.0 | 0.0 | 1.0 / 1.0 |
| 128×128 | 0.0 | 0.0 | 1.0 / 1.0 |

### 4.2 广形状（`r28_rmsnorm_shapes_raw.txt` 18 + `r28_rmsnorm_shapes2_raw.txt` 29 = 47 形状）

**47/47 的 y、dx、dw 都逐位 1.0（max_abs=0）**。覆盖：
- rows：1,2,3,4,7,8,9,15,16,17,32,33,64,127,128,192,200,256,512,1024,2048；
- d：64,96,128,132,160,256,384,512,768,1024,1664；
- 包含非 2 幂 d（132/768/1664）、非 4 倍数回退（d=132 仍是 4 倍数；96/160/384 等）；
- 小 rows 触发的 `bw=64/128/256/512` 跨 warp 归约。

示例（全部 eq=1.0）：(1,1024)、(4,1024)、(8,1024)、(15,1024)、(17,1024)、(32,64)、
(127,1024)、(128,768)、(128,1664)、(64,132)、(33,768)、(200,64)。

## 5. CSA 6 步复测（`r28_csa_multistep_after_exact_rmsnorm_bwd_raw.txt`）

与 Round 27（仅 dx 改到 4–6e-8、dw 仍 1e-7）对比：

### B) 严格 fp32 NS/state
| step | loss_rel | gnorm_rel |
|---:|---:|---:|
| 0 | 3.37e-8 | 2.25e-8 |
| 1 | 2.30e-8 | 1.08e-7 |
| 2 | 9.90e-8 | 6.09e-8 |
| 3 | 3.72e-8 | 1.15e-7 |
| 4 | 1.56e-7 | 1.66e-6 |
| 5 | 1.14e-7 | 1.36e-6 |

- weights max_abs 1.512e-6 → **1.213e-6**；max_rel 1.438e-5 → **1.268e-5**（连续两轮改善；
  起点 r26 1.785e-5 / r20 2.179e-5）；muon_state 1.356e-6 → **1.071e-6**。
- 严格路径：loss 2.3e-8~1.56e-7，gnorm ≤1.66e-6，weights 1.27e-5。

### A) 生产 fp16 NS/state
- step loss_rel：3.37e-8 / 1.287e-6 / 1.485e-5 / 4.92e-6 / 8.69e-6 / **3.03e-5**；
  gnorm：2.25e-8 / 4.38e-5 / 1.75e-4 / 5.72e-4 / 9.16e-4 / **5.47e-3**；
- weights max_abs 2.48e-3、max_rel **2.368e-2**（r27 2.45e-2 / r26 2.19e-2；仍是 fp16 边界翻转）；
  muon_state 2.0e-3 → **1.343e-3**（改善）。
- **A 仍不能算严格对齐**：1e-7 级上游差仍触发 fp16 NS 归一化边界翻转；需继续攻 fp16 NS 或确认
  fp32 NS 验收口径。

## 6. 回归与其它观察

- 13 个相关测试文件：**77 passed, 1 failed**（仍是 `test_schedule_cfg_and_resume_check` 的
  `_sched_cfg` 额外键，与本轮无关）。
- d1024 前向 ablation（`r28_d1024_ablation_after_raw.txt`）本轮一次运行：
  B_base loss_rel 9.70e-8 / qk 6.46e-7；no_attnres 7.99e-8 / 5.50e-7；no_hetero 7.97e-9 / 5.98e-7。
  **但**同一代码多次运行：B_base loss_rel 2.94e-8~9.70e-8、qk 4.7e-7~7.6e-7；
  在一次运行里对每次 `V.rmsnorm_orv` 输出与 PyTorch 参考逐元素比较，**全部 diff=0.0**
  （6 种实际调用 shape：`(1,128,1024)`, `(1,32,256)`, `(1,16,128,64)`, `(1,1,32,64)`,
  `(128,1024)`, `(1,1,128,64)`）。
  ⇒ RMSNorm 本身已逐位；剩余 ablation 波动来自其它算子（atomic/调度等），不能拿单次好数
  当固定回归门槛。
- 1.5B 低负载前向（`r28_15b_fwd_after_raw.txt`）：ORV loss_ce 仍 11.805704116821289、PyT
  11.805703163146973 → loss_ce_rel 8.078e-8、loss_total_rel 8.50e-8、aux_rel 0.0；
  qk max_rel 1.19e-6（本轮一次；前次 9.07e-7，同样有波动）。
- 逐层 hidden residual（`r28_layer_residual_raw.txt`，Round 25 后同一探针）：loss 7.056791305541992；
  layer0 a 2.669e-7 / m 5.528e-7 / xnew 5.495e-7；layer3 a 5.784e-7 / m 1.2105e-6 /
  xnew 9.432e-7 —— 与 Round 25 基本一致。RMSNorm 前向已逐位，hidden 残差不在 RMSNorm，
  仍在 attention 内部（softmax/SDPA ~2.2e-7 等）与其它算子。

## 7. 限制 / 下一步

1. **RMSNorm forward/backward 已在全部 47 个形状逐位**；仍依赖 `d%4==0` 的新内核（`TG_RMSNORM_VECNORM=0`
   或 d%4!=0 回退旧 `rmsnorm_bwd`，非逐位）。生产模型 d=1024/256/64 均走新内核。
2. `dw` 的 exact `sum(0)` 配置依赖 V100 的 `num_mp=80, max_threads_per_mp=2048`；
   主机用 `device_props()` 推导 ctas，其它 GPU 未实测。
3. **生产 fp16 NS 路径**仍是严格对齐的主要缺口（边界翻转）。
4. hidden residual（RoPE 1 ulp、softmax/SDPA 2.2e-7、sigmoid/gate 等）：RMSNorm 已不是来源；
   需继续用逐层/算子边界探针压。
5. 1.5B 多步/满负荷（WHEA）、AMP/sorted/ce_chunk512/grad_ckpt 严格对拍仍未做。
6. 本地 commit，未 push、未发版；V100 空着，推理仍停着。
