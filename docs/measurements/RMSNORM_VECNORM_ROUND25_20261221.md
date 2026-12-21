# Round 25：RMSNorm 前向对齐 PyTorch `vector_norm` 路径（FMA + warp 树）—— 2026-12-21

> 环境：V100 32GB / torch 2.6.0+cu124 / ORV 1.0.36。d1024/L4/E2/seq128 B1 与 1.5B 低负载前向。
> 证据：`docs/measurements/parity_20261221/r25_*`；脚本：`lab/rent/parity_remote/vecnorm_plan_probe.py`。

## 0. 背景

Round 23/24 把 CE 对齐后，loss 已经到 3e-8~8e-8（PyTorch fp32 run-to-run 噪声），但 **hidden
残差仍在**：`qk_max_rel ~1.1e-6`、逐层 `rel_rms ~1e-6`。Round 23 旁支发现：

- `model_v3.py::RMSNorm.forward`（2026-10-19 改）是
  ```python
  n = torch.linalg.vector_norm(x, 2, -1, keepdim=True, dtype=torch.float32).clamp_min(1e-12)
  rms = torch.rsqrt(n * n / x.shape[-1] + self.eps)
  return (x * rms).type_as(x) * self.weight
  ```
- 而 ORV `rmsnorm_fwd` / `_torch_rmsnorm_plan` 对齐的是 **`x.pow(2).mean(-1)`** 旧路径；
  per-op 差 1.06–1.95e-7 rel（Round 23 `rms_vecnorm_probe` 实测；V3 各处 RMSNorm 都受影响）。
- Round 23 把 RMSNorm 临时换成 vector_norm 公式（35 次调用）后，逐层 hidden 误差确实下降；
  本轮把这条路径做成正式 CUDA 内核。

## 1. 参考 PyTorch 源码（v2.6.0）

- [`ReduceNormKernel.cu`](https://raw.githubusercontent.com/pytorch/pytorch/v2.6.0/aten/src/ATen/native/cuda/ReduceNormKernel.cu)：
  `norm_kernel_cuda_impl` → `gpu_reduce_kernel<scalar_t, out_t>(iter, NormTwoOps<...>(), 0)`。
- [`SharedReduceOps.h`](https://raw.githubusercontent.com/pytorch/pytorch/v2.6.0/aten/src/ATen/native/SharedReduceOps.h)：
  ```cpp
  struct NormTwoOps {
    reduce(acc, data)  { return acc + data * data; }   // ← nvcc 默认 FMA！
    combine(a, b)      { return a + b; }
    project(a)         { return device_sqrt(a); }
  };
  ```
- [`Reduce.cuh`](https://raw.githubusercontent.com/pytorch/pytorch/v2.6.0/aten/src/ATen/native/cuda/Reduce.cuh)：
  `setReduceConfig` 对 `[rows,d]` 连续 fp32 形状：
  - `dim0=d, dim1=rows`；`d>128` 且 `vt0>=4` → **vectorize_input**（float4，`dim0 /= 4`），否则标量；
  - `block=(32, bh)`，`bh=min(last_pow2(rows),16)`，**每个 warp 处理一行**（`block_width=32`）；
  - `d>128`：lane 以 `idx=lane, lane+32, ...` 读 float4，`a0..a3` 各自 **FMA** 累加；
  - `d<=128`：4 个标量累加器（`while idx+3*32<d` + tail；等价 `i=0..3, idx+i*32<d`）；
  - combine：`((a0+a1)+a2)+a3`；warp `shfl_down` `off=1,2,4,8,16` 树形求和（lane0 得到行和）；
  - project：`sqrt`；然后 `rms = rsqrt(n*n/d + eps)`、`y=(x*rms)*w`。

### 1.1 关键发现：**FMA**

用 numpy 复刻 `NormTwoOps::reduce` 时：

| 归约累加方式 | `(128,1024)` norm vs `torch.linalg.vector_norm` | eq_frac |
|---|---:|---:|
| 先 `float32` 乘、再 `float32` 加（无 FMA） | max_abs 1.91e-6 | **0.922** |
| **`float64(x*x) + acc` → cast float32（FMA 语义）** | **0.0** | **1.0** |

FMA 后 (128,1024)、(2048,64)、(128,128)、(64,1664)、(128,256) 全部 **逐位相同**
（`r25_fma_norm_raw.txt`）。CUDA 里 `NormTwoOps::reduce` 的 `acc + data*data` 被 nvcc
默认融合成 `fmaf`，这就是旧 numpy/composed 公式差 1 ulp 的根因。

## 2. 实现

- 新 CUDA 内核 **`rmsnorm_vecnorm_fwd`**（`cuda.py`，追加到 `_device_source()`）：
  - block=(32, bh)，`bh=min(last_pow2(seq),16)`；grid.x=ceil(seq/bh)；一个 warp 一行；
  - d>128：float4 + 4 个 `__fmaf_rn` 累加器；d<=128：标量 4 累加器；`d%4!=0` 由调用方回退旧内核；
  - `__fadd_rn` combine、`__shfl_down_sync` 树、`__fsqrt_rn`、`__fdiv_rn(n*n,d)`、`rsqrtf`；
  - 输出 `__fmul_rn(__fmul_rn(r[i],rms),w[i])`。
- 主机方法 `_CudaAPI.rmsnorm_vecnorm_fwd(x,w,seq,d,eps)`（`cuda.py`，在 `rmsnorm_fwd` 后）。
- `v3_ops.rmsnorm_orv_fused`：`TG_RMSNORM_VECNORM` 默认开（设 `0/false/off/no` 可回退旧
  `rmsnorm_fwd`），`d%4==0` 且 `seq>0` 时走新内核。
- 调用点全部切到 `V.rmsnorm_orv`：
  - `v3_csa._rms`：`nn_ops.rms_norm` → `V.rmsnorm_orv`（CSA latent_norm/q_norm/k_norm）；
  - `v3_attnres.block_attn_res`：`nn_ops.rms_norm` → `V.rmsnorm_orv`（每层 attn/mlp 前深度注意力里的 RMSNorm）；
  - 其余 `ln1/ln2/post_norm/ln_f/qk-norm` 本来就走 `V.rmsnorm_orv`。
- **反向未改**：仍走旧 `rt.rmsnorm_bwd`（数学公式相同，但未按 PyTorch vector_norm autograd
  的舍入顺序对齐；见 §5）。
- 备份：V100 `*.bak_r25_vecnorm`；本地 `%TEMP%\orv_r25_backup_*`。

## 3. 内核前向对拍（`r25_kernel_raw.txt`）

`V.rmsnorm_orv`（新内核）vs PyTorch 当前 vector_norm RMSNorm 公式（同权重同输入，max_rel）：

| 形状 rows×d | max_abs | max_rel | eq_frac |
|---|---:|---:|---:|
| 128×1024 | 0 | 0 | **1.0** |
| 2048×64（qk-norm） | 0 | 0 | **1.0** |
| 128×128 | 0 | 0 | **1.0** |
| 128×256（CSA latent） | 0 | 0 | **1.0** |
| 1×1024 / 8×1024 / 3×64 | 0 | 0 | **1.0** |
| 64×1664 | 7.15e-7 | 1.19e-7 | 0.761 |
| 128×132 | 4.77e-7 | 9.78e-8 | 0.828 |

- **生产形状 d=1024/64/128/256 全部逐位**；d=1664/132 仍 1 ulp（该维度下 PyTorch 归约配置
  可能还有其他分支；未在生产模型出现，留待后续）。
- 旧 `rmsnorm_fwd` 对 pow.mean 路径仍保留（env 回退 / 非 4 倍数 d）。

## 4. hidden 残差与全模型实测

### 4.1 逐层 residual（`layer_residual_probe`；`r25_layer_residual_after_vecnorm_raw.txt`）

rel_rms（vs PyTorch 同层）——修前取 `r23_layer_residual_raw.txt`：

| 层 | a 修前→修后 | m 修前→修后 | xnew 修前→修后 |
|---:|---:|---:|---:|
| 0 | 3.53e-7 → **2.69e-7** | 6.50e-7 → **5.53e-7** | 6.46e-7 → **5.50e-7** |
| 1 | 5.42e-7 → **4.49e-7** | 1.02e-6 → **8.90e-7** | 8.55e-7 → **7.40e-7** |
| 2 | 5.88e-7 → **4.91e-7** | 1.17e-6 → **1.02e-6** | 9.65e-7 → **8.42e-7** |
| 3 | 6.58e-7 → **5.72e-7** | 1.37e-6 → **1.21e-6** | 1.073e-6 → **9.43e-7** |

hidden 误差整体降约 12–17%（最终 ~9.4e-7），与 Round 23 的 monkeypatch 结果一致。

### 4.2 全模型（新内核默认开）

- d1024 config B（`r25_d1024_ablation_after_vecnorm_raw.txt`）：
  - B_base：loss_rel **2.940e-8**（不变），**qk_max_rel 7.05e-7 → 4.699e-7**（−33%）；
  - B_no_attnres：loss 1.349e-8，qk 8.80e-7 → 6.05e-7；
  - B_no_hetero：loss 7.56e-8 → **7.97e-9**，qk 9.56e-7 → 5.98e-7。
- 1.5B 低负载前向（`r25_15b_fwd_after_vecnorm_raw.txt`）：
  - ORV loss_ce 11.805704116821289；PyT 11.805703163146973；loss_ce_rel 8.078e-8、
    loss_total_rel **8.50e-8**；
  - **aux_rel 6.7e-8 → 0.0**（逐位相同）；qk max_abs 3.62e-5 → 3.05e-5、
    **max_rel 1.077e-6 → 9.071e-7**（−16%）。
- 测试：13 个相关测试文件（`test_v3_rmsnorm / test_v3_pretrain / test_chunked_ce / attention /
  csa / layer / rope / situ / moe_route / attnres / moe_route_orv`）→ **77 passed, 1 failed**
  （仍是 `test_schedule_cfg_and_resume_check` 的 `_sched_cfg` 额外键，与本轮无关）。

## 5. 限制与下一步（Round 26）

1. **RMSNorm 反向还没对齐**：新内核只换前向；`rmsnorm_bwd` 仍是旧公式/旧归约；PyTorch 的
   vector_norm RMSNorm autograd 走 `vector_norm` 反向 + 后续广播乘的梯度，舍入顺序不同。
   要过最终训练验收（多步/grad/gnorm），下一步需按 PyTorch autograd 顺序实现/对拍反向。
2. **d=1664/132 未逐位**（1 ulp）：需要查这些形状下 PyTorch 的 reduce 配置（`block_width`/
   `output_vec_size` 可能性）；生产 d=1024/64/128/256 已逐位。
3. **hidden 残差仍未清零**：修后最终 rel_rms 9.4e-7、qk_max_rel 9.07e-7；remaining：
   RoPE 表 1 ulp、attention softmax/SDPA ~2.2e-7、sigmoid/gate 1 ulp、MLP 放大等。
4. CE 分块 numpy 满配置 5.7s（+10% 步时）；后续可把 32-thread 顺序搬 CUDA 内核。
5. 1.5B 仅低负载 forward；backward/gnorm/优化器、满配置 benchmark（WHEA）、AMP/sorted/
   ce_chunk512/grad_ckpt 仍未做。
6. 本地 commit，未 push、未发版；V100 空着，推理仍停着。
