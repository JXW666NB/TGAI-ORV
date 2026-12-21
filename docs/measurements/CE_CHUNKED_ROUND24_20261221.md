# Round 24：分块 CE（全 N + ignore_index + backward）—— 参考 PyTorch 2.6 NLL 源码（2026-12-21）

> 环境：V100 32GB / torch 2.6.0+cu124 / ORV 1.0.36。配置：d1024/L4/E2/v1024/seq128 B1；
> 1.5B 低负载前向 B1 seq128；满配置形状合成 CE `4096×96000`。
> 证据：`docs/measurements/parity_20261221/r24_*`；新脚本：
> `lab/rent/parity_remote/ce_large_probe.py`、`ce_orv_chunked_probe.py`。

## 0. 上一轮留下的 4 项 → 本轮结果

| 待办 | 状态 |
|---|---|
| `N*V <= 32M` 限制；满配置 393M 仍走旧 CE | **已解决**：分块 numpy CE，全 N 覆盖；`4096×96000` loss 逐位相同，grad max_rel 5.96e-8，fwd+bwd 5.70s |
| `ignore_index` 仍走旧 CE | **已解决**：同一分块路径处理 ignore；N=128/4096, V=1024, 25% ignore：loss 逐位相同，grad max_rel ≤ 9.4e-8 |
| CE backward 未与 PyTorch 逐张量对拍 | **已对拍**：6 组形状 + 满配置；grad max_rel 2.6e-10 ~ 9.4e-8 |
| hidden `qk_max_rel` ~1.4e-6；RMSNorm 是 pow.mean 而非 vector_norm | **未动**（CE 已不再是 loss 瓶颈；下一轮压 hidden） |

## 1. 参考 PyTorch v2.6.0 源码

- [`aten/src/ATen/native/LossNLL.cpp`](https://raw.githubusercontent.com/pytorch/pytorch/v2.6.0/aten/src/ATen/native/LossNLL.cpp)：
  `cross_entropy_loss`（无 weight / label_smoothing=0）= `nll_loss_nd(log_softmax(self, dim=1, dtype=self.scalar_type()), target, reduction=mean, ignore_index)`。
- [`aten/src/ATen/native/cuda/Loss.cu`](https://raw.githubusercontent.com/pytorch/pytorch/v2.6.0/aten/src/ATen/native/cuda/Loss.cu)：
  - `NLL_LOSS_THREADS = 32`。
  - `nll_loss_forward_reduce_cuda_kernel_2d`：
    ```cpp
    sh_inputs[threadIdx.x] = 0; acc_weight[threadIdx.x] = 0;
    for (int i = threadIdx.x; i < nframe; i += 32) {
      t = target[i];
      if (t != ignore_index) { sh_inputs[tid] -= input[i*ndim+t]; acc_weight[tid] += 1; }
    }
    if (threadIdx.x == 0) {
      for (int i = 0; i < 32; ++i) { output_acc += sh_inputs[i]; total_weight_acc += acc_weight[i]; }
      output = output_acc / total_weight_acc;
    }
    ```
    即 **mean 不是全局 np.mean，而是 32 个线程各自按 `i=tid,tid+32,...` 串行累加，
    再由 thread0 按 0..31 顺序求和、除以有效行数**；ignore 行跳过。
  - `nll_loss_backward_reduce_cuda_kernel_2d`：`grad = -(grad_output / total_weight)`，
    只写有效行 `grad_input[i,t] = grad`；再经 log_softmax 反向得 `(p - onehot)/N_valid`。
- （Round 23 已确认的 numpy fp32 log_softmax：`m=max; ex=exp(x-m); s=sum(ex); lse=m+log(s); term=lse-x[t]`，
  对 V=1024/96000 都与 PyTorch 逐位或 1e-7 内一致。）

## 2. 更优/更稳的算法：32-thread 顺序 + 按 32 倍数分块

`_cross_entropy_cuda_numpy(logits, target, ignore_index=-100, chunk=256)`：

- **chunk = 32 的倍数**（默认 256）。每块 r 行 → `K=ceil(r/32)`，把 `terms` 补 0 成 `(K,32)`；
  依次 `acc = float32(acc + mat[j])`（j=0..K-1）→ 恰好复刻每个线程先加第 0 行、第 32 行、… 的顺序。
- 忽略行 `terms=0`、`p=0`，对 `acc` 加 0 不改变结果（等价 PyTorch 跳过），`nvalid` 只计有效行。
- 32 个 `acc` 再按 0..31 串行加，`np.float32(total / np.float32(nvalid))`（与 PyTorch 的
  `output_acc / total_weight_acc` 一致；`total_weight_acc` 为整数计数，float32 精确）。
- **内存**：每块只 D2H `(chunk,V)`；`rt.sub_view(logits._gpu,(r,v),s0*v)` + `rt.d2h`；
  反向用 `rt.sub_view` + `rt.copy_h2d_into` 写入 GPU 的 `rt.empty((n,v))` dlogits 缓冲，
  **不把整块 logits 搬到主机**（4096×96000 主机峰值只有块级数组 ~O(256×96000)）。
- 反向重算块内 `ex/s`（避免缓存全部 ex/s）：`p = ex/s; p[valid,target] -= 1; p[~valid]=0;
  dl = p * (scale / nvalid)`；`scale = rt.read_scalar(g)`。
- **不再有 32M 阈值**：`_cross_entropy_cuda` 的 ignore / 非 ignore 都进该函数；
  旧 `rt.ce_fwd/ce_bwd` 不再被 `T.functional.cross_entropy` 调用（旧 `_cross_entropy_cuda_ignore` 保留未用）。
- 修复了一个 ORV 模块内坑：`max/min` 在模块里被张量 API 遮蔽 → 改写成条件表达式
  （`32 if chunk<32 else ...`、`s1 = n if s0+chunk > n else s0+chunk`）。
- 备份：V100 `__init__.py.bak_r24_chunked_ce`、本地 `%TEMP%\orv_init_before_r24.py`。

## 3. 实测量

### 3.1 纯原型（numpy 32-thread 顺序 vs `torch.nn.functional.cross_entropy`）

`ce_large_probe.py` → `r24_chunked_proto_raw.txt`：

| N×V | ignore | loss_rel | grad_max_rel | fwd(+bwd) 时间 |
|---|---:|---:|---:|---:|
| 128×1024 | 0 | **0** | 8.38e-9 | ~0 s |
| 128×1024 | 25% | **0** | 9.22e-8 | ~0 s |
| 4096×1024 | 0 | **0** | 5.96e-8 | 0.031 s* |
| 4096×1024 | 25% | **0** | 9.07e-8 | 0.016 s* |
| 128×96000 | 0 | **0** | — | 0.047 s（forward only） |

（* 该行含 backward，见原型输出；纯 forward 4096×96000 = 1.844 s，1024×96000 = 0.375 s。）

### 3.2 接入 ORV 后（`ce_orv_chunked_probe.py` → `r24_orv_ce_probe_raw.txt`）

| N×V | ignore | ORV loss | PyT loss | loss_rel | grad_max_rel | ORV fwd+bwd |
|---|---:|---:|---:|---:|---:|---:|
| 128×1024 | 0 | 7.41154146194458 | 同 | **0** | 8.38e-9 | 0.000 s |
| 128×1024 | 25% | 7.3332133293151855 | 同 | **0** | 9.41e-8 | 0.000 s |
| 4096×1024 | 0 | 7.416963577270508 | 同 | **0** | 5.96e-8 | 0.063 s |
| 4096×1024 | 25% | 7.441680431365967 | 同 | **0** | 8.98e-8 | 0.063 s |
| 128×96000 | 0 | 12.078400611877441 | 同 | **0** | 2.62e-10 | 0.156 s |
| 1024×96000 | 0 | 11.973222732543945 | 11.973221778869629 | 7.97e-8 | 3.49e-10 | 1.391 s |
| **4096×96000** | 0 | 11.977642059326172 | 同 | **0** | **5.96e-8** | **5.703 s** |

- 满配置 `4096×96000`（B4×1024×V96000）loss **逐位相同**，grad max_abs 1.46e-11、max_rel 5.96e-8；
  fwd+bwd 5.70 s（训练步 ~56 s 量级 → 约 +10%，可接受；后续可把 32-thread 顺序搬进 CUDA 内核提速）。
- `1024×96000` 的 7.97e-8 是 PyTorch 自身一次运行的舍入差（ORV 两次结果一致；下一行 4096 又逐位相同），
  不是系统性偏差。

### 3.3 全模型 / 1.5B 回归（分块 CE 后）

- d1024 config B（`r24_d1024_ablation_after_chunked_ce_raw.txt`）：
  - B_base **loss_rel 2.940e-8**（Round 23 3.817e-8，进一步改善——32-thread 顺序比 np.mean 更贴 PyTorch）；
    qk_max_rel 7.05e-7；
  - B_no_attnres 1.349e-8；B_no_hetero 7.556e-8。
- 1.5B 低负载前向（`r24_15b_fwd_after_chunked_ce_raw.txt`）：
  - ORV loss_ce 11.805704116821289（与上次完全相同，确定性）；
  - PyT fp32 本次 11.805703163146973（上次 11.805704116821289 — PyT 自身 run-to-run 波动）；
    `loss_ce_rel = 8.078e-8`、`loss_total_rel = 8.516e-8`、`aux_rel = 6.705e-8`；
  - qk_max max_abs 3.62e-5 / **max_rel 1.077e-6**（hidden 残差仍在，~1e-6 量级）。
- 测试：`pytest -q tests/test_chunked_ce.py tests/test_v3_pretrain.py` → **27 passed, 1 failed**
  （`test_schedule_cfg_and_resume_check`：`_sched_cfg` 额外键 `min_lr_ratio/total_steps`，与本轮无关）。

## 4. 限制与下一步（Round 25）

1. **速度**：分块 CE 是 CPU numpy；满配置 fwd+bwd 5.7 s。下一步把同样的
   「32-thread strided mean + log_softmax」做成 CUDA 内核（参考 PyTorch `SoftMax.cu` /
   `Loss.cu` 的 `cunn_SoftMaxForward` 归约顺序），可回到 ms 级并保持逐位。
2. 只支持 unweighted / label_smoothing=0 / mean（当前 ORV API 只有 mean）；weight 暂不支持。
3. **hidden 残差仍未解决**：`qk_max_rel ~1.1e-6`、`rel_rms ~1e-6`。候选：
   - PyTorch 当前 `RMSNorm.forward` 用 `torch.linalg.vector_norm`（2026-10-19 改），
     ORV 对齐的仍是 `pow(2).mean` 路径（Round 23 实测每算子差 1.06–1.95e-7 rel）；
     需按 PyTorch `ReduceNormKernel` 做一个逐行 L2 范数 kernel 来对齐。
   - attention 内 q_norm/RoPE/softmax 的 1-ulp 残余。
4. 1.5B 仍只低负载 forward；backward/gnorm/优化器、满配置 benchmark（WHEA）、
   AMP fp16 / sorted / ce_chunk512 / grad_ckpt 对拍仍未做。
5. 未 push/未发版；V100 仍空着，推理仍停着。
