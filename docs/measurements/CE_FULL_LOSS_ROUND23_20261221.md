# Round 23：全模型 loss 残差定位并修复 —— 主因是 CUDA CE（2026-12-21）

> 环境：V100 32GB / torch 2.6.0+cu124 / ORV 1.0.36。配置：d1024/L4/E2/v1024/seq128 B1
> （attn_res+hetero+qknorm+quantile MoE），以及 1.5B（`save_v3_1_5b`）低负载前向 B1 seq128。
> 证据：`docs/measurements/parity_20261221/r23_*`；脚本：`lab/rent/parity_remote/layer_residual_probe.py`、
> `rms_vecnorm_probe.py`、`round23_bounds_probe.py`。

## 结论（TL;DR）

**“全模型 loss 没变好”的原因不是 attention/GEMM/RMSNorm 没修够，而是 ORV 的 CUDA
cross-entropy 路径与 PyTorch CE 差了 ~1.5e-6 rel。** 把 CE 换成 PyTorch 的
`F.cross_entropy`（输入仍是 ORV 自己的 logits）后，d1024 的 `loss_rel` 从
**1.5247e-6 → 3.82e-8**；换成 numpy fp32 公式后 **2.94e-8**。RoPE 表 / SDPA / softmax
单独或一起替换成 PyTorch 的实现，总 `loss_rel` 都还是 1.5247e-6（不变）。

已在 ORV 里实现 numpy fp32 CE 路径（`N*V <= 32M`）并验证：

- d1024 config B：B_base `loss_rel` **1.5247e-6 → 3.817e-8**；no_attnres 1.349e-8；
  no_hetero 1.272e-7；
- 1.5B 低负载前向：**`loss_ce` 与 PyTorch 逐位相同**（11.805704116821289）；
  `loss_total_rel` **1.86e-6 → 4.565e-9**；aux_rel 6.705e-8；
- 残留：`qk_max_rel` 仍是 **1.417e-6**（CE 只修 loss，不修 hidden-state 的 QKmax）；
  hidden residual 仍在（见 §1.2），只是不再主导 loss 对比。

## 1. 怎么定位的

### 1.1 逐层 hidden residual（`layer_residual_probe.py`，`r23_layer_residual_raw.txt`）

monkeypatch `v3_attnres.run_attn_res_layers` 与 PyTorch forward hook，逐层对拍
`h_attn / a / newp / h_mlp / m / xnew`（rel_rms，相对 PyTorch 同层张量）：

| 层 | h_attn | a | newp | m | xnew |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 3.53e-7 | 3.49e-7 | 6.50e-7 | 6.46e-7 |
| 1 | 6.46e-7 | 5.42e-7 | 6.46e-7 | 1.02e-6 | 8.55e-7 |
| 2 | 8.55e-7 | 5.88e-7 | 8.52e-7 | 1.17e-6 | 9.65e-7 |
| 3 | 9.65e-7 | 6.58e-7 | 9.64e-7 | 1.37e-6 | 1.07e-6 |

- x0（embedding）逐位 0；h_attn layer0 逐位 0（block_attn_res 初始返回 partial）。
- layer0 attention 输出已有 3.53e-7（同输入），随后 MLP 把误差放大到 6.50e-7；
  后面每层继续放大到 ~1e-6 rel_rms。**这是 hidden 层面的残差，不等于 loss 残差。**
- 之前 Round 22 把 attention 投影 3D→2D flatten 后，attention 模块误差 5.97e-7→1.99e-7、
  CSA 5.33e-7→2.5e-7、MoE 1.52e-7；但全模型 loss_rel 没动（1.525e-6→1.525e-6）。

### 1.2 算子替换边界探针（`round23_bounds_probe.py`，`r23_operator_bounds_raw.txt`）

在同一个 ORV forward 上，逐项用 PyTorch 的算子替换 ORV 对应算子（只 forward 探针）：

| 改动 | loss_total | loss_rel |
|---|---:|---:|
| ORV baseline | 7.056802272796631 | 1.5247e-6 |
| 仅替换 RoPE 表（PyT cos/sin） | 7.056802272796631 | 1.5247e-6 |
| RoPE 表 + SDPA + softmax 全换 PyTorch | 7.056802272796631 | 1.5247e-6 |
| **仅 CE 换 PyTorch F.cross_entropy（ORV logits）** | 7.05679178237915 | **3.817e-8** |
| **仅 CE 换 numpy fp32 公式（ORV logits）** | 7.056791305541992 | **2.940e-8** |

> 注：`T.functional.*` 是 `_Functional` 实例方法，替换前先 `saved = ...`，probe 结束恢复。
> RoPE 表替换后 aux 有 1e-9 级变化，但 total 的 float32 ULP（~4.8e-7）都没动 → 不是主因。

### 1.3 CE 本体对拍

随机 logits [128,1024]，`T.functional.cross_entropy` vs `torch.nn.functional.cross_entropy`：

| logits scale | 修前 ORV vs PyT rel | 修后 ORV vs PyT rel |
|---:|---:|---:|
| 1.0 | **2.011e-6** | 0 |
| 5.0 | 4.623e-7 | 1.156e-7 |
| 10.0 | 1.878e-7 | 0 |

修前 ORV `_cross_entropy_cuda` 走 NVRTC `ce_fwd_rows`/`ce_fwd_mean`：
`term = (m + log32_bits(sum)) - row[t]`、串行 `acc += term` 后除 N，
且 `exp32_bits/log32_bits` 是多项式近似。PyTorch `F.cross_entropy` 是
`log_softmax(fp32 CUDA) → nll_loss`，归约顺序/exp/log 都不同 → ~1e-6 rel 差异。

## 2. 已实现修复（`python/tgai_go/train/__init__.py`）

新增 `_cross_entropy_cuda_numpy(logits, target)`：

```python
lg  = np.asarray(rt.d2h(logits._gpu), np.float32)
m   = lg.max(axis=1, keepdims=True)
ex  = np.exp((lg - m).astype(np.float32)).astype(np.float32)
s   = ex.sum(axis=1, keepdims=True, dtype=np.float32)
lse = (m + np.log(s)).reshape(-1)
val = np.mean((lse - lg[rows, tg]).astype(np.float32), dtype=np.float32)
```

反向用同一 `ex/s`：`p = ex/s; p[rows,tg] -= 1; dl = p * (scale/n)`。

`_cross_entropy_cuda` 在 `N*V <= 32_000_000` 且无 ignore_index 时走此路径；
否则仍走旧 `rt.ce_fwd/ce_bwd`。备份：`__init__.py.bak_r23_ce_np`。

### 2.1 修后结果

- d1024 config B（`r23_d1024_ablation_after_ce_raw.txt`）：
  - B_base loss_rel **3.817e-8**（loss_abs 2.69e-7）、qk_max_rel **6.46e-7**；
  - B_no_attnres **1.349e-8**；B_no_hetero **1.272e-7**；
  - 对比修前：1.5247e-6 → 3.82e-8（**~40×**）。
- 1.5B 低负载前向（`r23_15b_fwd_after_ce_raw.txt`）：
  - ORV `loss_ce` = **11.805704116821289** == PyTorch `loss_ce`（逐位相同）；
  - `loss_total_rel` = **4.565e-9**（修前 1.86–1.94e-6）；`aux_rel` = 6.705e-8；
  - `qk_max` max_abs 4.77e-5 / max_rel **1.417e-6**（hidden 残差仍在）；
  - 计时：ORV sec 0.906 vs PyT 0.391（CE 多一次 D2H/CPU 计算；小 N 可接受）。

### 2.2 测试

```
pytest -q tests/test_chunked_ce.py tests/test_v3_pretrain.py
→ 27 passed, 1 failed（test_schedule_cfg_and_resume_check：_sched_cfg 返回额外键
  min_lr_ratio / total_steps；Round 22 已见，未改 _sched_cfg，与 CE 无关）
```
Round 22 的 60 passed / 1 failed（同一调度测试）不变。

## 3. 旁支发现（不是 loss 主因，但记录）

- **PyTorch 当前 `model_v3.RMSNorm` 用的是 `torch.linalg.vector_norm`（2026-10-19 改的）**，
  不是 Round 19 文档里写的 `x.pow(2).mean` 路径。ORV `V.rmsnorm_orv` 与 `pow.mean` **逐位 0**，
  与当前 PyTorch `vector_norm` 路径有 **1.06–1.95e-7 max_rel**（随机 128×1024/2048×64 等
  5 个形状，eq 70–85%）。`rms_vecnorm_probe.py` 把 ORV RMSNorm 临时替换为
  vector_norm 公式（35 次调用、中间最大差 4.77e-7），全模型 total **最后一位不变** →
  对 loss 残差贡献 < 1 个 float32 ULP；但这是**真实的算子级不对齐**，后续如果要把
  hidden/QKmax 压到 1e-7，应把 RMSNorm 前向也改成 vector_norm 语义（需要新的归约 kernel）。
- Round 22 的 attention flatten 改动保留：它把 attention 模块误差压到 2e-7，虽不改变
  loss 主因，但减少了 hidden 残差；是否进正式版仍需回归（见 Round 22 文档）。

## 4. 限制 / 下一步

1. **只覆盖 `N*V <= 32M`**：d1024 与 1.5B 低负载（N=128,V=96000→12.3M）已走新 CE；
   满配置 B4×1024×96000 ≈ 393M 仍走旧 `rt.ce_fwd` → 满配置 loss_rel 仍会 ~1e-6。
   下一步：把 numpy fp32 CE 做成**按行分块**（避免 1.5GB 整块 D2H/内存）覆盖大 N，
   或重写 CUDA `ce_fwd/ce_bwd` 用准确 `expf/logf` + PyTorch 的 mean 归约顺序。
2. **未覆盖 ignore_index 路径**（`_cross_entropy_cuda_ignore` 仍走旧 ce_fwd/ce_bwd）；
   SFT 有 ignore 的 batch 仍是旧 CE。
3. **CE backward** 新公式用同一 ex/s 的 `(p-onehot)/N`，还没与 PyTorch CE backward
   逐张量对拍；`test_chunked_ce.py` 通过（主要测 CPU/语义）。
4. `qk_max_rel` 1.4e-6、hidden rel_rms ~1e-6 仍在；RMSNorm vector_norm 差异是下一个
   算子级候选；attention 的 softmax/RoPE 1-ulp 也仍在。
5. 1.5B 仍只做低负载 forward；backward/gnorm/优化器、满配置 benchmark（V100 WHEA）、
   AMP fp16 / sorted / ce_chunk512 / grad_ckpt 对拍仍未做。
6. 仅本地改动 + 本地 commit；未 push、未发版；推理仍停着（V100 空）。
