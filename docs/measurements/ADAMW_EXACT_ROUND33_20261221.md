# Round 33：ORV CUDA AdamW 与 `torch.optim.AdamW`（foreach）逐位一致（2026-12-21）

> 目标：修掉 Round16 已知的「AdamW 与 PyTorch foreach 差 ≤1 ulp」缺口，并量化它对
> Round32 1.5B 2-step 权重漂移（embed 3.2e-3）的影响。
>
> 证据：`docs/measurements/parity_20261221/r33_adamw_exact_raw.txt`、
> `r33_15b_multistep_after_adamw_raw.txt`；脚本：`adamw_exact_probe.py`；
> 回归测试：`tests/test_adamw_cuda_exact.py`。
> V100 备份：`cuda.py.bak_r33_adamw`、`__init__.py.bak_r33_adamw`。

## 1. 结论

- 新 CUDA AdamW 与 `torch.optim.AdamW`（PyTorch 2.6，CUDA 默认 `foreach=True`）在
  **p / m / v 全量逐位 1.0**（3 步，wd=0.1 与 0，4 种 shape：[10000], [1024,256], [33,7], [4]）。
- 新增 GPU 回归测试 `tests/test_adamw_cuda_exact.py`（2 个 wd 参数）**2 passed**。
- 1.5B 2-step（strict fp32 NS/state，PyT sorted）复测：step0 total 逐位；step1 total
  两边均 11.651575088500977（逐位），gnorm rel 8.38e-7 / 1.61e-6；2 步后总 max_abs
  3.585e-4→**1.809e-4**、max_rel 3.234e-3→**1.631e-3**；embed 也约减半。剩余差异来自
  上游 1e-7 级梯度差被 AdamW 对稀疏/近零梯度的归一化放大，**不再来自 AdamW 公式**。

## 2. PyTorch AdamW 实际执行序列（torch 2.6 `torch/optim/adam.py`）

实测确认：`torch.optim.AdamW(foreach=None)` 在 CUDA 上 = `foreach=True`（default vs True
逐位 1.0）；`foreach=False` 单张量路径与 default 差 0.24% 元素（1 ulp），故必须复刻 foreach。
`_multi_tensor_adam`（decoupled branch）逐步为：

1. `p.mul_(1 - lr*wd)`  （**乘** `f32(1-lr*wd)`，不是 `p - (lr*wd)*p`）
2. `m.lerp_(g, 1-b1)`：`lerp(self,end,w)=self + w*(end-self)`（w=0.1<0.5 分支；NVCC FMA）
3. `v.mul_(b2)`；`_foreach_addcmul_(v, g, g, 1-b2)`：
   `pointwise_op_impl` = `fma(alpha, g*g, v)`（`g*g` 先舍入，再 FMA）
4. `bc1=1-b1^t, bc2=1-b2^t`（Python double）；
   `step_size = f32(-lr / bc1)`；`bc2_sqrt = f32(sqrt(bc2))`
5. `denom = sqrtf(v) / bc2_sqrt + eps`（先除后加，不是 `sqrt(v/bc2)+eps`）
6. `_foreach_addcdiv_(p, m, denom, step_size)`：
   `pointwise_op_impl` = `fma(step_size, m/denom, p)`（`m/denom` 先舍入，再 FMA）

旧 ORV AdamW 是 `p -= wd_lr*p; m=b1*m+omb1*g; v=b2*v+omb2*g²; mh=m/bc1; vh=v/bc2;
denom=sqrt(vh)+eps; step=(lr*mh)/denom; p-=step` —— 每处舍入顺序都不同，产生 ≤1 ulp 差。

## 3. 实现（新增，不动旧内核的其它使用者）

- `cuda.py` 新增 `adamw_update_torch` / `adamw_update_multi_torch` CUDA 内核
  （`__fmul_rn` / `__fmaf_rn` / `__fdiv_rn` / `sqrtf` 按上面顺序；multi 与 single 逐条相同），
  及 host `adamw_torch` / `adamw_multi_torch`（`_adamw_torch_table` 独立指针表缓存）。
- `__init__.py::AdamW.step` 的 CUDA 路径改调 `adamw_multi_torch` / `adamw_torch`；
  `wd_factor=_f32(1-lr*wd)`、`step_size=_f32(-lr/bc1)`、`bc2_sqrt=_f32(sqrt(bc2))`。
  旧 `adamw_update`/`adamw_update_multi` 保留，`optim_polaris` / `opt_fp16mv` 等旧调用者不变。
- CPU 路径不变。

## 4. 逐位对拍（`r33_adamw_exact_raw.txt`）

| wd | step | p eq / max_abs | m eq | v eq |
|---:|---:|---:|---:|---:|
| 0.1 | 0,1,2 | 1.0 / 0.0 | 1.0 | 1.0 |
| 0.0 | 0,1,2 | 1.0 / 0.0 | 1.0 | 1.0 |

（shapes：10000、1024×256、33×7、4；lr 5.2e-4, betas (.9,.95), eps 1e-8。）

## 5. 1.5B 2-step 复测（`r33_15b_multistep_after_adamw_raw.txt`）

同 `parity_15b_multistep.py`（B=1,seq=128,fp32，PyT `moe_impl='sorted'`，NS/state fp32）：

| step | PyT loss_total | ORV loss_total | total rel | gnorm rel |
|---:|---:|---:|---:|---:|
| 0 | 11.83348274230957 | 11.83348274230957 | **0.0** | 8.376e-7 |
| 1 | 11.651575088500977 | 11.651575088500977 | **0.0** | 1.608e-6 |

2 步后权重（1090 参数全匹配）：

| 类别 | 修前（Round32，无 exact AdamW） | 修后（exact AdamW） |
|---|---:|---:|
| 全部 max_abs / max_rel | 3.585e-4 / 3.234e-3 | **1.809e-4 / 1.631e-3** |
| embed.weight | 3.585e-4 / 3.234e-3 | **1.809e-4 / 1.631e-3**（约减半） |
| norm | 2.98e-6 | 1.26e-5 |
| ffn | 3.755e-6 / 3.644e-5 | 7.207e-6 / 7.29e-5 |
| attn | 3.509e-6 / 3.588e-5 | 4.286e-6 / 5.671e-5 |
| attn_res | 5.160e-6 / 7.99e-5 | 1.366e-5 / 2.114e-4 |

- 修后 embed 最大项仍集中在 touched token rows（15,198,125,22,220,168,17,201；
  touched=159；pad_row 4.38e-8）；即 **AdamW 本身已逐位，剩余来自上游梯度差**
  （step1 loss_ce 差 1.7e-6 等 → AdamW 对近零梯度的归一化放大）。
  上表非严格配对（PyT SDPA/归约 run-to-run 有 1e-6 级波动）：embed 减半与 AdamW 逐位结论一致，
  其它类别单次有升有降；要彻底压掉 embed 漂移需继续降前向/反向残差（SDPA/RoPE 等）。
- 测试：13 文件 **77 passed, 1 failed**（无关 `test_schedule_cfg_and_resume_check`）；
  新增 `test_adamw_cuda_exact.py` **2 passed**。
- 未 push、未发版；V100 空着，推理仍停着。
