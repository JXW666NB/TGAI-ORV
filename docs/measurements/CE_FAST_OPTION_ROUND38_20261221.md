# Round 38：可选 CUDA fast CE（`TG_CE_FAST=1`）性能路径；默认精确路径不变

> 背景：R36 的 numpy 32-thread CE 在 1.5B seq1024/ce_chunk512 上 fwd+bwd 3.1–3.3s
> （vs PyT 0.75–1.08s）。本轮加入**可选** CUDA CE 快速路径（默认关闭，默认仍走 R36
> 精确 numpy 路径），并测量单算子精度/速度；1.5B 端到端 fast 复测因 **V100 被推理服务占用**
> 未能完成（见 §4，未干扰服务）。
>
> 证据：`r38_ce_fast_bench_raw.txt`、`r38_ce_fast_v1024_raw.txt`、`r38_15b_fast_oom_raw.txt`；
> 脚本：`ce_fast_bench_probe.py`、`ce_cuda_fast_probe.py`；备份：V100
> `cuda.py.bak_r38_cefast`、`__init__.py.bak_r38_cefast`。

## 1. 实现

- `cuda.py` 新增 host `ce_fwd_terms(logits, targets, n, v)`：调已有 `ce_fwd_rows` 内核
  返回 per-row `m + log(sum exp) - logit[target]`（CUDA 256-thread row stats）；
- `__init__._cross_entropy_cuda_numpy`：仅当 `TG_CE_FAST` 为真、且**无 ignore_index**、
  `nvalid==n>0` 时走快路径（默认环境变量为空 ⇒ 完全不进，R36 精确行为不变）：
  1. `ce_fwd_rows` terms → D2H 仅 n 个 float；
  2. CPU 按 `nll_loss_threads(n)` 的 32/64/256/1024 线程与 0..nt-1 串行 total（与 R36 相同）；
     `reduction='sum'` → total，`mean` → total/nvalid；
  3. backward：`ce_bwd`（CUDA, 返回 mean 梯度 `(p-onehot)/N`）× 标量 `scale`；
     sum 时 `scale*N`；mean 时 `scale`；`_acc` 写回 logits.grad。
- ignore_index/其它路径仍走 R36 numpy 精确路径；`reduction` API 不变。

## 2. 单算子精度/速度（V=96000 生产词表；`ce_fast_bench_probe.py`）

| N | 路径 | loss_rel | grad_max_rel | fwd+bwd 秒 |
|---:|---|---:|---:|---:|
| 512 | numpy（默认） | **7.957e-8** | 3.492e-10 | 0.7746 |
| 512 | **TG_CE_FAST=1** | 3.183e-7 | 5.960e-8 | **0.00341**（×227） |
| 1024 | numpy（默认） | **1.594e-7** | 3.492e-10 | 1.5228 |
| 1024 | **TG_CE_FAST=1** | 9.562e-7 | 5.960e-8 | **0.00499**（×305） |

- 快路径 loss 比默认 numpy 差 ~3e-7~1e-6（CUDA row logsumexp vs PyTorch log_softmax 几 ulp）；
  grad max_rel 6e-8 仍优秀。**默认关闭**以保留 R36 的严格精度（loss 逐位/≤1e-7）。
- 小词表 V=1024 测试（`r38_ce_fast_v1024_raw.txt`）：fast loss_rel 1.7e-6~2.05e-6、
  grad 8e-7~1.8e-6（比 V=96000 差）——不建议小词表用 fast；大词表生产收益大。
- 因为 fast 仅影响 loss 数值（~1e-6 级），**不可**用于 strict math 验收；适合做速度探针/吞吐演练。

## 3. 默认精确路径保持

- 未设置 `TG_CE_FAST`：`_cross_entropy_cuda_numpy` 完全走 R36 路径（loss/梯度数字不变）。
- R36 的 1.5B seq1024 2-step（`ce_chunk=512`, grad_ckpt1）结果仍有效：total rel 8.14e-8/8.26e-8、
  gnorm 9.46e-7/1.02e-7、权重 max_rel 8.12e-4。
- 本地 `tests/test_chunked_ce.py` 4 passed；`python -m compileall` 通过。

## 4. 端到端 fast 复测受阻（如实记录）

- 尝试 `TG_CE_FAST=1` 跑 1.5B seq1024 2-step 时，进程在 **PyTorch 优化器 step0** 就 OOM：
  `optim_v3.py:106 zeropower_via_newtonschulz5: X = a*X + B@X`，`Tried to allocate 20 MiB`，
  设备 31.86GiB 仅剩 13 MiB。
- 排查 `nvidia-smi --query-compute-apps`：V100 上有两个**推理服务**进程：
  - PID 9856 `run_tgaigo_server.py ... --port 11450 --think-level off`，8046 MiB；
  - PID 10964 `run_tgaigo_server.py ... --port 11451 --think-level low`，13694 MiB；
  - 两进程创建时间 **2026-12-21 20:51:22**；GPU total used **21.75 GiB / free 10.9 GiB**。
- 这不是本项目进程；**未 kill、未 stop、未做任何干预**。此前（20:44 前）V100 空着；
  20:51 后已被推理服务占用 ⇒ 不能在这张卡上继续 1.5B 实验。
- 因此 fast 路径的 1.5B 端到端速度未测；只测了单算子（§2）。**如要复测，请先与用户确认
  V100/推理服务窗口**。

## 5. 状态

- V100 当前被推理服务（11450/11451）占用；推理已恢复在线（非本代理启动）。
- 本轮未 push、未发版；仅新增可选 fast path（默认 off）。
- 下一步候选：等待用户授权 V100 窗口做最终满配置/ fast 端到端验收；或在 CPU 侧继续审计。
