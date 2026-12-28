# R243 — V100：AMP `min_out=5e6` 10 步质量尝试（7 步后 CUDA 异常中断）、step1 漂移复核、后端扩展能力契约

日期：2026-12-28　硬件：Tesla V100-PCIE-32GB（driver 580.88，torch 2.6.0+cu124 作 oracle）
模型：V3 1.5B（16L / E=16 / d=1024 / d_ff=1664 / top_k=2 / csa=4，1526.7M）；B4 × accum48 × seq1024；seed42。

## 1. AMP `min_out=5e6`（blocking=1）10 步质量：**7 步完成，step7 崩，未闭环**

命令：`v3_pretrain --preset save_v3_1_5b --amp gemm --grad-ckpt --opt muon ...`
环境：`TG_FP16_MIN_OUTPUT=5000000`、`CUDA_LAUNCH_BLOCKING=1`、`TG_CE_FAST=1`。
输出：V100 `D:\orv_r133\_r243_orv_amp5e6_10_blk\`；本机 `_r52_5090/r243_logs/r243_5e6_blk.log`。

| step | ORV fp32（R192）loss / gnorm | AMP 默认 262144（R192）loss（Δvs fp32） | **AMP 5e6 blocking（R243）loss（Δvs fp32）** / gnorm | PyT fp32（R194） | PyT amp16（R194） |
|---:|---|---|---|---|---|
| 0 | 11.700353 / 0.820 | 11.700650 (+2.97e-4) | **11.700404 (+5.12e-5)** / 0.823 | 11.6701 | 11.6707 |
| 1 | 11.702019 / 0.834 | 11.702275 (+2.56e-4) | **11.701969 (−4.95e-5)** / 0.835 | 11.6706 | 11.6708 |
| 2 | 11.696866 / 0.836 | 11.697271 (+4.05e-4) | **11.697174 (+3.08e-4)** / 0.839 | 11.6674 | 11.6677 |
| 3 | 11.687444 / 0.872 | 11.689782 (+2.34e-3) | **11.687862 (+4.18e-4)** / 0.878 | 11.6654 | 11.6652 |
| 4 | 11.681282 / 0.933 | 11.685107 (+3.83e-3) | **11.681215 (−6.67e-5)** / 0.939 | 11.6532 | 11.6531 |
| 5 | 11.673188 / 0.884 | 11.679013 (+5.82e-3) | **11.673461 (+2.73e-4)** / 0.890 | 11.6434 | 11.6435 |
| 6 | 11.655023 / 0.900 | 11.662319 (+7.30e-3) | **11.656297 (+1.27e-3)** / 0.907 | 11.6248 | 11.6245 |
| 7 | 11.642375 / 0.863 | 11.651114 (+8.74e-3) | **崩（无数据）** | 11.6060 | 11.6060 |
| 8 | 11.614958 / 0.954 | 11.627423 (+1.25e-2) | — | 11.5886 | 11.5885 |
| 9 | 11.587954 / 1.040 | 11.602335 (+1.44e-2) | — | 11.5587 | 11.5588 |

- **前 7 步（0–6）结论**：5e6 的 loss 差从 +5.1e-5 到 +1.27e-3，明显优于默认 262144 的 +7.30e-3（同一步约 5.7× 更小），
  但**仍有缓慢累积**；仅凭 7 步不能判定 10 步质量是否达标，也不能宣布 AMP 质量闭环。PyT amp16 的 10 步差 ≤6e-4。
- **步时**：R243 blocking 112.0/112.4/117.5/118.0/116.9/115.6/113.6s（均值 115.16s）；ORV fp32 均值 97.71s；
  AMP 默认均值 72.21s。blocking 下 5e6 比 fp32 慢约 1.18×，**不是速度改进配置**（非 blocking 的 5e6 在 R204 为 79.9–92.4s，
  但见下）。
- **崩溃现场（step6 之后、step7 backward）**：
  `v3_pretrain.py:2716 (loss*_accum_scale).backward()` → `_checkpoint_layer_multi` 的 `sub.backward(g)` →
  `__init__.py:1588 rt.add(node.grad._gpu, g)` → `cuda.py launch("ewise_add_v4")` →
  `CudaError: cuLaunchKernel(ewise_add_v4) 失败 rc=700 an illegal memory access was encountered`。
  事后 `nvidia-smi`：**ECC uncorrected/corrected volatile 均为 0**，GPU 显存回到 10 MiB，无残留进程。
- **与历史 5e6 对照**：R206 run3（非 blocking，accum48）同样在 step6 之后崩（`_route_quantile` D2H rc=700）；
  R204 run1 停在 step2 后、run2 停在 step0 后。并非每次都在同一步，但 **accum48 + 5e6 至今没有一次完整 10 步**。
- **低成本对照（同一模型/shape/seed，只改 accum）**：
  - `accum=1` + blocking + 5e6：**10 步全部通过**（`_r243_amp5e6_acc1_10`），步时 6.3s，峰值 live 17.01GiB；
    loss 11.6907→11.6911（不同有效 batch，不能与上表数值比）。说明“step 数到 7 必崩”不是简单原因。
  - `accum=2` + blocking + 5e6 两次运行均在 **step0 forward** 崩：
    `v3_csa.csa_forward` → `gemm_nt` → `cublasSgemm_v2 失败 rc=13`（execution failed）。该 GEMM 形状 m×n=1024×256=262144，
    在 5e6 下本来走 **fp32** 路径；而且是首个 forward。两次同点崩、ECC 仍为 0 → 当前 V100/580.88 的 CUDA 执行本身不稳定
    （与 R223/R224 的 700/716/硬件争议一致），**不能把 step7 的 700 单独归咎于 5e6 的逻辑 bug，也不能宣称 blocking 能兜底**。
- **结论（P0-1 AMP）**：
  1. 质量方向上 5e6 明显优于默认 262144（前 7 步证据），**但 10 步未完成，不把 5e6 设为默认，不改 `_FP16_MIN_OUTPUT` 默认值**。
  2. blocking 不能保证稳定（R243 仍 700；acc2 出现 rc=13）；当前 V100/580.88 不适合做满配置 10 步 AMP 结论。
  3. 下一步（需要稳定驱动/卡，或用户协助重装 580 驱动+两次冷重启）：
     重复 R243 至少跑通一次 10 步；同时加 `TG_AMP_DEBUG=1` 逐 step 打 `pool_stats()/f16_cache_stats()` 与
     `cuBLAS` 错误前的最后 kernel，区分“池/影子缓存生命周期 bug”与“驱动/卡异步执行异常”。
  4. **真 AMP（autocast 激活 fp16 + GradScaler 接主路径）仍未完成**；当前 `--amp gemm` 只是 GEMM 输入 fp16、激活/梯度 fp32 的保守路径。

## 2. step1 漂移复核（V100 同初值，R185 数据逐参数重算）

用 R185 的 V100 同初值 2 步 gdump（带参数名，1090 行）重算（`_r52_5090/r243_cmp_v100_r185.py`）：

| 指标 | step0 | step1 |
|---|---:|---:|
| ORV / PyT gnorm（covered 1084） | 0.775893 / 0.776634 → **rel −9.54e-4** | 0.808744 / 0.808755 → **rel −1.33e-5** |
| CE（R184 记录） | 11.66988868 / 11.6701366 → rel −2.1e-5 | 11.67090651 / 11.6706075 → rel +2.6e-5 |
| 逐参数 ratio 中位数 | 0.99993 | 0.999889 |
| 类别 ratio（step1） | — | 大参数类别约 0.990–1.001；最差为 `attn.gate`/`q_norm`/`k_norm` 等梯度极小（1e-5–1e-4）项 |

- **结论**：V100 同初值 2 步**没有复现** R52 在 5090 上的 step1 漂移（loss 1.3e-4 / gnorm 1.07%）；V100 step1 gnorm 差仅 1.3e-5。
- 另发现：R52 的 5090 `gdump_*_s2` 与 `orv_param_names.json` 有 **360/1090 条 numel 不匹配**，
  因此 R183/R52 里按该映射得出的 step1 逐参数结论（如 `attn.k_norm 1.29×`）**不可靠，不能作为归因证据**；
  聚合 loss/gnorm 漂移是真实观测，但逐参数归因未成立。5090 已不可用，无法继续定位。
- 因此：**不能宣称“满配置严格对齐”**；可宣称“V100 同初值 2 步到 step1 仍对齐（gnorm rel −1.3e-5），
  R52 的 5090 step1 漂移是 5090-specific / 未归因，当前无 5090 复现条件”。该风险写入交接。

## 3. 后端扩展能力契约（R243 代码改动，非 AMP 实验）

`python/tgai_go/train/backend.py` 新增：
- `EXTENSION_CAPABILITIES` / `CAPABILITY_PROBES`（`fp16_gemm`、`native_kernels`、`native_attention`、`moe_ops`）；
- `capabilities(inst)` / `supports(inst, cap)` / `require_capability(inst, cap, what=None)`；
- `report(inst)` 增加 `"capabilities"`。

`native_kernels.native_ready()` 现在先检查 `backend.supports(rt, "native_kernels")`：
非 CUDA 后端（如 `TG_BACKEND=numpy_ref`）明确判不可用并让调用方回退，不再依赖“碰巧缺 `free_device_bytes`”；
`native_status()` 增加 `backend` / `capability` 字段。新增 `tests/test_backend_capabilities_r243.py`（6 项）。

验证：`tests/test_backend_capabilities_r243.py + test_backend_coverage.py + test_numpy_backend.py` → **21 passed**。

边界：这层只是**能力契约与门禁**；R226–R242 的算子/原生内核**还没有全部改成按后端分派**，
CUDA 仍是唯一实现；不能据此声称后端抽象补课完成。

## 4. 证据路径

- V100：`D:\orv_r133\_r243_orv_amp5e6_10_blk\{run.log,train_log.jsonl}`、
  `_r243_amp5e6_acc1_10\{run.log,result.json}`、`_r243_amp5e6_acc2_10\run.log`（两次 step0 rc=13 的现场之一）。
- 本机：`_r52_5090/r243_logs/`（R243、R192、R194、R206 日志；R194/R192 为 10 步基线）、
  `_r52_5090/results_v100_r185/`（R185 gdump）、`_r52_5090/r243_cmp_v100_r185.py`、`r243_cmp10.py`、`r243_minout_attr.py`。
- R243 脚本：`_r52_5090/r243_amp5e6_10_driver.py`、`r243_acc1_10_driver.py`、`r243_acc2_10_driver.py`。
