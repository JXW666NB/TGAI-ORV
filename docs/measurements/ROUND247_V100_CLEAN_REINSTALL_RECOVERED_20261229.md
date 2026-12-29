# R247 — V100 拆机重插 + 干净重装 + 彻底冷启动后恢复：纯 torch / PCIe DMA / TGAI GO GPU 推理全部通过

日期：2026-12-29　硬件：Tesla V100-PCIE-32GB（driver **573.96**，`oem12.inf` / `nv_dispwi.inf` 32.0.15.7396，
Windows 10 19045，torch 2.6.0+cu124）
现场：用户完成物理清理（拆机、断电、重新插拔 GPU、彻底重装驱动、完全冷启动）；
`LastBoot = 2026-12-29 11:52:40`。用户 GPU-Z 截图：ECC Memory 已启用，Single/Double-Bit Errors = 0，
PCIe x16 3.0 @ x16 3.0，驱动 32.0.15.7396（573.96）。

## 0. 一句话结论

**清理/重插 + 干净重装 + 冷启动后，这块 V100 全面恢复：**
纯 torch `fill 1M/4M`、`matmul 256/512/1024/2048`、数值对拍、PCIe DMA 压测（13 GB/s）、
以及 **TGAI GO GPU 推理**（产线 v4 `.tg` + `libtgai_engine_gpu_fp16.dll`；12-04 基线 v3 `.tg` +
`libtgai_engine_gpu.dll`）全部通过，输出通顺中文。
之前 R244/R245 的失败（illegal memory access / uncorrectable ECC）**更可能是 GPU 插接/供电接触或上电状态问题**，
而非芯片永久损坏；但历史 `Aggregate → Register File double-bit = 3` 计数仍在，需持续观察是否复发。

## 1. 恢复后的初始状态（11:52:40 启动后）

- `nvidia-smi`：573.96，显存 10 MiB，温度 25°C，利用率 0%，无进程；
- ECC：Volatile 全 0；Aggregate：Single-bit Device Memory = 1，**Double-bit Register File = 3**（历史累计），
  Device Memory double-bit = 0；
- PCIe：Gen3 x16（Device Max 3 / Current 3，Host Max 4），`Replays Since Reset = 0`、`Replay Number Rollovers = 0`；
- 启动后 System 日志：**无 nvlddmkm / WHEA / Microsoft-Windows-PCI / pci / nhi 事件**；
- 仅 `v100_ops_agent.py` 一个 python 进程；无 llama-server / GO server / 训练进程。

## 2. 纯 PyTorch 验证

### 2.1 `gpu_torch_sanity.py` — ALL OK

`zeros10 / ones10 / empty10_fill / empty1m_fill / empty0.5g_fill / empty0.5g_zero / empty0.5g_add / empty8g_alloc`
全部 OK（此前 R244 在 `empty1m_fill` 即失败）。

### 2.2 `gpu_torch_size_probe.py` — 全部 OK

`fill 10 / 1k / 10k / 100k / 500k / 1M / 4M`、`randn 1M`、`arange 1M`、`copy 1M`、
**`matmul 256 / 512 / 1024 / 2048` 全部 OK**（此前 `matmul 1024/2048` 直接触发 `uncorrectable ECC`，
`arange 1M` / `mm 256` 也失败）。

### 2.3 `gpu_numeric_check.py` — ALL_PASS（与 CPU 参考对拍）

| 用例 | 结果 |
|---|---|
| elementwise 2M fp32 | max_abs_err = **0.000e+00**（逐位一致） |
| matmul 64 fp32 | max_abs_err 7.629e-6，allclose(1e-3, 1e-4) = True |
| matmul 128 fp32 | max_abs_err 2.098e-5，True |
| matmul 256 fp32 | max_abs_err 3.052e-5，True |
| matmul 512 fp32 | max_abs_err 6.104e-5，True |
| sum 100k fp32 | cpu = gpu = −457.984375（abs_err 0） |

`SUMMARY: ALL_PASS`；测试期间/之后 ECC volatile 0。

## 3. PCIe DMA 压测（直连 cudart，不经 SM）

| 大小 | 方向 | 次数 | 带宽 | 校验 |
|---|---|---:|---:|---|
| 64 MiB | H2D / D2H | 40 | 13.06 / 13.15 GB/s | OK / OK |
| 256 MiB | H2D / D2H | 30 | 13.07 / 13.17 GB/s | OK / OK |
| 512 MiB | H2D / D2H | 20 | 13.07 / 13.17 GB/s | OK / OK |

`probe_status = PASS (no CUDA errors)`；ECC volatile 压测前后均 0；Replays 0。

## 4. TGAI GO + `.TG` GPU 推理（恢复后）

引擎：`tgai_go 1.2.2`（`D:\tgai\TGAI-GO-wt\python`），`TGAI_ENGINE=cuda`、`TGAI_USE_GPU=1`、
`TGAI_KV_REUSE=1`、`TGAI_THINK_LEVEL=off`，`threads=8`。

### 4.1 产线 12-05 组合：`TGAI_NB_V2.7_v4.tg` + `libtgai_engine_gpu_fp16.dll` — 成功

- **首测**：`GPU backend: TAKEN OVER (GPU forward; model resident in VRAM)`；加载 **24.69 s**；
  prompt `你好，请用一句话介绍一下你自己。`（max_tokens=48, temp=0.3）→ **0.71 s**：
  `你好！✨ 我是一个人工智能语言模型，可以回答各种问题，提供自然语言处理、智能问答等功能…`
- **多 prompt 复测**（UTF-8 Python 脚本，避免 PowerShell 编码问题）：加载 **20.95 s**，`GPU TAKEN OVER`：
  | Prompt | 参数 | 用时 | 输出 |
  |---|---|---:|---|
  | 你好，请用一句话介绍一下你自己。 | 64 tok, temp 0.3 | 0.66 s | `嗨，我是 TGAI，由 JXW 独立研发的中英双语模型。我拥有超强的编程能力，可以在多种编程语言和框架上完成复杂的任务。` |
  | 用一句话解释什么是机器学习。 | 96 tok, temp 0.2 | 0.93 s | `机器学习是一种人工智能领域的分支，它通过数据训练和学习算法，使计算机能够自动地从数据中发现模式和规律。…` |
  | 写一个 Python 冒泡排序函数，只给代码。 | 160 tok, temp 0.2 | 1.34 s | 中文通顺，但代码有错且被 160 token 截断（与 CPU 对照同为模型能力问题，见 4.4） |

### 4.2 12-04 基线组合：`TGAI_NB_V2.7.tg`（v3）+ `libtgai_engine_gpu.dll`（11-09 构建）— 恢复

- `GPU backend: TAKEN OVER`；加载 **28.13 s**；prompt 同上（max_tokens=48, temp=0.3）→ **0.65 s**；
  输出为通顺中文（PowerShell 重定向导致 UTF-16/GBK 双重编码，还原后确认通顺；R246 时此组合输出乱码）。
  （该次日志 `r247_baseline_gpu.log` 中文本地还原有少量字符损失，但“GPU TAKEN OVER / 0.65s / 通顺中文”可确认。）

### 4.3 此前 R246 的“乱码/初始化失败”对照

- R246 时（清理前）：默认 kvslot DLL 与产线 fp16 DLL 都在 GPU 初始化报 `KV k alloc failed
  (illegal memory access)` → 回退 CPU；11-09 `gpu.dll` 能跑完但输出乱码。
- R247（清理后）：同一产线 fp16 DLL、同一 v4 模型 → `GPU TAKEN OVER`、输出通顺；
  GPU 初始化非法访存消失。⇒ 佐证 R246 的失败是卡/上电状态问题，而非 DLL 永久不兼容。

### 4.4 CPU 对照（v4 模型，`TGAI_ENGINE=cpu`）

- 加载 1.09 s；三 prompt 分别 **3.32 s / 4.68 s / 14.06 s**；输出同样通顺（Prompt 1 内容与 GPU 不同但同义合理）。
- Prompt 3 在 CPU 上也生成错误代码（`def bubble_sort(arr): if len(arr) <= 1: print("排序成功") …`）⇒
  Prompt 3 的代码错误/截断是**模型/采样层面**问题，不是 GPU 算错。
- GPU 生成速度相对 CPU：约 **4–10×** 更快（0.66–1.34 s vs 3.32–14.06 s，含首 token）。

### 4.5 一次无效测试的说明

`_cmd_r247_go2.txt` 以 ASCII 编码写 PowerShell，中文 prompt 被替换为 `??????????????`，
模型对 `???` 的回复 `In this sentence, the following sentences are:` 属于垃圾输入下的输出；
随后用 UTF-8 编码的 Python 脚本（`r247_go_multi.py`）重跑，输出正常（见 4.1）。不是 GPU 异常。

## 5. 全部测试后状态

- `LastBoot = 2026-12-29 11:52:40`；显存回到 10 MiB，ECC volatile 0，32°C，0%（空闲）；
- Aggregate：Double-bit Register File = **3**（历史累计，未增加），Device Memory double-bit = 0；
- PCIe Replays = 0；启动以来无 nvlddmkm / WHEA / PCIe 事件；
- 仅 `v100_ops_agent.py`（PID 4604）运行；本次未启动/修改任何产线服务或训练进程。

## 6. 结论与后续建议

1. **物理清理（重插 GPU/断电/干净重装驱动/冷启动）已解除当前故障**：本轮从最小 torch kernel、
   数值对拍、PCIe DMA 到 TGAI GO 生产组合 GPU 推理、CPU 推理全部通过。
2. 结合 R244/R245（重装驱动与冷启动曾短暂无效，本次彻底断电重插后恢复）及用户历史（购卡 1 周后
   同类问题经 2 次冷重启+重装驱动解决），**更可能是插槽/供电线接触、上电状态或驱动状态累计问题**，
   而非 Register File 永久性损坏；但 `Aggregate → Register File double-bit = 3` 历史计数仍在，
   **不能排除复发**。
3. 建议：
   - 保持 8-pin 辅助供电插紧、机箱/插槽清洁与散热正常；不要带负载频繁热插拔；
   - 持续观察 `nvidia-smi -q` 的 ECC volatile / aggregate（尤其 Register File double-bit 是否再增）
     与 nvlddmkm 事件；若再次出现 illegal memory access / ECC，优先检查电源/线缆/插槽，必要时换槽或 RMA；
   - 在运行 R243 AMP 5e6 10 步或恢复产线 11450 等服务前，先做一轮中等负载稳定性验证（可让训练步自己验证），
     且恢复产线/启动训练需用户明确授权。
4. 当前产线 11435/11440/11441/11450 未监听；本次未启动它们。

## 7. 证据文件

- 本机 staging（`_r52_5090/`）：
  - `r247_state_out.txt`（恢复后初始状态）
  - `r247_torch_sanity_out.txt`、`r247_torch_sizeprobe_out.txt`、`r247_gpu_numeric_out.txt`（纯 torch）
  - `r247_pcie_dma_out.txt`（PCIe DMA）
  - `r247_go_prod_fp16_gpu_out.txt`（产线组合首测成功）
  - `r247_go_multi_gpu_out.txt`、`r247_go_multi_cpu_out.txt`（GPU/CPU 多 prompt 对照）
  - `r247_baseline_gpu.log`（12-04 基线组合恢复；UTF-16 重定向）
  - `r247_final_state_out.txt`（最终 ECC/PCIe/事件）
- V100：`D:\orv_r133\r246_go_infer_any.py`、`D:\orv_r133\_r247_prod_fp16_gpu.log`、
  `D:\orv_r133\_r247_baseline_gpu.log`、`D:\orv_r133\_r247_prod_p2.log`。
- 前置：`docs/measurements/ROUND244_V100_DRIVER_REINSTALL_AND_TORCH_FAIL_20261228.md`、
  `docs/measurements/ROUND245_V100_573_96_COLD_ECC_CONFIRMED_20261228.md`、
  `docs/measurements/ROUND246_V100_PCIE_STRESS_AND_TGAI_GO_V27_20261228.md`。
