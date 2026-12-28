# R244 — V100 重装 580.88 + 冷启动后：纯 PyTorch 仍非法访存，卡/GPU 执行状态异常（非 ORV 代码问题）

日期：2026-12-28　硬件：Tesla V100-PCIE-32GB（driver 580.88，torch 2.6.0+cu124，Windows 10 19045）

## 1. 驱动重装（用户要求）

- 安装包：`D:\tgai_drivers\580.88-data-center-tesla-desktop-win10-win11-64bit-dch-international.exe`（707 MB，NVIDIA 数字签名有效）。
- 操作（SYSTEM 计划任务，日志 `D:\tgai_drivers\r243_reinstall.log`）：
  1. `pnputil /delete-driver oem19.inf /uninstall /force` → `delete_rc=0`（旧包 `nv_dispwi.inf` 32.0.15.8088）；
  2. 移除 V100 设备节点/扫描（`no V100 display node`，scan 完成）；
  3. 静默 clean 安装 `-s -clean -noreboot` → `install_rc=0`；
  4. 扫描后 `nvidia-smi` 已恢复 580.88；存在 `PendingFileRenameOperations`。
- 远程重启一次后：`PendingFileRenameOperations` 清空，V100 设备状态 `OK`、驱动包 `oem19.inf` / `nv_dispwi.inf` 32.0.15.8088、`nvidia-smi` 580.88、ECC volatile 0。
- 之后用户手动冷重启（拔电 30s）两次：`LastBoot=2026-12-28 13:55:12`、`2026-12-28 14:32:36`。

## 2. 冷启动后的 ORV 结果（Administrator 通道，非 SYSTEM）

| 配置 | 结果 |
|---|---|
| 5e6 + accum48 + 异步（`_r243c...`） | **step0 forward 崩**：MoE `gather_rows` `cuLaunchKernel rc=700 illegal memory access`；0 步完成 |
| 5e6 + accum1 + 异步（`_r243e_acc1_5e6_10_noblock`） | **10 步全通过**，3.79–4.24s/step，峰值 17.01 GiB |
| 默认 amp 262144 + accum48 + 异步（`_r243e_default_amp_1step_noblock`） | **1 步通过**，70.13s，loss 11.700650，gnorm 0.827，峰值 21.00 GiB |
| 5e6 + accum48 + blocking（重装前 `_r243...blk`） | 前 7 步通过后 step7 崩（`ewise_add_v4 rc=700`；ECC 0） |
| fp32 + accum48 + 异步（`_r243e_fp32_1step_noblock`） | step0 崩 `cuCtxSynchronize rc=700` |

## 3. 决定性对照：**纯 PyTorch**（不经过 ORV 任何代码）在冷启动后仍失败

`gpu_torch_size_probe.py`（每个用例 fresh process，`LastBoot=2026-12-28 14:32:36` 冷启动后、未跑 ORV 前先做 `gpu_torch_sanity.py`）：

| 用例（纯 torch） | 结果 |
|---|---|
| `torch.empty(10).fill_(2)` | OK |
| `torch.empty(1000/10000/100000/500000).fill_(2)` | OK |
| `torch.empty(1_000_000).fill_(2)` | **FAIL：CUDA error: an illegal memory access** |
| `torch.empty(4_000_000).fill_(2)` | **FAIL：CUDA error: misaligned address** |
| `torch.randn(1_000_000)` | **FAIL：illegal memory access** |
| `torch.arange(1_000_000)` / `copy_` 1M | OK（拷贝/生成路径可用） |
| `torch.matmul` 256/512/1024/2048 | **全部 FAIL：`cublasCreate(handle)` → `CUBLAS_STATUS_ALLOC_FAILED`**（2048 为 `NOT_INITIALIZED`） |
| 1M 显存切成 100 个 10k 分块依次 `fill_`（之前一轮测试） | **全部 OK** → 不是坏地址/显存不足，而是单次 kernel 规模一大就出错 |

- 失败时 Windows System 日志出现 `nvlddmkm` **Event ID 13**（多次，与测试失败时间对应）；`nvidia-smi` 仍显示 10 MiB、ECC volatile 0、GPU 温度 30°C。
- 远程重启、冷重启、PnP 禁用/启用 V100 设备均无法让纯 torch `fill_ 1M` / `matmul` 恢复。
- 结论：**驱动已正确重装（580.88），但 V100 在纯 PyTorch 最小 kernel 上就非法访存，问题在卡/GPU 执行状态（或该卡与当前驱动/固件的底层兼容），不是 ORV 代码或 AMP 5e6 逻辑 bug。** ECC volatile 0 不能排除硬件故障；`fill` 分块对照排除了“坏地址/容量不足”。

### 3.1 不是 V100 架构不支持（2026-12-28 追加核对）

- 官方 Release Notes（[580.65.06 Linux / 580.88 Windows](https://docs.nvidia.com/datacenter/tesla/tesla-release-notes-580-65-06/index.html)）：
  - 「API Support」写明 R580 支持 CUDA 13.x for **Maxwell, Pascal, Volta, Turing, Hopper, Ampere, Ada**；
  - 支持的操作系统含 **Windows 10 22H2**（本机 19045）；
  - Volta/V100 在 R580 的 passthrough 支持列表内；R580 是最后一个支持 Volta 的 LTS 分支。
- 本地 PyTorch：`torch 2.6.0+cu124`，`torch.cuda.get_arch_list()` = `['sm_50','sm_60','sm_61','sm_70','sm_75','sm_80','sm_86','sm_90']`（**含 sm_70**）；`get_device_capability(0)=(7,0)`。
- 历史实测：同一张 V100、同驱动 580.88、同 torch 2.6.0+cu124 在 12/26–12/27 跑过 PyTorch fp32/amp16 10 步对照（R184/R192/R194）和 R230 的 torch 算子对照，说明不是静态的架构/版本不兼容；本会话还能运行小规模 torch/Triton kernel。
- 独立 Triton 3.2.0（不经过 PyTorch elementwise 内核）对照：
  | 用例 | 结果 |
  |---|---|
  | Triton fill 10k / 50k 元素（10/49 个 block） | OK |
  | Triton fill 1M / 4M 元素（977/3907 个 block） | FAIL illegal memory access |
  | Triton `grid=53` × 1024 元素/block | OK |
  | Triton `grid=54` × 1024 元素/block | FAIL |
  | Triton `grid=100` × 1 元素/block | OK |
  | Triton `grid=1000` × 1 元素/block | FAIL |
  | Triton `grid=1` 单 block 循环写 1M 元素 | OK |
  → 小规模 kernel 可执行、单 block 写 1M 也可执行；“并发 block/工作量大”时才非法访存，不符合“架构不被支持”（那会在加载/编译阶段报 no kernel image / sm_70 not compatible）。
- **ECC 计数**：`nvidia-smi -q -d ECC` 在冷启动后仍显示 `Aggregate → Double Bit → Register File = 2`（volatile 为 0）；R223 早先 compute-sanitizer 也抓到过 ECC uncorrectable。按 NVIDIA/云厂商 V100 ECC 处理判据，Register File/L1/L2 double-bit >0 属于硬件错误、应联系技术支持或换卡。
- 保留：网上有 580 系列驱动在 V100 上出现非法访存的报告（如 Ubuntu 570 回退可解），**完全排除 580.88 驱动回归还需要换驱动/换卡对比**；但 Register File double-bit=2 + 同驱动历史可跑 + 跨框架并发失败三点，硬件故障是首要解释。

## 4. 处置建议

1. **停止在这块 V100 上继续跑 R243 AMP 10 步/任何训练**（结果不可信，且可能反复触发故障）。
2. 优先：更换 V100 卡或送修（Register File double-bit 属不可纠正类）；或换一台可用机器继续 AMP 5e6 10 步闭环。
3. 若想最后确认是否 580.88 驱动回归：在换卡前可试一版 570/575 LTS 数据中心驱动（V100 最后支持分支是 580；580.159.04 亦有报告称 CUDA 13 不适用于 V100，但 CUDA 12 软件应可用）；这只能作为排除项，不能再把 580.88 重装当修复手段。
4. 保留软件侧已有成果：R243 前 7 步 5e6 数据、acc1 10 步通过、默认 amp 1 步通过（证明 5e6 质量方向更好，但 10 步仍待稳定 GPU 复跑）；R243 文档与后端能力契约已提交。

## 5. 证据/脚本

- V100：`D:\tgai_drivers\r243_reinstall.log`、`D:\orv_r133\_r243c_orv_amp5e6_10_noblock\run.log`、
  `_r243e_acc1_5e6_10_noblock\`、`_r243e_default_amp_1step_noblock\`、`_r243e_fp32_1step_noblock\`、
  `_r243f_amp5e6_acc2_async\run.log`、`_r243f_fp32_acc2_async\run.log`、`fill_probe.cu`。
- 本机 staging：`_r52_5090/r243_reinstall.log`、`r243_reinstall_580.bat`、`driver_probe_admin.py`、
  `driver_verify_after.py`、`gpu_torch_sanity.py`、`gpu_torch_size_probe.py`、`gpu_torch_chunk_probe.py`、
  `gpu_torch_kernel_controls.py`、`gpu_highmem_stress_torch.py`。
