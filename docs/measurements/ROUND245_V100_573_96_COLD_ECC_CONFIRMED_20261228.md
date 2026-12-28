# R245 — V100 换装 573.96（R570 LTS）+ 冷重启：纯 PyTorch 触发 **uncorrectable ECC**，硬件故障定案

日期：2026-12-28　硬件：Tesla V100-PCIE-32GB（Windows 10 19045，torch 2.6.0+cu124）

## 0. 一句话结论

按用户建议从 580.88 降级到 **573.96（R570 数据中心 LTS，CUDA 12.8，支持 Volta/V100）** 并做普通重启 + 拔电 30s 冷重启后，
**纯 PyTorch（不经过 ORV）`matmul 1024/2048` 直接报 `CUDA error: uncorrectable ECC error encountered`**；
`nvidia-smi` 的 `Volatile → Double Bit → Register File` 从 0 变为 **1**，`Aggregate → Register File double-bit` 从 2 增到 **3**。
⇒ **V100 卡/寄存器文件（SM SRAM）硬件故障，已非驱动/架构/ORV 问题；应停用并换卡/送修。**

## 1. 573.96 安装

- 下载：`https://us.download.nvidia.com/tesla/573.96/573.96-data-center-tesla-desktop-win10-win11-64bit-dch-international.exe`
  （NVIDIA CDN 需带 `Referer: https://www.nvidia.com/`；682,670,912 B，Authenticode `Valid`，NVIDIA Corporation）。
- 卸载旧驱动：`pnputil` 删除 `oem12.inf`（旧 GT730 27.x，已失效/phantom）与 `oem19.inf`（580.88 nv_dispwi），`delete_rc=0`；
  清理设备节点/扫描后 `-s -clean -noreboot` 静默安装 → `install_rc=0`。
- 安装结果：新包 `oem12.inf` / `nv_dispwi.inf` 32.0.15.7396；`nvidia-smi` 显示 **573.96**、V100 32GB、ECC volatile 0。
- 普通重启（`LastBoot=2026-12-28 18:27:01`）后纯 torch `empty(1M).fill_` 仍失败；用户再拔电 30s 冷重启
  （`LastBoot=2026-12-28 18:36:22`）。

## 2. 冷重启后纯 PyTorch（不经过 ORV）实测

`gpu_torch_size_probe.py`（每项独立进程）：

| 用例 | 结果 |
|---|---|
| `empty(10/1000/10000/100000/500000/1000000/4000000).fill_(2)` | **全部 OK**（冷启动后本轮 fill 路径恢复） |
| `randn(1_000_000)` | OK |
| `arange(1_000_000)` | **FAIL illegal memory access** |
| `copy_` 1M | OK |
| `matmul 256` | **FAIL `cublasCreate` → `CUBLAS_STATUS_NOT_INITIALIZED`** |
| `matmul 512` | OK |
| `matmul 1024` | **FAIL：`CUDA error: uncorrectable ECC error encountered`** |
| `matmul 2048` | **FAIL：`CUDA error: uncorrectable ECC error encountered`** |

安装后的 `gpu_torch_sanity.py`（冷启动后立刻单独跑）仍在 `empty(1M).fill_` 失败；随后 size probe 中 `fill 1M/4M` 通过、
matmul 触发 uncorrectable ECC —— **故障随负载/内核间歇出现，属硬件级不稳定**。

## 3. ECC 计数变化（决定性证据）

`nvidia-smi --query-gpu=...,ecc.errors.uncorrected.volatile.total,...` 冷启动后 matmul 失败后：

- `ecc.errors.uncorrected.volatile.total`：**0 → 1**
- `nvidia-smi -q -d ECC`：
  - Volatile → Double Bit → **Register File = 1**（此前为 0），Total=1；
  - Aggregate → Double Bit → **Register File = 3**（此前为 2）；
  - Device Memory double-bit 仍为 0。
- 说明不是显存地址坏，而是 **GPU 寄存器文件（SM SRAM）发生不可纠正 ECC 错误**；这类错误会表现为非法访存、
  `cublasCreate`/kernel 随机失败，与 R223（compute-sanitizer 曾报 ECC uncorrectable）和 R244 的纯 torch/Triton
  并发失败完全一致。

## 4. 结论与处置

1. **架构不支持、驱动版本、ORV/AMP 5e6、PyTorch 版本均可排除**：
   - 官方 R580 release notes 支持 Volta/V100 + Win10 22H2；573.96（R570 LTS）同样支持 V100；
   - torch 2.6.0+cu124 含 `sm_70`；同卡同驱动历史跑过 PyTorch 10 步对照；
   - 现在换到 573.96 + 2 次冷启动后，纯 torch 直接给出 **uncorrectable ECC error** 且计数增长。
2. **该 V100 卡需要 RMA/送修/更换**；在更换前不要再跑训练、R243 或任何基准测试，以免结果不可信或扩大硬件损伤。
3. R243 的 5e6 前 7 步 / acc1 10 步 / 默认 amp 1 步质量数据仍有效保留；AMP 10 步闭环需等可用卡后重跑。
4. 现场证据：V100 `D:\orv_r133\_r243*`、`D:\tgai_drivers\r245_reinstall_573.log`；本机 `_r52_5090/` 下
   `_cmd_dl_573.txt`、`r245_reinstall_573.ps1`、`gpu_torch_sanity.py`、`gpu_torch_size_probe.py`、`read_r245_log.py`。
