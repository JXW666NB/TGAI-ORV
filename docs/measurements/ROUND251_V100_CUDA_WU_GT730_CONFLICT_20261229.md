# R251（2026-12-29 18:15–18:20）：V100 CUDA 被 Windows Update 的 GT 730 旧驱动顶掉 —— 根因与即时恢复

> 现象：用户 GPU-Z 截图显示 Tesla V100-PCIE-32GB 驱动 573.96，但 **Computing → CUDA 未勾选**、显存类型/容量 Unknown/0 MB。
> 结论：**不是 GPU-Z 误报，也不是 V100 再次硬件损坏**。是 12:19 Windows Update 为机器上的 GeForce GT 730 自动安装
> 2020 年旧驱动（27.21.14.5671）时，覆盖了 System32 的 CUDA/NVML 用户态 loader，并把 `nvlddmkm` 服务指向旧内核驱动包，
> 导致正在运行的 573.96 驱动与旧用户态 DLL 不匹配。已做**可回滚即时恢复**（未重启），CUDA/torch 已恢复，但**重启前仍需清理
> GT 730 旧驱动并禁止 WU 自动装驱动**，否则下次重启/WU 可能复发。

## 1. 根因证据（只读诊断）

| 项 | 实测 |
| --- | --- |
| GPU-Z 截图 | V100-PCIE-32GB，Driver 573.96，CUDA 未勾选、显存 Unknown/0 MB |
| `nvidia-smi` | `Failed to initialize NVML: Unknown Error`（rc=255） |
| torch 2.6.0+cu124 | `cuda.is_available()=False`；警告 `driver too old (found version 11010)` |
| `ctypes nvcuda.dll`（System32） | `cuDriverGetVersion=11010`（CUDA 11.1）、`cuInit=999`、`cuDeviceGetCount=0` |
| System32 `nvcuda.dll` / `nvml.dll` | 版本 **27.21.14.5671**（2020/10/07），size 2,508,528 / 1,023,216；CreationTime **2026/12/29 12:19:08** |
| 573.96 包（`nv_dispwi.inf_amd64_cfb8a7de442a1704`） | `nvcuda_loader64.dll` 32.0.15.7396（3,944,680 B）、`nvml.dll` 8.17.15.7396；`nvcuda64.dll` 32.0.15.7396；`nvlddmkm.sys` 32.0.15.7396 |
| 旧包（`nv_dispi.inf_amd64_1c83a5d7cffd7bff`） | 2026/12/29 **12:19:11** 创建；`nvlddmkm.sys` 27.21.14.5671（2020/10/07）；`oem32.inf` 12:19:15 创建 |
| `nvlddmkm` 服务 ImagePath（12:19 后） | `\SystemRoot\System32\DriverStore\FileRepository\nv_dispi.inf_amd64_1c83a5d7cffd7bff\nvlddmkm.sys`（**旧 27.21.14.5671 包**） |
| PnP 设备 | V100 绑定 `oem12.inf` 32.0.15.7396（Status OK, problem 0）；GT 730 实例 `PCI\VEN_10DE&DEV_1287...\6&1DD41D3D&0&0000020A` 绑定 `oem32.inf` 27.21.14.5671，**Error / CM_PROB_NEED_RESTART**；另两个 GT 730 为 CM_PROB_PHANTOM |
| 事件 | 12:19:22/23 `UserPnp 20003` 为 GT 730 安装 `nvlddmkm`/`NVDisplay` 服务；12:19:24 WU 安装完成；12:03/11:57 WU 下载更新；12:28:09/10 `nvlddmkm` Event 54（警告）；`RebootRequired` 置位 |
| 硬件仍在的证据 | 直接用 573.96 包的 `nvml.dll`：`nvmlInit_v2 rc=0, count=1, name=Tesla V100-PCIE-32GB`；V100 PnP Status OK |
| 附带发现 | `C:\Windows\System32\drivers\nvlddmkm.sys` 为 32.0.15.8088（580.88，2025/7/29）残留；当前 ImagePath 已不走它（无实际影响，但建议清理） |

**时间线**：12/28 18:26 安装 573.96（oem12）→ 12/29 11:52 冷启动，R247 验证 CUDA/TGAI GO 全过（约 11:55–12:10）→ **12:19 Windows Update 为 GT 730 安装旧驱动 27.21.14.5671**，覆盖 System32 的 `nvcuda.dll`/`nvml.dll` 并把 `nvlddmkm` ImagePath 指向旧包 → 此后 CUDA/NVML 失效（GPU-Z 截图即此状态）。

## 2. 即时恢复（18:18，可回滚，未重启）

备份位置：`D:\orv_r133\_r250_cuda_backup_20261229\`（旧 `nvcuda.dll`/`nvml.dll` + `nvlddmkm_service.reg`）。

1. 关闭两个 GPU-Z 进程（占用 `nvcuda/nvml` 导致覆盖 PermissionError；kill 后复制成功）。
2. `System32\nvcuda.dll` ← 573.96 包 `nvcuda_loader64.dll`；`System32\nvml.dll` ← 573.96 包 `nvml.dll`。
3. `HKLM\SYSTEM\CurrentControlSet\Services\nvlddmkm\ImagePath` ← `\SystemRoot\System32\DriverStore\FileRepository\nv_dispwi.inf_amd64_cfb8a7de442a1704\nvlddmkm.sys`。
4. 验证（重启前运行内核仍是 573.96）：
   - `nvidia-smi`：**Driver 573.96 / CUDA Version 12.8**，V100-PCIE 32768 MiB，30°C，150→151 MiB used，No running processes；
   - `ctypes nvcuda.dll`：`cuDriverGetVersion=12080`、`cuInit=0`、`count=1`、Tesla V100-PCIE-32GB 32626 MiB；
   - `torch 2.6.0+cu124`：`cuda.is_available()=True`，`matmul(1024,1024)` 返回 `-23049.001953125` 成功；
   - ECC：volatile single/double 0；Aggregate RF double-bit **3**（与 R247 相同，未增加）；PCIe Gen3 x16。

## 3. 残留风险（重要）

- **GT 730 旧驱动仍安装**（oem32.inf / 27.21.14.5671），其 present 实例处于 `CM_PROB_NEED_RESTART`；两个 phantom GT 730 条目仍在。
- `RebootRequired` 已置位；**下次重启或 WU 再次安装 GT 730 驱动时，可能把 `nvlddmkm` ImagePath 与 System32 loader 再改回旧版，CUDA 会复发**。
- `System32\drivers\nvlddmkm.sys` 580.88 残留文件仍在（当前未被 ImagePath 使用）。
- 目前只恢复了 CUDA/NVML 两个用户态文件；GT 730 旧包可能还覆盖了其它共享显示 DLL（V100 为 TCC 计算卡、GameViewer 虚拟显示正常，暂未见影响）。

## 4. 建议的永久修复（待用户确认后执行）

1. 禁用/移除 GT 730 的 old 驱动绑定：`pnputil /disable-device`（present 实例）→ `pnputil /delete-driver oem32.inf /uninstall /force`；若本地显示器经 GT 730，可让其使用 Microsoft Basic Display Adapter（或确认不需要本地显示）。
2. 清理 phantom GT 730 旧条目（可选）；删除 `System32\drivers\nvlddmkm.sys` 580.88 残留（或重装一次 573.96 让其覆盖）。
3. 禁止 Windows Update 自动装驱动：设置策略 `ExcludeWUDriversInQualityUpdate=1` / 关闭设备安装的 WU 驱动搜索（按用户偏好）。
4. **重启后复验**：`nvidia-smi` 573.96 / CUDA 12.8、torch CUDA matmul、ECC volatile 0；确认 GT 730 不再回装。
5. 若暂不清理：**不要重启**；如必须重启，重启后先检查 `System32\nvcuda.dll` 版本与 `nvlddmkm` ImagePath，若再被改回旧包，重新执行 §2 即可恢复（脚本：`_r52_5090\fix_cuda_r250.py`，本机 staging，未提交）。

## 5. 复现/诊断脚本（staging，未入 git）

`_r52_5090/diag_cuda_20261229.py`、`diag_cuda2_20261229.py`、`diag_cuda3_20261229.py`、`diag_cuda4_20261229.py`、`diag_cuda5_20261229.py`、`diag_cuda6_20261229.py`、`fix_cuda_r250.py`。
