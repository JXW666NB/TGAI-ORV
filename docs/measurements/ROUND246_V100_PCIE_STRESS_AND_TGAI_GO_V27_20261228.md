# R246 — V100 PCIe 压力测试 + TGAI GO（`.TG`）V2.7 推理：PCIe 链路/DMA 正常；GO GPU 路径不可用，CPU 回退正常

日期：2026-12-28　硬件：Tesla V100-PCIE-32GB（driver **573.96**，Windows 10 19045，torch 2.6.0+cu124）
软件：**TGAI GO 1.2.2**（`D:\tgai\TGAI-GO-wt\python`）+ `D:\tgai_gguf\TGAI_NB_V2.7.tg`（v3）/
`D:\tgai\models\V2.7\TGAI_NB_V2.7_v4.tg`（v4）

## 0. 一句话结论

- **PCIe 链路与 DMA 路径正常**：Gen3 x16 满速、`Replays Since Reset = 0`、无 WHEA/PCIe AER 事件；
  直连 cudart 的 H2D/D2H 大块拷贝 64/256/512 MiB 全部通过，**13.06–13.43 GB/s**，ECC volatile 保持 0。
- **TGAI GO + `.TG` 的 CPU 推理正常**（V2.7 v3/v4 均为 3–4 s 生成 32 token，输出通顺）；
  **GPU 路径在此卡上不可用**：默认/产线 GPU 引擎都在 **CUDA 初始化阶段报 illegal memory access** → 自动回退 CPU；
  唯一能跑完 GPU forward 的旧 `libtgai_engine_gpu.dll` 输出**乱码**。
- 结合 R244/R245（580.88 与 573.96 两版驱动下，纯 PyTorch/Triton 均失败、且 573.96 冷启动后直接触发
  uncorrectable ECC），**主因仍是 GPU/SM（寄存器文件）硬件故障，不是 PCIe**；用户计划的“拆机重插 GPU +
  重装驱动 + 彻底冷启动”值得做一次作为最后物理排除，若仍失败则应 RMA/换卡。

## 1. 起点：R245 后的粘滞 ECC 状态

R245 在 573.96 冷启动后由纯 PyTorch `matmul 1024/2048` 触发 `uncorrectable ECC`，之后：

- 新进程 `torch.cuda.init(); torch.cuda.synchronize()` → `CUDA error: uncorrectable ECC error encountered`；
- 直接 cudart `cudaSetDevice(0)` → `cudaError 214 (cudaErrorECCUncorrectable)`；
- `nvidia-smi`：`ecc.errors.uncorrected.volatile.total = 1`，`Register File double-bit volatile = 1`、`aggregate = 3`。

Windows 上 `nvidia-smi --gpu-reset` 不可用（`Option --gpu-reset is not recognized`），因此执行了普通重启：
`22:32:19` 发起，`LastBoot = 2026-12-28 22:32:38`；恢复后 ECC volatile 清零，GPU 可重新初始化。

## 2. PCIe 压力测试（纯 DMA，不经 SM 计算内核）

### 2.1 链路状态

- `PCIe Generation Max 3 / Current 3`（`Device Current 3 / Device Max 3`，`Host Max 4`——V100 本身最高 Gen3，正常）；
- `Link Width Max 16x / Current 16x`；
- `Replays Since Reset = 0`，`Replay Number Rollovers = 0`（压测前后均 0）；
- 22:32 重启后，System 日志无任何 `nvlddmkm` / `WHEA` / `Microsoft-Windows-PCI` / `pci` / `nhi` 事件
  （事件日志只出现 18:09–18:16 的 `nvlddmkm` Event ID 13 与 22:24:56 的 ID 14，均在 22:32 重启之前）。

### 2.2 拷贝压测

用 `D:\llama-cpp-cuda\cudart64_12.dll` 直接调用 `cudaMallocHost` / `cudaMalloc` /
`cudaMemcpyAsync`（stream 0）/ `cudaStreamSynchronize`，**不经过 PyTorch 与任何 SM kernel**；
首/中/尾哨兵字节校验通过；逐次同步检查 CUDA 错误。

| 大小 | 方向 | 次数 | 用时 | 带宽 | 校验 |
|---|---|---:|---:|---:|---|
| 64 MiB | H2D | 40 | 0.205 s | **13.06 GB/s** | OK |
| 64 MiB | D2H | 40 | 0.204 s | **13.15 GB/s** | OK |
| 256 MiB | H2D | 30 | 0.616 s | **13.07 GB/s** | OK |
| 256 MiB | D2H | 30 | 0.599 s | **13.43 GB/s** | OK |
| 512 MiB | H2D | 20 | 0.821 s | **13.07 GB/s** | OK |
| 512 MiB | D2H | 20 | 0.819 s | **13.11 GB/s** | OK |

- 约 **83–85%** PCIe 3.0 x16 理论上限（15.75 GB/s），双向对称、稳定；
- 全程 `probe_status = PASS (no CUDA errors)`；ECC volatile 压测后仍为 **0**；
  Aggregate Register File double-bit 保持 **3**（历史累计，未增加）；Replays 仍为 **0**。

### 2.3 判读

在这块卡上，**PCIe 链路训练（Gen3 x16）、AER/重放计数、主机↔显存大块 DMA 都没有异常**。
这不能 100% 排除插槽/供电接触在别的工况下出问题，但没有“PCIe 链路错误”的证据；
而 R244/R245 的失败发生在 SM 计算 / PyTorch/Triton kernel 内部并伴随 Register File ECC 计数增长，
更符合 GPU 自身（SM/寄存器文件）故障。

## 3. TGAI GO + `.TG` V2.7 推理实测

引擎：`tgai_go 1.2.2`（`D:\tgai\TGAI-GO-wt\python`），`TGAI_ENGINE=cuda`、`TGAI_USE_GPU=1`、
`TGAI_KV_REUSE=1`、`TGAI_THINK_LEVEL=off`；prompt = `你好，请用一句话介绍一下你自己。`，
`max_tokens=32, temperature=0.3, top_k=40, top_p=0.9`，`threads=8`。

生产配置参考（本地文档）：
- 12-04 基线（`docs/measurements/V100_INFER_BASELINE_20261204.md`）：`tgai_server.py` +
  `D:\tgai_gguf\TGAI_NB_V2.7.tg`（v3）+ `D:\tgai\libtgai_engine_gpu.dll`；当时 88–119 tok/s、输出正常。
- 12-05 产线（`docs/measurements/PROD_RESTORE_FP16_20261205.md`）：11450 =
  `run_tgaigo_server.py -m D:\TGAI\models\V2.7\TGAI_NB_V2.7_v4.tg --dll D:\TGAI\libtgai_engine_gpu_fp16.dll`；
  当时 120–168 tok/s、输出正常。

### 3.1 结果总表

| # | 配置 | GPU 结果 | 实际生成 | 输出 |
|---|---|---|---|---|
| 1 | 默认 GO CUDA（自动选 `libtgai_engine_gpu_kvslot.dll`，10-13 构建）+ `TGAI_NB_V2.7.tg`（v3） | **FAIL**：`[CUDA-SLOT] slot 0: KV k alloc failed (an illegal memory access was encountered) cap=8192 need=8192` → `slot pool init FAILED -> refusing to run GPU forward` → 自动回退 CPU | CPU：加载 29.88 s，生成 2.85 s | `你好，我叫艾瑞，很高兴认识你。` |
| 1b | 同上，复跑 | 同上，**可重复** | CPU：加载 25.99 s，生成 2.70 s | `嗨！你好呀<UNK>很高兴认识你！✨` |
| 2 | 显式 CPU（`TGAI_ENGINE=cpu`，CPU DLL）+ v3 | 不启用 GPU（显存保持 10 MiB） | CPU：加载 0.94 s，生成 3.01 s | `你好，我是TGAI，由JXW训练出来的AI助手。我主要通过文本和数据为`（32 token 截断） |
| 3 | 小模型对照 `mini_cm.TG`（6 层/d=192/128 ctx，复制到 ASCII 路径）+ 默认 GO CUDA | **GPU TAKEN OVER**（成功） | GPU：加载 0.28 s，生成 0.16 s，显存 368 MiB | `不对…不不都看`（测试小模型，无质量意义；证明小模型 GPU 路径可跑） |
| 4 | `libtgai_engine_gpu.dll`（**11-09** 构建，193,536 B；12-04 基线同款）+ v3 | **GPU TAKEN OVER**（成功，无 CUDA 报错） | GPU：加载 25.99 s，生成 0.30 s，显存 14,285 MiB | **乱码**：`inspire麴roughlyupdatedcircurepresentativeperiods琍partsEnvironmentfavorDetails甄revolinsp` |
| 5 | 生产 12-05 组合：`TGAI_NB_V2.7_v4.tg` + `libtgai_engine_gpu_fp16.dll` | **FAIL**：同 #1 `KV k alloc failed (illegal memory access)` → GPU forward 被拒 → 回退 CPU | CPU：加载 22.34 s，生成 3.88 s | `你好，我是一个人工智能语言模型，可以自主创作文本，并执行各种任…`（32 token 截断） |
| 6 | 纯 PyTorch 数值对照（GO GPU 测试之后） | **FAIL**：`elementwise 2M fp32` → `illegal memory access`；matmul 64 / sum 继承该错误，未能完成数值比对 | — | — |

失败时的关键日志（#1 / #5 相同）：

```
[CUDA-SLOT] slot 0: KV k alloc failed (an illegal memory access was encountered) cap=8192 need=8192
[CUDA-SLOT] default slot full-size KV alloc failed
[CUDA] slot pool init FAILED -> refusing to run GPU forward
[tg_load] GPU forward: CPU fallback (tg_cuda_load failed ...)
GPU backend 未启用: tg_cuda_load failed ...
```

### 3.2 判读

- **CPU 路径（GO + `.TG`）正常**：v3 / v4 模型都能加载并生成通顺中文；加载快（权重 mmap/懒加载）到
  首 token 约 3–4 s（32 token 上限），说明模型文件、分词、模板、采样链路是好的。
- **默认 GO GPU 路径与产线 fp16 路径都在 GPU 初始化阶段失败**：均报 `KV k alloc failed
  (illegal memory access)`，随后 GO 按设计回退 CPU（安全，但意味着这一轮 11450 若直接起在这张卡上
  也会以 CPU 运行）。
- **小模型能走 GO GPU**（0.16 s 生成），而 28 层 / 8192 ctx 的 V2.7 初始化即失败 —— 与 R244 的
  “Triton 53 block OK / 54 block FAIL、单 block 写 1M OK”、R245 的“fill 1M OK / matmul 1024 ECC”
  的**随规模/并发触发**的模式一致。
- **#4 乱码需谨慎归因**：该 `libtgai_engine_gpu.dll` + v3 模型组合就是 12-04 基线（当时输出正常），
  现在能跑完 GPU forward 但输出乱码，且没有抛 CUDA 错误；之后纯 torch `elementwise 2M` 再次非法访存。
  乱码**可能是 GPU 静默算错**，但当前驱动是 573.96（12-04 基线时通常为 580.88），也不能完全排除
  GO 旧 DLL/驱动兼容问题；无论哪种，**这块卡当前不能用于可信的 GPU 推理**。
- 本次没有启动或停止任何产线服务/端口（11435/11440/11441/11450 未监听、未触碰），全部为一次性进程，
  测试结束已退出（仅剩 `v100_ops_agent.py`，PID 8356）。

### 3.3 测试后状态

- `LastBoot = 2026-12-28 22:32:38`；显存回到 10 MiB；ECC volatile = **0**；
- Aggregate：Register File **double-bit = 3**（历史累计，Device Memory 0，single-bit Device Memory 1）；
- `Replays Since Reset = 0`；22:32 之后无 nvlddmkm / WHEA / PCIe 事件；
- 直接 cudart `cudaSetDevice(0)` 返回 0（这次未粘滞），但纯 torch `elementwise 2M` 仍非法访存。

## 4. 结论与给拆机重插方案的建议

1. **PCIe 不是当前证据指向的原因**：链路 Gen3 x16、Replays 0、无 AER/WHEA、13 GB/s DMA 压测通过、
   压测期间 ECC 不变。拆机重插 GPU/检查供电接触作为最后物理排除可以做，但预期不要把“PCIe 链路”当作
   主要修复点；重点仍是 **GPU 本体（SM/寄存器文件）**。
2. **拆机建议**：完全断电并等电容放电；检查/清理 PCIe 金手指与插槽；**同时检查 V100 的辅助供电线
   （8-pin）是否插紧、有无氧化/松动，电源功率与线缆是否足够**；若主板有另一条直连 CPU 的 x16 插槽可换槽
   验证；重装后 **彻底冷启动**（拔电 30 s 以上）。
3. **驱动**：只装一个支持 V100 的版本（573.96 或 580.88 均可，二者都已验证过“装好但卡仍失败”），
   装前用 DDU/卸载清干净旧驱动，装后校验设备管理器/`nvidia-smi` 与签名。
4. **重装后复测顺序**（在再次出现不可纠正 ECC 前把轻的测完）：
   - ① `nvidia-smi -q` ECC volatile=0、Register File double-bit 是否仍增长；
   - ② 纯 torch：`fill_ 1M/4M`、`randn 1M`、`matmul 512/1024/2048` + `gpu_numeric_check`（CPU 对拍）；
   - ③ Triton grid 阈值（可选）；
   - ④ 直连 cudart PCIe DMA 压测（本文件 `cuda_copy_probe.py`）；
   - ⑤ 生产 GO GPU 推理：`TGAI_NB_V2.7_v4.tg` + `libtgai_engine_gpu_fp16.dll`（或 12-04 基线组合），
     在**非产线端口**（如 11452）起 `tgai_server.py`/`run_tgaigo_server.py`，验证 `GPU TAKEN OVER`、
     输出通顺、显存符合基线（fp16 约 8 GiB）、随后关闭测试服务；同时跑一次 `TGAI_ENGINE=cpu` 对照。
5. 若拆机重插 + 干净驱动 + 冷启动后仍出现 illegal memory access / uncorrectable ECC，则基本可定案为
   **该 V100 卡硬件故障**，建议 RMA/送修/换卡，不再在其上跑训练或生产推理。

## 5. 证据文件

- 本机 staging（`_r52_5090/`）：
  - `cuda_copy_probe.py` / `cuda_copy_probe_out.txt`（PCIe DMA 压测 PASS）
  - `pcie_stress_out.txt`（重启前 torch 版压测因粘滞 ECC 未能开始）
  - `r246_v27_infer.py` / `r246_v27_infer_gpu_out.txt` / `r246_v27_infer_gpu2_out.txt`（默认 GO CUDA + CPU 回退）
  - `r246_v27_infer_cpu.py` / `r246_v27_infer_cpu_out.txt`（显式 CPU）
  - `r246_go_mini2_out.txt`（小模型 GO CUDA 成功）
  - `r246_go_altdll_out.txt`（11-09 `gpu.dll` + v3 → GPU forward 乱码）
  - `r246_go_prod_fp16_out.txt`（产线 v4 + fp16 DLL → 初始化失败、CPU 回退）
  - `gpu_numeric_check_out.txt`（纯 torch 数值对照前即非法访存）
  - `r246_final_state_out.txt` / `r246_final_state2_out.txt`（最终 ECC/PCIe/事件/进程状态）
  - `r246_go_dll_inspect_out.txt` / `r246_go_api_probe_out.txt`（GO 引擎选择、DLL 构建时间）
- V100：`D:\orv_r133\r246_go_infer_any.py`、`D:\orv_r133\_r246_mini_cm.TG`、
  `D:\orv_r133\_r246_alt_dll.log`、`D:\orv_r133\_r246_prod_fp16.log`。
- 参考：`docs/measurements/V100_INFER_BASELINE_20261204.md`、`docs/measurements/PROD_RESTORE_FP16_20261205.md`、
  `docs/measurements/ROUND244_V100_DRIVER_REINSTALL_AND_TORCH_FAIL_20261228.md`、
  `docs/measurements/ROUND245_V100_573_96_COLD_ECC_CONFIRMED_20261228.md`。

> 注：本文件中的“乱码”仅是实测输出记录；对“硬件静默算错 vs GO DLL/驱动兼容”的归因保留区分，
> 但“该 V100 存在不可纠正 ECC/RF 硬件故障、不能继续用于训练或可信 GPU 推理”的结论不受影响。
