# Round 45：满配置 B4×48 2-step 尝试 → V100 主机在 step0 中段意外重启（硬件）

> 目标：在 Round43/44 满配置 step0 成功基础上，跑 `--stop-at 2`（`TG_CE_FAST=1`）验证第 2 步
> 稳定性/loss 曲线。**结果：V100 主机的 Windows 在运行开始约 83s 后意外重启，2-step 未完成**；
> 与 2026-12-16 R17 满配置多步期间 WHEA MCE 重启同类。未重试（避免反复打坏主机）。

## 1. 经过（可核对）
- 启动：2026-12-21 22:23:35（本机时间），命令：
  `bench_v3_15b.py --mode full_off --stop-at 2 --work D:\orv_work\bench15b_full_off_r44s2 --timeout 1200`
  env `TG_CE_FAST=1`；真实语料只读、`--no-final-save`；推理保持停止；V100 空。
- 本机 wrapper 收到 **`client_loop: send disconnect: Connection reset`**（SSH 断）。
- 复查 V100：
  - `Win32_OperatingSystem.LastBootUpTime = 2026/12/21 22:24:57`；系统日志
    `Kernel-Boot`：`上一次关机的成功状态为“false”`；`Kernel-General` 22:24:58 重新初始化启动。
    ⇒ 主机在启动后 **~83s** 意外重启（此时 build ~23s+scan ~7s，刚进 step0 的 micro-batch，
    尚未写出 train_log 行；`bench15b_full_off_r44s2/train_log.jsonl` 0 字节，无 result.json）。
  - 重启后：V100 9 MiB used / 32618 free；无 v3_pretrain/bench/推理/ka_loop 进程；
    `D:` 31.87 GiB free。
  - WHEA-Logger 当前仅保留 2026-12-16 10:41:32 与 2026-11-23 20:23:59 两条 fatal MCE（CPU core,
    Bus/Interconnect Error, APIC 0）；本轮重启未留下新的 WHEA 事件（可能日志未落盘/原因不同，
    只能确认“非正常关机重启”）。
- 之前同一满配置 step0 已成功两次：R43 exact 594.49s、R44 fast 313.78s；说明硬件是间歇性不稳定。

## 2. 结论 / 处理
- **满配置多步（≥2 stepping）在本 V100 主机上不可靠**：有 2026-12-16 step0 后 WHEA、本轮 step0
  中段意外重启两条独立证据；需要硬件排查（供电/散热/CPU/PCIe）或换机后才能做满配置多步与长稳。
- 没有证据表明本轮是 ORV 数值错误（崩溃前无任何 ORV/CUDA 异常栈、无 NaN 日志；主机直接重启）；
  与 R17 的硬件事件同类。
- 按用户「允许实际硬件上的物理误差」：接受该限制，不再重试满配置多步；现有可复现证据：
  - 满配置 B4×48 step0（exact + fast，均成功）；
  - 1.5B seq1024 2-step（B1 low-load，exact 与 PyT 对拍、fast 端到端）；
  - 1.5B seq128 2-step + grad_ckpt；
  - 小模型 CSA 6 步等。
- 不把“满配置多步完成”写入任何完成声明；保留为硬件阻塞项。
- 清洗：本轮后删除了我们自己的 diag 目录（diag_var_*/diag_data_*/旧 aborted bench）；
  V100 空闲，推理保持停止（用户要求），未启动训练任务、未 push/发版。
