# R223 — 5e6 AMP 崩溃的根因：**V100 硬件 ECC 不可纠正错误**（不是软件内存 bug）

## 决定性证据

### 1. compute-sanitizer memcheck（detached 长跑，accum=1，stop 12，14:17:15 起）

日志 `D:\orv_r133\_r221_diag\san_acc1_long.log`（9583 B）：

```
========= COMPUTE-SANITIZER
========= Program hit CUDA_ERROR_ECC_UNCORRECTABLE (error 214) due to "uncorrectable ECC error encountered"
          on CUDA API call to cuMemAlloc_v2.
...
========= Program hit CUDA_ERROR_ECC_UNCORRECTABLE (error 214) due to "uncorrectable ECC error encountered"
          on CUDA API call to cuMemGetInfo_v2.
...
========= ERROR SUMMARY: 2 errors
```

—— 不是 invalid read/write（memcheck 2 步内 0 错），而是驱动直接报 **ECC 不可纠正**。

（附带：抛 CudaError 的报错文本里含 `\ufffd` → 控制台 GBK 编码抛 `UnicodeEncodeError`；只是报错路径的显示问题。）

### 2. nvidia-smi ECC 计数

```
ecc.errors.uncorrected.volatile.total = 1
ecc.errors.corrected.volatile.total   = 0
```
`nvidia-smi -q -d ECC`：
```
Volatile  Double Bit: Register File = 1, Total = 1     (Single Bit 全 0)
Aggregate Single Bit: Device Memory = 1
          Double Bit: Register File = 2, Total = 2
```
→ **寄存器堆（Register File）出现 double-bit（不可纠正）ECC 错误**。

### 3. Windows 系统事件日志（nvlddmkm）

```
13:33:16 id=13 ×4      （今天）
00:40:40 id=13 ×3
00:10:17 id=13         （昨晚 5e6 崩溃时段）
```
时间与各次 700/716 崩溃对得上。

## 结论

- 这几天 5e6 的崩溃（`cuMemsetD32Async` rc=700 / `cuMemcpyDtoHAsync` rc=700 / `cuMemcpyDtoHAsync` rc=716 / `cuCtxSynchronize` rc=700，
  位置从 optimizer init → step0/1/3/6 → backward sync → cross_entropy d2h 随机）**不是 ORV 的软件内存 bug**，
  而是**这块 V100 的硬件 ECC 故障**：寄存器堆 double-bit ECC → 随机的非法访存/错位地址/ECC 报错。
- 之前"5e6 多步不稳、默认 amp 10 步能跑"的解释不再成立：5e6 只是当时跑得最多、暴露最充分的配置；
  硬件错误是随机的。**R203 的 5e6 单步数值结论（median 0.27%）不受影响。**
- 已尝试/排除：blocking（可跑 3 步）、accum=1（第 8 步也崩 → 与 accum 无关）、memcheck（0 invalid access，直接撞上 ECC 214）、
  pool/f16 缓存台帐（未发现异常）。

## 建议

1. **重启 V100 / 换卡**（volatile 计数归零）后再跑 5e6；若 ECC 计数再增长 → 卡确实坏了，别再拿它做长跑。
2. 在健康卡上重跑 `tools/v100_amp_diag_r221.py noblock5e6`（accum 48, stop 4）即可确认是否还有软件 bug。
3. 不要在 ECC 计数 > 0 的卡上采信任何"随机崩"的归因（会误杀正常配置）。

## 相关文件

- `tools/v100_amp_diag_r221.py`（repro/default_min/block1e8/adamw/noblock5e6/noblock5e6_acc1 + `--stop`）
- `_r221_diag/san_acc1_long.log`（ECC 记录）、`_r221_diag/noblock5e6_acc1/run.log`（acc1 第 8 步崩的 traceback）
- `docs/measurements/ROUND221_…`、`ROUND222_…`（前两轮诊断）


## R224 addendum（2026-12-27 重启后，重要修正）

用户 14:26:32 远程重启了 V100，ECC volatile 计数归 0（driver 580.88）；但**崩溃照样发生**：
非 blocking 5e6 崩 3 次（init alloc/memset rc=700、step0 后 d2h rc=716），
**非 blocking + 默认 min_out 也崩**（29.4s, mul_bcast8 rc=700），而 blocking 的 default_min 通过 1 步。

⇒ 本页「硬件 ECC 是根因」的结论**不足**：ECC 214 只是重启前抓到的一个症状；
「不是 5e6 的事」已由 default_min_noblock 证伪——共同因素是**非 blocking（异步执行）**，指向 580 驱动 / 卡状态。
详见 `ROUND224_POST_REBOOT_NONBLOCK_20261227.md`。
