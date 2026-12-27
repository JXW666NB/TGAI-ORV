# R224 — 重启后复测：ECC 清零但崩依旧；**默认 min_out（非 blocking）也崩** ⇒ 不是 5e6 的事，非 blocking 才是共同因素

## 背景
用户 14:26:32 远程重启了 V100（`LastBootUpTime`）。重启后 `ecc.errors.uncorrected.volatile.total`
= 0 / `corrected.volatile` = 0。driver = **580.88**。
（用户说明：这类问题需要「重装 580 驱动 + 两次冷重启」才能解决，目前只能先远程重启。）

## 重启后的实测（全部在同一 session：V100 / D:\orv_r133）

| # | 配置 | 结果 |
|---|---|---|
| A | `noblock5e6`（非 blocking, min_out=5e6） | 40.9s 崩：optimizer init → `rt.zeros` → `_alloc` → `_raise_alloc_failed` rc=700 |
| B | `noblock5e6` | 29.2s 崩：`cuMemsetD32Async` rc=700（optimizer init） |
| C | `default_min`（**blocking=1**, min_out 默认 262144） | **通过**：step0 `loss=11.700650 gnorm=0.827 105.6s peak_live=21.00GiB`，rc=0 |
| D | `noblock5e6` | step0 正常（loss 11.700404 / gnorm 0.823 / 79.856s）→ 第 2 步 backward 崩 `cuMemcpyDtoHAsync rc=716 misaligned`：`_comb.backward()` → … → `__init__.py:2204 bw: np.asarray(g.to_numpy())` |
| E | **`default_min_noblock`（非 blocking, 默认 262144）** | **29.4s 崩**：step0 forward 起手 `cuModuleGetFunction(mul_bcast8) rc=700`（steps 0） |
| F | 纯 18 GiB `rt.zeros((1<<28,)) × 18`（非 blocking） | **通过**：`alloc+zero 18GiB ok 18` |

（新增 diag 模式 `default_min_noblock`：blocking=False, minout=None, opt=muon, stop=1。
`git` 拉取第一次 Connection reset，重试后成功。）

## 结论（修正 R223）

1. **不是 5e6 的问题**：重启后非 blocking 下**默认 min_out 也崩**（E）。5e6 只是此前跑得最多的那个配置。
2. **共同因素是「非 blocking」**：blocking 的 C 通过（1 步）；此前阻塞版 5e6 也过 3 步。非 blocking 的 A/B/D/E 全崩。
3. 崩溃位置依旧随机（init 的 alloc/memset、step0 后的 d2h、step0 forward 的 kernel 查找）→ 像异步执行/驱动层问题，
   而不是某个固定算子的逻辑 bug；纯 18 GiB alloc+memset 非 blocking 正常 → 不是简单「大显存」。
4. **R223 的 ECC 结论要降级**：重启前 compute-sanitizer 确实抓到 `CUDA_ERROR_ECC_UNCORRECTABLE (214)`，
   nvidia-smi 也显示过 volatile uncorrected=1 / Register File double-bit；**但重启后 ECC 计数一直为 0，崩溃照样发生**。
   → ECC 是（当时）出现的症状之一，不能解释重启后的全部崩溃；「5e6 内存 bug」与「硬件 ECC」两个结论都不成立/不足。
5. 现在的证据更指向**驱动 580.88 + 这块 V100 的异步执行异常**。用户说的处置（重装 580 驱动 + 两次冷重启）与证据一致。
   **期间若必须跑训练**：`CUDA_LAUNCH_BLOCKING=1` 能通过（约慢 40%：105–118s vs 80s），权宜之计。

## 下一步
- 用户：重装 580 驱动 + 两次冷重启（或换卡）后，重跑这条链确认：
  `tools\v100_amp_diag_r221.py default_min_noblock`（应 1 步过）→ `noblock5e6`（应过）→ 再看 5e6 的 10 步。
- 我：等驱动/卡恢复后，继续 5e6 的 10 步质量验证；期间不做新的 5e6 结论。
