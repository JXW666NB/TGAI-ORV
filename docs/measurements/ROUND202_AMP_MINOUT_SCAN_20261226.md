# R202 — `TG_FP16_MIN_OUTPUT` 阈值扫描（同初值 1 步）：1e7 时 grad 分布和 PyT amp16 一样干净（median 0.07%）

接 R201 更正。全是 V100 同初值（`_r185_pytinit_params`）1 步 amp gemm，只改 `TG_FP16_MIN_OUTPUT`（默认 262144），
其余同 R196/R199（batch4×accum48, muon, seed42, gdump 到 `_r20x_gdump_*`）。

| 配置 | min_out | K | step0 loss | gnorm | gnorm vs fp32 | median\|r−1\|* | 步时 |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp32 | — | — | 11.69687853 | 0.77589293 | 0 | — | 90.0s |
| amp 默认 | 262144 | ∞ | 11.69695298 | 0.79816120 | **+2.87%** | 5.06% | **70.9s** |
| amp K≤1280 (R199) | 262144 | 1280 | 11.69699550 | 0.76651945 | −1.21% | 4.02% | 81.7s |
| amp minout 2e6 | 2000000 | ∞ | 11.69703553 | 0.754 | **−2.8%** | (未比) | 75.2s |
| amp minout 5e6 | 5000000 | ∞ | 11.6968805 | 0.781 | +0.66% | (未比) | 80.2s |
| amp minout 1e7 | 10000000 | ∞ | 11.69687871 | 0.776931999 | **+0.13%** | **0.07%** | (未单独记) |
| amp minout 1e8 | 1e8 | ∞ | 11.69687853 | 0.77589293 | 0 | — (逐位=fp32) | — |

\* median |r−1| 来自 gdump 逐参数比（`_r202_cmp` 对 `_r202_gdump_orv_amp_minout1e7`：total ratio **1.0010**、r>1.1: 0 个、r<0.9: 7 个；
所有类别都在 0.993–1.005，`res_gn_attn/res_w_attn` **1.000**、`ln_f` 1.000）。

## 读法
- **minout=1e7 时 ORV amp 的 grad 质量 = PyT amp16**（median 0.07% vs PyT 0.06%；总比 1.0010 比 PyT 1.0068 还好）。
  → 不是「fp16 必然差」；是**哪些 GEMM 走 fp16** 的问题。
- 阈值扫描**非单调**：2e6 是 −2.8%，5e6 是 +0.66%，1e7 是 +0.13%，默认 +2.87% → 没有单个「坏 GEMM」，
  更像是多类 fp16 GEMM 的系统性误差互相抵消/叠加（哪几类进 fp16 决定偏差方向与大小）。
- 安全但几乎没加速：minout1e7 把绝大多数 forward/dW GEMM 都挡回 fp32（1e7 以上只剩 lm_head 等），
  所以「质量」与「速度」目前不是同一个配置能满足的——**阈值不是最终答案**。
- 值得注意：PyT amp16 的 gnorm 也是 +0.68%（总比 1.0068），它也有 0.7% 级别偏差，只是 per-param 分布很集中（median 0.06%）。
  → 「总 gnorm 比 1.007」本身不算异常；ORV 异常的是 **per-param median 5%**。

## 工程：低流量通道协议（`tools/v100_ops_bg.py`，本轮新增）
- 背景：send_and_collect 要在 90–300s 的 run 期间每 8s poll → 几十个请求 → 又把 ntfy 桶打空 →
  TIMEOUT 但任务其实已经跑完（r201 就是这样，后来 single GET 查到文件）。
- 另发现 agent 的 **结果可能丢**：`seen.add(mid)` 在 `_handle` 之前；如果 `_handle` 或 `_send_result` 抛异常（例如 429），
  except 后该命令已进 seen → 永远不会重发结果（r202 第一次发送就没收到回复）。
- `v100_ops_bg.py sendpy <file> [timeout]`（只 POST 1 次）→ 本地干等 → `collect [--since 6m]`（只 GET 1 次）。
  实测：sendpy → sleep 20 → collect，r202_check / r202_cmp 都一次成；r203/r204 run 用 sleep 130 → collect 也成。
  → 每个 run 只要 2–4 个 ntfy 请求（vs 原来 ~20–40）。

## 证据（V100）
- `_r202_orv_amp_minout1e7/`、`_r202_gdump_orv_amp_minout1e7/`（1e7，有 gdump）
- `_r203_orv_amp_minout5e6/`、`_r204_orv_amp_minout2e6/`（有 gdump，未比）
- 本机：`_r52_5090/r201_run_minout.py`（1e8 模板）、`r202_*`、`r203_*`、`r204_*`；`tools/v100_ops_bg.py`
