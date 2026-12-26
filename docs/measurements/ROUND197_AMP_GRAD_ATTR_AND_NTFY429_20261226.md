# R197 — 通道真相（ntfy 429，不是隧道）+ 同初值 amp-vs-fp32 逐参数梯度归因（结构化偏差）

> ⚠ **R201 更正**：本文件里「同初值 amp step0 loss +0.027」为口径错误（loss vs ce_loss）；正确为 +7.44e-5。其余（per-param 梯度表、类别表、ntfy 429 根因）有效。

## 1. 通道诊断：不是内网穿透，是 ntfy 限流 429

- 用户在 UU 远程开了终端；`终端远控` 窗口显示 **已连接 / DESKTOP-5F9M8MB** → 隧道正常。
- 旧 agent **没死**：PID 738760（今早 9:25 起）仍在跑 `v100_ops_agent.py --loop`，CommandLine 正常。
- `D:\orv_ops\agent.err` 尾部全是：`[v100_ops_agent] poll error: HTTPError: HTTP Error 429: Too Many Requests`
  → **ntfy.sh 限流**（今天消息/poll 太多）。ping 偶尔通是因为偶有令牌；py 请求多半拿不到响应。**不是盘满导致 py 挂**（%TEMP% 在 C: 有 36.5GB）。
- 处理：在 UU 终端里 `创建新的终端会话` → session2（原 session1 被一个挂起的 `Invoke-WebRequest` 卡住，Ctrl+C 无效）。
  在 session2 里 `Stop-Process 738760` → 新起 agent **PID 161396**，`--interval 8 --since 30s`（2s→8s，7.5 req/min，原 30/min），日志重定向到 `C:\Users\Administrator\AppData\Local\Temp\agent2.{err,out}`。
  重启后 `agent2.err` 仍出现 429 → 限流未解除 ⇒ 本轮改用 **UU 终端直接跑命令**（base64 写文件 → `C:\Python311\python.exe`）。
- **盘满仍未清**（用户指示先看隧道；`wmic`：D: free 2.6MB / 870.9GB）。清理前先看清单、不动模型库/语料库。

## 2. 同初值 amp-vs-fp32：逐参数梯度归因（`_r196_gdump_orv_amp/g.rank0.step0` vs `_r185_gdump_orv/g.rank0.step0`）

整体：gnorm 0.77589 → 0.798（+2.8%）；逐参数范数之和 10.8364 → 11.0330（1.0181×）。
**median |r−1| = 5.08%**；r>1.1: 28 个，r<0.9: 105 个（1090 里，8 个 fp=0）。

类别（sqrt(sqsum) amp/fp32，极端两端）：

| 偏小 | 比值 | 偏大 | 比值 |
|---|---:|---|---:|
| ln_f | **0.246** | router | 1.113 |
| L*.wq | **0.477** | L*.csa.wk | 1.090 |
| L*.res_gn_attn | 0.505 | L*.csa.wq | 1.083 |
| L*.res_w_attn | 0.507 | L*.wk | 1.072 |
| L*.csa.gate | 0.746 | L*.res_gn_mlp | 1.072 |
| L*.S1 / S2 / S3 | 0.954 / 0.959 / 0.967 | L*.res_w_mlp | 1.071 |
|  |  | L*.W1.5 / W1.3 | 1.069 |

逐参数最偏（|log r| 最大，fp>0）：
`layers.14.csa.wq 0.05`, `13.csa.wq 0.05`, `12.csa.wq 0.06`, `10.csa.wq 0.06`, `5.csa.wq 0.22`,
`8.ln1 0.23`, `8.csa.wkv 0.23`, `4.csa.wq 0.24`, `ln_f 0.25`, `7.wq 0.26`, `9.csa.wkv 0.27`,
`9.ln1 0.28`, `14.csa.wkv 0.28`, `13.csa.gate 3.73`。

类别绝对差贡献（sqrt 尺度）：`csa.wv +0.014`、`emb +0.013`、`csa.wk +0.011`、`csa.wq +0.011`、`ln_f −0.010`、`csa.wkv +0.006`、`W1.0 +0.003`…

## 3. 初步读法
- amp 的梯度偏差**不是均匀舍入噪声**：是**结构化**的 —— 若干层的 csa.wq/wkv、ln1 与 ln_f 梯度掉到 0.05–0.28×；
  同时 router/wk/wq 略升（1.07–1.11）。
- 这像是某条对 fp16 舍入敏感的通路（例如 CSA 的稀疏选择/gate 的离散翻转）被触发；也可能是某些 GEMM 的 fp16 路径 bug。
- 待做：**PyT amp16 同初值 1 步 grad**（PyT gdump 是 dict 格式，没 "names"，本轮脚本踩 KeyError 后改成 ORV-only）→
  看 PyT amp16 是否也呈现同样模式。若无 → ORV 的 fp16 路径有 bug；若有 → 模型/CSA 对 fp16 本身敏感（PyT 10 步不漂只是巧合？）。

## 证据
- 本机 `_r52_5090/r196_cmp_amp_grads3.py`（类别+top10）、`r196_cmp_amp_grads4.py`（top20 非零 + abs 贡献）
- V100：`D:\orv_r133\_r196_cmp3.py` / `_r196_cmp4.py` / `_r196_cmp3.txt`；gdump 见上
- 终端：WindowsTerminal 窗口 656834，session2（UU 终端远控，window 329376）


## 补（R200）：429 的真正根因——我们自己的轮询把 ntfy token bucket 打空
- ntfy.sh 的 visitor(IP) request token bucket：burst 60，**每 5s 补 1**（可持续 ~12 req/min）。
- 修复前 **client 每 1.5s poll 一次（~40/min）** → 本地 IP 桶打空 → 429/RemoteDisconnected → 即使 agent 回了结果 client 也看不到；
  agent 之前 2s 轮询（30/min）同样超。
- 修复：	ools/v100_ops_client.py poll 间隔 1.5s→**8s**（V100_OPS_POLL_SLEEP，7.5/min）；agent 21:19 起 --interval 8。22:36–22:37 实测 ping/py 正常 → **不依赖 UU 恢复通道**。
