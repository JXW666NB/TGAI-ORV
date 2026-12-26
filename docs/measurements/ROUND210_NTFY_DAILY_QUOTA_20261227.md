# R210 — 通道被 ntfy 每日消息配额打死（250 msg/IP/24h），reset ≈ 14:56 CST

## 事实（`GET https://ntfy.sh/v1/account` + 429 头）
- `{"role":"anonymous","limits":{"basis":"ip","messages":250,"messages_expiry_duration":43200,...},
   "stats":{"messages":250,"messages_remaining":0,...,"reset_at":1798354562}}`
- POST 429 头：`Ratelimit "messages";r=0;t=50358`、`Ratelimit-Policy "messages";q=250;w=86400`、`Retry-After: 50358`，
  body `{"code":42908,"error":"limit reached: daily message quota reached; ..."}`。
- ⇒ **ntfy.sh 免费层：每个 visitor(IP) 250 条消息 / 24h 滚动窗口**（不是只靠 request bucket）。
  我们这边：本地 IP 已 250/250；V100 IP 大概率同样耗尽（之前 ping 时通时断，就是消息配额见底的过程）。
  reset_at = 1798354562 ≈ 2026-12-27 14:56 CST（Retry-After 50358s ≈ 14h）。
- 这个配额**不能用降频解决**（是计条数，不是计频率）；降频只解决 request bucket（60 burst，1/5s 补充）。

## 影响
- `v100_ops_client.py` / `v100_ops_bg.py` 在 reset 之前无法再发命令（POST 429）或收结果（V100 也发不出）。
- UU 终端远控「与被控端的连接已断开」→ 不能当备路。
- ⇒ V100 通道暂时全断（约到 14:56 CST）。可选：等 reset；或用户重开 UU 终端远控 / 给别的通道，
  趁机在 V100 上装一个不受配额限制的通道（例如 cloudflared quick tunnel + 小 HTTP server，
  client 直接 POST→响应，不走 ntfy 队列；或自建 ntfy 实例）。

## 当前实验状态（等通道恢复后接着做）
- 5e6 min_out 的 10 步：崩溃（CUDA 700/716），最新一次 `CUDA_LAUNCH_BLOCKING=1` 的 traceback 是
  `cuMemsetD32Async 失败 rc=700 an illegal memory access`（run `_r209_orv_amp_5e6_10_blk`，28.9s 时就崩）→
  **完整 traceback 还在 `_r209_orv_amp_5e6_10_blk/run.log` 里没读到**（readlog 的 POST 被 429 拒了）。
- 拿到 traceback → 看 `_memset32` 的调用栈定位。
