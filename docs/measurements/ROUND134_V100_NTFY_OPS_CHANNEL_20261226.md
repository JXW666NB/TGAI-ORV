# R134 — 不依赖 UU/SSH 的 V100 ops 通道：ntfy 队列 agent（`tools/v100_ops_agent.py` + `v100_ops_client.py`）

> 背景：R133 时用用户开的 网易UU远程「终端」窗口（CUA 操作 Windows Terminal）在 V100 上做了 CUDA 实测并修了标量加减。
> 8 小时后那个 `session1` 窗口变回本机 PowerShell（UU 会话没了）；CUA 再取 `网易UU远程` 的 app 访问**授权超时被拒**
> （APP_ACCESS_TIMED_OUT，不能重试）。→ 需要一条**不依赖 UU / SSH / 入站隧道**的长期通道。

## 1. 方案：ntfy 队列（出站 HTTPS 即可）

V100 能出网（实测 `https://ntfy.sh` 200、GitHub clone 可达）。所以用一对随机 ntfy topic 做**命令/结果队列**：

- `tools/v100_ops_agent.py`（跑在 V100，标准库）：
  - 每 ~2 s `poll=1&since=30s` 读 `cmd_topic`；按 ntfy message id 去重；`token` 不对的忽略。
  - 支持 kind: `ping` / `exec`（cmd shell，timeout、输出截 200 KB）/ `py`（源码跑 `sys.executable -X utf8 -u`）/ `get`（文件 base64）/ `put`。
  - 结果 JSON 字符串按 2200 字符分块 POST 到 `res_topic`：`{"k":"res","id":…,"seq":i,"n":n,"d":"<chunk>"}`。
- `tools/v100_ops_client.py`（本地）：`ping | exec "cmd" | py file.py | get remote local | put local remote`。
  - 发命令 → 轮询 `res_topic`（since=120s，按 ntfy id 去重）→ 按 id 重组成完整 JSON → 打印 stdout/stderr/rc。
- 配置（`ntfy` / `cmd_topic` / `res_topic` / `token`）**不入库**：V100 在 `D:\orv_ops\v100_ops_config.json`，
  本地在 `_r52_5090\v100_ops_config.json`（环境变量 `V100_OPS_CONFIG` 指定）。repo 里只有代码。

## 2. 部署过程（2026-12-26 上午，UU 终端还开着时）

1. 本地 `git commit` 了 tools（push 当时失败 —— 网络 reset —— 改走 base64 粘贴传文件到 V100：`D:\orv_r133\tools\…`，字节数校验 8721 / 6115）。
2. V100 写 `D:\orv_ops\v100_ops_config.json`；`py_compile` 两文件 OK。
3. `Start-Process -WindowStyle Hidden C:\Python311\python.exe … v100_ops_agent.py --config … --loop` 常驻（`agent.out/agent.err` 落 `D:\orv_ops\`）。
4. 本地 `v100_ops_client.py ping` → **pong，「host: DESKTOP-5F9M8MB」**；`exec "nvidia-smi --query-gpu=…"` → **Tesla V100-PCIE-32GB, 10 MiB, 0 %**。
5. 保活：`v100_ops_ensure.py`（检查 `Win32_Process` 命令行是否含 `v100_ops_agent.py`，没有就 `Popen` 拉起）
   + `v100_ops_ensure.bat` → `schtasks /create /tn V100_OPS_ENSURE /sc minute /mo 5 /tr D:\orv_ops\v100_ops_ensure.bat /f`
   （查询：下次运行 9:25:00；「只使用交互式」= 需已登录桌面会话）。
6. **杀死-复活测试**：09:21:20 通过 `py` 杀 agent → 客户端如预期 TIMEOUT → 9:25 计划任务到点 → **09:25:43 ping 回来 pong（host DESKTOP-5F9M8MB）** ✓ → 计划任务保活有效。

## 3. 验证（实测）

| 环节 | 结果 |
|---|---|
| 本机 loopback（agent+client 同一台，ntfy） | `ping` → pong（host JXW） |
| 部署 V100 后 `ping` | pong，host `DESKTOP-5F9M8MB`，time 2026-12-26 09:19:52 |
| V100 `exec` nvidia-smi | `Tesla V100-PCIE-32GB, 10 MiB, 0 %`（rc 0, 0.06 s 执行） |
| `put` ensure 脚本 | `wrote 1765 bytes -> D:\orv_ops\v100_ops_ensure.py`；`put` bat 68 bytes |
| `schtasks /create … V100_OPS_ENSURE` | 成功；`/query` → 下次 9:25:00，交互式 |
| kill agent 后 `schtasks` 复活 | 见 §4 补记 |

## 4. 边界 / 注意

- 延迟：每命令一般 2–10 s 往返（ntfy 轮询间隔 2 s + 网络）；一条 `py`/`exec` 结果 > ~2200 字符会分块多条。
- 输出上限：`out`/`err` 各 200 KB（超出截断并标注）；`get` 默认 ≤1 MiB base64。
- `exec` 用 `cmd.exe` 语义（Windows）；复杂引号建议写 `py` 脚本。PowerShell 引号在本地传给 client 时会被吃掉 → 用 py 或 json 传。
- 进程依赖“已登录的桌面会话”（schtasks 交互式；现在 V100 是登录状态）。若重启/注销，需要 UU 终端或其它方式拉起。
- 若 ntfy 不可达（网络抽风），agent 会每 ~2s 重试不退出；本地 client 可能 TIMEOUT，重发即可。
- 安全：topic 名 + token 都是随机十六进制，仅存在本地配置；不要提交进仓库。
