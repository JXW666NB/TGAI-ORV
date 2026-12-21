# Round 46：zero-row 修复后的回归复测；V100 重启后推理被 `ka_loop` 自动拉起（已再次停止）

> 接 Round45（V100 主机 22:24:57 意外重启）。本轮在重启后的 V100 上复测回归，并发现/处理推理自动恢复。

## 1. 重启后推理被自动拉起 → 已按用户要求再次停止
- 重启后 `ka_loop.py --loop` 于 **22:26:04** 自动启动（PID 7776），并拉起：
  run_tgaigo_server 11450(PID 2340, 8046MiB)、11451(PID 9604, 13694MiB)、tgai_lb 11440(PID 11100)、11441(PID 9716)。
  → 即：该机器存在**开机自动启动推理**机制（我们在停机时只杀了进程，未改任何开机项；不擅自改）。
- 因此当时 GPU 又被占（21.75GiB），一次 vecnorm on/off 小对比 OOM，未完成（不影响结论）。
- 已再次按用户「把推理停下」要求停止：先 `taskkill /F 7776` 停 watchdog，再停 2340/9604/11100/9716；
  cmd 子进程随之退出；验证 GPU **10 MiB used / 32617 free**、无 `ka_loop|run_tgaigo_server|tgai_lb` 残留。
- 若之后机器再次重启，推理还会被开机项拉起；需要用户决定是否禁用该开机项（本代理未改）。

## 2. zero-row RMSNorm 修复后的 V100 回归（重启后、停推理前已完成）
- 9 个针对性测试文件：
  `test_v3_rmsnorm.py`、`test_rmsnorm_zero_row.py`、`test_chunked_ce.py`、`test_adamw_cuda_exact.py`、
  `test_v3_grad_ckpt_aux.py`、`test_ckpt_parallel_calls.py`、`test_grad_ckpt_layers.py`、
  `test_checkpoint_grad.py`、`test_ce_reduction_cpu.py`
  → **43 passed, 12 warnings in 13.62s**（0 failed）。
- 13 个 V3 文件套件（`_run_r25_tests.py`）：**77 passed, 1 failed**（既有无关
  `test_v3_pretrain.py::test_schedule_cfg_and_resume_check`：schedule max 55 vs 60，历轮同样）。
- 本机（CPU）全量回归上轮 1288 passed/69 skipped/23 pre-existing env fails；本轮改动只涉及
  CUDA RMSNorm 反向内核与 GPU/CPU 测试，不影响 CPU 路径。
- 曾尝试用 `TG_RMSNORM_VECNORM=0/1` 做 B4 accum1 的 gnorm 归因，因推理占用 OOM 未完成；
  结论保持：gnorm 1.019 vs 旧 0.8199 的差异待同 seed PyT full step0 或硬件窗口确认。
