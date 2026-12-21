# 最终验收审计（Round 47 / 2026-12-21）

> HEAD 基线：本轮提交后 `git log -1`。V100 空闲（推理保持停止）；未 push、未发版。

## 1. 回归总览
- 本机全量 pytest：**1301 passed, 72 skipped, 23 failed**（60.6s；23 项均为既有环境问题：
  pre-existing docs/bench CRLF、中文 Windows 路径工具 FileNotFound、`_vk_test.py` 采集错误）。
- V100 后修复回归（9 文件，含 `test_rmsnorm_zero_row.py`、`test_chunked_ce.py`、`test_adamw_cuda_exact.py`、
  `test_v3_grad_ckpt_aux.py`、`test_ce_reduction_cpu.py` 等）：**43 passed**（13.6s）。
- V100 13 个 V3 文件套件：**77 passed, 1 failed**（既有无关 `test_schedule_cfg_and_resume_check`）。
- 本轮新增测试：`tests/test_rmsnorm_zero_row.py`（3 passed，GPU）、`tests/test_ce_reduction_cpu.py`（13 passed，CPU）。
- 证据：`parity_20261221/r47_regression_raw.txt`、`r46_summary.json`、`r43_*`、`r36_*`。

## 2. 交付物
- 9 项验收矩阵：`ACCEPTANCE_MATRIX_20261221.md`（R37 起，含 R43–R46 追记）
- 最终清单：`FINAL_VALIDATION_CHECKLIST_20261221.md`
- 关键修复/对拍文档：`RMSNORM_ZERO_PAD_ROUND43_20261221.md`、`ROUND44_FULL_FAST_20261221.md`、
  `ROUND45_FULL_2STEP_HOST_REBOOT_20261221.md`、`ROUND46_FINAL_TESTS_AND_AUTOSTART_20261221.md`、
  `CE_DYNAMIC_THREADS_CHUNK512_ROUND36_20261221.md`、`GRAD_CKPT_AUX_ROUND34_20261221.md`、
  `ADAMW_EXACT_ROUND33_20261221.md`、`MOE_SORTED_PAD8_ROUND31_20261221.md`、`PARITY_15B_*` 等。

## 3. 验证结论（按用户「允许数学/硬件物理误差，但不能影响训练质量」口径）
- **已修复关键训练质量 bug**：真实数据 pad 行（pad_id=256 嵌入 0）→ RMSNorm vector_norm 反向 0/0 NaN；
  `cuda.py rmsnorm_vecnorm_bwd_dx` 加 `n>0` 分支；非零行 bitwise 不变；回归 3 passed。
- 满配置 B4×48/seq1024 step0：**exact = ok**（loss 11.700330、gnorm 1.019431、QKmax 41.331、n_valid 4085、
  594.49s、330.7 tok/s、peak 32555MiB）；**fast = ok**（loss 11.700347 rel 1.44e-6、gnorm 1.019431、
  313.78s、626.6 tok/s、peak 32625MiB）。
- 1.5B seq1024 2-step strict：step0 total rel 8.14e-8；step1 total 逐位；gnorm rel 1.0e-6/8.2e-7；
  2 步权重 max_rel 1.65e-3（PyT run-to-run 8e-4~1.7e-3 波动）。
- 1.5B seq1024 fast 端到端 2-step：total rel 1.95e-6/1.74e-6；fwd+bwd 1.31/1.17s（exact 3.28/3.14s）。
- 未闭合（如实，不宣称完成）：
  1. **满配置多步**：2-step 尝试时 V100 主机 22:24:57 意外重启（~83s，step0 中段；与 R17 WHEA 同类）；
     仅 step0 成功两次；硬件间歇不稳定，需排查/换机或用户接受按 step0+低负载 2-step 验收。
  2. **AMP fp16 autocast+GradScaler** ORV 无等价实现（PyT amp16 自身 run-to-run 非确定）。
  3. **速度**：exact 594s 比旧 241.75s 慢 2.46×（未 profile）；仍比 PyT 生产 56s 慢 ~10.6×（fast ~5.6×）。
  4. **gnorm 1.019 vs 旧 0.8199 / PyT log 0.781** 需同 seed PyT full step0 才能定论。
  5. 推理开机自启项未改；重启会把推理重新拉起（已再次停止）。

## 4. Round 48–50 追加（控制变量消融 + CLI 修复 + 推理恢复）

### 4.1 控制变量实验（Round 48/49，提交 ad708af/d2791c5/a126989）
- B4 accum1 seq1024 真实数据、同代码/同 batch/seed42：base 两次**逐位一致**（确定性）。
- **速度回退定位到 exact numpy CE**：旧 R17 `c3ce7ae` 9.30s vs 当前 exact 15.47–17.60s；当前 fast
  10.12s ≈ 旧 1.09×；fast loss rel 1.31e-6、gnorm 逐位不变。NS fp16 比 fp32 快；vecnorm 开关不影响 gnorm。
- **gnorm 0.8199 vs 1.019 闭环**：修 CLI 优先级后 `--z-loss 0 --aux-alpha 0` 生效：gnorm 4.67873876，
  与旧 R17 代码 4.67873998 相对差 2.6e-7，而 base 4.67916658 ⇒ 旧 R17 缺 aux/z-loss 上游梯度（R34 修复前），
  当前值包含修复后的 aux 梯度，**不是回退**（旧 full 未重跑，避免主机重启）。
- **CLI 优先级 bug 修复**：`_explicit_cli_dests`，显式 `--z-loss/--aux-alpha/--pad-id` 不再被 preset 覆盖；
  `tests/test_preset_cli_override.py` 2 passed；V100 同测 2 passed；备份 `v3_pretrain.py.bak_r49_cli_override`。

### 4.2 推理恢复（用户指令「V100重启了，你就恢复啊」）
- 用户指令后已用 `D:\tgai_orv\ka_loop.py --ensure` 恢复：ka_loop PID 6460；
  run_tgaigo_server 11450/11451 = 5484/5696；tgai_lb 11440/11441 = 5884/1564。
- 4 端口 LISTEN，`/v1/models` 均 `tgai`；短问答冒烟 11450/11440 均 0.48s 返回 32 tokens；
  GPU 21757 MiB used / 10870 MiB free。**推理已恢复运行，V100 不再用于训练实验**。
- 此前 Round 46 的「推理保持停止、V100 空闲」为当时状态；以本条为准。

### 4.3 回归（Round 50）
- 本机全量 pytest：**1303 passed, 72 skipped, 23 failed**（57.97s；23 项仍为既有环境问题）。
- 证据：`r50_local_pytest_raw.txt`。
