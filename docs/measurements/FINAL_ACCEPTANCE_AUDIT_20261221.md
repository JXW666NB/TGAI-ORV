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
