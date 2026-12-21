# 最终验收清单（Round 42 / 2026-12-21）：V100 空闲后按此执行

> 当前 HEAD：`0314092`（Round 41）；V100 自 2026-12-21 20:51:22 起被两个推理服务占用
> （PID 9856 `--port 11450 --think-level off` 8046 MiB；PID 10964 `--port 11451 --think-level low`
> 13694 MiB；GPU used 21.75 GiB / free 10.9 GiB）。**不要 kill/stop 推理服务**；等用户给窗口。
> 本清单是可复现的最终验证步骤，不是新实验。

## 0. 先决条件
1. `nvidia-smi` 确认 GPU 空闲（或用户明确授权的时间窗）；**不要**动 11450/11451 推理进程。
2. `D:\orv_work\orv_1036\python` = V100 overlay（已含 R31–R38 全部修改；本地 repo 已同步）。
3. `cd D:\orv_work\orv_1036\lab\rent\parity_remote`；env：`PYTHONPATH=D:\orv_work\orv_1036\python`，
   `PYTHONIOENCODING=utf-8`，`V100_HOST=192.168.0.99`（从本机用 `v100.run_py` 调）。
4. **备份后再改**：本轮所有 V100 备份：`cuda.py.bak_r25..r38_cefast`、
   `__init__.py.bak_r30_div/r36_ce/r38_cefast`、`v3_pretrain.py.bak_r34_ckptaux/r36_ce`、
   `v3_train_cli.py.bak_r34_ckptaux`、`v3_moe.py.bak_r31_pad8`、`v3_ops.py.bak_r34_rope`（已回退）。

## 1. 必跑：1.5B seq1024 2-step strict 精确对拍（R36 复核）
- 脚本：`parity_15b_seq1024_ckpt.py`（B=1, seq1024, `ce_chunk=512`, `grad_ckpt=1`, PyT sorted,
  strict fp32 NS/state；含 PyT/PyT-ckpt、aux、gnorm、2 步权重）。
- 期望（R36 实测，`docs/measurements/CE_DYNAMIC_THREADS_CHUNK512_ROUND36_20261221.md`）：
  - step0 total rel 8.14e-8，gnorm rel 9.46e-7；
  - step1 total rel 8.26e-8，gnorm rel 1.02e-7；
  - 2 步权重 max_abs 9.007e-5 / max_rel 8.117e-4（embed）；
  - PyT peak allocated 18.68GB；总探针 95s；ORV fwd+bwd 3.28/3.11s（chunked numpy CE 慢）。
- **不要用 TG_CE_FAST=1 作为 strict 验收**（fast loss 差 ~1e-6）。

## 2. 可选：fast CE 端到端速度（R38 单算子已验，端到端未测）
- 同一脚本加 `TG_CE_FAST=1` 环境；CUDA fast CE 单算子 V=96000：N512 ×227、N1024 ×305
  （loss_rel 3.18e-7 / 9.56e-7；grad 5.96e-8）。预期 ORV fwd+bwd 3.1s → <1s 量级。
- 若 OOM/失败：检查是否又被推理服务占了；不要 kill。
- fast 结果如实标注 loss_rel 不是 strict（≥3e-7 量级）；仅性能/吞吐演练。

## 3. 可选：满配置 B=4×accum48/seq1024 最终 benchmark（高风险，需用户授权）
- 参考命令见 `BENCH_V3_1_5B_V100_20261216.md` §2；注意该文件显示 2026-12-16 运行期间主机
  两次 WHEA MCE 重启；**未排查硬件前不跑满负载**。
- 已知满配置 ORV amp-off step0：241.75s / 813.3 tok/s / ORV pool 23.55 GiB / nvidia peak 31.77 GiB；
  PyT 生产参考 56.22s/step、3470 tok/s、peak 25.92GB（amp16）。
- 若用户批准：先 `--skip`/短跑 step0；保存 json；不要启动生产训练任务。
- ORV full step 与 PyT 的差距在性能（CE numpy 等），不在已对齐的数学路径。

## 4. AMP 口径（需用户确认，不在 strict 验收内）
- `amp=fp16` autocast+GradScaler 在 ORV 无等价实现；ORV `--amp gemm/mlp` 是保守 GEMM/MLP fp16，
  不等价。Round17/19：PyT amp16 本身 run-to-run 非确定（loss_ce 11.812/11.804/11.817），
  不可逐位。建议：strict 数学验收 = PyT fp32 + NS/state fp16（或 strict fp32 NS/state 已做）；
  AMP 作为单独的非确定生产噪声项记录，不要求逐位。
- 如用户要求实现等价 AMP：需单独一轮设计/实现（fp16 激活存储 + autocast 算子白名单 + GradScaler），
  当前未做。

## 5. 回归清单（已跑）
- V100 13 files: 77 passed, 1 failed（无关 `test_schedule_cfg_and_resume_check`）；
- V100 `test_chunked_ce.py` 4 passed；`test_adamw_cuda_exact.py` 2 passed；`test_v3_grad_ckpt_aux.py` 1 passed；
  checkpoint tests 2+11+2 passed；
- 本地全量（Round37）：1288 passed, 69 skipped, 23 failed（既有环境：CRLF in pre-existing docs、
  中文 Windows 路径工具 FileNotFound、_vk_test.py 收集错误）；改动文件 0 CRLF；
- 本地 CPU 验收（Round40/41）：CE reduction 13 passed；QK-Clip/accum/observability/Muon/export 65 passed 3 skipped。

## 6. 交付物索引
- 验收矩阵：`ACCEPTANCE_MATRIX_20261221.md`
- 生产配方差距（含 R37 状态更新）：`PROD_RECIPE_GAP_20261216.md`
- 数学对拍系列：`RMSNORM_*ROUND28`、`ACCURATE_DIV_SIGMOID_ROUND30`、`MOE_SORTED_PAD8_ROUND31`、
  `ADAMW_EXACT_ROUND33`、`GRAD_CKPT_AUX_ROUND34`、`PARITY_15B_MULTISTEP_CKPT_ROUND35`、
  `CE_DYNAMIC_THREADS_CHUNK512_ROUND36`、`CE_FAST_OPTION_ROUND38`
- 1.5B benchmark：`BENCH_V3_1_5B_V100_20261216.md`；1.5B parity：`PARITY_15B_*_ROUND29..36`
- 证据：`docs/measurements/parity_20261221/r24..r41_*`
- 脚本：`lab/rent/parity_remote/` 下 `ce_reduction_probe.py`、`ce_fast_bench_probe.py`、
  `adamw_exact_probe.py`、`grad_ckpt_parity_probe.py`、`parity_15b_seq1024_ckpt.py` 等。

## 7. 当前结论
- 9 项要求均有代码/测试/实测/文档；R31–R36 把 sorted、grad_ckpt+aux、AdamW、CE 动态线程/chunk
  语义补齐；1.5B seq1024 2-step strict 对拍到 loss rel ~8e-8、gnorm ~1e-7、权重 8.1e-4 max_rel。
- **未完成/未验证**：满 B4×48 多步（WHEA 风险+GPU 被推理占用）、1.5B fast 端到端速度、
  `amp=fp16` 等价实现、embed ~1e-3 残差清零。因此 goal 仍 active，不宣称“整体完成”。
