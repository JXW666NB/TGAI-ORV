# 最终状态（Round 40/40，2026-12-21）：已交付、未闭合与阻塞

> 本 goal 共 40 轮。本轮为最后一轮；**不宣称整体完成**。V100 自 2026-12-21 20:51:22
> 起连续 6 次只读确认被推理服务占用（PID 9856 端口 11450 8046 MiB；PID 10964 端口 11451
> 13694 MiB；GPU used 21.75 GiB / free 10.9 GiB），本代理未干预。满配置/fast 端到端最终
> 验收因此无法进行；`amp=fp16` 等价口径未确认。代码/测试/文档已全部提交。

## 1. 本轮（R31–R40）完成并提交
| Round | 提交 | 内容 |
|---:|---|---|
| 31 | `3829298` | MoE sorted 语义核对 + PyTorch `_pad_to_multiple(8)`（m=63 1.79e-7→0）；sorted step0 loss 逐位、ffn grads 2.8e-8 |
| 32 | `e4e6047` | 1.5B seq128 2-step（no-ckpt, sorted, strict fp32 NS/state）：step0 loss 逐位，step1 rel 1.6e-7，gnorm rel 9e-7/1.4e-6 |
| 33 | `87b081a` | CUDA AdamW = PyTorch foreach 逐位（p/m/v 3 步 1.0）；1.5B 2-step embed 漂移约减半 |
| 34 | `3dbe745` | 修复 grad_ckpt + MoE aux/z-loss 静默梯度丢失（2.79e-4→1.23e-7）；RoPE GPU 负结果回退 |
| 35 | `e483abe` | 1.5B seq128 2-step + grad_ckpt=1：loss 逐位/rel 8e-8，gnorm rel 9e-7/1.7e-6；验证 R34 |
| 36 | `c101565` | CE 动态 `nll_loss_threads(nframe)` + `reduction='sum'` + `ce_chunk512` per-chunk sum；1.5B **seq1024** 2-step：loss rel 8.1e-8/8.3e-8、gnorm 9.5e-7/1.02e-7、权重 max_rel 8.1e-4 |
| 37 | `4715a90` | 9 项验收矩阵 + 生产配方差距状态更新；本地全量 1288 passed/69 skipped/23 pre-existing env fails |
| 38 | `c1be9f5` | 可选 `TG_CE_FAST=1` CUDA CE（默认 off；V96000 N512 ×227、N1024 ×305；loss rel 3e-7~9.6e-7、grad 5.96e-8）；V100 被推理占用，fast 端到端未测 |
| 39 | `40a1141` | 验收矩阵/追溯审计（15 doc refs 全在、5 源 compile、CPU 8 passed 1 skipped） |
| 40 | `c38b3e4`/`0314092`/`287920c` | CPU CE reduction 13 passed；10 文件验收回归 65 passed/3 skipped；最终验收清单 |

更早（第 1–30 轮）的 QK-Clip/遥测、MoE aux/z、Hetero/MQA/SWA、accum、Muon 状态、可观测性、
1.5B V100 基准（满配置 step0 241.75s/813 tok/s/pool 23.55GiB）、导出链路、CSA 多步、RMSNorm/div/sigmoid
等见 `ACCEPTANCE_MATRIX_20261221.md` 与各 R* 文档。

## 2. 已验证的核心数字（strict fp32 NS/state，PyT sorted，1.5B B=1）
- **seq1024, ce_chunk512, grad_ckpt=1 (R36)**：step0 total rel **8.14e-8**，gnorm rel **9.46e-7**；
  step1 total rel **8.26e-8**，gnorm rel **1.02e-7**；2 步权重 max_abs **9.007e-5**，max_rel **8.117e-4**
  （embed；norm 2.98e-6；ffn 6.55e-4；attn 3.57e-4；attn_res 5.65e-5）。
- R36 前 R32/33/35 seq128：step0 loss 逐位；step1 total rel 1.6e-7（R33 逐位）；权重 max_rel 1.57e-3~3.23e-3。
- 残余 embed 1e-3：差分集中在 touched token rows；来自上游 1e-7 梯度差被 AdamW 归一化放大，
  不是公式错误；RoPE 表 1 ulp 已量化但非主因（R34 负结果）。

## 3. 未闭合 / 阻塞（如实）
1. **V100 占用**：推理服务 11450/11451 自 20:51:22 起占用 21.75GiB；满配置 B4×48 多步/
   fast CE 端到端最终验收无法执行；**不能 kill 服务**，需用户授权窗口。
2. **amp=fp16 autocast+GradScaler 未实现等价**；PyT amp16 自身 run-to-run 非确定（loss_ce 极差 ~1.3e-2）
   ⇒ 无法逐位；建议 strict 验收用 PyT fp32 + NS fp16/state fp16；如必须等价需单独实现。
3. **满配置多步**还受 2026-12-16 主机 WHEA MCE 风险约束，未排查前不应运行。
4. **ORV chunked CE 性能**：python/numpy 3.1–3.3s vs PyT 0.75–1.08s；fast CUDA 单算子 ×227/×305
   但端到端未复测；满配置 ORV 241.75s vs PyT 56.22s。
5. 1.5B 多步 embed 残差 ~1e-3 未清零。

## 4. 待用户窗口执行的步骤
见 `FINAL_VALIDATION_CHECKLIST_20261221.md`。
- 跑 `parity_15b_seq1024_ckpt.py`（exact）复核 R36；可选 `TG_CE_FAST=1` 测 fast 端到端；
  经授权再考虑短跑满配置 step0；确认 AMP 验收口径。
- 不要动 11450/11451 推理服务；不要擅自发 PyPI/恢复训练。

## 5. 状态
- HEAD：`287920c`（本文件提交后另有 docs commit）；未 push、未发版。
- Goal 在 Round 40 以 **blocked** 记录：V100 被推理服务持续占用（≥3 轮只读确认）+ AMP 等价未定；
  不是全部完成。
