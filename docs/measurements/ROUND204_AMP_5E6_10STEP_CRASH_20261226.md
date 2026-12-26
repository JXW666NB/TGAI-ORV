# R204 — 5e6 min_out 的 10 步质量验证：两次都在步间崩 CUDA（rc=700 / rc=716）

接 R203（5e6 = 单步最均衡点：median 0.27%、总比 1.0068、80.2s）。本轮跑同默认初值 10 步（`_r206_orv_amp_5e6_10`，
跟 R192 的 fp32 / amp 默认 10 步可比）：

## 结果：两次都崩，没跑满 10 步

- **run 1**（23:43:48 起，sec=353.5）：step0 11.700404 gnorm 0.823、step1 11.701936 0.835、step2 11.697128 0.840 →
  step3 之前 `tgai_go.train.cuda.CudaError: cuMemcpyHtoDAsync 失败 rc=700 an illegal memory access was encountered`。
- **run 2**（同 launcher 重跑，23:51:08 起，sec=147.2）：step0 同上（11.700404 / 0.823）→ step1 之前
  `cuMemcpyDtoHAsync 失败 rc=716 misaligned address`。
- 对比：**同配置 1 步**（1e8 / 1e7 / 5e6 / 2e6 各 1 次）全部成功；**默认 amp 10 步**（R192 / R195）以前是跑通的。
  → `TG_FP16_MIN_OUTPUT=5000000` 这条「质量好」的配置**多步不稳定**（1 步看不出来）。

## 读法 / 待查
- 两次错误不同（700 illegal memory access → 716 misaligned address），且崩溃点不同（step2 后 / step0 后）→
  像 **amp 路径里的 latent 内存 bug** 被 min_out 改了 fp16 GEMM 集合后暴露（例如 scratch 复用/异步释放、
  cast2 的 grid/边界、或某个 GEMM 的 na/nb 算小了）。
- 本轮没抓到完整 traceback（launcher `stdout=PIPE` 且只过滤打印了含 "Error" 的行）→ 下一步：把 run 的
  stdout 全写 `run.log`，重跑一次拿完整栈（崩溃前最后一个调用是哪个）。
- 因此 **R203 的「5e6 是均衡点」结论降级**：单步数值 OK，但多步会崩 → 暂不可用。默认 amp 10 步能跑完是它目前
  唯一的优势；1e7（83.9s）只有 1.07× 速度。
- 下一步方向：① 抓 traceback 找内存 bug（修好可能同时解决性能和正确性）；② 或回退到「默认 amp + 别的小修」。

## 证据
- V100：`_r206_orv_amp_5e6_10/train_log.jsonl`（3 行）、`_r206_gdump_5e6_10/`（未用）
- 本机：`_r52_5090/r206_run_5e6_10.py`

## 补（00:26）：第 3 次（带完整 run.log）挂死 → 25min 超时；agent 之后 ping 恢复
- r207（r206 的 launcher + 把 stdout 全写 
un.log）：23:59:18 发出 → 到 00:24 仍无结果 → 25min 的 subprocess timeout 生效后
  00:26:36 测 ping 恢复（pong）→ 但 res 里**没有 r207 的结果消息**（也没有随后 status 检查的结果）→ 状态不明。
- 该次 run 从 23:59 到 00:24 一直没结束（>25min），既没崩溃消息也没完成消息 → 像是 **挂死**（不是 700/716 崩溃）。
  可能：前两次 CUDA 崩溃后 GPU/进程残留状态，或 timeout 的 kill 路径也卡住（subprocess.run timeouts on Windows 会 kill 再 communicate）。
- UU 终端远控此时显示「与被控端的连接已断开」→ 暂时不能靠 UU 救。
- 结论不变：**min_out=5e6 的 10 步不稳定（崩溃/挂死）→ 不可用**；下一步先要看到 
un.log 的尾巴（read 可能被 429 挡住）。


## 补 2（00:29 拿到 run.log / train_log）——第 3 次其实跑到 step6，崩在 routing 的 D2H

- run.log 的 traceback（4027 字节）：
  `_f_mlp` → `_mlp_half` → `CLI._route_quantile(hn, L["router"], top_k, _bias)` → `idx_buf.to_numpy()` → `cuda.py d2h` →
  `cuMemcpyDtoHAsync 失败 rc=700 an illegal memory access`。即崩在**路由的 D2H 读回**（async copy 报错 → 实际非法访存多半在更早的 kernel）。
- train_log 11 行 = run1(3 行 step0–2) + run2(1 行 step0) + **run3 的 7 行 step0–6**。→ run3 是**跑到 step6 之后**才崩的（不是挂死）。
- run3 的 loss 轨迹（对 R192 fp32 10 步）：

  | step | fp32 | **5e6 run3** | 默认 amp |
  |---|---|---|---|
  | 0 | 11.700353 | 11.700404 (+5.1e-5) | 11.700650 |
  | 1 | 11.702019 | 11.701954 (−6.5e-5) | 11.702275 |
  | 2 | 11.696866 | 11.697163 (+3.0e-4) | 11.697271 |
  | 3 | 11.687444 | 11.688042 (+6.0e-4) | 11.689782 |
  | 4 | 11.681282 | 11.681… | 11.685107 |

  → **5e6 的 loss 轨迹比默认 amp 贴 fp32 得多**（单步质量结论成立）；但 step 时 79.9→81.4→91.9→92.4s **越来越慢**（可疑：泄漏/碎片）。
- 之后 00:29:33 起再发的 readrunlog / status 都没回应（00:35 ping timeout）→ ntfy 又 429 或 agent 状态不明。
- 待查：非法访存源自哪儿。可疑点：`_f16_scratch` grow-only 的「换大 buffer 就丢旧 buffer」、fp16 与 fp32 路径混跑时 buffer 生命周期/流同步；
  以及 step 时间渐增（是否泄漏）。
