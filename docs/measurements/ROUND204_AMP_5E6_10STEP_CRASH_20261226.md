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
