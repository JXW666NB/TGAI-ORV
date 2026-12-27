# R238 — 原生 overlap-add 内核（iSTFT 重建加速）

> V100-PCIE-32GB（driver 580.88，torch 2.6.0+cu124，`CUDA_LAUNCH_BLOCKING=1`）实测。
> 继 R235/R236 后，把 `istft` 里最后一个主机侧多步编排 `_overlap_add`（J 次 pad+add）换成
> 原生内核（加入既有 `window` 组，无新模块）。

## 1. 内核（`native_kernels.py`：`window` 组，`r233_overlap_add_fwd/bwd`）

`frames [B,T,K]` → `out [B,Lout]`，`Lout=(T-1)*hop+K`：

- **fwd**：每个输出位置 `(b,p)` 一个线程，`out[b,p]=Σ_{t:0<=p-t·hop<K} frames[b,t,p-t·hop]`；
  候选 `t∈[t_lo, min(T-1, p//hop)]`，`t_lo = (p>=K) ? (p-K)//hop+1 : 0`。
  （注意：C 整数除法向零截断，`p<K` 时不能对负的 `p-K` 直接 `/hop+1`——探针阶段发现并修正，
  否则重叠区前向偏移、反向却正确。）
- **bwd**：`frames[t,q]` 只贡献到唯一输出位置 `p=t·hop+q` → `dframes[b,t,q]=g[b,t·hop+q]`
  （确定性 gather，无 atomic、无需清零）。
- 支持任意 `hop`（含 `hop>K`）；`K` 不必是 `hop` 整数倍。
- Python API：`native_kernels.overlap_add(frames, hop)`，一次自定义 autograd（fwd 1 内核 + bwd 1 内核），
  不适用返回 `None` 回退旧实现。
- **接入点**：`audio_ops._overlap_add` 顶部 CUDA 分支（`istft` 的分子 `frames_time*wp` 与分母
  `w²` 两次 overlap-add 都受益；`T.istft` / 音频重建链路自动使用）。

## 2. 验证（V100）

**新测试 `tests/test_native_overlap_add_r238.py`**：
- `test_native_overlap_add_parity`：5 组 `(B,T,K,hop)`（含 `hop>K`、`[2,63,1024,256]`）CUDA 原生 vs ORV CPU
  （旧 pad+add 实现）前向+梯度；断言 `r233_overlap_add_fwd/bwd` 发射。
- `test_native_istft_parity_and_fallback`：6 组 `istft` 配置（`n_fft=1024/hop=256/T=63/B=2` center True/False、
  `length=16000`/None、小尺寸 16/32、`normalized` True/False、hann/矩形窗）CUDA vs CPU 前向+spec 梯度；
  并验证 `TG_NO_NATIVE=1` 时回退旧编排结果一致。

探针误差：
- `_overlap_add` 5 组：fwd ≤1.22e-7（多数 0），grad **0**（逐位一致）；
- `istft` 6 组：fwd ≤4.14e-7、grad ≤6.81e-7。

**V100 组合回归**（`_cmd_r238_test.txt`）：新测试 + R233–R237 + R226/R229/R231/R228 CUDA 测试 → **35 passed**。
**R230 全量体检复跑**：`MATH SUMMARY: 41/41 OK`（istft 数学项 `fwd_rel=1.22e-7`）。
**本地 CPU 回归**：R225–R232 相关 19 文件 **249 passed, 2 skipped**（CPU 路径未改）。

## 3. 速度（V100 async，fwd+bwd；orv/torch）

| 算子（shape） | R237 终版 orv / torch | R238 orv / torch | 本轮提速 |
|---|---|---|---|
| R228 istft `[2,513,63,2]` n1024 hop256（R230 体检口径） | 4.758 / 0.645 ms（7.4×） | **1.835 / 0.637 ms（2.9×）** | **2.6×** |
| 探针 istft `[2,513,63,2]` n1024 hop256 length16000 | — | 1.477 / 0.507 ms（2.91×） | — |
| R230 体检 stft_mag / stft_power / mel（未改，仍待优化） | 1.500 / 1.457 / 1.208 ms | 1.517 / 1.465 / 1.232 ms | — |

## 4. 诚实边界与下一批

- **istft 仍 2.9× torch**：`_overlap_add` 一次编排已消除（4.76→1.84ms），剩余开销在 `istft` 的
  其余 Python/组合步骤：`_window_padded` 每次重新 H2D 常量、`_ones(1,Tn,nf)*w²` 造分母帧、
  `den.to_numpy().min()` 的 D2H 同步（NOLA 校验）、多次 permute/reshape/连续化、两次 cuBLAS matmul
  与除法/裁剪等。后续可：按 (window, n_fft, device) 缓存设备端窗与 `w²` 分母 overlap-add（形状不变时复用）、
  把 NOLA 校验留在设备侧或按形状缓存、将逆 DFT 基 matmul + 窗乘 + overlap-add 进一步融合。
- **stft/FFT 仍是剩余最大类**：`stft_mag` 3.6×、`stft_power` 2.7×、`mel` 5.8×、`rfft/fft` 2.0–2.2×；
  目前 FFT 用预计算 DFT 基做 cuBLAS matmul（非 cuFFT 级 radix FFT），且 `stft` 链路仍有
  pad/unfold/window/permute 组合开销；若要进一步逼近 torch 需要专门 FFT 内核或融合幅度/功率/梅尔后处理。
- 原生内核仅连续 f32 CUDA；`TG_NO_NATIVE=1` 可整组关闭做 A/B；`overlap_add` 仅 3D `[B,T,K]`。
- 其他剩余慢项：一元算子 2–3×（固定开销）、`conv2d` 1.9–3.1×、`conv_transpose1d` 大形状 2.8×、
  `bicubic` 1.9×、`T.pad` 3D+、池化 `return_indices`、`instance_norm` eval 统计等。
