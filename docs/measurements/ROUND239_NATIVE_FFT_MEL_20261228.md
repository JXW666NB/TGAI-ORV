# R239 — 原生 radix-2 FFT、原生频谱后处理/Mel 投影、Mel/istft 缓存

> V100-PCIE-32GB（driver 580.88，torch 2.6.0+cu124，`CUDA_LAUNCH_BLOCKING=1`）实测。
> 目标：FFT/STFT/Mel 是 R238 后剩余最大一类慢项（`mel` 5.8×、`stft_mag` 3.6×、`stft_power` 2.7×、
> `rfft/fft` 2.0–2.2×）；其中 FFT 原用「预计算 DFT 基做 cuBLAS matmul」，频谱功率/Mel 投影则是多步组合。

## 1. 原生 FFT（`native_kernels.py`：新内核组 `fft`，`tgai_r233_fft.cu`）

**内核**（一块处理一行，动态 shared memory `8*N` 字节，N 为 2 的幂且 ≤4096）：

| 内核 | 作用 |
|---|---|
| `r233_fft_fwd` | 实数输入 `[M,N]` → 打包输出 `[M,F,2]`（`onesided=1`: F=N/2+1；0: F=N），输出乘 `scale`。位反转 + 迭代 DIT 蝶形（`sincosf` 旋转因子）。 |
| `r233_fft_adjoint` | 正变换的伴随（rfft/fft 反向）：打包梯度 `[M,F_in,2]` 零填充到 N，做未归一化逆变换 `e^{+iθ}`，输出实部 × `scale`（或 `out_packed=1` 输出完整实/虚部）。 |
| `r233_ifft_fwd` | irfft/ifft 前向：打包 `[M,F_in,2]` → 实数 `[M,N]`；`onesided=1` 时在 shared 内做 Hermitian 扩展（偶数 N 的 Nyquist 不重复），再做未归一化逆变换，取实部 × `base_scale`。 |
| `r233_ifft_adjoint` | 逆变换的伴随（irfft/ifft 反向）：实数梯度 `[M,N]` → 打包 `[M,F_out,2]`；`onesided=1` 时 `FFT_unscaled(g)` 前 F 项乘 `base*s_k`（`s_k`：DC 与偶数 N 的 Nyquist 为 1，其余 2；full 模式全为 1）。 |

**Python API**：`fft_real(x2d, onesided, scale)`、`ifft_packed(packed2d, n, onesided, base_scale)`，
各一次自定义 autograd（前向 1 内核 + 反向 1 内核）。`NativeKernels.launch` 增加可选 `shared` 参数。
**接入**：`audio_ops.rfft / fft / irfft / ifft` 在 CUDA、连续 f32、N 为 2 的幂（2…4096）时走原生；
否则（非 2 的幂、N>4096、CPU）自动回退原 DFT 基 matmul 实现。轴移动/`n` 填充截断/`norm` 语义与校验保持原逻辑。

> 精度：N=2…4096 × norm=backward/ortho/forward × rfft/fft/irfft/ifft，对 ORV CPU 与 torch 2.6 CUDA
> 前向/梯度相对误差 ≤6.7e-7（多数 ~1e-7）；非末维 dim、n 填充/截断用例 ≤1.6e-7。

## 2. 原生频谱功率/幅值后处理（`fft` 组：`r233_spec_power_fwd/bwd`）

打包频谱 `[...,F,T,2]` → `[...,F,T]`：`is_mag=1` 为 `sqrt(re²+im²)`（反向 `(g/mag)*(re,im)`，`mag=0`
处梯度置 0 防 NaN）；`is_mag=0` 为 `re²+im²`（反向 `2g*(re,im)`）。单内核替代原
`_unpack_pair`（2 次切片）+ 乘 + 加 + 开方 的多步编排。接入 `audio_ops.stft_mag / stft_power`。
V100 分解显示该段原占 fwd ~0.181ms（stft_mag/power fwd 0.631ms 中的最大单项）。

## 3. 原生 Mel 投影（新组 `audio`：`r233_mel_fwd/bwd`）+ Mel/istft 缓存

- **`r233_mel_fwd`**：`spec [B,F,T] × fb [F,M] → mel [B,M,T]`，每线程 `(b,m,t)` 循环 f；
  **`r233_mel_bwd`**：`dspec[b,f,t]=Σ_m g[b,m,t]·fb[f,m]`（fb 视为常量，与 `melscale_fbanks` 不可微语义一致）。
  `native_kernels.mel_project(spec, fb)` 接入 `mel_spectrogram`，替代原 `permute/reshape + matmul` 编排。
- **Mel 缓存**：`mel_spectrogram` 默认 hann 窗设备张量 + `wnorm` 按 (wl, device) 缓存；Mel 滤波器组按
  (n_freqs, f_min, f_max, n_mels, sr, norm, mel_scale, device) 缓存（原每次重建 numpy + H2D 占 fwd **0.217ms**）。
- **窗/分母缓存**：`_window_padded` 对无梯度常量窗按 (nf, wl, device, 窗内容) 缓存设备张量；
  `istft` 的 `den`（窗口² 重叠相加）与 NOLA 校验用 numpy 值按 (Tn, nf, hl, device, 窗内容) 缓存，
  避免每次重复造 `ones_frames` + `_overlap_add` + D2H min 校验；窗需要梯度时不缓存、走原路径。

## 4. 验证（V100）

**新测试 `tests/test_native_fft_r239.py`**：
- `test_native_fft_family_parity`：rfft/fft/irfft/ifft 覆盖 N=2…4096 × norm 三档 CUDA vs CPU 前向+梯度；
  多维/非末维/pad/truncate；非 2 的幂 N=12 回退路径；断言 4 个 FFT 内核全部发射。
- `test_native_fft_matches_torch_cuda`：rfft/fft 值+梯度直接对拍 torch 2.6 CUDA。
- `test_native_spectrum_power_and_mel`：`stft_mag/stft_power`（含零幅值安全）、`mel_spectrogram` fwd+grad 对 CPU；
  重复调用缓存一致性；断言 `spec_power_fwd/bwd`、`mel_fwd/bwd` 发射。
- `test_native_fft_fallback_and_istft_cache`：`TG_NO_NATIVE=1` 回退一致；istft 常量窗缓存连续调用一致、
  缓存命中后带梯度调用仍正确。

**V100 组合回归**（`_cmd_r239_test.txt`）：新测试 + R233–R238 + R226/R229/R231/R228 CUDA 测试 → **39 passed**。
**R230 全量体检复跑**：`MATH SUMMARY: 41/41 OK`（rfft/irfft/fft/stft 5 项/stft_power/istft 全过，
`fwd_rel` ≤2.2e-7）。
**本地 CPU 回归**：含 `test_audio_ops_r228.py` 在内 19 文件 **249 passed, 2 skipped**（CPU 路径语义不变）。

## 5. 速度（V100 async，fwd+bwd；orv/torch，R230 体检口径）

| 算子（shape） | R238 终版 orv / torch | R239 orv / torch | 本轮提速 |
|---|---|---|---|
| R228 rfft `[16,1024]` dim=-1 | 0.706 / 0.359 ms（2.0×） | **0.650 / 0.338 ms（1.9×）** | 1.09× |
| R228 fft `[16,1024]` dim=-1 | 0.701 / 0.318 ms（2.2×） | **0.632 / 0.321 ms（2.0×）** | 1.11× |
| R228 stft_mag `[2,16000]` n1024 hop256 | 1.517 / 0.427 ms（3.6×） | **0.929 / 0.421 ms（2.2×）** | **1.63×** |
| R228 stft_power 同上 | 1.465 / 0.540 ms（2.7×） | **0.928 / 0.545 ms（1.7×）** | **1.58×** |
| R228 istft `[2,513,63,2]` n1024 hop256 | 1.835 / 0.637 ms（2.9×） | **1.240 / 0.605 ms（2.0×）** | **1.48×** |
| R228 mel `[2,16000]` n1024 hop256 m80（fwd） | 1.232 / 0.214 ms（5.8×） | **0.694 / 0.211 ms（3.3×）** | **1.78×** |

探针（独立稳态测量，fwd+bwd）：
- rfft `[16,1024]` 0.305 / 0.234 ms（1.31×）；fft 0.263 / 0.215（1.22×）；rfft `[2,63,1024]` 0.272 / 0.231（1.18×）
  （体检口径含 `_pair_complex` 额外实/虚分离与权重图，故比值更高）。
- **FFT 内核微基准**（fwd，`NK.fft_real` 直接调用）：`[126,1024]` 0.078ms（含 ORV 分配/发射 ~0.067ms 固定开销）；
  对比 `[16,1024]`→`[126,1024]` 的增量 GPU 时间仅 ~0.011ms，已与 cuFFT 的 0.0137ms 同量级；
  大头是 ORV 单次调用固定开销与 `T.rfft` 的轴处理/Python 层（0.112ms vs 内核 0.067ms）。
- stft_mag fwd-only 0.472ms、stft_power 0.474ms、stft fwd 0.389ms；mel fwd 0.634ms。
- istft 探针：带 hann 窗 1.215 / 0.507 ms（2.40×）；window=None 1.189 / 0.521（2.28×）。

  V100 STFT 阶段分解（fwd-only，加频谱/缓存优化前测得）：pad reflect 0.084、unfold 0.076、乘窗 0.043、
  rfft 0.170、permute 0.032、功率组合 0.181、mel 滤波器组重建+H2D 0.217、Mel 投影 0.087ms；
  本轮已消除功率组合（原生内核）与滤波器组重建（缓存），并替换 Mel 投影为原生内核。

## 6. 诚实边界与下一批

- **原生 FFT 仅支持 2 的幂且 N≤4096**（动态 shared 8N 字节）；非 2 的幂或更大 N 回退 DFT 基 matmul（正确但慢）。
  内核为标量 radix-2（每级 `__syncthreads`、每蝶形 `sincosf`），未做 radix-4/共享旋转因子表；
  但 GPU 本体已接近 cuFFT 量级，当前主要差距在 ORV Python/launch/autograd 固定开销。
- **stft_mag/power 仍 1.7–2.2×、mel 3.3×**：STFT fwd 链仍是多步 ORV 算子组合
  （pad → unfold → 乘窗 → rfft → permute → 功率/幅值；Mel 再投影）。下一步可把
  「pad+unfold+乘窗+rfft+输出转置」融合为原生 STFT 内核（fwd 一次发射，反向拆成原生 adjoint + unfold_bwd + pad_bwd），
  并把 power 与 Mel 投影进一步融合，可望把 mel 压到 ~2× 内；或降低 ORV 单算子固定开销（参数模板/分配池缓存已较薄）。
- **istft 仍 2.0×**：剩余在 `frames_time` 的两次 cuBLAS matmul、两次 permute/连续化、窗乘/除法、`_pad` 裁剪等；
  缓存仅在常量窗（无梯度）时生效，`window` 需要梯度时回退原重建路径。
- 其他剩余慢项：一元算子 2–3×（固定开销）、`conv2d` 1.9–3.1×、`conv_transpose1d` 大形状 2.8×、
  `bicubic` 1.9×、`T.pad` 3D+、池化 `return_indices`、`instance_norm` eval 统计等。
