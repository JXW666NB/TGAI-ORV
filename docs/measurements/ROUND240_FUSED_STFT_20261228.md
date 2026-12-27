# R240 — 融合原生 STFT 内核（pad 映射 + 分帧 + 加窗 + FFT + 输出布局）

> V100-PCIE-32GB（driver 580.88，torch 2.6.0+cu124，`CUDA_LAUNCH_BLOCKING=1`）实测。
> 接 R239（原生 FFT / 频谱后处理 / Mel 投影）之后，把 STFT 前向链剩余的多算子组合
> （pad → unfold → 乘窗 → rfft/fft → permute，5 步 + autograd 节点）融合成**单个原生内核**；
> 反向用 2 个原生内核（帧级伴随逆变换 + 输入中心 pad/分帧伴随）。

## 1. 内核（`fft` 组，`tgai_r233_fft.cu` 追加，复用 `r233_fft_inplace`）

**语义**：`x [B,L]`，`window [N]`（已居中零填充的常窗），`n_fft=N`（2 的幂且 ≤4096），
`hop`，`pad = center ? N//2 : 0`，`pad_mode ∈ {constant, reflect, replicate, circular}`，
`onesided`，`scale = _forward_scale(norm,N)`；`Lp=L+2*pad`，`T=(Lp-N)//hop+1`，`F=N//2+1` 或 `N`。

| 内核 | 作用 |
|---|---|
| `r233_stft_fwd` | 一块处理一帧 `(b,t)`：padded 坐标 `p=t·hop+i` 经 `r233_stft_src` 映射回原信号（constant→越界 0；reflect→单次反弹 `q<0→-q`, `q≥L→2(L-1)-q`；replicate→clamp；circular→模 L），乘 `window[i]` 入 shared 复数，做正 FFT，**直接按 `[B,F,T,2]` 写出**（省去原 permute）。 |
| `r233_stft_bwd_frames` | 反向第 1 步：`g [B,F,T,2] → dtw [B,T,N]`；每帧从 `g[b,:,t]` 装入（`k≥F` 补 0）做未归一化逆变换（`e^{+iθ}`），取实部 × `scale` × `window[i]`。 |
| `r233_stft_bwd_dx` | 反向第 2 步（**输入中心确定性 gather**）：`dtw [B,T,N] → dx [B,L]`；对每个输入位置 `q` 求其 padded 原像 `p`（reflect ≤3 点；replicate 边界为连续区间；circular 每 L 一点；constant 仅 `pad+q`），再枚举覆盖 `p` 的帧 `t`（`p-N < t·hop ≤ p`），累加 `dtw[t, p-t·hop]`。无 atomic、无需清零。 |

**Python API**：`stft_forward(x2d, window, n_fft, hop, pad, pad_mode, onesided, scale)` →
`[B,F,T,2]`，一次自定义 autograd（前向 1 内核 + 反向 2 内核）。
**接入**：`audio_ops.stft` 在 CUDA、f32、`N` 为 2 的幂 ≤4096 时先走融合原生内核（`window` 经
`_window_padded` 缓存设备张量）；不适用（非 2 的幂、N>4096、`pad_mode=reflect` 且 `pad≥L` 等）自动回退旧链路，
参数校验/错误语义保持（如 `pad≥L` 的 reflect 仍由旧路径抛 `ValueError`、`Lp<N` 仍报原错误）。
`stft_mag/stft_power` 由 R239 的 `spectrum_power` 原生内核接在融合 STFT 之后；`mel_spectrogram` 再接
R239 的 `mel_project` 原生投影 + 滤波器组缓存 → 整条 STFT/Mel 前向链只剩 2–3 个原生内核。

## 2. 验证（V100）

**新测试 `tests/test_native_stft_r240.py`**：
- `test_native_stft_fused_parity`：17 组 STFT 配置——4 种 `pad_mode`、`center` True/False、`onesided` True/False、
  `normalized` True/False、hann/矩形窗、`[2,16000]→n1024`、多维前导 `[2,3,200]`、`L=1` 反射/复制/循环、
  小长度 `L=5,n8`、非整除 hop；CUDA 融合 vs ORV CPU 旧链路前向+梯度；断言 3 个 STFT 内核发射。
- `test_native_stft_end_to_end_chains`：`stft_mag/stft_power`（含 constant 非单边）与 `mel_spectrogram` fwd+grad；
  reflect `pad≥L` 仍抛 `ValueError`。
- `test_native_stft_fallback_when_disabled`：`TG_NO_NATIVE=1` 回退旧链路，前向/梯度与融合路径一致。

探针误差：17 组 STFT **val ≤4.68e-7、grad ≤3.47e-7**；stft_mag/power/mel 链 ≤5.5e-7（梯度 ≤4.4e-7）。

**V100 组合回归**（`_cmd_r240_test.txt`）：新测试 + R233–R239 + R226/R229/R231/R228 CUDA 测试 → **42 passed**。
**R230 全量体检复跑**：`MATH SUMMARY: 41/41 OK`（rfft/irfft/fft、stft 5 项、stft_power、istft 全过，`fwd_rel` ≤2.2e-7）。
**本地 CPU 回归**：19 文件 **249 passed, 2 skipped**（CPU 路径语义不变）。

## 3. 速度（V100 async，fwd+bwd；orv/torch，R230 体检口径）

| 算子（shape） | R239 终版 orv / torch | R240 orv / torch | 本轮提速 |
|---|---|---|---|
| R228 stft_mag `[2,16000]` n1024 hop256 | 0.929 / 0.421 ms（2.2×） | **0.406 / 0.428 ms（0.9× — 快于 torch）** | **2.29×** |
| R228 stft_power 同上 | 0.928 / 0.545 ms（1.7×） | **0.375 / 0.486 ms（0.8× — 快于 torch）** | **2.47×** |
| R228 mel `[2,16000]` n1024 hop256 m80（fwd） | 0.694 / 0.211 ms（3.3×） | **0.415 / 0.216 ms（1.9×）** | **1.67×** |
| R228 istft `[2,513,63,2]` n1024 hop256 | 1.240 / 0.605 ms（2.0×） | 1.219 / 0.613 ms（2.0×） | —（未改） |
| R228 rfft / fft `[16,1024]` dim=-1 | 0.650 / 0.632 ms | 0.563 / 0.690 ms（1.6× / 2.1×） | 体检口径变异 |

探针（独立稳态测量）：`stft` 前向 **0.123ms**（R239 时 0.389ms，**3.2×**）；mel 前向 **0.348ms**（R239 0.634ms，
R238 前 1.23ms）；stft_mag fwd+bwd **0.387ms**、stft_power **0.400ms**（含 grad 完整链路）。
R239→R240 累计：stft_mag 1.517→0.406ms（**3.7×**）、stft_power 1.465→0.375ms（**3.9×**）、
mel 1.232→0.415ms（**3.0×**）。

## 4. 诚实边界与下一批

- **STFT 融合仅支持 2 的幂 `n_fft≤4096`**（动态 shared 8N 字节）；非 2 的幂/更大 n_fft 回退旧链路（正确但慢）。
  支持全部 4 种 `pad_mode`、center/onesided/normalized、任意 hop、多维前导与 `L=1` 边界。
- **window 按常量处理**（与原路径一致：旧 `_window_padded` 也转 numpy 构造常张量，window 梯度从未支持）；
  `window` 每次由 `_window_padded` 按内容缓存设备张量。
- **反向为 2 个内核**（帧级伴随 FFT + 输入中心 pad/分帧 gather）；`replicate` 边界元素需遍历 `pad+1` 个 padded 位置
  （典型 pad≤512 时仅影响首/末元素）；无 atomic、确定性。`n_fft` 非 2 的幂时的旧链路仍用 DFT 基 matmul 反向。
- **istft 仍 2.0×**：尚未做融合逆 STFT（当前是逆 DFT 基两次 cuBLAS matmul + 窗乘 + 原生 overlap-add + 缓存分母）；
  下一步可做对称的「原生 iSTFT 核心」（共轭对称扩展 + 逆 FFT + 窗/重叠相加融合），或把 istft 的 basis matmul 换成原生逆 FFT。
- **rfft/fft 体检口径 1.6–2.1×**：`_pair_complex` 在 ORV 侧含实/虚分离 + 两次乘加与权重图，torch 侧为 complex 运算；
  独立探针 rfft 1.31×、fft 1.22×；FFT 内核本体 GPU 时间已与 cuFFT 同量级（126 帧 ~11µs vs 13.7µs），
  差距在 ORV 每算子固定开销与测试口径。
- 其他剩余慢项：一元算子 2–3×（固定开销）、`conv2d` 1.9–3.1×、`conv_transpose1d` 大形状 2.8×、`bicubic` 1.9×、
  `T.pad` 3D+、池化 `return_indices`、`instance_norm` eval 统计、Pixelshuffle 等（2.4–2.8×）。
