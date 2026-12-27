# R228 — 音频/信号频域基础算子：unfold + 窗函数 + FFT（实数打包）/ STFT / iSTFT / Mel（CPU + V100 CUDA 实测）

TGAI V3 原生多模态（音频 / 图片 / 视频）的**音频地基**。本轮之前 ORV 完全没有 FFT/STFT/窗函数/Mel
（`docs/EXTERNAL_SVS_2026-11-15.md` 里明确记为缺口；当时只有 examples 下的组合式插件 `stft_mag`）。
本轮补进引擎主体：`python/tgai_go/train/audio_ops.py` + `T.unfold`。

## 关键设计：没有 complex dtype → 实数打包 `[..., freq, time, 2]`

ORV Tensor 只有实数 float32。频域接口统一用最后一维 `[real, imag]` 打包复数，与 PyTorch 一一对应：
`T.stft(x)[..., 0]` ↔ `torch.stft(x).real`，`[..., 1]` ↔ `.imag`；`T.rfft` 同理。
`return_complex=True` 会明确报 NotImplementedError（不假装支持）。

## 新增 API（全部 `T.` 顶层 + `T.functional.`）

| 类别 | 函数 | 语义/对拍 |
|---|---|---|
| 形状 | `T.unfold(input, dim, size, step)`（+ `Tensor.unfold`） | **`torch.Tensor.unfold`** 语义（dim 维→窗口数、size 追加在最后）；gather_flat 实现、可微 CPU/CUDA；不是 `F.unfold`（im2col 未实现） |
| 窗函数 | `hann_window / hamming_window / blackman_window / bartlett_window / kaiser_window` | torch 公式，`periodic` 默认 True；n=0/1 边界；`device=` 支持 CPU/CUDA |
| FFT | `fft / ifft / rfft / irfft`（打包实数） | 对齐 `torch.fft.*` 的 real/imag；支持 n 截断/零填充、任意 `dim`、`norm=backward|ortho|forward`；fwd+grad |
| STFT | `stft`（打包）、`stft_mag`（幅值）、`stft_power`（功率）、`istft` | 对齐 `torch.stft / torch.istft`：center、pad_mode(constant/reflect/replicate/circular)、win_length（窗居中零填充到 n_fft）、normalized、onesided、length（含 >natural 补零语义）、`(real, imag)` 二元组输入 |
| Mel | `hz_to_mel / mel_to_hz / melscale_fbanks / mel_spectrogram` | 对齐 `torchaudio`：HTK/Slaney、norm="slaney"、power、n_fft/win_length/hop_length、center/pad_mode/onesided、normalized（True/"window"/"frame_length"）、f_min/f_max |

实现方式：DFT 基矩阵 matmul（缓存）+ `unfold` 分帧 + 分块重叠相加（`_overlap_add`，仅 ceil(n_fft/hop) 次 pad+加，
不是逐帧循环）；**不写新内核**，前向/反向全部走 ORV autograd（CPU/CUDA 共用）。

## 验证（实测）

**本地 CPU**（torch 2.13.0+cpu、torchaudio 2.11.0+cpu）：
- `pytest tests/test_audio_ops_r228.py -q` → **6 passed**（约 100 个配置子用例）：
  - unfold：4 组 shape/dim/size/step 前向+梯度 vs torch（误差 0）；Tensor 方法；错误路径
  - windows：5 种 × n∈{1,2,3,8,17} × periodic 两态 vs torch，max abs ≤ 7.2e-7
  - FFT：rfft/irfft(奇偶 n)/fft/ifft、dim=-1/1、n 截断/补零、ortho；fwd+grad rel ~1e-7；往返误差 ~3e-7
  - STFT：9 组（center=False、normalized、win_length=8、奇 n_fft=15、4 种 pad_mode、onesided=False）real/imag rel ≤ 1.5e-7；
    mag/power rel ≤ 1.1e-7；power 和对波形梯度 rel 1.4e-7；window=None≡矩形窗；return_complex=True 报错
  - iSTFT：8 组（length=100/120/80/105、normalized、win_length=8 + odd n_fft、center=False+ones 窗）rel ≤ 9.4e-7；
    stft→istft→sum(y²) 对波形梯度 rel 1.6e-7；(real,imag) 输入≡packed；NOLA 不满足报 ValueError
  - Mel：10 组（norm=slaney、mel_scale=slaney、power=1、normalized=True/"frame_length"、center=False、
    win_length=32、f_min/f_max、默认 hop=win_length//2）vs torchaudio MelSpectrogram rel ≤ 1.1e-6；
    melscale_fbanks rel ≤ 1.4e-6；mel 梯度 rel 8.6e-7；onesided=False 自洽检查
- 形状回归（*shape*.py）+ R228：**26 passed, 11 skipped**（skip 为无 CUDA 的 CUDA 测）。

**V100（driver 580.88，`CUDA_LAUNCH_BLOCKING=1`，torch 2.6）**：
- `pytest tests/test_audio_ops_cuda_r228.py -q` → **4 passed in 3.59s**
  （unfold+windows / FFT 族 / STFT+iSTFT / Mel：CUDA 前向+梯度 vs CPU rel < 5e-5，且断言输出 device=cuda）
- 注：V100 上未装 torchaudio，故 `test_audio_ops_r228.py` 整文件被 importorskip（CPU parity 已在本机完成）。

## 诚实边界 / 已知限制

1. **性能**：组合式 DFT 是 O(n_fft²)（比 cuFFT 慢；`EXTERNAL_SVS` 测过旧插件 33×）。本轮目标是正确性 + 可微 + CPU/CUDA 共用；
   真正追平需要原生 cuFFT 内核（R2C/C2R + 重叠相加），留待后续；接口已按 packed real 定好，换内核不动上层。
2. **复数**：只能实数打包，不是 torch complex dtype；`ifft` 只返回实部。
3. `F.unfold`（im2col）未实现；只有 `Tensor.unfold` 语义。
4. `torchaudio.MelSpectrogram(onesided=False)` 已弃用并忽略；ORV 的 `mel_spectrogram(onesided=False)` 按全谱实现（自洽，非 torchaudio 对拍）。
5. 基矩阵按 (n_fft, device) 缓存；极多不同 n_fft 时会占显存/内存（实验规模可接受）。
6. Mel/STFT 的 CUDA 数值在 V100 上与 CPU 对拍（torch 2.6 CPU 参考），未宣称与 cuFFT 逐位一致。
