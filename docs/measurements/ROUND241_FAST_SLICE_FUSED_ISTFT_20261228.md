# R241 — 原生快切片路径、`native_ready` 驱动查询缓存、融合原生 iSTFT

> V100-PCIE-32GB（driver 580.88，torch 2.6.0+cu124，`CUDA_LAUNCH_BLOCKING=1`）实测。
> 针对 R240 表中剩余三项（`mel` 1.9×、`istft` 2.0×、`rfft/fft` 1.6–2.1×）继续下压：
> ① 修原生包装层的隐藏固定开销（每次 `native_ready()` 都调 `cuMemGetInfo`）；
> ② 给 CUDA 简单单轴切片/整维索引加原生快路径（`rfft/fft` 体检中 `_pair_complex` 的 `narrow`
>    走通用 `index_gather` + `index_scatter_add`，两次 narrow fwd 就占 0.122ms，单 narrow fwd+bwd 0.279ms）；
> ③ 融合原生 iSTFT（帧级逆 FFT + overlap-add/NOLA 归一化，替代逆 DFT 基两次 matmul + 窗乘 + overlap-add 组合链）。

## 1. `native_ready()` 固定开销修复（惠及所有原生算子）

旧实现每次调用都执行 `rt.free_device_bytes()` → `cuMemGetInfo_v2` 驱动调用。运行时就绪后改为直接返回
`rt.ready`（未就绪仍走旧探测；`TG_NO_NATIVE` 语义不变），省去每次原生算子 ~0.05–0.08ms 固定开销。
实测（同一探针，其他代码不变）：`stft_mag` fwd+bwd 0.376→0.283ms、`mel` fwd 0.352→0.192ms、
`rfft` healthbench 路径 0.556→0.481ms。

## 2. 原生切片快路径（新内核组 `slice`，`tgai_r233_slice.cu`）

| 内核 | 作用 |
|---|---|
| `r233_slice_axis_fwd` | `x` 视为 `[O,D,I]`，取第 1 维 `[start,start+R)`：`y[(o*R+r)*I+j] = x[(o*D+start+r)*I+j]`。 |
| `r233_slice_axis_bwd` | 伴随（确定性）：`dx[(o*D+d)*I+j] = (d∈[start,start+R)) ? g[(o*R+d-start)*I+j] : 0`；零填充+写入切片，无 atomic。 |

**接入**：`__init__.py::_getitem_cuda` 在通用 `index_gather` 前加入 `_simple_axis_slice` 识别器——当索引只有
**一个维度**是非整维的步长 1 切片或整数索引、其余维全取（含 Ellipsis 展开、负整数索引、空切片）时走原生内核；
其余（多轴切片、负步长、`x.T` lazy 转置、非 f32、`TG_NO_NATIVE`）自动回退通用路径。
20 组切片（2D/3D/4D、中间轴/末轴/首轴、Ellipsis、负索引、空切片、多轴回退、逆序步长回退）CUDA vs CPU
前向/梯度逐位一致（`val=0, grad=0`）；`narrow+reshape×2` fwd 0.122→0.105ms，单 narrow fwd+bwd 从 0.279ms 大幅下降。

## 3. 融合原生 iSTFT（`fft` 组追加 4 内核 + `istft_core()`）

语义：`spec [B,F,T,2]`（onesided: F=N/2+1；full: F=N），`window [N]`（常窗），`base = _inverse_base_scale(norm,N)`，
`full=(T-1)*hop+N`，输出坐标 `p` 对应 full 坐标 `p_full=p+start`（`start = center ? N/2 : 0`）。

| 内核 | 作用 |
|---|---|
| `r233_istft_frames` | 一块一帧：装入打包频谱（`k≥F` 补 0）→ `onesided` 时 shared 内 Hermitian 扩展 → 未归一化逆 FFT → 取实部 × `base` × `win[i]` 写入 `fw[B,T,N]`。 |
| `r233_istft_ola` | 每输出采样点 `(b,p)`：`p_full=p+start`；`p_full≥full` 写 0（`length` 超全长尾部补零）；否则枚举覆盖 `p_full` 的帧 `t`（`p_full-N < t*hop ≤ p_full`），`num=Σ_t fw[t,p_full-t*hop]`，`den=Σ_t win[p_full-t*hop]²`，输出 `num/den`。 |
| `r233_istft_bwd_ola` | `g [B,L] → dfw [B,T,N]`：每 `(b,t,i)` 求 `p_full=t*hop+i`；在有效区间内 `g/den`（den 用同一公式现算），其余 0。 |
| `r233_istft_bwd_spec` | `dfw → dspec [B,F,T,2]`：`dfw*win*base` 作实部做正 `FFT_unscaled`，乘 `s_k`（onesided：DC 与偶数 N 的 Nyquist 为 1，其余 2；full：全 1）。 |

**接入 `audio_ops.istft`**：CUDA、连续 f32、n_fft 为 2 的幂 ≤4096 时先走融合原生路径（`istft_core` 一次自定义
autograd：fwd 2 内核 + bwd 2 内核）；NOLA 校验改用缓存的 numpy 分母 `_istft_den_np`（按 Tn/hop/窗内容缓存，
与旧 GPU 分母 min 判据等价语义，无 D2H 同步）；`center`、`onesided` True/False、`normalized`、`length` 给定/None/0/
超全长尾部补零、tuple/打包输入、自定义窗与错误语义全部保持；不适用（非 2 的幂、`length=0`、极小 full 边界、
`TG_NO_NATIVE`）自动回退 R238/R239 的旧链路。

**验证**：13 组 iSTFT 配置（nf 16/32/1024、hop 4/8/256、center True/False、normalized True/False、onesided
True/False、length 7/40/50/100/500/8000/16000/None/0、hann/矩形/自定义窗、打包与 (re,im) tuple 输入）
CUDA 融合 vs ORV CPU 旧链路：**fwd ≤4.79e-7、grad ≤6.37e-7**；NOLA 违例仍抛 `ValueError`。

## 4. 验证与体检（V100）

**新测试 `tests/test_native_slice_istft_r241.py`**：
- `test_native_slice_fast_path_parity`：20 组切片 CUDA vs CPU 前向+梯度；断言 `slice` 组与两个内核发射。
- `test_native_istft_fused_parity`：13 组 iSTFT 配置前向+梯度；NOLA 错误；断言 4 个 iSTFT 内核发射。
- `test_native_istft_fallback_non_pow2_and_disabled`：非 2 的幂 `n_fft=12` 回退旧链路、`TG_NO_NATIVE=1` 回退一致。

**V100 组合回归**（`_cmd_r241_test.txt`）：新测试 + R233–R240 + R226/R229/R231/R228 CUDA 测试 → **45 passed**。
**R230 全量体检复跑**：`MATH SUMMARY: 41/41 OK`（rfft/irfft/fft、stft 5 项、stft_power、istft 全过，`fwd_rel` ≤2.2e-7）。
**本地 CPU 回归**：19 文件 **249 passed, 2 skipped**。

## 5. 速度（V100 async，fwd+bwd；orv/torch，R230 体检口径）

| 算子（shape） | R240 orv / torch | **R241 orv / torch** | 本轮变化 |
|---|---|---|---|
| R228 rfft `[16,1024]` dim=-1 | 0.563 / 0.354 ms（1.6×） | **0.453 / 0.338 ms（1.3×）** | 1.24× |
| R228 fft `[16,1024]` dim=-1 | 0.690 / 0.325 ms（2.1×） | **0.443 / 0.338 ms（1.3×）** | 1.56× |
| R228 stft_mag `[2,16000]` n1024 hop256 | 0.406 / 0.428 ms（0.9×） | **0.268 / 0.425 ms（0.6×）** | 1.51× |
| R228 stft_power 同上 | 0.375 / 0.486 ms（0.8×） | **0.279 / 0.504 ms（0.6×）** | 1.34× |
| R228 istft `[2,513,63,2]` n1024 hop256 | 1.219 / 0.613 ms（2.0×） | **0.379 / 0.612 ms（0.6×）** | **3.22×** |
| R228 mel `[2,16000]` n1024 hop256 m80（fwd） | 0.415 / 0.216 ms（1.9×） | **0.242 / 0.217 ms（1.1×）** | 1.71× |

探针（独立稳态测量，fwd+bwd）：istft `[2,513,63,2]` length=16000 hann **0.373 / 0.507 ms（0.74×）**；
length=None hann 0.405/0.527（0.77×）；rect 0.369/0.482（0.77×）；stft_mag 0.283ms；mel fwd 0.192ms；
rfft 体检路径 0.481ms（`_split_pair` 切片优化后）、`narrow+reshape×2` fwd 0.105ms。
R239 → R241 累计：stft_mag 2.2×→0.6×、stft_power 1.7×→0.6×、istft 2.0×→0.6×、mel 3.3×→1.1×、
rfft 1.9×→1.3×、fft 2.0×→1.3×。

## 6. 诚实边界与下一批

- **快切片**仅覆盖「单轴步长 1 切片 / 整维整数索引 + 其余维全取」；多轴切片、负步长、数组索引、
  lazy 转置仍走通用 `index_gather/scatter_add`（正确，较慢）；非 f32/CPU 不变。
- **融合 iSTFT** 需 `n_fft` 为 2 的幂 ≤4096；`window` 按常量（与原路径一致，window 梯度从未支持）；
  `length=0`/极小 full 边界回退旧路径；NOLA 校验用缓存的 numpy float64→float32 分母（判据语义等价，
  极端接近 0 的边界值可能与 GPU float32 累加差 1 ulp）。
- **rfft/fft 仍 1.3×**：FFT 内核 GPU 时间已与 cuFFT 同量级（126 帧 ~11µs vs 13.7µs）；差距主要是 ORV 单算子
  固定开销（`T.rfft` fwd ~0.11ms 含分配/发射/Python vs torch 0.014ms 内核）与 `_pair_complex` 的额外实/虚分离+加权图。
- **mel 仍 1.1×**（0.242 vs 0.217ms）：现为 3 个原生内核（stft_forward + spectrum_power + mel_project）+ Python；
  下一步可把「STFT + 功率/幅值 + Mel 投影」融合为单内核（fwd 1 内核，bwd 2 内核），预计 ~0.9× 以下。
- 其他剩余慢项：一元算子 2–3×（固定开销）、`conv2d` 1.9–3.1×、`conv_transpose1d` 大形状 2.8×、`bicubic` 1.9×、
  `pixel_shuffle/unshuffle` 2.4–2.8×、`T.pad` 3D+、池化 `return_indices`、`instance_norm` eval 统计等。
