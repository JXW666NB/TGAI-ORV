# R230 — R225/R226/R228/R229 新算子体检：数学对齐 + 速度对齐（V100）

> 2026-12-27 · V100-PCIE-32GB（driver 580.88，torch 2.6.0+cu124，Python 3.11）通过 SSH 实测；
> 本地 macOS/Linux? 不——本地 Windows + torch 2.13.0+cpu（CPU 对拍基准）。
> 工具：`tools/op_healthcheck_r230.py`（`--math` / `--speed` / `--all --json`）；
> Mel 参考：`tools/goldens/mel_r230.npz`（本地 torchaudio 2.11 生成，因为 V100 没装 torchaudio）。

## 0. 结论（先说结果）

1. **数学对齐：41/41 OK**。覆盖 R225 bicubic、R226 16 个常用算子 + area、R228 `unfold`/窗/FFT/STFT/iSTFT/Mel、
   R229 pooling 1d/2d/3d + adaptive pool 1d/3d + instance_norm + conv_transpose1d。
   前向 `fwd_rel` 全部 ≤ 4.4e-6（多数 0~2e-7；Mel 对 torchaudio golden 为 4.33e-6），
   可导项梯度 `allclose(rtol=3e-4, atol=2e-4)` 全过。
2. **速度对齐：先测基线，再按瓶颈优化；本轮把 5 类最慢项拉低了 6×~340×**：
   - `avg_pool2d` 22.9 → **2.1 ms**（142× → 12.8× torch）
   - `interpolate area` 271 → **0.78 ms**（1630× → 4.5× torch）
   - `adaptive_avg_pool3d` 114.9 → **0.98 ms**（743× → 6.6× torch）
   - `reflection_pad2d` / `replication_pad2d` 12.8 / 5.9 → **1.07 / 0.95 ms**（~6× torch）
   - `conv_transpose1d` 76.4~103 → **2.1 ms**（273× → 6.2× torch）
   - `adaptive_avg_pool2d` 23.3 → **3.9 ms**；`avg_pool3d` 4.9 → 4.6 ms（见 §4 诚实说明）
   - 数学在优化前后都重跑 **41/41 OK**；本地/V100 回归全过。
3. **剩余慢项已定位到根因**（多数是 CUDA 路径走主机 numpy 回退或缺少原生 kernel）：
   max_pool2d/3d、hardsigmoid/hardswish、threshold、bicubic、unfold、istft、instance_norm、mel 等；
   本轮不假装它们已对齐，列在 §4 作为下一批内核/优化候选。

## 1. 方法与口径

- **数学**：ORV CUDA vs PyTorch CUDA（torch 2.6，V100）同形状前向 + 梯度；Mel 无 torchaudio →
  对 `tools/goldens/mel_r230.npz`（本地 torchaudio 2.11 CPU 生成，4 组配置）。容差：前向 `fwd_rel < 3e-5`，
  梯度 `np.allclose(rtol=3e-4, atol=2e-4)`。
- **速度**：ORV CUDA vs PyTorch CUDA，**async 计时**（不设 `CUDA_LAUNCH_BLOCKING`；`warmup=3, iters=10`，
  个别 `iters=5`），fwd+bwd 除标注 fwd 外；`ratio = orv_ms / torch_ms`。
  同一进程、同一张 V100 上对比；单次测量有 ±10–30% 噪声（GPU 时钟/功耗状态），
  **同次运行内的相对关系为准**，绝对值仅作量级参考。
- 初始基线（优化前）与终版（本轮全部优化后）各跑一次 `--all`，分别保存在
  `r230_health_out2.txt` / `r230_health_out4.txt`（本地 staging；JSON：`_r230_health.json`）。
- 复现：`C:\Python311\python.exe -X utf8 tools\op_healthcheck_r230.py --all --json out.json`
  （`PYTHONPATH=D:\orv_r133\python`；V100 运行，或本地 `--math` 仅 CPU 对拍部分）。

## 2. 数学对齐明细（41/41 OK，V100 CUDA）

| 组 | 条目 | 前向 fwd_rel | 梯度 |
|---|---|---|---|
| R228 音频 | windows（5 窗 × 5 长度 × periodic） | 1.07e-6 | 无解析梯度项 |
| | unfold `[4,3,10]` dim=2 k4 s3 | 0 | OK (0) |
| | rfft / irfft / fft | 1.95e-7 / 8.7e-8 / 1.95e-7 | OK (1.05e-7 / 9.67e-8 / 9.66e-8) |
| | stft（center / center=False / normalized / 窗 / 全谱） | 2.2e-7（win8 1.61e-7） | 无解析梯度项 |
| | stft_power | 2.2e-7 | OK (1.72e-7) |
| | istft | 1.22e-7 | 无解析梯度项 |
| | mel_spectrogram（4 配置 vs torchaudio golden） | 4.33e-6 | OK (3.6e-7) |
| R226 | hardsigmoid / hardswish / softsign / reciprocal / threshold | 0 | OK（hardswish 1.4e-7，其余 0） |
| | glu / lerp / hypot | 0 / 3.8e-8 / 5.57e-8 | OK (3.46e-8 / 1.4e-8 / 1.19e-7) |
| | pixel_shuffle / pixel_unshuffle / channel_shuffle | 0 | OK (0) |
| | reflection_pad1d / replication_pad1d / reflection_pad2d / replication_pad2d | 0 | OK（0 / 0 / 4.01e-8 / 6.99e-8） |
| | adaptive_avg_pool2d (2,3) | 8.76e-8 | OK (4.97e-8) |
| | interpolate area 4D | 6e-8 | OK (9.93e-8) |
| | interpolate bicubic ac=False | 2.13e-7 | OK (2.06e-7) |
| R229 | max_pool1d / avg_pool1d | 0 | OK (0 / 0) |
| | max_pool2d / avg_pool2d（cip=False） | 0 | OK (0 / 9.08e-8) |
| | max_pool3d k(2,3,2) s(1,2,2) p(1,1,0) / avg_pool3d k3 s2 p1 ceil | 0 | OK (6.39e-8 / 5.75e-8) |
| | adaptive_avg_pool1d out=5 / adaptive_avg_pool3d (2,3,4) | 2.15e-8 / 1.47e-7 | OK (1.01e-7 / 1.15e-7) |
| | instance_norm affine eps=1e-5 | 1.19e-7 | OK (1.36e-7) |
| | conv_transpose1d s2 p1 op1 | 0 | OK (9.68e-8) |

> `grad_ok=None` 的条目（windows/stft/istft）在健康检查脚本里没有解析梯度参考（非“梯度不通过”）。
> 优化后（切片池化、gather adaptive、pad 快路径、relu6 硬激活、conv_transpose1d 余数类快路径）
> 再跑 `--math` 仍 **41/41 OK**。

## 3. 速度对齐：优化前 → 优化后（V100 async，ms，fwd+bwd）

| 算子（shape） | 优化前 orv / torch | 优化后 orv / torch | 提速 | 优化手段 |
|---|---|---|---|---|
| R226 reflection_pad2d `[4,32,64,64] p2` | 12.78 / 0.17 | **1.07 / 0.17**（6.2×） | 12× | slice+flip+cat 替代 gather_flat 大索引 |
| R226 replication_pad2d 同上 | 5.88 / 0.17 | **0.95 / 0.16**（6.1×） | 6.2× | 同上（edge 切片重复） |
| R226 adaptive_avg_pool2d `[8,64,56,56]->7×7` | 23.33 / 0.16 | **3.90 / 0.18**（21.9×） | 6× | 窗口 gather 计划（缓存）+ 权重一次乘/归约 |
| R226 interpolate area `[8,8,112,112]->28×28` | 271.0 / 0.17 | **0.78 / 0.17**（4.5×） | **346×** | 复用 adaptive gather |
| R226 interpolate bicubic `[2,3,64,64]->128` | 7.33 / 0.16 | 7.51 / 0.16（47.6×） | ~1× | 未优化（gather 4×4×4 tap 计划，见 §4） |
| R228 unfold `[8,16,1024] dim2 k4 s2` | 2.38 / 0.16 | 2.36 / 0.17（13.8×） | ~1× | 未优化 |
| R228 rfft / fft `[16,1024]` | 0.74 / 0.37；0.71 / 0.32 | 0.71 / 0.34；0.71 / 0.34（2.1×） | ~1× | 已接近（组合 DFT） |
| R228 stft_mag / stft_power `[2,16000]` n1024 hop256 | 1.90 / 0.42；1.81 / 0.55 | 1.89 / 0.55；1.82 / 0.48（3.5–3.8×） | ~1× | 未优化 |
| R228 istft `[2,513,63,2]` | 4.8–17 / 0.64–1.75 | 4.8–17 / 0.64–1.75（6.7–27×） | 波动大 | 未优化（overlap-add 组合） |
| R228 mel `[2,16000]`（fwd） | 1.76 / 0.215 | 1.79 / 0.212（8.4×） | ~1× | 未优化 |
| R229 avg_pool2d `[8,64,56,56] k3 s2 p1` | 22.93 / 0.16 | **2.11 / 0.17**（12.8×） | **10.9×** | slice+stack+sum（原生内核）替代 3.6M gather |
| R229 avg_pool3d `[2,8,16,32,32] k3 s2 p1` | 4.86 / 0.17 | 4.65 / 0.16（29.9×） | ~1.05× | 27 片 slice+stack+sum；前向单测 2.3ms，反向另 ~2.3ms（见 §4） |
| R229 adaptive_avg_pool3d →(4,8,8) | 114.9 / 0.16 | **0.98 / 0.15**（6.6×） | **117×** | 同上 gather 计划 |
| R229 max_pool2d `[8,64,56,56] k3 s2 p1` | 24.02 / 0.17 | 24.01 / 0.17（138.5×） | ~1× | 未优化（见 §4） |
| R229 max_pool3d `[2,8,16,32,32]` | 4.08 / 0.17 | 4.07 / 0.16（26.3×） | ~1× | 未优化 |
| R229 instance_norm `[8,32,56,56]` affine | 3.39 / 0.30 | 3.39 / 0.30（11.4×） | ~1× | 未优化（group_norm 组合） |
| R229 conv_transpose1d `[2,64,1600] k4 s2 p1` | 76.4–103 / 0.28–0.31 | **2.13 / 0.35**（6.2×） | **36–50×** | 按 stride 余数类分解：每 k 一次 matmul + 移位切片求和 |
| R226 hardsigmoid `[1024,1024]` | 21.04 / 0.14 | 15.73 / 0.14（113×） | ~1.3× | 改 relu6(x+3)/6，但 relu6 CUDA 仍主机回退 |
| R226 hardswish `[1024,1024]` | 21.31 / 0.14 | 21.55 / 0.15（144×） | ~1×（噪声内） | 改 x·relu6(x+3)/6，同上未获实质加速 |
| R226 softsign / reciprocal `[1024,1024]` | 2.30/0.25；2.19/0.15 | 2.30/0.26；2.18/0.15（9–15×） | ~1× | 未优化 |
| R226 threshold `[1024,1024]` | 7.36 / 0.16 | 7.76 / 0.14（55×） | ~1× | 未优化 |
| R226 glu / lerp / hypot | 0.83 / 0.22 / 0.33 | 0.83 / 0.22 / 0.31（1.5–4.5×） | ~1× | 已可接受 |
| R226 pixel_shuffle/unshuffle/channel_shuffle | 0.48–0.64 / 0.18–0.52 | 0.48–0.48 / 0.17–0.19（1.2–2.9×） | ~1× | 已可接受 |

> `torch` 列在两次运行间也会波动（例：istft torch 0.68 → 1.75 ms），所以同一行前/后对比看 orv 绝对 ms 与
> 同次 ratio 更稳；表中优化前/后来自两次独立 `--all`。

## 4. 根因、改动与诚实边界

### 4.1 本轮实际改了什么（代码）

1. **池化计划向量化 + 缓存**（`layers_extra._pool_plan`、`vision_video_ops._pool_plan_3d`）：
   旧的 4/6 层 Python 循环建索引（`[8,64,56,56]` 一次 24ms，且每次重建）；改为 numpy 广播
   生成 + 16 条 LRU 缓存。语义/输出顺序不变。
2. **avg_pool2d 切片快路径**（`layers_extra._avg_pool2d_slices`，k≤64）：
   旧路径 `gather_flat` 3.6M 索引（单 gather 9ms）→ 零填充 + 每 tap 切片 + stack + `sum(dim=4)`
   + 每输出位置分母（count_include_pad / cip=False / divisor_override 三种语义保留）。
3. **avg_pool3d 切片快路径**（`vision_video_ops._avg_pool3d_slices`，k≤64）：三轴切片 27 份 →
   stack + sum；分母为三轴计数乘积。
4. **adaptive_avg_pool 通用 gather 实现**（`vision_video_ops._adaptive_avg_pool_gather`）：
   1D/2D/3D 共用；窗口 index/权重按 shape 缓存（越界补 idx=0、权重 0 的哑槽）。
   替代旧逐 cell `narrow+mean`（28×28 输出 ~800 次算子调用）。R226 的 `adaptive_avg_pool2d`
   与 `interpolate(area)` 改调它。
5. **reflect/replicate pad 快路径**（`functional_batch_r226._pad`）：
   沿各轴依次 slice+flip（reflect）或重复边界 slice（replicate）+ cat；语义校验保留
   （reflect 要求 pad < 该轴长度；负 pad 仍 NotImplementedError）。
6. **hardsigmoid / hardswish 改 relu6 组合**（`functional_batch_r226.py`）：数学与 torch 2.13
   边界梯度一致（±3 点已核对：hardsigmoid 0、hardswish -3→0 / +3→1）。但 `relu6` 的 CUDA 路径
   目前是 `_relu6_cuda` D2H→numpy→where 回退，所以**没拿到预期加速**（见下）。
7. **conv_transpose1d 余数类快路径**（`vision_video_ops.py`）：
   `t = i*s - p + k*d` 按 `t mod s` 分余数类 → 每个 kernel tap 一次 matmul（`x^T @ w_k`），
   再按 shift 对切片求和，最后按余数类 `stack` 交错。相对旧版（经 `conv_transpose2d` 逐通道逐 tap
   gather+cat）在 `[2,64,1600] k4 s2 p1` 上 **76–103ms → 2.1ms**；支持 stride/dilation/groups/output_padding。
   新测试 `tests/test_conv_transpose1d_fast_r230.py` 覆盖 ~78 组配置 + 大形状 + 非法 output_padding。

### 4.2 仍然慢的项（不掩饰）

- **max_pool2d 138× / max_pool3d 26×**：当前 max 池化仍靠 numpy 侧 argmax 选最大位置
  （CUDA `T.amax` 实测 14ms fwd / 35ms bwd，反而更慢；且没有 `T.maximum` 原生 kernel）。
  下一步需要原生 CUDA `maximum`/pool-max kernel（或 fused max-pool 内核），不能靠组合再挤多少。
- **hardsigmoid 113× / hardswish 144× / softsign 9× / reciprocal 15× / threshold 55×**：
  R126 的 `activation_extra` CUDA 路径多为 host numpy 回退（`_relu6_cuda` 也是），
  要真正快需把这批逐元素激活搬到 CUDA 内核（`cuda.py` NVRTC 元素级内核已有基础）。
  当前 relu6 版**数学正确且略省算子，但速度没有实质对齐**，这是已知差距。
- **bicubic 47×（7.5ms）**：4×4×4 抽头 gather 计划与 4 次加权；可考虑缓存索引/权重为 CUDA 张量
  或 separable 1D 卷积两次。**unfold 13.8×（2.36ms）**：1M 级 gather 索引；可做原生 unfold 内核。
- **istft 6.7–27×（4.8–17ms 波动）**：overlap-add 组合（scatter/add 多步）；后续可换成
  fold/矩阵乘或 CUDA scatter-add 内核。
- **instance_norm 11.4×（3.4ms）**：走 group_norm 组合；后续可 fused（减小中间张量）。
- **avg_pool3d 29.9×（4.6ms）**：slice 路径把 27 片堆成 `[N,C,od,oh,ow,27]`（884k 元素），
  前向 stack ~1.8ms、反向再 2ms+。可改**可分离三轴池化**（每轴 3 片，共 9 片，逐轴 sum × 各轴计数）
  进一步降到 ~1.5ms 量级（下轮候选；本轮先用 slice 路径保证正确/可微）。
- **adaptive_avg_pool2d 21.9×（3.9ms）**：gather 计划 3.6M 索引（~9ms 级在旧 gather；现权重乘+sum）。
  与 area 相同实现但 7×7 输出位置多、计划更大；可进一步改 slice 版或缓存 CUDA 索引。
- **mel 8.4×（1.8ms fwd）/ stft 3.5×**：组合 DFT（`O(n_fft²)`）对比 cuFFT；后续原生 cuFFT 内核。
- **conv_transpose1d 6.2×（2.1ms）**：已从 273× 拉到 6×，剩余是 matmul+切片组合开销；
  `conv_transpose2d` 仍走旧 gather 组合（未优化，2D 上采样后续同样可做余数类分解）。

### 4.3 诚实边界

- 速度数字是**单卡单进程、短迭代、async** 的体检口径，不是训练稳态吞吐；不能直接外推为端到端训练加速。
- 所有优化都保持 41/41 数学体检通过 + 本地/ V100 既有回归通过；但没有对每个优化都做逐位/逐配置穷举
  （e.g. avg_pool3d slices 覆盖了 R170/R172/R176/R229 既有全部测试配置；conv_transpose1d 新测试覆盖
  ~78 配置的随机抽样 + 6 组大形状；均与 torch 2.13/2.6 对拍）。
- V100 上 torch 是 2.6、本地是 2.13；对拍容差按 fwd<3e-5、grad allclose(3e-4, 2e-4) 判定，
  个别算子（hardsigmoid/hardswish ±3 边界）torch 2.6 与 2.13 符号约定不同，健康检查沿用 R226 处理
  （健康检查的输入不含恰好 ±3 的边界点，边界单测在本地 torch 2.13 上验证）。

## 5. 验证记录（本轮命令与结果）

本地（Windows，torch 2.13.0+cpu / torchaudio 2.11）：
- `pytest tests/test_conv_transpose1d_fast_r230.py tests/test_vision_video_ops_r229.py -q` → **99 passed**
  （其中 conv_transpose1d 快路径参数化 + 7 个 R229 测试）。
- 全量相关回归（R225/R226/R228/R229 + conv/pool/norm + R230 新测试）→ **205 passed, 13 skipped**
  （13 skipped 为本地无 CUDA 的 CUDA 专项测试）。
- `pytest tests/test_ops_batch_r226.py tests/test_interpolate.py tests/test_interp_bicubic_r225.py
  tests/test_vision_video_ops_r229.py tests/test_audio_ops_r228.py tests/test_avgpool_* tests/test_pool_ceil_mode_r176.py -q`
  → **76 passed**（优化后中间回归）。
V100（driver 580.88，torch 2.6.0+cu124，`CUDA_LAUNCH_BLOCKING=1`）：
- `pytest tests/test_ops_batch_r226.py tests/test_ops_batch_r226_cuda.py tests/test_interpolate.py
  tests/test_interp_bicubic_r225.py tests/test_avgpool_count_include_pad_r170.py
  tests/test_avgpool_divisor_override_r172.py tests/test_pool_ceil_mode_r176.py -q` → **68 passed**。
- `pytest tests/test_conv_transpose1d_fast_r230.py tests/test_vision_video_ops_r229.py
  tests/test_vision_video_ops_cuda_r229.py tests/test_audio_ops_cuda_r228.py -q` → **106 passed**。
- `python tools/op_healthcheck_r230.py --all` → **MATH SUMMARY: 41/41 OK**，30 项 speed 完成并写 `_r230_health.json`。
