# R236 — 原生 bicubic 2D 插值（可分离两趟 + 输入中心确定性反向）

> V100-PCIE-32GB（driver 580.88，torch 2.6.0+cu124，`CUDA_LAUNCH_BLOCKING=1`）实测。
> 目标：替换 R230 体检中剩余最大慢项 `interpolate bicubic`（9.11ms，56× torch；
> 旧实现为 16 次主机 numpy 索引 + `gather_flat` + 乘加的组合，反向再 16 路）。

## 1. 内核设计（`native_kernels.py`：`resample` 组，`tgai_r233_bicubic.cu`）

PyTorch bicubic 语义：4-tap cubic convolution，`A = -0.75`；`align_corners=False` 时
`src = scale*(o+0.5)-0.5`，`True` 时 `src = scale*o`；tap 下标裁剪到 `[0, in_s-1]`；
权重 `c2(t+1), c1(t), c1(1-t), c2(2-t)`。**利用可分离性拆成水平 + 垂直两趟**（每趟 4 读 1 写，
而非 16 路 gather）：

| 内核 | 作用 |
|---|---|
| `r233_bicubic_axis` | 对每条轴预计算每个输出坐标的 4 个 tap 下标 + 4 个权重（存 f32 缓冲，H/W 各调一次）。 |
| `r233_bicubic_h_fwd` | 沿 W 插值：`x[NC,H,W] → tmp[NC,H,OW]`（每线程 4 读 1 写）。 |
| `r233_bicubic_v_fwd` | 沿 H 插值：`tmp[NC,H,OW] → y[NC,OH,OW]`。 |
| `r233_bicubic_v_bwd` | `g[NC,OH,OW] → dtmp[NC,H,OW]`：**输入中心**枚举可能覆盖该输入行 `h` 的输出行 `oh`（区间由 `scale` 与 `ac` 解析给出，含 ±1 余量，边界由 tap 匹配精确判定），把重复 tap 的权重相加 `wsum=Σ_{t:tap==h} w_t` 后累加 `g*wsum`。确定性、无 atomic。 |
| `r233_bicubic_h_bwd` | `dtmp[NC,H,OW] → dx[NC,H,W]`（同理沿 W）。 |

Python API：`native_kernels.bicubic2d(x, out_h, out_w, scale_h, scale_w, align_corners)`，
一次自定义 autograd 完成前向（5 次内核：2×axis + h_fwd + v_fwd；axis 也可视为一次性计划）
和反向（v_bwd + h_bwd，2 次内核），返回 `None` 时回退旧组合实现。
接入点：`interp.py` 的 `mode == "bicubic"` 分支（`F.interpolate` / `nn.Upsample` 共用）。
scale 计算与旧实现/ PyTorch 完全一致：`ac`: `(in-1)/(out-1)`；否则 `1/scale_factor`
（`recompute_scale_factor is not True`）或 `in/out`。

## 2. 验证（V100）

**新测试 `tests/test_native_bicubic_r236.py`**：
- `test_native_bicubic_matches_torch_cuda_fwd_and_grad`：13 组用例（R225 全部 7 组 + 大规模
  64×64→128×128 / 非整数缩放 64→100×37（ac True/False）/ 下采样 17×19→0.5 / `size=(1,7)` 边界），
  前向+输入梯度直接对拍 **torch 2.6 CUDA**；断言 `resample` 组加载且 5 个内核全部发射。
- `test_native_bicubic_upsample_module_and_errors`：`nn.Upsample(mode="bicubic")` CUDA 路径；
  3D 输入 ValueError、`antialias=True` NotImplementedError 语义保持。
- `test_native_bicubic_fallback_when_disabled`：`TG_NO_NATIVE=1` 时回退旧组合实现，仍与 torch 一致。

探针逐项误差（14 组含上述用例）：

| 对比 | 前向 rel | 梯度 rel |
|---|---|---|
| **vs torch 2.6 CUDA** | **0.00e+00（全部逐位一致）** | ≤ 3.98e-7 |
| vs torch 2.13/2.6 CPU | ≤ 9.79e-7 | ≤ 6.67e-7 |
| vs ORV CPU（旧实现） | ≤ 4.53e-6（仅 64→100×37 非整数缩放） | ≤ 3.35e-6 |

> 与 torch CUDA 前向逐位一致得益于相同的 float32 坐标/权重运算顺序；与 CPU 双精度权重实现
> 在极端非整数缩放时有 ~4.5e-6 的 float32 舍入差（CUDA 测试以 torch CUDA 为基准）。

**V100 组合回归**（`_cmd_r236_test.txt`）：`test_native_bicubic_r236.py` + `test_native_pad_unfold_glu_r235.py` +
`test_native_conv_norm_r234.py` + `test_native_kernels_r233.py` + `test_ops_batch_r226_cuda.py` +
`test_vision_video_ops_cuda_r229.py` + `test_r231_cuda.py` + `test_audio_ops_cuda_r228.py` → **30 passed**。

**R230 全量体检复跑**：`MATH SUMMARY: 41/41 OK`；bicubic 数学项 `fwd_rel=0`、`grad_rel=2.06e-7`。

**本地 CPU 回归**：含 `test_interp_bicubic_r225.py` 在内的 19 个测试文件 **249 passed, 2 skipped**
（CPU 路径未改动，仍为原组合实现）。

## 3. 速度（V100 async，fwd+bwd；orv/torch）

| 形状 / 模式 | R233–R235 旧实现 orv / torch | R236 orv / torch | 本轮提速 |
|---|---|---|---|
| R230 体检 `[2,3,64,64]→128×128` ac=False | 9.106 / 0.162 ms（56.2×） | **0.282 / 0.161 ms（1.8×）** | **32×** |
| `[2,3,64,64]→128×128` ac=True（探针） | — | 0.289 / 0.191 ms（1.51×） | — |
| `[4,8,32,32]→64×64` ac=False（探针） | — | 0.295 / 0.215 ms（1.37×） | — |
| `[2,3,64,64]→100×37` 非整数缩放（探针） | — | 0.292 / 0.158 ms（1.84×） | — |

## 4. 诚实边界与下一批

- **仍比 torch 慢 1.4–1.8×**：旧实现 16 路 gather × 16 路反向已消除；剩余差距主要是 ORV 固定开销
  （每次调用 6 次内核发射：2×axis + h_fwd + v_fwd + v_bwd + h_bwd，另加 `(y*gw).sum()` 的 autograd 乘法/归约与多次缓冲分配），
  以及 `axis` 权重缓冲每次重新计算（未按 shape/scale 缓存）。后续可缓存 axis 计划、把 axis 计算融合进 fwd 首趟、
  或对 fwd 做双线性/双立方共享 tap 加载的 tile 优化。
- **反向为输入中心循环**：每个输入行枚举候选输出行范围（2× 上采样约 10 行）；大倍率上采样（如 10×）
  时单线程循环变长，但总量仍与输出元素数同阶（每输出约 4 个贡献 tap）；未做向量化。
- 原生路径仅连续 f32 CUDA 4D；非 CUDA/非 f32/非 4D 自动回退旧实现；`TG_NO_NATIVE=1` 可关闭做 A/B。
- **剩余慢项**（R230 表）：`conv_transpose1d` 6.5×、`stft_mel` 8.6×、`istft` 7.2×、`stft_mag/power` 3.4–4.4×、
  `max/avg_pool1d` 2.7×、`amax/amin dim=None` 2.9×、一元算子 2–3×、`T.pad` 3D+、`return_indices` 等。
