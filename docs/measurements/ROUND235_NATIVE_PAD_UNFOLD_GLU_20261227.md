# R235 — 原生 pad（reflect/replicate）、Tensor.unfold、glu 内核

> V100-PCIE-32GB（driver 580.88，torch 2.6.0+cu124，`CUDA_LAUNCH_BLOCKING=1`）实测。
> 延续 `native_kernels.py` 的模块组抽象，新增 `pad` 与 `window` 两个独立 NVRTC 组。

## 1. 新增内核组

| 组 | 内核（`r233_` 前缀） | 设计要点 |
|---|---|---|
| `pad`（`tgai_r233_pad.cu`） | `r233_pad2d_fwd` / `r233_pad2d_bwd` | 2D reflect/replicate 统一内核（`mode` 0/1）：`x` 前导维展平为 `B`，`[B,H,W] → [B,OH,OW]`；**1D 经 H=1 视图复用**（`(C,L)`/`(N,C,L)` 等任意前导维）。fwd 输出中心映射到输入坐标；bwd **输入中心**求输出原像（reflect 每维至多 3 个镜像点；replicate 为连续区间），确定性累加、无 atomic/无需清零。reflect 保持「pad < 输入维」约束（内核为单次反弹公式），`L<=1` 全部映射到 0。 |
| `window`（`tgai_r233_window.cu`） | `r233_unfold_fwd` / `r233_unfold_bwd`；`r233_glu_fwd` / `r233_glu_bwd` | **unfold**：任意维滑窗，`outer×L×inner` 展平，fwd 直接映射 gather；bwd 输入中心 gather `dx[o,l,j]=Σ_r g[o,(l−r)/step,j,r]`（确定性、无 atomic）。**glu**：沿任意维对半切，`y=a·sigmoid(b)` 单内核；bwd 单内核写 `da=g·s`、`db=g·a·s(1−s)`。 |

**Python API（返回 `None` → 调用方回退旧实现）**：
`pad(x, padding, mode)`、`unfold(x, dimension, size, step)`、`glu(x, dim)`。
均为连续 f32 CUDA 张量专用，自定义 autograd 前向/反向各 1 次内核发射（pad bwd 对边界多原像点做少量标量 gather）。

**接入点**：

| 算子 | 接入位置 | 说明 |
|---|---|---|
| `reflection_pad1d/2d`、`replication_pad1d/2d` | `functional_batch_r226._pad` | 尾 1/2 维走原生；更高维/负 padding/非法返回 `None` 由旧 slice+flip/cat 路径处理/报错 |
| `T.pad(..., mode="reflect"/"replicate")` | `pad.py::pad` | 尾 1/2 维走原生；3D+ 或非法参数回退通用 `gather_flat` 实现 |
| `Tensor.unfold`（`T.unfold`） | `shape_extra.unfold` | 任意 dim；参数校验（size/step>0、size≤L）保持在 Python 侧 |
| `glu` | `functional_batch_r226.glu` | 任意 dim；奇数维/越界报错语义保持不变 |

## 2. 验证（V100）

**新测试 `tests/test_native_pad_unfold_glu_r235.py`**（CUDA 原生 vs torch 2.6 CUDA 前向+梯度，并断言内核发射）：
- glu：5 组 shape/dim（末维、中间维、dim=0、3D/4D）；奇数维仍抛 `ValueError`；
- unfold：8 组（含 `[8,16,1024]` dim=2 k4 s2/s4、dim=0/1/2/3/-2、1D 张量）；`size>L` 仍抛 `ValueError`；
- pad：12 组 reflect/replicate 1D/2D（不对称 padding、单侧 padding、大 padding、2D 张量、`(3,10)` 1D 输入）
  + 5 组 `T.pad` 通用入口（含 3D 回退）+ reflect `pad>=dim` 仍抛 `ValueError`；
- `native_status()`：`pad`/`window` 组加载成功、`failed={}`，发射 `r233_pad2d_fwd/bwd`、`r233_unfold_fwd/bwd`、`r233_glu_fwd/bwd`。

探针逐项误差（CUDA vs CPU 与 torch CUDA 双向）：**全部 val ≤1.1e-7、grad ≤1.2e-7**；
unfold 大多数配置逐位一致（val/grad = 0）；pad 前向逐位一致、梯度 ≤1.0e-7。

**V100 组合回归**（`_cmd_r235_test.txt`）：`test_native_pad_unfold_glu_r235.py` + `test_native_conv_norm_r234.py` +
`test_native_kernels_r233.py` + `test_ops_batch_r226_cuda.py` + `test_vision_video_ops_cuda_r229.py` +
`test_r231_cuda.py` + `test_audio_ops_cuda_r228.py` → **27 passed**。

**R230 全量体检复跑**：`MATH SUMMARY: 41/41 OK`（含 unfold/glu/reflection_pad1d/replication_pad1d/
reflection_pad2d/replication_pad2d 数学项）。

**本地 CPU 回归**：R225–R232 相关 19 个测试文件 **249 passed, 2 skipped**（CPU 路径未改）。

## 3. 速度（V100 async，fwd+bwd；R230 体检口径 orv/torch）

| 算子（shape） | R233/R234 终版 orv / torch | R235 orv / torch | 本轮提速 |
|---|---|---|---|
| R228 unfold `[8,16,1024]` dim2 k4 s2 | 2.308 / 0.164 ms（14.1×） | **0.206 / 0.161 ms（1.3×）** | **11.2×** |
| R226 glu `[8,1024,512]` dim=-1 | 0.869 / 0.186 ms（4.7×） | **0.306 / 0.181 ms（1.7×）** | 2.8× |
| R226 reflection_pad2d `[4,32,64,64]` p2 | 1.077 / 0.166 ms（6.5×） | **0.396 / 0.164 ms（2.4×）** | 2.7× |
| R226 replication_pad2d 同上 | 0.924 / 0.155 ms（6.0×） | **0.312 / 0.154 ms（2.0×）** | 3.0× |

探针（独立稳态测量，预建 GPU 张量，fwd+bwd orv/torch）：
- unfold `[8,16,1024]` dim2 k4 s2：0.214 / 0.075ms（2.85×）；`[2,4,5,6]` dim2 k3 s2：0.198 / 0.079ms（2.49×）
- glu `[8,1024,512]` dim=-1：0.305 / 0.103ms（2.95×）；`[4,10,6,7]` dim=1：0.205 / 0.088ms（2.33×）
- reflection_pad2d `[4,32,64,64]` p2：0.326 / 0.088ms（3.71×）；replication_pad2d：0.313 / 0.105ms（2.98×）
- reflection_pad1d `[4,32,256]` p4：0.209 / 0.079ms（2.65×）；replication_pad1d：0.209 / 0.080ms（2.61×）

> 两套口径差异来自基准脚本是否包含 `(y*gw).sum()` 的额外 autograd 内核：R230 体检口径与 torch 同构，
> 探针口径直接对 y 做 `y*gw` 反传。绝对值以各自表格为准；相对提速（R235 vs 之前）一致。

## 4. 诚实边界与下一批

- **仍比 torch 慢 1.3–3.7×**：ORV 单算子 fwd+bwd 的固定开销（每次发射/分配、`(y*gw).sum()` 的 autograd 节点）
  占相当比重；pad 的 bwd 对边界元素做至多 9 点标量 gather，1D 复用 2D 网格略浪费；
  unfold/glu 目前标量内核（未做 float4/多元素每线程），后续可用 grid-stride/向量化继续压缩。
- **pad 仅覆盖尾 1/2 维**的 reflect/replicate；3D+ padding 仍走 `pad.py` 通用 gather 或 `_pad` 的逐维 slice+cat（未原生）。
- 原生内核仅连续 f32 CUDA；非 f32/CPU/非法参数自动回退旧实现；`TG_NO_NATIVE=1` 可整组关闭做 A/B。
- **下一批候选**（R230 表剩余慢项）：`bicubic interpolate` 56×、`conv_transpose1d` 6.5×、`stft_mel` 8.6×、
  `istft` 7.2×、`stft_mag/power` 3.4–4.4×、`max/avg_pool1d` 2.7×、`amax/amin dim=None` 2.9×、一元算子 2–3×。
