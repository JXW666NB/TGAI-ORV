# R234 — 原生 conv2d（im2col/col2im 设备内核 + cuBLAS）与原生 instance_norm 内核

> V100-PCIE-32GB（driver 580.88，torch 2.6.0+cu124，`CUDA_LAUNCH_BLOCKING=1`）实测。
> 延续 R233 的原生内核抽象（`native_kernels.py`，独立 NVRTC 模块组 + `r233_` 前缀），
> 把 R230 体检与 R232 音频 CNN 实验里最大的两个剩余慢项换成原生内核。

## 1. 原生 conv2d（`native_kernels.py`：`conv` 内核组 + `conv2d()` 包装）

**CUDA 内核（独立模块组 `conv`，`tgai_r233_conv.cu`）**

| 内核 | 作用 | 设计要点 |
|---|---|---|
| `r233_im2col2d_fwd` | 输入 `[N,C,H,W]` → 补丁矩阵 `cols[P, K]`，`P=N*OH*OW`，`K=C*kh*kw` | 列序 `(c, ka, kb)` 与 `w.reshape(Cout, K)` 一致；每个线程负责一个输出元素，直接从输入 gather；padding/越界位置写 0；支持 stride / padding / dilation。 |
| `r233_col2im2d_bwd` | `dcols[P,K]` → `dx[N,C,H,W]` | **输入中心**遍历：每个 `dx` 元素累加所有覆盖它的窗口/补丁位置；确定性串行累加，**无 atomicAdd、无需清零**，天然可复现。 |

**Python 侧（`native_kernels.conv2d(x, weight, bias, stride, padding, dilation)`）**

1. `im2col` 设备内核生成 `cols`（`[P,K]`，连续 f32）；
2. `cols_t = Tensor._from_gpu(cols, requires_grad=x.requires_grad, _parents=(x,))`，
   自定义 `_backward` 收到 `dcols` 后调用 `r233_col2im2d_bwd` 得到 `dx` 并 `_acc` 回 `x`；
3. `cols_t @ w2`（`w2 = w.reshape(Cout,K).T`）走 ORV 既有 **cuBLAS matmul**；
   `weight`、`bias` 的梯度由既有 matmul/add 反向自动得到；
4. reshape → permute → `+ bias.reshape(1,Cout,1,1)` 得到标准 `[N,Cout,OH,OW]` 输出。

**接入点**：`conv.py::_conv2d_cuda_single` 顶部先尝试原生路径，返回 `None` 才回退旧 gather 实现。
`conv1d`（H=1 视图）与 `conv3d`（按深度切片循环）都经 `_conv2d_cuda_single`，自动获得原生加速；
`groups>1` 由 `conv.py` 的分组切片逻辑拆成多个单组调用（原生内核按 `groups=1` 设计）。

## 2. 原生 instance_norm（`norm` 内核组 + `instance_norm()` 包装）

**CUDA 内核（`tgai_r233_norm.cu`）**：把每个 `(N,C)` 平面展平成一行 `[rows=N*C, S=prod(spatial)]`。

| 内核 | 作用 | 设计要点 |
|---|---|---|
| `r233_instancenorm_fwd` | 每行均值/中心化方差 + 可选 γ/β 仿射 | 一块处理一行（block=256）；**两遍法**（先均值，再中心化平方和，数值稳定）；写出 `mean[r]`、`rstd[r]` 供反向复用，不重算。 |
| `r233_instancenorm_bwd` | 一次给出 `dx`，并写每行统计 `dw_row[r]=Σg·xhat`、`db_row[r]=Σg` | 反向按标准归一化公式 `dx=(γ/σ)·(g − mean(g) − xhat·mean(g·xhat))`，块内 warp/shared 归约。 |
| `r233_instancenorm_affine_bwd` | 按通道汇总 N 行：`dγ[c]=Σ_n dw_row[n,c]`，`dβ[c]=Σ_n db_row[n,c]` | 仅 C 个输出线程、每个读 N 行，确定性累加，无 atomic。 |

**Python 侧（`native_kernels.instance_norm(input, weight=None, bias=None, eps=1e-5)`）**：
单次自定义 autograd 同时给出 `dx / dγ / dβ`（只对 `requires_grad` 的输入/参数累加），支持任意秩 ≥2
（1D/2D/3D 空间维展平），支持 `affine` 与 `non-affine`；要求 CUDA 连续 f32，权重形状 `[C]`，否则返回 `None`。

**接入点**：`vision_video_ops.instance_norm` 在 `use_input_stats=True` 且 CUDA 时先调原生内核，
不适用则回退 `group_norm` 组合路径；`nn.InstanceNorm1d/2d/3d` 模块走同一入口。

## 3. 数值验证（V100，CUDA vs CPU / torch CUDA）

**新测试 `tests/test_native_conv_norm_r234.py`**：
- `test_native_conv2d_matches_torch`：6 组配置（含 stride=2、dilation=2、非方形 kernel、groups=2/4），
  前向 `y` 与 `dx/dw/db` 直接对拍 **torch 2.6 CUDA**，并断言发射 `r233_im2col2d_fwd` / `r233_col2im2d_bwd`；
- `test_native_conv1d_conv3d`：conv1d（stride=2,padding=1）与 conv3d（k=2,padding=1）fwd+梯度对拍 torch CUDA；
- `test_native_instance_norm`：1D/2D/3D 与 `(4,8,56,56)` × eps∈{1e-5,1e-3} × affine/non-affine × 仅 weight，
  CUDA 原生 vs ORV CPU 前向/梯度；断言 `r233_instancenorm_fwd/bwd/affine_bwd` 均实际发射；模块路径对拍。

V100 组合回归（`_cmd_r234_test.txt`）：`test_native_conv_norm_r234.py` + `test_native_kernels_r233.py` +
`test_ops_batch_r226_cuda.py` + `test_vision_video_ops_cuda_r229.py` + `test_r231_cuda.py`
→ **20 passed**（含新文件 3 项）。

**探针逐项误差（相对误差 max|Δ|/max|ref|）**：

| 用例 | y | dx | dw | db |
|---|---|---|---|---|
| conv2d `[2,3,7,8]→4 k3 p1` | 0.0 | 9.6e-8 | 1.4e-7 | 8.8e-8 |
| conv2d `[2,4,9,10]→4 k3 s2 p1` | 0.0 | 1.6e-7 | 2.0e-7 | 1.6e-7 |
| conv2d `[1,2,9,9]→4 k3 p2 d2` | 0.0 | 1.7e-7 | 8.4e-8 | 6.4e-8 |
| conv2d groups=2 `[2,4,8,8]→4` | 0.0 | 1.3e-7 | 2.7e-7 | 1.2e-7 |
| conv2d groups=4 `[2,4,8,8]→8 k3 s2 p1` | 6.2e-8 | 6.8e-8 | 1.9e-7 | 8.7e-8 |
| instance_norm 10 组（1D/2D/3D/56×56 × eps 两档） | ≤1.6e-7 | ≤1.8e-7 | ≤2.7e-7 | ≤1.7e-7 |

## 4. 速度（V100 async，fwd+bwd；orv/torch）

**conv2d**（torch 用 `F.conv2d`，cuDNN）：

| 形状 | ORV 原生 ms | torch ms | ratio |
|---|---|---|---|
| 音频 CNN conv1 `[32,1,40,101]→8 k3 p1` | 0.802 | 0.263 | 3.05× |
| 音频 CNN conv2 `[32,8,20,50]→16 k3 p1` | 0.574 | 0.259 | 2.22× |
| vision `[8,64,56,56]→64 k3 p1` | 1.457 | 0.551 | 2.65× |
| `[4,64,32,32]→128 k3 s2` | 0.535 | 0.281 | 1.91× |

**R232 音频 CNN 端到端复跑**（同一脚本/数据/初值，400 步，`tools/exp_r232_audio_cnn.py`）：
- ORV step：**24.27 → 4.58 ms/step（5.3×）**；PyTorch 2.20 ms/step → 差距 10.9× → **2.08×**
- loss 1.3922→0.2090，val acc **97.9%**；PyT loss 1.3922→0.2089、val acc 97.9%
- max|Δloss| = **9.10e-5**，末步 5.94e-5，val acc 差 0

**instance_norm**（affine，fwd+bwd，稳态预建 GPU 张量）：

| 形状 | ORV 原生 ms | torch ms | ratio |
|---|---|---|---|
| `(2,3,17)` | 0.234 | 0.264 | 0.89× |
| `(2,4,7,9)` | 0.236 | 0.243 | 0.97× |
| `(2,3,4,5,6)` | 0.237 | 0.240 | 0.99× |
| `(4,8,56,56)` | 0.243 | 0.236 | 1.03× |
| `(8,32,56,56)` | 0.372 | 0.230 | 1.62× |
| R230 体检 `[8,32,56,56]` | **0.374** | 0.333 | **1.1×**（R233 前 3.39 ms / 10.8×） |

**R230 全量体检复跑**：`MATH SUMMARY: 41/41 OK`（30 项速度测量；`instance_norm` 行见上）。

**本地 CPU 回归**：R225–R232 相关测试 **249 passed, 2 skipped**（CPU 路径未改动）。

## 5. 诚实边界与下一批

- **conv2d 仍比 cuDNN 慢 1.9–3.1×**：cuDNN 直接用隐式 GEMM/Winograd 等算法且对 V100 深度调优；
  我们的路线是「原生 im2col 内核 + cuBLAS matmul + 原生 col2im」，中间补丁矩阵
  `P×K` 需要物化（大 batch/大 kernel 时显存与带宽压力明显），col2im 输入中心循环按 kernel 点数串行累加。
  后续可做：tiled col2im（smem/向量化）、按形状选择直接卷积/隐式 GEMM、fwd 输出布局免 permute（把 NCHW→NHWC 提前融合）等。
- **instance_norm 只覆盖训练统计路径**（`use_input_stats=True`）：`use_input_stats=False`（eval 用 running stats）
  仍走原组合路径；原生内核要求连续 f32 CUDA；一行一 block，当空间维 S 很大时单块串行循环变长
  （V100 上 S=3136 已测 1.62×；更大的 S 可做多块分段归约）。
- **通用限制**：原生内核均为 f32 CUDA；非 f32 / CPU / 非连续或形状不满足时自动回退旧实现；
  `TG_NO_NATIVE=1` 可整组关闭做 A/B；`native_status()` 可观测每组成员与发射记录。
- **下一批原生候选**（R230 表中剩余慢项，按收益）：`reflection/replication_pad` 6.0–6.5×、
  `unfold` 14.1×、`bicubic interpolate` 56×、`glu` 4.7×、`conv_transpose1d` 6.5×、
  `stft/mel/istft` 3.4–8.6×、`max_pool*/adaptive_max_pool* return_indices`、一元算子 2–3×（削减 launch/autograd 固定开销）。
