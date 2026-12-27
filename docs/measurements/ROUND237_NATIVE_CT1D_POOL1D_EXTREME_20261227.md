# R237 — 原生 conv_transpose1d、专用 1D 池化、dim=None 两段式 amax/amin

> V100-PCIE-32GB（driver 580.88，torch 2.6.0+cu124，`CUDA_LAUNCH_BLOCKING=1`）实测。
> 延续 `native_kernels.py` 的模块组抽象：本轮的 conv_transpose1d 内核加入 `conv` 组，
> 1D 池化加入 `pool` 组，dim=None 极致归约加入 `reduce` 组（均无需新模块）。

## 1. 原生 conv_transpose1d（`conv` 组：`r233_ct1d_fwd/dx/dw/db`）

**语义**：`x[N,Cin,L]`，`weight[Cin,Cout/g,K]`，`bias[Cout]`；
`Lout=(L-1)*s-2p+d*(K-1)+op+1`；
`y[n,co,t]=bias[co]+Σ_{ci∈group(co)}Σ_{k: t=i*s-p+k*d,0<=i<L} x[n,ci,i]·w[ci,co_g,k]`。

| 内核 | 线程映射 | 要点 |
|---|---|---|
| `r233_ct1d_fwd` | 每线程一个输出 `(n,co,t)` | 遍历 `k`（校验 `(t+p-k*d)` 整除 `s` 且在 `[0,L)`），内层遍历组内 `Cin_g`；bias 可选融合。 |
| `r233_ct1d_dx` | 每线程一个输入 `(n,ci,i)` | **输入中心**：遍历 `k` 与组内 `Cout_g`，`t=i*s-p+k*d` 有效时累加 `g[n,co,t]·w[ci,co_g,k]`。 |
| `r233_ct1d_dw` | 每线程一个权重 `(ci,co_g,k)` | 固定权重下标，遍历 `(n,i)`（`t` 有效时累加 `x·g`）；无 atomic。 |
| `r233_ct1d_db` | 每线程一个输出通道 `co` | 遍历 `(n,t)` 累加 `g`。 |

完整支持 `stride / padding / output_padding / dilation / groups`；一次自定义 autograd 完成 fwd 与
dx/dw/db（只对 `requires_grad` 的输入/参数发射与累加）。数值全部确定性累加、无 atomic。
`native_kernels.conv_transpose1d(...)` 返回 `None` 时回退旧 R230 编排（余数类 matmul+移位）。
接入点：`vision_video_ops.conv_transpose1d`（`nn.ConvTranspose1d` 共用）。

> 过程记录：先试过「保留 cuBLAS matmul + 原生 stitch 折叠」混合方案，正确性通过但大形状仅
> 2.08→1.62ms（固定开销在多路 matmul/permute/cat/autograd 编排），因此改为完整原生的 4 内核实现。

## 2. 专用 1D 池化（`pool` 组：`r233_maxpool1d_fwd/bwd`、`r233_avgpool1d_fwd/bwd`）

- 直接以 `[NC, L] → [NC, OL]` 展平，不再经 `H=1` 的 2D 视图；支持 `kernel/stride/padding/ceil_mode/
  count_include_pad/divisor_override`；max 并列取窗口内第一个最大值（`arg` 为 int32 局部下标），
  bwd 输入中心 gather 所有 `arg==i` 的输出梯度；avg bwd 输入中心 gather 并按每窗口除数归一。
- 接入 `layers_extra._pool1d`（`max_pool1d/avg_pool1d` 及对应 `nn` 模块共用）。

## 3. dim=None 两段式 amax/amin（`reduce` 组：`r233_global_extreme_part/final/bwd`）

- 旧路径 `rowwise_min/max` 在 `dim=None` 时只有 **1 个 block**（1M 元素每线程串行扫 4096 个元素）。
- 新路径：`n≥32768` 时 `nblocks=min(256, ceil(n/4096))`：
  1. `part`：每个 block 处理连续 chunk，块内 warp/shared 归约出局部 `(val, idx)`；
  2. `final`：单 block 对 `nblocks` 个局部结果归约（并列保持**最小全局下标**，与 ORV CPU/旧路径一致）；
  3. `bwd`：一次 grid-stride 内核写 `dx[i]=(idx[0]==i)?g[0]:0`（`idx` 为 int32，无 float 下标精度上限）。
- `n<32768` 或 `dim=-1/任意 dim` 仍走原有内核（未改动）；接入 `native_kernels.extreme`（`T.amax/T.amin`）。

## 4. 验证（V100）

**新测试 `tests/test_native_ct1d_pool_extreme_r237.py`**：
- conv_transpose1d：9 组配置（s1/s2/s3/s4、p0/p1/p2、op0/op1/op2、dilation=2、groups=2/3、k1/k4/k5、
  `[2,8,16]`）+ 无 bias，fwd 与 `dx/dw/db` 直接对拍 torch 2.6 CUDA；断言 `ct1d_fwd/dx/dw/db` 全部发射。
- pool1d：9 组 max/avg 配置（ceil_mode、count_include_pad=False、k1、大形状 `[8,64,4096]`）对拍 torch CUDA；
  `divisor_override` 对拍 ORV CPU；整数输入并列 tie-break 对拍 ORV CPU；断言 4 个 1D 池化内核发射。
- amax/amin：`[1024,1024]`（keepdim True/False）、`[257,1020]`、`[8,32,1024]`、`[32,64]` 对拍 torch CUDA；
  重并列输入 `[64,1025]` 验证输出值与**最小全局下标**（梯度落点）同 ORV CPU；末维/dim 路径仍对齐；
  断言 `global_extreme_part/final/bwd` 发射。

探针误差：conv_transpose1d 8 组 **fwd ≤1.42e-7、dx ≤2.15e-7、dw ≤1.33e-7、db ≤2.66e-7**；
pool1d 全部标准用例 **val=0、grad=0（逐位一致）**，divisor_override 用例 ≤1.84e-7；
amax/amin 常规用例 val=0、grad=0，tie-break 下标与值精确一致。

**V100 组合回归**（`_cmd_r237_test.txt`）：新测试 + R233–R236 + R226/R229/R231/R228 CUDA 测试 → **33 passed**。
**R230 全量体检复跑**：`MATH SUMMARY: 41/41 OK`。
**本地 CPU 回归**：R225–R232 相关 19 文件 **249 passed, 2 skipped**（CPU 路径未改）。

## 5. 速度（V100 async，fwd+bwd；orv/torch）

| 算子（shape） | R236 终版 orv / torch | R237 orv / torch | 本轮提速 |
|---|---|---|---|
| R229 conv_transpose1d `[2,64,1600]` k4 s2 p1（R230 体检口径） | 2.083 / 0.290 ms（7.2×） | **0.951 / 0.334 ms（2.8×）** | **2.2×** |
| R233 bench max_pool1d `[8,64,4096]` k5 s2 p2 | 0.581 / 0.217 ms（2.67×） | **0.523 / 0.214 ms（2.44×）** | 1.11× |
| R233 bench avg_pool1d 同上 | 0.583 / 0.207 ms（2.82×） | **0.515 / 0.211 ms（2.44×）** | 1.13× |
| R233 bench amax `[1024,1024]` dim=None | 0.508 / 0.175 ms（2.90×） | **0.161 / 0.174 ms（0.92×）** | **3.2×** |
| R233 bench amin 同上 | 0.506 / 0.170 ms（2.98×） | **0.153 / 0.145 ms（1.05×）** | **3.3×** |
| R233 bench amax / amin dim=-1 同上 | 0.177 / 0.154 ms | 0.185 / 0.164 ms（0.91× / 0.89×） | 未退化 |

探针（独立稳态测量，预建 GPU 张量，fwd+bwd）：
- conv_transpose1d：`[2,64,1600]` 1.216 / 0.301 ms（4.04×）；`[4,32,512]` 0.645 / 0.279（2.31×）；
  `[2,16,256]` 0.309 / 0.231（1.34×）；`[2,16,256] groups=2` 0.322 / 0.251（1.28×）。
- max_pool1d `[8,64,4096]` 0.520 / 0.247 ms（2.11×）；avg_pool1d 0.511 / 0.218（2.34×）。
- amax/amin dim=None：`[1024,1024]` 0.190/0.203（0.94×）、0.186/0.189（0.99×）；
  `[2048,2048]` 0.212/0.250（0.85×）、0.206/0.252（0.82×），**已快于 torch**。

## 6. 诚实边界与下一批

- **conv_transpose1d 大形状仍 2.8–4× torch**：4 个内核均为标量朴素循环（fwd 每输出线程循环 `K·Cin_g`、
  dw 每权重线程串行扫 `N·L`、无 shared-memory tile / 寄存器分块 / float4）；cuDNN 用隐式 GEMM/Winograd 级优化。
  中小形状与 groups 路径已 1.3–2.3×。后续可做 dw 的分块归约（按 (n,i) 分块 + 两段归约）、fwd/dx 的
  channel/kernel 分块与向量化，或按尺寸选择 cuBLAS 混合路径。
- **pool1d 专用内核收益有限**（2.67×→2.44×）：小/中形状下 ORV 每次调用的 Python/autograd/发射固定开销
  占主导；内核本身已逐位对齐。更大收益需降低 ORV 单算子固定开销（如合并 `(y*gw).sum()` 类 autograd 节点、
  减少缓冲分配/缓存 launch 参数）。
- **amax/amin dim=None**：仅 `n≥32768` 走两段式；`n<32768` 仍单 block（小张量本来 ~µs 级）。
  并列 tie-break 与 ORV CPU/旧路径一致（最小全局下标）；`int32` 下标无 float 精度上限。
- **剩余慢项**（R230 表）：`istft` 7.4×（4.76ms）、`mel` 5.6×（1.21ms）、`stft_mag/power` 3.5×/2.3×、
  `rfft/fft` 2.0–2.2×、一元算子 2–3×（固定开销）、`conv2d` 1.9–3.1×、`bicubic` 1.9×、
  `T.pad` 3D+、`return_indices`、`instance_norm` eval 统计等。
