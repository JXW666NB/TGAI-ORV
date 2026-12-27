# R233 — 原生 CUDA 内核抽象层 + 第一批原生算子（elementwise / pooling / extreme reduce）

> V100-PCIE-32GB（driver 580.88，torch 2.6.0+cu124，CUDA_LAUNCH_BLOCKING=1）实测。
> 目标：不再用 host 回退/纯组合糊 CUDA 算子，建立可复用的原生内核抽象，并把 R230 体检里
> 最慢的一批算子换成原生内核。

## 1. 内核抽象（`python/tgai_go/train/native_kernels.py`）

| 机制 | 说明 |
|---|---|
| **声明式一元算子 spec** | `UnaryKernelSpec(name, fwd_expr, bwd_expr, params)` → `_gen_unary_source()` 自动生成 4 个内核：`r233_fwd_<op>` / `r233_fwd_<op>_v4` / `r233_bwd_<op>` / `r233_bwd_<op>_v4`（标量尾部 + float4 向量化，block=256）。fwd/bwd 共享同一 spec，参数顺序由 `params` 固定。 |
| **独立 NVRTC 模块组 + 懒编译** | 3 组源码：`ewise`（48 个一元内核）、`pool`（固定 avg/max 2D/3D + adaptive avg/max 2D/3D，共 16 个内核）、`reduce`（`rowwise_min/min_bwd` + 任意轴 `axis_extreme_fwd/bwd`）。由 `CudaRuntime._load_optional_module()` 编译加载（cubin 优先、逐级 arch 降级），不编进主模块、不增加引擎启动开销。 |
| **统一发射对象 `NativeKernels`** | 挂在 `CudaRuntime._r233_native`：缓存每组 `(function module, cubin/PTX keep)`、函数句柄（`launch(..., module=...)`）、已发射内核集合；调用方只写 `nk.launch(group, kernel, grid, block, args)`。 |
| **命名/参数约定** | 内核名一律 `r233_` 前缀（全局唯一，避免与主模块/插件/attention 模块撞名）；Python 侧统一 ctypes 参数表、grid 计算、`Tensor._from_gpu` + `_acc` autograd 包装；CUDA 张量均为连续 f32 缓冲（ORV permute/reshape 已物化）。 |
| **可观测 / 可回退** | `native_status()` 返回已加载模块、失败信息、已发射内核名；测试据此断言确实走了原生路径。`TG_NO_NATIVE=1` 整组关闭做 A/B；模块编译/加载失败时 API 返回 `None`，调用方回退旧实现并 stderr 提示一次。 |
| **数值语义** | 边界点按 torch 2.13：relu6/hardsigmoid/hardtanh 边界梯度 0、hardswish x=+3 梯度 1；max/adaptive_max 并列取窗口 row-major 第一个最大值（同 numpy/torch CPU），bwd 按 argmax 索引定位（无 atomic、确定性）；amax/amin 梯度落到第一个极值位置（与 ORV CPU 一致）。 |

Python API（返回 `None` 表示不适用/不可用 → 调用方回退）：
`unary(name, x, **params)`、`pool2d/pool3d(x, mode, kernel, stride, padding, count_include_pad, divisor_override, ceil_mode)`、
`adaptive_pool2d/3d(x, ..., mode)`、`extreme(x, dim, keepdim, is_max)`、`native_ready()`、`native_status()`。

## 2. 覆盖范围与接入点

| 类别 | 原生内核 | 接入的算子实现 |
|---|---|---|
| 一元逐元素（12 op，fwd+bwd，float4 向量化） | `relu6, hardsigmoid, hardswish, softsign, reciprocal, threshold(thr,value), hardtanh(lo,hi), hardshrink(lambd), softshrink(lambd), celu(alpha), logsigmoid, tanhshrink` | `functional_batch_r226.py`（hardsigmoid/hardswish/softsign/reciprocal/threshold）；`activation_extra.py`（relu6/hardtanh/celu/tanhshrink/hardshrink/softshrink/logsigmoid） |
| 固定池化（fwd+bwd） | `avg_pool2d, max_pool2d, avg_pool3d, max_pool3d`（支持 stride/padding/ceil_mode/count_include_pad/divisor_override；1D 经 H=1 视图复用 2D） | `layers_extra._pool2d`、`vision_video_ops._pool3d` |
| 自适应池化（fwd+bwd） | `adaptive_avg_pool2d/3d, adaptive_max_pool2d/3d`（1D 经 H=1 视图复用 2D；`adaptive_max` 的 `return_indices=True` 仍走旧 gather 路径） | `vision_video_ops._adaptive_avg_pool_gather`、`_adaptive_max_pool_gather` |
| 极值归约（fwd+bwd） | `rowwise_min/min_bwd`（与主模块 `rowwise_max` 对称）+ `axis_extreme_fwd/bwd`（任意轴 `[outer,R,inner]`） | `indexing._extreme_cuda`（`T.amax / T.amin`；dim=None / 任意 dim / keepdim；非 f32 或原生不可用则回退旧 host 路径） |

未改 CPU 路径（CPU 仍走 numpy/组合实现，已与 torch 对拍）。

## 3. 速度（V100 async，fwd+bwd，orv/torch；R230 终版 → R233）

| 算子（shape） | R230 终版 orv / torch | R233 orv / torch | 本轮提速 |
|---|---|---|---|
| R226 hardsigmoid `[1024,1024]` | 15.73 / 0.14 ms（113×） | **0.465 / 0.144 ms（3.2×）** | **33.8×** |
| R226 hardswish 同上 | 21.55 / 0.15 ms（144×） | **0.462 / 0.143 ms（3.2×）** | **46.6×** |
| R226 softsign 同上 | 2.30 / 0.26 ms（9.0×） | **0.461 / 0.240 ms（1.9×）** | 5.0× |
| R226 reciprocal 同上 | 2.18 / 0.15 ms（14.6×） | **0.461 / 0.148 ms（3.1×）** | 4.7× |
| R226 threshold 同上 | 7.76 / 0.14 ms（55×） | **0.465 / 0.140 ms（3.3×）** | 16.7× |
| R229 max_pool2d `[8,64,56,56] k3 s2 p1` | 24.01 / 0.17 ms（138.5×） | **0.304 / 0.174 ms（1.8×）** | **79×** |
| R229 avg_pool2d 同上 | 2.11 / 0.17 ms（12.8×） | **0.315 / 0.168 ms（1.9×）** | 6.7× |
| R229 max_pool3d `[2,8,16,32,32]` | 4.07 / 0.16 ms（26.3×） | **0.231 / 0.197 ms（1.2×）** | 17.6× |
| R229 avg_pool3d 同上 | 4.65 / 0.16 ms（29.9×） | **0.226 / 0.163 ms（1.4×）** | 20.6× |
| R226 adaptive_avg_pool2d `[8,64,56,56]->7×7` | 3.90 / 0.18 ms（21.9×） | **0.267 / 0.169 ms（1.6×）** | 14.6× |
| R226 interpolate area `[8,8,112,112]->28×28` | 0.78 / 0.17 ms（4.5×） | **0.230 / 0.177 ms（1.3×）** | 3.4× |
| R229 adaptive_avg_pool3d `[2,8,16,32,32]->(4,8,8)` | 0.98 / 0.15 ms（6.6×） | **0.220 / 0.157 ms（1.4×）** | 4.5× |

`tools/bench_native_kernels_r233.py` 另外测的新原生项（V100，orv / torch / ratio）：

| 算子 | orv ms | torch ms | ratio |
|---|---|---|---|
| unary hardtanh / logsigmoid / tanhshrink（1M fwd+bwd） | 0.475 / 0.473 / 0.655 | 0.172 / 0.176 / 0.183 | 2.76× / 2.69× / 3.57× |
| adaptive_max_pool2d `[8,64,56,56]->7×7` | 0.250 | 0.205 | 1.22× |
| adaptive_max_pool3d `[2,8,16,32,32]->(4,8,8)` | 0.216 | 0.173 | 1.25× |
| max_pool1d / avg_pool1d `[8,64,4096] k5 s2 p2` | 0.581 / 0.583 | 0.217 / 0.207 | 2.67× / 2.82× |
| amax dim=-1 / amin dim=-1 `[1024,1024]` | 0.177 / 0.154 | 0.160 / 0.167 | 1.11× / 0.93× |
| amax dim=None / amin dim=None | 0.508 / 0.506 | 0.175 / 0.170 | 2.90× / 2.98× |

> 同一行 R230 数字来自 R230 终版 `--all`，R233 数字来自本轮 `--all`（同一脚本/口径）；
> unary 行 ORV 侧基准含 `y * w.sum().backward()` 的额外 mul/sum autograd 开销（与 torch 同构），
> 单看 fwd+bwd 原生内核本身的相对差距仍是 2–3×（见 §5）。

## 4. 验证（实测）

**V100（`CUDA_LAUNCH_BLOCKING=1`，torch 2.6）**
- `pytest tests/test_native_kernels_r233.py -q` → **5 passed**
  - 一元 12 op（含 ±3/0 边界点、1M vec4 路径）CUDA vs CPU 前向 rel<2e-5、梯度 rel<5e-4；
    并断言 `native_status()` 已加载 `ewise` 且发射了 `r233_fwd_hardsigmoid*`、`r233_bwd_hardswish*`
  - 固定池化 2D/1D/3D（含 ceil、asymmetric、count_include_pad=False、divisor_override）前向+梯度；
    并列最大值 tie-break 测试（max_pool2d/adaptive_max_pool2d/max_pool3d 与 CPU 逐位一致）
  - adaptive avg/max 1D/2D/3D（含 56×56→7×7、`(None,4)`）；`return_indices=True` 旧路径仍一致
  - amax/amin dim=None/0/1/2/3/-1/-2/keepdim 前向+梯度 vs CPU，并与 `torch.amax/amin` 直接对拍
  - `native_status()`：3 组模块全部加载成功、`failed={}`、已发射 52 个内核
- 相关 CUDA 回归：`test_native_kernels_r233.py` + `test_ops_batch_r226_cuda.py` +
  `test_vision_video_ops_cuda_r229.py` + `test_r231_cuda.py` + `test_audio_ops_cuda_r228.py`
  → **21 passed**
- `python tools/op_healthcheck_r230.py --all` → **MATH SUMMARY: 41/41 OK**（速度表见 §3）

**本地（torch 2.13 CPU）**
- R225–R232 相关回归 249 passed, 2 skipped（跳过项为 CUDA 专项测试）；CPU 路径未变。

## 5. 诚实边界与下一批

- **一元算子仍 2–3× torch**：ORV 单算子 fwd+bwd 基准里包含 `y*w.sum()` 的额外 autograd 内核
  （mul/sum 反向等），原生 unary 自身是 1 次 fwd + 1 次 bwd 启动；0.47ms 中相当部分是 ORV
  Python/分配/发射固定开销（torch 侧同样含 autograd 但融合/调度更省）。下一步可做
  grid-stride + 多元素/线程、合并 mul 等 epilogue，或 profiler 定位每次 launch 固定成本。
- **pooling 1D 走 H=1 的 2D 内核**（2.7×）：形状小、网格浪费；后续可加专门 1D 内核或合并 batch/home 维。
- **amax/amin dim=None 2.9×**：`rowwise_max/min` 单 block 归约（1M 元素每线程 4096 次循环）；
  可改两段式 block-reduce + 二次归约达到 ~1×。非末维 axis 内核是每输出线程串行扫 R，适合小/中 R。
- **仍未原生化的慢项**（R230 表）：`instance_norm` 10.8×、`bicubic` 44.6×、`unfold` 13.4×、
  `stft_mel` 3.5–8×、`istft` 7.3×、`conv_transpose1d` 6.0×、`reflection/replication_pad` 5.6–6.1×、
  `conv2d` CUDA（gather+matmul；R232 音频 CNN 24ms/step vs torch 2.2ms）——下一轮优先
  **native conv2d im2col/col2im** 与 **native instance_norm**。
- 兼容性：原生内核只处理连续 f32 CUDA 缓冲；非 f32/非 CUDA 自动回退旧路径。`max_pool*` 的
  `return_indices=True` 仍未支持（内核已计算 argmax，后续可评估 int64 indices 返回）；
  `adaptive_max_pool*` 的 `return_indices=True` 仍走旧 gather 路径。
