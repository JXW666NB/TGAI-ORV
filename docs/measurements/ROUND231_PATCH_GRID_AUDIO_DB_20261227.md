# R231 — 图像 patch/采样 + 自适应最大池化 + 音频 dB 变换

接 R230（算子体检+优化），继续按「多模态 > 图像生成 > 扩散」补 PyTorch 常用缺口。
本轮新增 4 类 API，全部前向/梯度与 torch 2.13 CPU / torchaudio 2.11 对拍，并在 V100 上验证 CUDA 对拍。

## 1. 新增 API

### 1.1 `F.unfold`(im2col) / `F.fold`（`python/tgai_go/train/patch_grid_ops.py`）

| API | 语义 | 说明 |
|---|---|---|
| `T.functional.unfold(input, kernel_size, dilation=1, padding=0, stride=1)`（别名 `T.unfold2d`；也挂在 `T.nn.functional.unfold`） | `F.unfold`：`[N,C,H,W]` → `[N, C*kh*kw, oh*ow]` | **注意与 `T.unfold` 区分**：`T.unfold` 仍是 R228 的 `Tensor.unfold`（滑窗分帧）；`T.functional.unfold` 才是 im2col（PyTorch 同名约定：`torch.nn.functional.unfold` vs `Tensor.unfold`） |
| `T.fold(input, output_size, kernel_size, dilation=1, padding=0, stride=1)` | `F.fold`：`[N, C*kh*kw, L]` → `[N,C,H,W]`，重叠 patch 累加 | 与 `F.fold` 一致 |

实现：`_unfold_plan` 广播构造扁平索引并缓存（带尾部 0 哨兵，padding 位置前向取 0、梯度不回流）；
`unfold` 一次 `gather_flat`；`fold` 用 `scatter_flat`（gather 的转置，自带 autograd/CUDA）累加，
无效槽写入尾哨兵后丢弃。CPU/CUDA 共用。

### 1.2 `adaptive_max_pool1d/2d/3d` + 自适应池化模块（`vision_video_ops.py`）

- 函数：`T.adaptive_max_pool1d(input, output_size, return_indices=False)`、`adaptive_max_pool2d`、`adaptive_max_pool3d`。
  `output_size` 支持 int / 2/3 元组 / `None` 分量（None→保持该维输入尺寸）。
  `return_indices=True` 时返回 `(out, indices)`（indices 为每通道空间展平下标，int64，与 torch 逐元素一致）。
- 模块：`T.nn.AdaptiveAvgPool1d/2d/3d`、`T.nn.AdaptiveMaxPool1d/2d/3d`（`AdaptiveMaxPool*` 支持 `return_indices`）。
- 实现：与 R230 `adaptive_avg_pool` 同款窗口计划（按 shape 缓存）：窗口元素展平为 `K=max窗口大小` 的
  gather 列表；越界槽用尾部 `-inf` 哨兵（`gather_flat`）；`amax(dim=-1)` 求最大（复用 ORV amax 反向：
  梯度到首个最大值位置 → 与 torch 的 tie-break 一致）；`return_indices` 用 numpy 从计划与输入求 argmax。
- 对齐：`[N,C,L]`/`[N,C,H,W]`/`[N,C,D,H,W]` 多种 output_size（含 `(None,4)`）；前向 rel 0.0，indices 逐位一致，
  `x` 梯度 rel < 2e-5。

### 1.3 `grid_sample`（2D）与 `affine_grid`（2D）（`patch_grid_ops.py`）

- `T.grid_sample(input, grid, mode="bilinear", padding_mode="zeros", align_corners=None)`：
  `input [N,C,H,W]` + `grid [N,Hout,Wout,2]`（最后维 `(x,y)`，x 沿 W、y 沿 H，归一化 [-1,1]）。
  支持 `bilinear` / `nearest`；`zeros` / `border` / `reflection`；`align_corners=None(≡False)/True/False`。
  - 实现：4 个角点经 `gather_flat` 取数（索引为 numpy 常数）；权重 `w(fx,fy)` 是关于 grid 的可微 Tensor 表达式
    （`ix = ax*gx + bx`，`fx = ix - floor(ix)` 的常数 floor；zeros 用 numpy 掩码常量乘权重；border 对坐标
    clamp；reflection 按 PyTorch `reflect_coordinates` 的 `|u-min| + fmod + ±1 斜率` 折返后取权重与 clamp 索引）。
    因此 **对 `input` 与 `grid` 都自动可微**，无需手写 backward。
  - nearest 用 `np.rint`（round-half-to-even，与 torch `nearbyint` 一致）；对 grid 的梯度为 0（通过零贡献项
    保持 `grid.grad` 为全 0 Tensor，与 torch 一致）。
- `T.affine_grid(theta, size, align_corners=None)`：`theta [N,2,3]` + `size [N,C,H,W]` → `grid [N,H,W,2]`；
  基坐标按 align_corners 归一化后与 `theta^T` 做 matmul（对 theta 可微）。
- 限制：仅 2D（4D input/4D size）；`grid_sample` 目前每次调用做少量 host 同步/建索引（正确性优先，未做 CUDA 索引缓存）；
  未支持 `uint8` 输出。

### 1.4 音频 dB 变换（`audio_ops.py`）

| API | 语义（对齐 torchaudio 2.11） |
|---|---|
| `T.amplitude_to_db(x, amin=1e-10, top_db=None, ref=1.0)` | `20*log10(max(x,amin)) - 20*log10(max(amin,ref))`；`top_db` 非空时截断到 `max- top_db`（= `AmplitudeToDB(stype="magnitude")`） |
| `T.power_to_db(x, amin=1e-10, top_db=None, ref=1.0)` | 同上，multiplier=10（= `AmplitudeToDB(stype="power")`） |
| `T.db_to_amplitude(x, ref=1.0, power=0.5)` | `ref * (10^(x/10))^power`（= torchaudio `DB_to_amplitude`） |
| `T.db_to_power(x, ref=1.0)` | `ref * 10^(x/10)`（power=1.0） |

实现为组合式（clamp → log10 → 乘/减 → top_db 用 `amax` + `relu` 取 max），前向/反向可微、CPU/CUDA 共用。

## 2. 验证（实测）

**本地（Windows，torch 2.13.0+cpu / torchaudio 2.11）**
- `pytest tests/test_patch_grid_ops_r231.py tests/test_audio_db_r231.py -q` → **29 passed**
  - unfold/fold：4 组 kernel/stride/padding/dilation 配置前向 + 梯度（unfold 输入梯度、fold 输入梯度）；stride=1 往返；错误路径
  - adaptive_max_pool：1d（5/11/(7,)）、2d（3/(2,3)/(None,4)）、3d（(2,3,2)/(3,4,3)）前向 rel <2e-5、indices 全等、梯度 <5e-4；AdaptiveAvgPool/MaxPool 模块对拍
  - grid_sample：`bilinear/nearest × zeros/border/reflection × align_corners False/True` 12 组 fwd + `input` 梯度 + `grid` 梯度（bilinear）/零梯度（nearest），rel <2e-5/5e-4；另含 12×5 边界点逐点对拍与非法参数报错
  - affine_grid：align_corners False/True 前向 + theta 梯度 rel <2e-5/5e-4；identity 对拍；错误路径
  - dB：`amplitude_to_db/power_to_db` 在 top_db ∈ {None,80,40,0}、amin clamp 边界、`ref` ∈ {1,2,0.5} 值 rel <2e-5；梯度（含 top_db=80/40 的 amax+clamp 反向）rel <5e-4；`db_to_amplitude/db_to_power` 值与梯度；非法参数
- 相关回归（R225/R226/R228/R229/R230/R231 + pool 测试）→ **197 passed**

**V100（driver 580.88，torch 2.6.0+cu124，`CUDA_LAUNCH_BLOCKING=1`）**
- `pytest tests/test_r231_cuda.py tests/test_patch_grid_ops_r231.py tests/test_audio_db_r231.py tests/test_vision_video_ops_cuda_r229.py tests/test_audio_ops_cuda_r228.py -q` → **36 passed, 1 skipped**
  - 1 skipped = `test_audio_db_r231.py`（V100 无 torchaudio，`importorskip`）；dB 的 CUDA 路径由 `test_r231_cuda.py::test_cuda_audio_db` 覆盖并通过
  - `test_r231_cuda.py`：unfold/fold、adaptive_max_pool（1d/2d/3d 值+梯度+indices 全等）、grid_sample（bilinear 三种 padding × align_corners 前向 + input/grid 梯度；nearest 前向 + input 梯度）、affine_grid（前向 + theta 梯度）、dB（top_db None/80 值+梯度）全部 CUDA vs CPU 通过
  - 同时复跑 R229/R228 CUDA 测试仍全过

## 3. 诚实边界

- 速度：R231 未做速度基准（新算子以正确性/可微性优先）；`grid_sample`/`adaptive_max_pool` 在 CUDA 上有主机侧
  索引/归约（adaptive_max 的 `amax` CUDA 为 host-fallback；`grid_sample` 每次 `to_numpy()` 取坐标建索引），
  大批量/训练热路径上不是最优，后续可做原生 kernel 或缓存 CUDA 索引。
- `grid_sample` 仅 2D；3D（5D）与 `affine_grid` 3D 明确未实现（NotImplementedError/ValueError）。
- `F.unfold` 仅 4D batched；`T.unfold`（滑窗）保持不变，已用测试/文档明确区分。
- dB 的 `top_db` 截断在 `x == 截断边界` 的梯度与 torch 的 clamp 边界语义可能差（零测度点）；随机连续输入下梯度 rel 达标。
- 所有对齐基于 torch 2.13 CPU / torchaudio 2.11（本地）与 torch 2.6 CUDA（V100）；V100 上 torch 2.6 的 grid_sample 边界/tie 规则与 2.13 一致（边界点逐点对拍通过）。
