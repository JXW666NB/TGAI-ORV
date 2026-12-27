# R229 — 视觉/视频/音频补批算子上线：全维池化 + adaptive pool + instance_norm + conv_transpose1d

接 R228（音频频域）继续为 TGAI V3 原生多模态（音频 / 图片 / 视频）补地基。本轮补的是
**视频/图像/上采样/归一化**这一批 PyTorch 常用但 ORV 缺失的算子。

## 新增（`python/tgai_go/train/vision_video_ops.py` + `T.nn` 模块）

| 类别 | API | 之前状态 | 说明 |
|---|---|---|---|
| functional 池化入口 | `T.max_pool1d / max_pool2d / max_pool3d`、`T.avg_pool1d / avg_pool2d / avg_pool3d`（+ `T.functional.*`） | 只有 `T.nn.MaxPool1d/2d`、`AvgPool1d/2d` 类，无 functional 名；无 3D 池化 | 对齐 `F.max_pool* / F.avg_pool*`：stride/padding、`ceil_mode`、`count_include_pad`、`divisor_override`；max 不返回 indices（传 `return_indices=True` 明确报 NotImplementedError）；dilation≠1 报 NotImplementedError |
| 3D 池化模块 | `T.nn.MaxPool3d`、`T.nn.AvgPool3d` | 无 | 视频/3D 特征下采样 |
| adaptive 池化 | `T.adaptive_avg_pool1d(input, output_size)`、`T.adaptive_avg_pool3d(input, output_size)` | 只有 R226 的 `adaptive_avg_pool2d` | 1D（音频/序列）与 3D（视频）；3D 支持 int / 3 元组 / `None` 分量；窗口 `[floor(i*in/out), ceil((i+1)*in/out))` |
| 归一化 | `T.instance_norm(input, running_mean=None, running_var=None, weight=None, bias=None, use_input_stats=True, momentum=0.1, eps=1e-5)`；`T.nn.InstanceNorm1d/2d/3d` | 无（有 group_norm / layer_norm） | 训练路径 = `group_norm(num_groups=C)`；`use_input_stats=False` 用给定 running 统计（不做原地 running 更新——已在 docstring 写清）；默认 affine=False、track_running_stats=False，`track_running_stats=True` 明确报 NotImplementedError |
| 转置卷积 | `T.conv_transpose1d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1)`；`T.nn.ConvTranspose1d` | 只有 `T.conv_transpose2d` / `ConvTranspose2d` | 经 conv_transpose2d 实现（reshape 到 2D）；音频上采样/DDSP 用 |

实现：复用已有 `_pool1d/_pool2d`（R228 前就在 layers_extra）、新写 3D 池化计划（gather_flat + valid/inpad 计数，语义对齐 R170/R172/R176）、
adaptive pool 用 narrow+单轴 mean（R226 同款）、instance_norm 走 group_norm、conv_transpose1d 走 conv_transpose2d。
前向/反向都走 ORV autograd（CPU/CUDA 共用），未写新内核。

## 验证（实测）

**本地 CPU**（torch 2.13.0+cpu）：
- `pytest tests/test_vision_video_ops_r229.py -q` → **7 passed**
  - pool1d / pool2d / pool3d（max+avg）：各 4–6 组配置（asymmetric kernel/stride/pad、ceil_mode、count_include_pad=False、
    divisor_override、stride=None）前向 + 梯度 vs `torch.nn.functional`，rel ≤ 2e-5 / 梯度 allclose；
    nn.MaxPool3d / AvgPool3d 模块对拍
  - adaptive_avg_pool1d：4 组 output_size；adaptive_avg_pool3d：5 组（含 `(None,3,2)`）fwd+grad
  - instance_norm：1D/2D/3D × eps 两档 × affine 两态 fwd+grad；`use_input_stats=False` eval 路径；
    InstanceNorm2d 模块对拍
  - conv_transpose1d：5 组 stride/padding/output_padding/dilation × groups∈{1,3} fwd+grad；ConvTranspose1d 模块对拍
- 回归：pool/conv/norm 相关既有测试 + R229 → **78 passed, 1 skipped**（既有 R170/R172/R176/R171/R173/R177/R141 等全过）

**V100（driver 580.88，`CUDA_LAUNCH_BLOCKING=1`，torch 2.6）**：
- `pytest tests/test_vision_video_ops_cuda_r229.py tests/test_audio_ops_cuda_r228.py -q` → **7 passed in 3.69s**
  - R229 CUDA 3 测：1D/2D/3D pooling（max/avg，含 ceil/count_include_pad）、adaptive_avg_pool1d/3d、
    instance_norm（含 InstanceNorm2d 搬 CUDA）、conv_transpose1d（groups=3 + dilation=2）—— CUDA 前向+梯度 vs CPU rel<5e-4（梯度）/2e-5（前向）
  - R228 CUDA 4 测复跑仍全过
- 期间发现并修的唯一问题在测试自身：groups=3 的 conv_transpose1d 用例 bias 长度写成 4（应为 Cout=9）。

## 诚实边界

- 3D 池化用 numpy 循环构造 gather 计划（正确性优先；大视频张量上计划构造/内存较慢，后续可向量化或上内核）。
- max_pool 的 `return_indices=True`、`dilation≠1` 未支持；InstanceNorm 的 running stats 原地更新未实现（`use_input_stats=False` 只读）。
- adaptive_max_pool 未做（只有 adaptive_avg）。
- 仍未做：`grid_sample` / `affine_grid`、`F.unfold`(im2col)、conv_transpose3d、batch_norm functional、ConvTranspose2d 的 CUDA 专项测试等。
