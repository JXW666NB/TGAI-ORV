# R141 — CUDA conv2d：修 padding mask 设备 bug ＋ autocast 接入（fp16/bf16 操作数舍入 + STE）

> R120 只把 autocast policy 接进 **CPU** conv2d（"conv 降精"）；CUDA 分支没有消费 policy。
> 本轮补 CUDA：V100 上先发现 **CUDA conv2d 一加 padding 就炸**（mask 是 CPU 张量），修后接 autocast。

## 1. 抓到的 bug：CUDA conv2d + padding 报 `mul 不能混用 CPU 和 CUDA 张量`

V100 探针：`T.conv2d(x_cuda, w_cuda, padding=0)` OK；`padding=1` →
`conv.py:_conv2d_cuda_single` 里 `if not msk.all(): cols = cols * _T.tensor(msk)` 的 mask 是 CPU 张量
→ `_mul_cuda` 混用设备 RuntimeError。

**修复**：`cols * _T.tensor(...).cuda()`（mask 上设备）。修后 padding=1 前向/反向 OK（见 §3 测试）。

## 2. CUDA conv autocast（`conv.py`）

- 新增 `_cuda_autocast_round(t, dt)`：把 CUDA fp32 张量**按值**舍入到 fp16/bf16（fp32 存储），并带 **STE**：
  `out ≈ round(t)`，`dout/dt = 1`（`_backward` 里 `_acc(grads, t, g)` 恒等）。
  - fp16: `arr.astype(np.float16).astype(np.float32)`；bf16: `_to_low` 同款位运算舍入（round-to-nearest-even）
  - 经 `h2d` 回 CUDA（numpy 往返；每调用一次，开销如实）
- `conv2d` 的 cuda 分支：`autocast_dtype_for("conv2d")` ≠ fp32 时先 `x=_cuda_autocast_round(x,dt)`、`w=...`，再走既有
  `_conv2d_cuda`（gather_flat im2col + matmul）→ **fp32 累加 / fp32 输出**；bias 不 cast（同 torch）。
- 语义与 R120 的 CPU conv autocast 一致；反向梯度经 STE 回 fp32 master（用舍入操作数算梯度）。
- 注：`conv1d` 走 reshape+conv2d，所以也自动获得 CUDA autocast；`conv3d` CUDA 经 conv2d 切片，同样受益。

## 3. V100 验证（`tests/test_conv_autocast_cuda_r141.py`，4 CUDA tests；无 GPU skip）

V100：`tests/test_conv_autocast_cuda_r141.py + tests/test_conv_autocast_cpu.py` → **10 passed**（4 + 6）。

- `test_cuda_conv2d_padding_bias_and_backward`：pad=0 与 pad=1，带 bias；`(y*y).sum()` 反向后
  y / x.grad / w.grad / b.grad 与 `torch.nn.functional.conv2d` 对拍（rtol 1e-5）
- `test_cuda_conv2d_autocast_fp16_matches_rounded_reference`：autocast 作用域内 y 与
  「fp16 舍入操作数的 torch fp32 conv」对拍；x.grad / w.grad / b.grad 对拍；**y 与 fp32 baseline 不同**
  （说明 autocast 生效）；退出作用域后 conv 与 fp32 baseline 逐位相同
- `test_cuda_conv2d_autocast_bf16_matches_rounded_reference`：bf16 舍入参考对拍（值 + x/w grad）
- `test_cuda_conv2d_autocast_stride2_dilation_no_bias`：stride=2、padding=1、无 bias，fp16 autocast 对拍（值+grad）

本地（无 CUDA）：`test_conv_autocast_cpu.py` 6 passed，新 CUDA 文件 4 skipped（CPU conv autocast 无回归）。

## 4. 边界

- `_cuda_autocast_round` 走 numpy 往返（D2H+H2D 每调用 x,w 各一次）→ 小 conv 会明显变慢；大 conv 才有意义。
- CUDA conv 还是 `gather_flat`+matmul 组合（无 cuDNN），慢；groups>1 的 CUDA 路径仍不支持（既有）。
- 只接 conv2d（conv1d/3d 经它间接获得）；未接 normalize/softmax/CE 的 CUDA autocast（它们本来就是 fp32 计算）。
- 未做显存/速度数字（见 R140 的 AMP 测量：autocast 目前不省显存）。
