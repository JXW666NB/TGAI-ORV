# R120 — 真 AMP：`T.autocast_policy` 接进 conv2d / conv1d（操作数降精 + fp32 累加，autograd 到 fp32 master）

> 用户目标 M3 真 AMP：「autocast（**GEMM/conv 降精**，norm/softmax/CE 等 fp32…）」。
> 审：`T.autocast_policy` 已接 `matmul`（R92 CPU / R93-97 CUDA）→ 但 **conv 类没接**：
> `conv.py` 里没有任何 `autocast` 引用，`T.conv2d(x,w)` 在 `with T.autocast_policy(dtype="fp16")` 下仍按 fp32 算
> （而 `autocast_dtype_for("conv2d")` 返回 "fp16"）。torch CPU autocast 下 conv2d 会给出低精输出（实测 fp16/bf16）。
> 本轮补上：**conv2d 的 CPU 路径消费 autocast 策略**（conv1d 委派 conv2d、nn.Conv2d 走 conv2d → 一并生效）。

## 1. 改动（`conv.py` `conv2d` CPU 分支）

```python
_ac_dt120 = "fp32"
try:
    from .amp_api import autocast_dtype_for as _ac_dt_for
    _ac_dt120 = _ac_dt_for("conv2d")
except Exception: ...
if _ac_dt120 != "fp32":
    from .autocast_cpu import _to_low
    xn = _to_low(xn, _ac_dt120)       # 操作数 x 舍入到 fp16 / bf16(软件舍入)
    wn = _to_low(wn, _ac_dt120)       # 权重 w 同样
```
- 语义与 ORV 的 `autocast_matmul_tensor` 一致：**操作数舍入到低精 → im2col + matmul(fp32 累加) → 输出 fp32 master**；
  反向用**已舍入**的操作数算 dx/dw（梯度回流到 fp32 master；不回传到舍入 cast）。
- `conv1d` 委派 `conv2d`（kh=1 reshape 视图）→ 自动生效；`T.nn.Conv2d/Conv1d` 走 conv2d/conv1d → 自动生效。
- 作用域外（无 `autocast_policy`）→ `autocast_dtype_for("conv2d") == "fp32"` → 原 fp32 路径不变。
- 说明：bias 不参与舍入（torch autocast 下 bias 也保留 fp32/低精混合；这里保留 fp32 master 语义）。
  CUDA 路径（`_conv2d_cuda`，gather+matmul 组合）本轮**未接**（CPU host 为准；CUDA 侧 `matmul` 已有 autocast 消费）。

## 2. 验证（`tests/test_conv_autocast_cpu.py` **6 passed**；torch 2.13 CPU oracle）

- `autocast_policy(dtype="fp16")` 下 conv2d 前向+梯度 vs「torch conv2d 用 fp16 舍入后的操作数（+fp32 累加）」：
  ferr ≈ 2.86e-6、dx 0.0、dw ≈ 1e-6（rtol 1e-4 / atol 1e-5）。
- `dtype="bf16"`：vs bf16 软件舍入操作数的 torch 参考 → 通过。
- **无 autocast**：conv2d 与 torch fp32 一致（rtol 1e-5）—— 未被改动。
- 作用域退出后 `autocast_dtype_for("conv2d")` 恢复 "fp32"，且 autocast 结果与 fp32 结果有可见差（>1e-5，证明确实舍入了）。
- conv1d autocast：前向结果 vs fp16 舍入操作数参考通过，梯度有限。
- `T.nn.Conv2d` 模块在 autocast 下前向通过。
- 既有 conv/autocast 套件：`test_conv.py / test_conv3d.py / test_conv_transpose2d.py / test_autocast_policy.py /
  test_autocast_sim.py / test_qwen_mlp_autocast_cpu.py` + 新文件 → **46 passed, 1 skipped**。
- 与 torch autocast 的差异（如实）：torch CPU `autocast(dtype=fp16)` 的 conv2d 输出 dtype 是 fp16（并在内部做更多的低精运算），
  ORV 输出 fp32 master（与 ORV autocast matmul 语义一致）→ 两者数值差 ~3.5e-3（fp16 舍入量级）。
  对拍标准取「操作数舍入 + fp32 累加」的 ORV 语义参考。

## 3. 回归

- 本机全量：**1697 passed, 113 skipped, 23 failed**（23 = 同一批 pre-existing；较 R119 的 1691 +6 = 新测试）。

## 4. 边界

- 只接了 CPU host 路径（`conv2d` 的 `_check_cpu` 分支）；CUDA conv 路径未接（CUDA 侧 im2col 是 gather_flat + matmul，
  matmul 自己可能已消费 CUDA autocast 的 fp16_gemm；**未验证**，不宣称）。
- conv3d / conv_transpose2d 未接（本轮仅 conv2d/conv1d）。
- `nn.Conv2d` 的 weight 是 Parameter（fp32 master）；autocast 下每次前向现舍入（与 autocast_matmul_tensor 同）。
