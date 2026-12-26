# R161 — functional_extra CUDA：elu / selu / mish / softplus / logaddexp + 修 copysign 混用 / heaviside device drop

> V100 探针（R161 前）：`layer_norm` / `rms_norm` / `addcmul` / `addcdiv` / `clamp_min` / `clamp_max` / `frac` 已经走 CUDA 组合；
> `elu`/`selu`/`mish`/`softplus`/`logaddexp` → NotImplementedError（host-only）；`copysign` → RuntimeError（CPU mask 与 CUDA 混用）；
> `heaviside` → 返回 **CPU** 张量（device drop）。

## 实现（`functional_extra.py`）

- **`_unary` 加 CUDA host-fallback**（覆盖 elu/selu/mish/softplus）：CUDA 输入 → `x = t.to_numpy()` float64 →
  同一 `fwd64` 前向 → `Tensor._from_gpu(h2d(y))`；bw `g.to_numpy()` → 同一 `bwd64` 解析反向 → h2d → `_acc`。
  0-d 时不用 `ascontiguousarray`（避免 (1,) 形状 bug）；CPU 路径不变。
- **logaddexp**：`a + softplus(b-a)` —— softplus 通 CUDA 后自动可用（算术已 CUDA）。
- **copysign**：常量符号 mask 是 CPU Tensor → 与 CUDA `ax` 混用报错 → `if _is_cuda_tensor(ax): sign = sign.cuda()`。
- **heaviside**：`ones`/`eq0` 原为 CPU → 结果 CPU。改：CUDA 时用 `_from_gpu(h2d(ones/eq0))` 两个 CUDA 常量，
  `ot + et * v`；**标量 values**（python float / 0-d CPU Tensor）→ `.cuda()` 成 CUDA 标量（R161b，V100 首跑抓到）。

## V100 验证（`tests/test_functional_extra_cuda_r161.py`，2 CUDA tests）→ **V100 2 passed**

- `test_cuda_unary_activations_values_and_grads`：elu(alpha=1.3) / selu / mish / softplus(beta=2.0) / logaddexp(x, 0.5x)
  × 含 x=0 的 2×3 输入 → 值+grad 对拍 torch（`F.elu/F.selu/F.mish/F.softplus/torch.logaddexp`）
- `test_cuda_copysign_and_heaviside`：copysign 值+grad 对拍 torch.copysign；heaviside(cuda_x, 0.5) → CUDA 输出值对拍 torch
- 本地 CPU：`test_functional_extra.py` 8 passed（补丁后）

### 首跑 1 failed（真 bug，被测试抓到）
`T.heaviside(cuda_x, 0.5)` → `_as_tensor(0.5)` 是 **CPU** 标量 Tensor → `et * v` 混用 RuntimeError。
→ R161b：CUDA 分支里若 `v` 非 CUDA 且元素数==1，`v = v.cuda()`；非标量 CPU values 明确报错。→ 2 passed。

## 边界

- host numpy（numpy 前向 + 解析反向 → CUDA 壳；D2H/H2D）；`_unary` 的 x=0 导数是解析式（同 CPU 的 torch 约定）。
- heaviside：CUDA input 时 values 须 CUDA 张量或标量；copysign：CUDA x + CPU scalar other 可（mask 转 CUDA）。
- functional_extra 其余 (layer_norm/rms_norm/addcmul/addcdiv/clamp_min/clamp_max/frac) 之前已 CUDA。
