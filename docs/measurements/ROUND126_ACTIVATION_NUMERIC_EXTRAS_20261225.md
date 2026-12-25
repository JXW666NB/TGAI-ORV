# R126 — 激活/数值补充（`relu6 / hardtanh / celu / tanhshrink / hardshrink / softshrink / logsigmoid / softmin / xlogy / xlog1py / logaddexp2 / entr` + 顶层 `T.relu` / `T.tanh`）

> 续 op parity 补齐：审计 `functional` vs 顶层 vs torch 发现：torch 有 `torch.relu` / `torch.tanh`（顶层）但 ORV 只有 functional/Tensor；
> 缺 `relu6 / hardtanh / celu / tanhshrink / hardshrink / softshrink / logsigmoid / softmin / xlogy / xlog1py / logaddexp2 / entr`。
> **边界导数按 torch**：ORV 的 `clamp` 在边界给 grad 1（如 clamp(x,0,6) 在 x=0 给 1），而 torch 的 relu6/hardtanh 在边界给 0 →
> 用显式 mask（严格不等式）写解析反向。torch 2.13 CPU oracle。

## 1. 新增 `activation_extra.py`（numpy float64 前向 + 解析反向，按 torch 边界语义）

| op | 公式 / 边界（torch 同） |
|---|---|
| `relu6(x)` | clip(x,0,6)；**grad 1 仅当 0<x<6**（x=0 / x=6 → 0） |
| `hardtanh(x, min_val=-1, max_val=1)` | clip；grad 1 仅当 min<x<max（边界 0） |
| `celu(x, alpha=1.0)` | x<0 → α(exp(x/α)−1) 否则 x；x=0 grad 1 |
| `tanhshrink(x)` | x − tanh x（组合，可微） |
| `hardshrink(x, lambd=0.5)` | |x|>λ → x 否则 0；grad 1/0 |
| `softshrink(x, lambd=0.5)` | x>λ → x−λ；x<−λ → x+λ；否则 0 |
| `logsigmoid(x)` / `log_sigmoid` | −softplus(−x)（数值稳定，可微） |
| `softmin(x, dim=None)` | softmax(−x, dim)（dim=None 1-D→0 否则 1） |
| `xlogy(x, y)` | x==0 → 0（对 y 梯度亦 0）否则 x·log y；dx=log y（x≠0），dy=x/y（x≠0） |
| `xlog1py(x, y)` | x==0 → 0 否则 x·log1p(y) |
| `logaddexp2(a, b)` | log2(2^a+2^b) = logaddexp(a ln2, b ln2)/ln2（数值稳定） |
| `entr(x)` | x>0 → −x log x；x==0 → 0；x<0 → **−inf**；grad：x>0 → −(log x+1)，x==0 → **+inf**，x<0 → **nan**（均对齐 torch） |

导出：`T.*` / `T.functional.*` / `Tensor.*`（5 个带 mask 反向的 + 组合的）；另加**顶层 `T.relu` / `T.tanh`**（torch 有顶层；ORV 原本只有 functional 与 Tensor 方法）。

## 2. 自审发现并修的问题

1. `xlogy` 初版 backward 有冗余死代码（`dx/dy` 两套计算）→ 简化为干净的两分支：dx=log y（x≠0），dy=x/y（x≠0）。
2. 初版测试用全局长度 6 的梯度 G 给长度 5/7 的数组 → `_chk` 改为 `len(arr)` 不匹配时用 `ones_like(arr)`。
3. **`entr` 语义初版写成 x<0 → 0**（错）：torch 实测 x<0 → **−inf**，且 grad：x=0 → **+inf**、x<0 → **nan**（我最初给 0）→ 改为逐元素与 torch 相同的值/梯度。

## 3. 验证（`tests/test_activation_extra_r126.py` **8 passed**；torch 2.13）

- relu6 / hardtanh：前向+梯度对拍；边界梯度 [−1,0,1,3,5,7]→relu6=[0,0,1,1,1,0]、hardtanh [−1,0,1,3]→[0,1,0,0]（torch 同）
- celu（α=1/2）、tanhshrink 前向+梯度对拍
- hardshrink / softshrink（λ=0.5/1.0）前向+梯度对拍
- logsigmoid 对拍；softmin dim=-1 对拍 F.softmin 并等于 softmax(−x)、梯度对拍
- xlogy：x==0 → 0、x≠0 → x log y；梯度 dx=log y、dy=x/y；xlog1py 对拍 torch.special
- logaddexp2 前向+梯度对拍 torch；entr 值（x<0 → −inf）+ 梯度（x>0 / x=0 → inf）对拍 torch.special
- 顶层 `T.relu`/`T.tanh`；全部 15 个名字在 T / T.functional（及 Tensor 12 个）可调用
- 全量：**1737 passed, 114 skipped, 23 failed**（23 = 同一批 pre-existing；较 R125 的 1729 +8 = 新测试）。

## 4. 边界

- CPU numpy host 前向 + 解析反向（与 R116 同风格）；CUDA 张量传入时 `_cpu_data` 走 `to_numpy()`（d2h），**不是 CUDA 内核**（未在 V100 测）。
- 仅 float32；`softmin` 的 `dtype` 参数未使用；`entr` 的 −inf/inf/nan 行为按 torch 但不用于数值稳定训练（正常用 x>0）。
- `celu` 的 alpha<=0 未校验（torch 要求 alpha>0）。
