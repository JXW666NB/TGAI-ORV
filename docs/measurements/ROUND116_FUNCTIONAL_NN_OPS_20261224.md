# R116 — M2 batch 9：functional nn 风格算子（layer_norm / rms_norm / elu / selu / mish / softplus / logaddexp / …）

> 用户指示（本轮）：「先照搬 PyT 算子代码函数，后面逐步优化；精简 + 插件扩展；对齐 PyT 功能，确认可支持完整 AI LLM 训练；
> 为扩散语言模型/扩散模型训练设立基础」。
> 环境：torch 2.13.0+cpu oracle，本机 CPU；CUDA：本批为 CPU host / 组合实现（未 CUDA 化）。

## 1. 新增（`functional_extra.py`，14 个 op；`T.<op>` / `T.functional.<op>` / `x.<op>()` 皆可用）

| 类 | op | 实现 |
|---|---|---|
| 归一化 | `layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5)` | 组合 mean/var/sqrt；支持 1 维与多维 `normalized_shape`（多轴用 reshape 展开为 (outer, inner) 后沿 inner 求均值/方差）；带 weight/bias |
| | `rms_norm(input, normalized_shape, weight=None, eps=1e-6)` | `x / sqrt(mean(x²)+eps) * weight`（组合） |
| 激活 | `elu(x, alpha=1.0)`、`selu(x)`、`mish(x)`、`softplus(x, beta=1.0, threshold=20.0)`、`logaddexp(a, b)` | **numpy float64 前向 + 精确解析反向**（见 §2） |
| 逐元素 | `addcmul(input, t1, t2, value=1.0)`、`addcdiv(...)`、`clamp_min(x, min)`、`clamp_max(x, max)`、`frac(x)`、`copysign(x, other)`、`heaviside(x, values)` | ORV 组合 + 常量 mask |

- 导出：`__init__.py` 末尾（R116 块）挂 `T.<op>`、`functional.<op>`、`Tensor.<op>`（`_elem_method` 带 `__doc__`，`T.help(tag='算子')` 可见）。
- 与 contrib 冲突的 4 个名字（`elu/selu/mish/softplus`）：core 版预登记进 `ops_plugin._REGISTRY`（`source="core"`, `replaced_core=False`），
  `contrib.autoload()` 跳过同名插件；并更新 `tests/test_op_plugins.py::test_load_from_directory`（示例 `softplus_plugin.py` 与 core 同名 → 只加载 `gelu_exact_plugin.py` + 验证 core `x.softplus()`）。

## 2. 为什么激活类用「精确解析反向」而不是 ORV 组合链

先写组合版（`elu = x*mm + neg*(1-mm)` 等），逐元素对拍 torch 时发现 **x=0 处梯度与 torch 不一致**：

| op | torch 在 x=0 的梯度 | ORV 组合链 |
|---|---|---|
| `elu(alpha=1.5)` | **1.5**（x=0 走负分支 `alpha·exp(0)`） | 1.0 或 mask 选正分支给 1 |
| `selu` | **scale·alpha = 1.7581** | 同 elu 错 |
| `softplus(beta)` | **0.5**（sigmoid(0)） | 0（`maximum(0,x)` 并列给 0 次梯度 + `abs` 0 处 0） |
| `mish` | **0.6** | 0.313 前向错（括号 bug）→ 修后 x=0 仍 0 |
| `logaddexp(0,0)` | 各 **0.5** | 0（`maximum` 并列给 0） |

根因：ORV 的 `maximum/minimum/abs` 在并列点取 0 次梯度；组合公式在 x=0 的次梯度与 torch 不同。
**修**：`elu/selu/mish/softplus` 改为 numpy float64 前向 + 精确解析反向（`elu'(0)=alpha`、`softplus'=sigmoid(beta*x)`、`mish'=tanh(sp)+x(1-tanh²)σ`）；
`logaddexp(a,b) = a + softplus(b-a)`（softplus 精确后并列点正确 0.5）。
- 修后逐元素对拍：ferr ≤ 5.96e-8、gerr ≤ 4.77e-7（含 x=0 的 5 点数组）。
- `softplus` 大数稳定（±100 不溢出）；`threshold` 行为 torch 一致（beta·x > threshold → x, 梯度 1）。

## 3. 验证（`tests/test_functional_extra.py` **8 passed**，torch 2.13 CPU oracle）

- elu（alpha 1.0/1.5，含 x=0 导数=alpha 断言）、selu（x=0 导数=scale·alpha）、mish（x=0 导数=0.6）、
  softplus（beta=1/2、threshold=-1、x=0 导数 0.5、±100 有限）、logaddexp（含 tie 各 0.5）
- addcmul / addcdiv / clamp_min / clamp_max / frac / copysign（含 0 符号）/ heaviside（0 处取 values）
- `layer_norm`：3-D/4-D 输入、affine 与否、2-D `normalized_shape` (2,3)，前向+随机 g 反向对拍 torch
  （梯度容差 rtol=1e-3、atol=5e-5：fp32 组合方差 vs torch Welford 的累积差，近零元素 ~1.5e-5）
- `rms_norm`：前向对参考公式、梯度对拍 torch autograd
- 导出检查：14 个 op 在 `T` / `T.functional` / `T.Tensor` 三处可调用

## 4. 回归

- `test_op_plugins/test_contrib_ops/test_help_*/test_functional_extra` 等 67+8 passed。
- 本机全量：**1674 passed, 113 skipped, 23 failed**（23 = 同一批 pre-existing；较 R115 的 1666 +8 = `test_functional_extra.py` 8 项）。

## 5. 边界

- **CPU host 优先**：`elu/selu/mish/softplus/logaddexp` 是 numpy 前向（CUDA 张量传入 → `_host` 检查抛 NotImplementedError）；
  `layer_norm/rms_norm/addcmul/…` 是 ORV 组合（CUDA 取决于底层算子）。
- `layer_norm` 的 fp32 方差累积与 torch Welford 有 ~1e-5 级差（近零元素相对 ~0.5%）；要严格对齐可后续用双精度累积。
- `copysign` 的 -0.0 符号位简化为 `other >= 0 → +`（-0.0 归 +；torch 区分 -0.0）。`frac` 的整数点梯度按 `trunc` 的 0（同 torch）。
- 仅 float32 输入/输出（内部 float64 计算）。
