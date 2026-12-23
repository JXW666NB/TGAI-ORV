# R105 — M2 batch 6：elementwise 数学原语 + 精确 GELU 默认对齐 torch

> 环境：本机 CPU，torch 2.13.0+cpu 作 oracle。新增 `python/tgai_go/train/elementwise_math.py`。
> 背景：ORV 的核心 elementwise 只有 tanh/silu/gelu-tanh 等寥寥几个，**连 `erf`、`sigmoid`、
> `log1p` 都没有**；`erf` 只存在于可选 `contrib` 插件里，而 `F.gelu` 默认走 tanh 近似 ——
> 与 `torch.nn.functional.gelu` 默认的精确 erf 版**不一致**（而且 `approximate="none"` 也被默默当成 tanh）。

## 1. 新增 op（18 个导出；`T.<op>`、`T.functional.<op>`、`x.<op>()` 三处可用）

| op | torch | 说明 |
|---|---|---|
| `erf` / `erfc` | `torch.erf/erfc` | float64 `math.erf`（numpy 无 erf）→ float32；`erfc` 直接算避免 1−erf 抵消；梯度 `±2/√π·e^{−x²}` |
| `sigmoid` | `torch.sigmoid` | float64 稳定计算（大负数不 overflow），梯度 `g·y·(1−y)` |
| `log1p` / `expm1` / `log2` / `log10` | 同名 | 数值稳定/对数；梯度解析式 |
| `rsqrt` / `square` | 同名 | `1/√x`；梯度 `−0.5·g·y³` / `2·g·x` |
| `sign` / `trunc` / `round` | 同名 | 梯度 0（同 torch）；`round` 银行家舍入（numpy 同 torch） |
| `sinh` / `cosh` | 同名 | 梯度 `g·cosh(x)` / `g·sinh(x)` |
| `leaky_relu(x, negative_slope=0.01)` | `F.leaky_relu` | `inplace=True` 明确 NotImplementedError |
| `isclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=False)` | `torch.isclose` | bool Tensor；同号 ±inf 视为 close（同 torch） |
| `allclose(a, b, ...)` | `torch.allclose` | Python bool |
| `gelu_exact(x)` | `F.gelu`（erf 版） | 仅顶层 `T.gelu_exact`（不在 functional/Tensor 占名，避免与 contrib/示例插件冲突） |

全部 **CPU host（numpy）**；CUDA 张量传入 → 明确 `NotImplementedError`（带修法）。
实现走统一自定义 backward（随机 g 与 torch 对拍，见 §2）。

## 2. 精确 GELU 成为默认（parity 修复）

- `nn_ops.gelu(x, approximate="none")` 现在默认 **精确 erf 版** `x·0.5·(1+erf(x/√2))`，
  梯度 `Φ(x) + x·φ(x)`；`approximate="tanh"` 仍是原 tanh 近似（旧行为保留）；
  `T.functional.gelu` / `Tensor.gelu` 默认值同步改为 `"none"`（与 torch 默认一致）。
- 旧行为：ORV `gelu(x)` 默认走 tanh 近似（x=1 时与 torch 默认差 1.5e-4），且 `approximate="none"`
  被当作 tanh 静默接受 —— 现在不再是。
- 实测：`x=[-3,-1.5,-0.3,0,0.7,2,5]` 默认（精确）rel ≤ 1e-5；tanh 路径不变；
  `x.gelu()` 与 `torch.nn.functional.gelu` 在 `[-2,-0.3,0,0.7,2.5]` 上 fwd ≤1e-5 / grad ≤2e-5
  （fp32 舍入量级 1–2 ulp；torch 自身实现也非逐位）。

## 3. 对拍（`tests/test_elementwise_math_batch6.py` **11 passed**）

- 每个 op：前向 `assert_allclose(rtol=1e-5, atol=1e-7)`，反向用随机 g（非全 1）与 torch 梯度 `rtol 5e-5, atol 1e-5`。
- 边缘：`erfc` 尾巴（3/4/5）；`sigmoid` 极值 ±40；`log1p(-0.9)`；`rsqrt/ log1p` 在 0/-1 返回 ±inf 同 torch；
  `isclose` 的 NaN/±inf/equal_nan 组合与 torch 逐位一致；`sign/trunc/round` 梯度为 0 且值逐位一致。
- 方法存在性：`Tensor.<op>` / `functional.<op>` 15 个方法逐一可调用。

## 4. 兼容性处理（自审中发现并修复）

- 新 core 名与 `contrib.autoload()` 的插件名冲突（`erf/log1p/sign/trunc/leaky_relu/...` 会报「与核心算子重名」）。
  → 在 `__init__` 末尾把 core 版注册进 `ops_plugin._REGISTRY`（`source="core"`，`replaced_core=False`），
  并重置 `_CORE_NAMES` 缓存；contrib 的 `register_all()` 遇已注册名自动跳过 → 两条路径统一到 core 实现。
- `gelu_exact` 故意不挂 `functional`/`Tensor`（只顶层 `T.gelu_exact`），否则示例插件 `gelu_exact_plugin.py`
  的 `ops_plugin.load_plugin_file` 会撞名（`test_load_from_directory`）。`functional.gelu_exact` 曾短暂挂过又去掉。
- `tests/test_api_completeness.py`：gelu 用例改为「默认 = torch 精确版」+「`approximate='tanh'` = torch tanh」两组；
  `tests/test_api_completeness.py` 全过（10 passed），`test_op_plugins`（10）、`test_contrib_ops`（20）、
  `test_nn_ops` 等合跑 **74 passed**。
- 用户可观察变更：`F.gelu`/`x.gelu()` 默认从 tanh 近似 → 精确 erf 版（对齐 torch）；需要旧值请显式 `approximate="tanh"`。

## 5. 边界（未做 / 不夸大）

- **CUDA 未实现**（这 18 个 op 全是 CPU host numpy；CUDA 路径仍走原有 tanh/silu/… 或明确报错）。
- `erf/erfc` 用 Python `math.erf` 逐元素（float64），**未向量化为 numpy ufunc**；大张量慢（host 参考）。
- `leaky_relu` 不支持 `inplace=True`；`isclose` 不处理 float64/float16 dtype 提升（ORV float32）。
- 不追求与 torch 的逐位一致：精确 GELU 前向与 torch 差 1–2 ulp（3.5e-6 相对），已按此设容差。
- 仍缺 `softplus/elu/selu/mish/hardswish/...`（在 contrib 里有；本轮未迁 core）。
