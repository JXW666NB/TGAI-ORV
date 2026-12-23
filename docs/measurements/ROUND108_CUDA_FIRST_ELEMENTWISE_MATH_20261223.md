# R108 — elementwise 数学原语 CUDA 优先实现（V100 对拍 torch 逐位）+ T.help 词条

> 用户指示（本轮）：「算子优先在 CUDA 上实现，后面再搬到 CPU」；「善用 T.help」。
> 环境：V100-PCIE-32GB（192.168.0.99，torch 2.6.0+cu124），ORV 代码同步到 `D:\orv_r108\python`。
> 本机无 CUDA 驱动 → 本机 CPU 回归 + V100 实测。

## 1. 做了什么

**CUDA 内核**（`cuda.py` 新增 `_R108_ELEMENTWISE_KERNELS` 源码字面量，挂进 `_device_source()`；
`CudaRuntime` 新增对应方法）：16 个 elementwise op 的前向 + 解析反向（共 29 个 kernel：13 对 fwd/bwd + sign/trunc/round 3 个单向）：

| 前向 | 反向 | 说明 |
|---|---|---|
| `ewise_erf` / `ewise_erfc` | `ewise_erf_bwd` / `ewise_erfc_bwd` | `erff/erfcf`；梯度 `±2/√π·e^{−x²}` |
| `ewise_sigmoid` | `ewise_sigmoid_bwd` (y,g) | `1/(1+expf(-x))`；`g·y·(1−y)` |
| `ewise_log1p` / `ewise_expm1` | `_bwd` | `log1pf/expm1f`；`g/(1+x)` / `g·exp(x)` |
| `ewise_log2` / `ewise_log10` | `_bwd` | `log2f/log10f`；`g/(x·ln2)` / `g/(x·ln10)` |
| `ewise_rsqrt` | `ewise_rsqrt_bwd` (y,g) | `rsqrtf`；`−0.5·g·y³` |
| `ewise_square` | `_bwd` | `x²`；`2gx` |
| `ewise_sign` / `ewise_trunc` / `ewise_round` | （无 kernel，grad 0） | `signf/truncf/rintf` |
| `ewise_sinh` / `ewise_cosh` | `_bwd` | `sinhf/coshf`；梯度 `g·cosh(x)` / `g·sinh(x)` |
| `ewise_leaky_relu` (+slope) | `ewise_leaky_relu_bwd` (+slope) | `x > 0 ? x : slope·x`（x=0 走 negative 分支，同 torch） |
| `ewise_gelu_exact` | `ewise_gelu_exact_bwd` | `0.5x(1+erf(x/√2))`；`g(Φ(x)+xφ(x))` |

**路由**（`elementwise_math.py`）：新增 `_cuda_unary(input, fwd, bwd, bwd_on_y=False, slope=None)`：
CUDA Tensor → 调 `rt.<fwd>` 内核 + `Tensor._from_gpu`；backward 调 `rt.<bwd>`；`sign/trunc/round`
用 `rt.zeros(shape)` 作零梯度（与 CPU 路径一致）；`requires_grad=False` / no_grad 不建图。
`erf/erfc/sigmoid/leaky_relu/gelu_exact` 与 `_unary_op` 系列（log1p/expm1/log2/log10/rsqrt/square/
sign/trunc/round/sinh/cosh）都走这条路；**CPU numpy 路径保留为参考 fallback**。
`isclose/allclose` 仍 CPU-only（明确 NotImplementedError）；`Tensor.sigmoid` 等 path 不变。

## 2. V100 实测（vs torch 2.6.0+cu124）

- 固定 8 点边界值（含 0、负值、±2）16 个 op 前向/反向：最大误差 **≤2.4e-7**（多数 0.0）。
- 随机数据：(37,)、(4,5)、(2,3,4) 三种形状 × 16 op，随机 g 反向：**BAD count 0**；
  ferr/gerr ≤ 1e-6（多数 **0.0 逐位一致**）。
- `x.gelu()` 默认精确版（CUDA）：fwd err 0.0、grad 0.0；`T.functional.gelu` 同；`leaky_relu slope=0.2` 0.0/0.0；
  chain `erf(x)*sigmoid(x)+gelu(x)` fwd 0.0 / grad 1.8e-7；`no_grad` 下 `requires_grad=False` 且 fwd 正确。
- 两处自审发现并在 V100 上验证修正：
  1. `leaky_relu` 在 x=0 的分支：初版 `>=0` 给 g，torch 给 slope·g → 改 `>0`，V100 grad 误差 0.0；
  2. `sign/trunc/round` 无 `_bwd` → `_unary_op` 对这三个传 `bwd=None` 走零梯度。
- V100 上跑 pytest（PYTHONPATH=D:\orv_r108\python）：
  `tests/test_elementwise_math_cuda.py`（17）+ `tests/test_elementwise_math_batch6.py`（11）→ **28 passed**。
- 本机 CPU：`test_elementwise_math_batch6.py` 等 11 套件合跑 **157 passed, 19 skipped**（CUDA 用例 skip）；
  全量见 §4。

## 3. T.help 词条（用户提醒「善用 T.help」）

`T.help` / `T.help.check()` 里新 op 原本 `documented=False`（引擎条目 780，原覆盖 25 → 3.2%）。
按其 `wiki/README_词条规范.txt` 新增 3 条词条：`op:erf`（erf/erfc 族 + 与精确 GELU 关系 + CUDA 实现）、
`op:gelu`（R105 起默认精确 erf 版、tanh 需显式、fp32 ulp 说明）、`api:gelu_exact`（顶层别名缘由）。
`T.help.refresh(); T.help.check()` → **ok=True，28/780 条（3.6%）**，无解析错误/未知 ID/死链。
词条按仓库约定写在**根 `wiki/`**（作者唯一入口），再跑 `scripts/sync_wiki_package.py` 同步进
`python/tgai_go/wiki/`（「已同步 30 个文件（新增 3）」），`test_help_wiki_packaged.py` 的
「两边一致 / `--check`」断言通过。
`tests/test_help_wiki.py` **33 passed**（其中一条把「未写词条的真实 ID」例子从 `op:gelu` 换成仍
未写词条的 `op:tanh`——因为 `op:gelu` 现在已 documented；该测试文件在 tests/ 下未入库）。
`T.help` 还会自动把新 CUDA 内核识别为 `kernel:ewise_erf` / `kernel:ewise_gelu_exact` … 等条目
（`documented=False`，待写）。

**R108b（同轮补，按 skill「先自省」：新内核/新算子要能在 `T.help` 里查到、带说明）**：
1. `apilist._EN/_CN` 给 29 个 R108 内核补了中英双语说明 → `T.help(tag="内核", s="ewise_erf")`
   现在显示「逐元素 erf(x)（CUDA erff）。/ Elementwise erf(x) via CUDA erff.」+ 参数签名。
2. `_elem_method` 原来没把原函数 `__doc__` 带给 Tensor 方法 → `T.help(tag="算子")` 对 R105/R106/R107
   的新方法显示空说明；R108b 补 `meth.__doc__ = fn.__doc__` → `T.help(tag="算子", s="gt")` /
   `T.help(tag="算子", s="median")` 都能显示说明。
3. 自审数错：实际 **29 个 kernel**（13 对 fwd/bwd + sign/trunc/round 3 个单向），不是 30；
   CHANGELOG / ROADMAP / OP_PARITY_MATRIX / 本文档已改正。
4. `tests/test_help_*.py` 7 个文件 **91 passed**；`T.help.check()` 仍 ok=True。
注意：`functional`/`Tensor` 的 `gelu_exact` 未挂（避免与 contrib/示例插件同名冲突，见 R105），
词条 `api:gelu_exact` 即顶层 `T.gelu_exact`。

## 4. 回归

- 本机相关套件（batch6/batch7/batch8/einsum/numeric/contrib/op_plugins/api/nn_ops/reductions...）
  **157 passed, 19 skipped**。
- 全量（本机，含 R108b）：**1659 passed, 89 skipped, 23 failed** —— 23 个为同一批 pre-existing；较 R106 的 1646
  增加 9（R107 batch8）+ 4（R108b `tests/test_help_ops_r108.py`）；skipped 72→89（+17 = `test_elementwise_math_cuda.py` 在本机无 CUDA 自动 skip）。
  新增 wiki 词条曾让 `test_help_wiki_packaged` 2 项红（根 wiki 与包内副本不一致），把词条放到根 `wiki/` 并
  `sync_wiki_package.py` 后恢复（37 passed）；`tests/test_help_*.py` 7 文件 **91 passed**。
- V100：见 §2 的 28 passed。

## 5. 边界

- **仅这 16 个 op 有 CUDA 内核**；`isclose/allclose` 仍 CPU-only；R106 shape 原语、R107 统计原语
  目前仍 CPU host（下一步按「CUDA 优先」策略补）。
- 内核为 1 元素/线程（未 float4 向量化）；未测大张量带宽。
- 未接 `contrib` / 旧 `amp` autocast 的策略表（`autocast_dtype_for` 的 FP32_OPS 只列了 exp/log/sqrt... 未含新 op）。
- V100 上 ORV 与 torch 逐位一致是「同一 CUDA 数学库函数」的合理结果，不代表所有形状/极值都逐位。
- 本机无 CUDA：本机 `test_elementwise_math_cuda.py` 自动 skip（19 skipped 中 17 个来自它）。
