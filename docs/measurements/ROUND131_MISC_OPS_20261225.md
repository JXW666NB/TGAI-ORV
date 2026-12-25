# R131 — 杂项通用算子补充（`misc_ops.py`：`cummax/cummin/trace/argwhere/clip/signbit/tri*_indices/block_diag/trapezoid/lgamma/digamma/erfinv/sinc/i0/histc/bucketize`）

> 续 op parity 补齐：审计常见 torch 函数，ORV 缺上述 17 个（其中 `clip` 是 `clamp` 的别名、`cummax/cummin` 返回 values+indices、
> `lgamma/digamma/erfinv` 是分布计算常用特殊函数）。**ORV 依赖只有 numpy** → 特殊函数纯 numpy 实现（不引入 scipy）。
> torch 2.13 CPU oracle 对拍。

## 1. 新增 `misc_ops.py`（导出 T / T.functional / Tensor；tri*_indices/block_diag 只在 T/functional）

| API | 语义（torch 对齐） |
|---|---|
| `cummax(input, dim)` / `cummin(input, dim)` | 返回 `_CumResult(.values, .indices)`（可解包 v,i）；indices int64；**并列时取最新 index**（torch 实测 `[2,2,1]` cummax → idx [0,1,1]，初版用严格 > 给 [0,0,0] 错→改 ≥） |
| `trace(input)` | 2-D 对角和；非 2-D→RuntimeError |
| `argwhere(input)` | 非零坐标 [N, ndim] int64；全零 → (0, ndim) |
| `clip(input, min=None, max=None)` | = clamp（Tensor.clip = Tensor.clamp） |
| `signbit(input)` | bool Tensor；-0.0 → True |
| `triu_indices(row, col, offset=0)` / `tril_indices` | [2, N] int64 行优先同 torch（offset 支持） |
| `block_diag(*tensors)` | 块对角矩阵（0-D/1-D 按 torch 视作 1×1 / 1×N） |
| `trapezoid(y, x=None, dx=1.0, dim=-1)` | 沿 dim 梯形积分；x 给定时用 diff(x)；2-D 沿 dim 归约后**剩余维度保持原顺序**（修了 moveaxis bug） |
| `lgamma(input)` | math.lgamma 向量化（极点 → inf） |
| `digamma(input)` | 递推到 x≥8 + 渐近级数 + 反射公式（Ipsen）；对拍 torch ~2e-7（float32 舍入内） |
| `erfinv(input)` | Winitzki 初值 + Newton 8 步（math.erf）；±1 → ±inf；对拍 torch |
| `sinc(input)` | sin(πx)/(πx)= np.sinc；x=0 → 1 |
| `i0(input)` | np.i0（第一类修正贝塞尔 I₀） |
| `histc(input, bins=100, min=0, max=0)` | torch.histc 语义（min==max → 数据范围；值==max 归最后一桶；越界丢弃） |
| `bucketize(input, boundaries, right=False)` | 委托 searchsorted（right 语义同 torch） |

## 2. 验证（`tests/test_misc_ops_r131.py` **6 passed**；torch 2.13）

- cummax/cummin dim=0/1/-1 的 values+indices 对拍；并列 index = 最新（同 torch）；可解包；indices int64
- trace 5.0；非 2-D RuntimeError；argwhere 值 + 空输入 (0,2)；clip min/max/单边/Tensor.clip；signbit（含 -0.0→True）
- triu/tril_indices offset 0/1/-1 对拍；block_diag 对拍；trapezoid dx / x / 2-D dim=1 对拍
- lgamma/digamma（1,2,3.5,10）、erfinv（0,±0.5,0.9 → 含 ±1→∞）、sinc、i0 对拍（rtol 1e-5）
- histc（2/4/5 桶，含 max 归末桶）对拍；bucketize right=False/True 对拍
- 导出名：17 个 T.* / functional.*；14 个 Tensor 方法
- 全量：**1768 passed, 114 skipped, 23 failed**（23 = 同一批 pre-existing；较 R130 的 1762 +6 = 新测试）。

## 3. 自审抓到并修的 bug

1. `signbit` 里有误写的 `from . import bool` → ImportError → 删除。
2. cummax/cummin **并列取 index**：初版 `v > cur` 得 [0,0,0]，torch 是 [0,1,1]（最新）→ 改 `>=` / `<=`。
3. 2-D `trapezoid(dim=1)` 的 `np.moveaxis(res, 0, d)` 越界（归约后 1-D 无需再移轴）→ 删除该行（归约后剩余维保持原序）。
4. 测试里 `abs(...) - 5.0 < 1e-6 == ...` 链式比较笔误 → 拆成两个断言。

## 4. 边界

- 纯 numpy 计算（float64 内算 → float32 输出）；**全部不可微**（requires_grad=False）：cummax/cummin 的 values、trace、
  lgamma/digamma/erfinv/sinc/i0/histc 等。torch 的部分算子（cummax values、trace、lgamma…）是 autograd 支持的 → 不声称对齐。
- 特殊函数精度：lgamma=math.lgamma（双精度）；digamma 自带级数 ~1e-7 相对 float32；erfinv Newton（近似域内 ~1e-12）。
- `histc` 用 numpy compute；`bucketize` 依赖 ORV `searchsorted`（已存在）。
- 未做 `torch.histogram` / `unique_consecutive` / `unique_dim` / `i0e` 等。
