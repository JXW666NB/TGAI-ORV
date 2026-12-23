# R107 — M2 batch 8：比较 / 逻辑 / 顺序统计 / NaN-aware 归约 / `*_like` 构造器（24 个，对拍 torch）

> 环境：本机 CPU，torch 2.13.0+cpu 作 oracle。新增 `python/tgai_go/train/stats_ops.py`。
> 状态：**CPU host 实现**（按用户「CUDA 优先」新指示，这批尚未 CUDA 化；见边界）。

## 1. 新增 op（`T.<op>` / `T.functional.<op>` / `x.<op>()`；`masked_fill` 仅 functional/顶层）

| 类 | op | 说明 |
|---|---|---|
| 比较 | `gt, ge, lt, le, eq, ne` | 返回 **bool Tensor**（`x > 0` 这种运算符写法仍返回 numpy ndarray——不动它）；支持标量 other |
| 逻辑 | `logical_and, logical_or, logical_xor, logical_not` | bool Tensor |
| 归约布尔 | `any, all` | `dim=None` → Python bool；指定 dim → bool Tensor |
| NaN-aware | `nansum, nanmean`（dim/keepdim） | NaN 当 0 / 忽略；**可微**：nansum 非 NaN 处 grad=1；nanmean 均分 1/cnt，全 NaN 切片 grad 0 |
| 顺序统计 | `kthvalue(x, k, dim=-1, keepdim=False)` → (values, indices)；`median`（dim=None→Tensor；dim→(values, indices)）；`nanmedian`（dim=None）；`quantile / nanquantile`（线性插值） | k 1-based；even 中位数取 lower-middle（同 torch）；kthvalue 可微（梯度落到第 k 个元素位置）；quantile 无梯度（torch 支持但此处前向） |
| 其他 | `masked_fill(input, mask, value)`（functional 版；Tensor 方法原有不动）、`equal`（Python bool）、`zeros_like / ones_like / full_like / empty_like` | masked_fill 可微（mask 位置 grad 0）；empty_like 返回全 0 占位 |

## 2. 对拍（`tests/test_stats_ops_batch8.py` **9 passed**）

- 比较：6 种比较 × 张量/标量、含 NaN 元素，dtype==bool 且逐位同 torch。
- 逻辑：logical_* 逐位；`any/all` 的 dim/keepdim 与 torch 一致（`dim=None` 返回 bool）；全非零 → True。
- nansum/nanmean：前向同 torch；**随机 g 反向**：nansum grad=[1,0,1,1]、nanmean grad=[1/3,0,1/3,1/3]；
  dim 形式 + 全 NaN 切片（nanmean→nan、nansum→0）。
- kthvalue：k=1/2/3/6 与 torch 同（values/indices）；dim=1/keepdim；**梯度**落第 k 位置（row0 idx2、row1 idx2）；
  k=0/7 → IndexError。
- median：全张量（even→lower middle，同 torch）；dim=1 → (values, indices) 一致；梯度只落中位位置。
- nanmedian/nanquantile：忽略 NaN 后同 torch。
- quantile：q∈{0,.25,.5,.75,1}、1-D q 向量、dim=1；q 越界 RuntimeError；nanquantile 同。
- masked_fill（functional）：值同 torch，梯度 mask 外通过；equal（含形状不同）；zeros/ones/full/empty_like。
- 方法存在性：`Tensor.*` / `functional.*` 24 个逐一可调用。

## 3. 自审修掉的 bug

1. **`T.any` / `T.all` 覆盖了模块级 builtin `any/all`** → `tgai_go/train/__init__.py` 里 `any(gen)`（如 `cat`）
   全部走到张量算子 Explode（`T.cat` 直接炸）。修：`any(input=None,...)` / `all(...)` 在输入**不是 Tensor** 时
   回退 `builtins.any/all`；Tensor 参数时走 torch 语义。（这是导出名撞 builtin 的教训，与 R105 的 `round` 不同：
   已有 `T.min/T.max/T.abs` 早已被 ORV 覆盖并注释提示。）
2. `kthvalue` 1-D 输入返回 shape (1,) 而非 0-d（`np.ascontiguousarray` 对 0-d 会升 (1,)）→ 保留 0-d，同 torch。
3. `kthvalue` 内部 `idx` from `np.take(order,k,axis)` 少一维 → `expand_dims` 后 `take_along_axis`/`put_along_axis` 修正。
4. 测试最初对 `kthvalue(..., dim=1)` 梯度的期望写错（row1 [1,5,4] 第2小是 4@idx2）→ 按 torch 输出修正。
5. `nansum` 梯度初版用了 mean 的 `g/cnt` → 改为 sum 的 `g`（mask 外 0）。
6. 新 core 名（`gt/ge/logical_*/any/all/nanmean/...`）注册进 `ops_plugin._REGISTRY` 让 `contrib.autoload()` 去重。

## 4. 回归

- 相关套件（batch8/batch7/batch6/contrib/op_plugins/api/nn_ops/einsum/numeric）合跑 **123 passed**（修 `any/all` 后）。
- 全量（本机，与 R108 同 commit）：**1655 passed, 89 skipped, 23 failed**（23 为同一批 pre-existing；
  较 R106 的 1646 +9 = 本轮 batch8 的 9 个测试；skipped +17 是 R108 的 CUDA 用例本机 skip）。

## 5. 边界

- **R110 已把 `nansum/nanmean`（dim/keepdim）、`*_like`、`equal` 接上 CUDA**（见
  `ROUND110_CUDA_STATS_NAN_REDUCE_20261223.md`）；其余仍 CPU-only。
- 仍 CPU-only（CUDA 张量 → NotImplementedError）：`gt/ge/lt/le/eq/ne`、`logical_*`、`any/all`、
  `kthvalue/median/nanmedian/quantile/nanquantile`、`masked_fill`；
  `quantile/nanquantile` 无梯度；`nanmedian(dim=...)` 未实现（明确报错）；`kthvalue` 非 last dim 用 argsort 稳定排序，
  并列时取第一个（torch 也如此）；`empty_like` 返回 zeros 占位（不保证未初始化内存语义）；
  `masked_fill` 的 `value` 仅标量。
