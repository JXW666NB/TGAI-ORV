# R111 — CUDA bool dtype + 比较/逻辑/any/all/masked_fill CUDA 化（R107 第二批）+ masked_fill CUDA 组合修复

> 承接 R108→R109→R110 的「CUDA 优先」：R107 剩余算子长期卡在「CUDA 没有 bool dtype」。
> 本轮给 ORV 的 CUDA 张量加可选 dtype 跟踪，解锁比较/逻辑/布尔归约/masked_fill 的 CUDA 路径。
> 环境：V100-PCIE-32GB（192.168.0.99，torch 2.6.0+cu124）；ORV 在 `D:\orv_r108\python`。

## 1. CUDA bool dtype（最小改动）

- `Tensor.__slots__` 加 `_dtype`；`_from_gpu(..., dtype=None)` 新增可选 `dtype`（None ⇒ float32）；
- `dtype` 属性：CUDA 张量（`data is None`）若 `_dtype` 非 None 返回它（`_wrap_dtype(np.dtype("bool"))` → `torch.bool`）；
- `to_numpy()`：CUDA 张量 d2h 后按 `_dtype` 转换（bool → numpy bool）。
- 影响面：只有显式传 `dtype=` 的新路径（比较/逻辑/any/all）会设置 `_dtype`；其余 CUDA 张量 `_dtype=None`，行为不变；
  CPU 张量不受影响。

## 2. 新内核（`cuda.py` `_R111_CMP_KERNELS`，挂进 `_device_source()`）+ rt 方法

| 内核 | 语义 |
|---|---|
| `ewise_cmp_tt(a, b, c, n, op)` | 张量-张量比较（op 0 gt,1 ge,2 lt,3 le,4 eq,5 ne），输出 **float 0/1 缓冲** |
| `ewise_cmp_ts(a, b_scalar, c, n, op)` | 张量-标量比较 |
| `ewise_logical_tt(a, b, c, n, op)` | and/or/xor（非零为真） |
| `ewise_logical_not(a, c, n)` | 非零→0，否则 1 |

bool 语义在 host 侧包装：`stats_ops._bool_cuda_tensor(buf) = Tensor._from_gpu(buf, dtype=torch.bool)`。

## 3. `stats_ops.py` CUDA 路径

- `gt/ge/lt/le/eq/ne`：CUDA 输入 → `rt.cmp_tt`（同形）/ `rt.cmp_ts`（标量 other）/ `+zeros` 广播 `rt.cmp_tt`
  （张量-张量不同形）；另一侧是 CUDA 时用翻转 opcode（`gt(a_cpu, b_cuda)` → `lt(b, a)`）；混用 CPU/CUDA 明确报错。
- `logical_and/or/xor`：两个 CUDA → `rt.logical_tt`（可广播）；标量另外侧 → 提升为 CUDA 同形 `T.full`；混用报错。
- `logical_not`：`rt.logical_not`。
- `any/all`：`dim=None` → Python bool（d2h 一次）；`dim` 指定 → bool CUDA Tensor：
  `any = (x!=0).sum(axis=d, keepdim) > 0`；`all = (x!=0).sum(axis=d, keepdim) == n_along`（`rt.cmp_ts` 比较，`_bool_cuda_tensor`）。
- `functional.masked_fill`：CUDA 输入 → 组合 `t*(1-m)+m*v`（mask 可为 bool CUDA Tensor（如 `T.gt(a,0)`）、CPU Tensor 或 numpy）。

## 4. V100 实测（vs torch.cuda 2.6.0+cu124）

- 6 种比较（含 NaN 元素，张量-张量 + 标量 other）：`dtype == torch.bool`、`device == cuda`、`to_numpy().dtype == bool`，
  逐位等于 torch；**广播**（(2,3) vs (3,)）→ 同 torch。
- `logical_and/or/xor/not`（含标量 other）：bool CUDA Tensor，逐位同 torch。
- `any/all`：`dim=1`、`dim=0 keepdim=True` 的 bool 张量与 torch 一致；全 0 → any False/all False；含 NaN → any True；
  零长度维 `all(dim=1)` → True（同 torch）。`any(x)`/`all(x)`（无 dim）→ Python bool。
- `masked_fill`（bool CUDA mask）+ 随机 g 反向：值与梯度均同 torch；CPU numpy mask 也接受。
- **V100 pytest**：`tests/test_stats_ops_cuda.py`(8) + `test_stats_ops_batch8.py`(10) → **18 passed**。

## 5. 自审发现并修的 bug

1. `Tensor` 有 `__slots__` → 新增 `_dtype` 必须加入 slots（V100 首次运行 `AttributeError`，已修）。
2. **`Tensor.masked_fill` 既有 CUDA 分支本身就坏**：`1.0 - mt` 走 `__rsub__` → `_as_tensor(1.0) + (-mt)` →
   `_add_cuda` 要求两个都是 CUDA tensor → 报「add 不能混用 CPU 和 CUDA」。改成 `ones + mt*(-1)`（全 CUDA 同形）。
   `functional.masked_fill` 用同一写法。
3. `torch.logical_and(t, True)` 不接受 bool（torch 要 Tensor）→ 测试 oracle 改用 `t.bool()`。
4. V100 子进程 pytest 捕获：`PYTHONIOENCODING=utf-8` + `errors="replace"`（原先 cp936 解码失败）。

## 6. 回归与文档

- 本机相关子集 87 passed / 30 skipped。
- 本机全量（重跑确认）：**1663 passed, 102 skipped, 23 failed** —— 23 个为同一批 pre-existing；较 R110（1662/98）：
  passed +1（`test_help_ops_r111.py`；`test_stats_ops_cuda.py` 新增 4 个本机 skip → skipped +4），无新增失败。
  （首次全量跑曾报 24 failed，重跑未复现，非本改动相关的不稳定。）
- `apilist` 4 个内核中英说明；`tests/test_help_ops_r111.py` 守卫。
- CHANGELOG / ROADMAP / OP_PARITY_MATRIX 加 R111 行；R107 / R110 文档边界更新。

## 7. 边界

- 仍 **CPU-only**（R107 剩余）：`kthvalue / median / nanmedian / quantile / nanquantile`（需排序统计）。
- CUDA `any/all(dim)` 是组合实现（cmp + sum + cmp）；`any/all()` 无 dim 走一次 d2h（同步）。
- 只支持 float32 输入（bool 只在输出/mask 上出现）；`masked_fill` value 仅标量。
- 全部 4 个内核 1 元素/线程未向量化。
