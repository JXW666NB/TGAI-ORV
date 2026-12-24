# R123 — Tensor 就地/克隆 + 梯度模式 API（`clone/requires_grad_/zero_/fill_/copy_/swapaxes/swapdims/split/chunk`，`T.is_grad_enabled/enable_grad/set_grad_enabled`）

> 续 R122 基础 Tensor API 补齐：审计发现 `clone()`、`requires_grad_()`、就地 `zero_/fill_/copy_`、`swapaxes/swapdims`、
> `Tensor.split/chunk`（只有顶层 `T.split/T.chunk`）都缺；`T.is_grad_enabled()` / `T.enable_grad` / `T.set_grad_enabled()`
> 也不存在（只有 `T.no_grad`）。torch 2.13 CPU oracle 对拍。

## 1. 新增（`__init__.py` 末尾 R123 块）

| API | 行为 |
|---|---|
| `x.clone()` | 独立副本（改副本不影响原张量）；保留 `requires_grad` 与计算图 → `(x.clone()*2).sum().backward()` 梯度=2 ✓；CUDA 走 `rt.clone` |
| `x.requires_grad_(flag=True)` | 就地设 `requires_grad`，返回 self（torch）；非浮点 dtype（int/bool）→ RuntimeError（同 torch） |
| `x.zero_()` / `x.fill_(v)` / `x.copy_(src)` | 就地写；返回 self。`copy_` 形状不一致 → RuntimeError。**CUDA 张量明确抛 NotImplementedError**（不静默） |
| `x.swapaxes(d0, d1)` / `x.swapdims(d0, d1)` | 交换两维（= transpose） |
| `x.split(size_or_sections, dim=0)` / `x.chunk(chunks, dim=0)` | 复用顶层 `T.split/T.chunk`（签名与 torch 一致） |
| `T.is_grad_enabled()` | 当前梯度模式（`no_grad` 内 False） |
| `T.enable_grad` | 上下文：作用域内临时开启梯度（可嵌套，退出恢复） |
| `T.set_grad_enabled(mode)` | 上下文：设置梯度模式并在退出时恢复（可嵌套） |

## 2. 验证（`tests/test_tensor_inplace_api_r123.py` **6 passed, 1 skipped**；torch 2.13）

- clone：独立（改副本原张量不变）、requires_grad 保留、梯度连通（=2.0）；非 grad 张量 clone 后 requires_grad False
- requires_grad_：True/False 就地设置返回 self；int 张量抛 RuntimeError
- zero_/fill_/copy_ 返回 self、就地修改；copy_ 形状不匹配抛 RuntimeError；与 torch zero_/fill_ 一致
- swapaxes/swapdims：3-D (2,3,4)→(4,3,2) 与 torch 一致、值 = np.swapaxes
- Tensor.split/chunk：shape 与 torch 一致（含 dim=1 split）
- grad-mode：`is_grad_enabled` 在 no_grad / enable_grad / set_grad_enabled(False/True) 及嵌套下与 torch 一致
- CUDA 就地写 guard：本机无 GPU → skip（V100 未跑）
- 全量：**1717 passed, 114 skipped, 23 failed**（23 = 同一批 pre-existing；较 R122 的 1711 +6 = 新测试，skipped +1 = CUDA guard 用例）。

## 3. 边界

- 就地写（zero_/fill_/copy_）只支持 CPU 张量（CUDA 抛 NotImplementedError）；无 autograd 版本追踪（PyT 的 in-place autograd 版本检查未实现——ORV autograd 是闭包式，无 version counter）。
- `clone()` 的 CUDA 路径走 `rt.clone` 未在本机验证。
- `x.split/chunk` 返回 tuple/list 同 ORV 顶层返回类型（torch 返回 tuple）。
- 未做：`add_/sub_/mul_/div_` 等就地算术（需要 in-place autograd 语义，风险更高，留待后续）。
