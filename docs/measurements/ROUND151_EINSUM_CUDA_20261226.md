# R151 — `T.einsum` CUDA（host numpy 值 + CUDA Tensor；GpuBuf 梯度 → numpy VJP → h2d）

> 之前 `T.einsum` 遇到任何 CUDA 操作数直接 `NotImplementedError("CUDA einsum 尚未实现")`。
> 本轮走 host-fallback：值与 VJP 用现成的 numpy 通用 einsum（支持省略号/重复下标/广播/多操作数），
> 输出装 CUDA Tensor，反向把 GpuBuf 梯度 `to_numpy()` 喂同一个 VJP，再 h2d 回 `_acc`。

## 实现（`nn_ops.py`）

- 新增 `_einsum_host_array(o)`：Tensor → numpy float32（CUDA → `o.to_numpy()`）；
  `_einsum_normalize` 里原来 `np.asarray(o.data ...)` 改用它（CUDA Tensor 没有 `.data` numpy）。
- `einsum()`：去掉 CUDA 的 NotImplementedError；`is_cuda` 时：
  - 前向：同一 `np.einsum` 得 `out_data` → `Tensor._from_gpu(rt.h2d(out_data), requires_grad=need, _parents=tuple(ops))`
    （0-d 输出 h2d 0-d：R139 已修）
  - 反向：`gg = np.asarray(g.to_numpy(), np.float32)` → 对每个 requires_grad 操作数 `_einsum_vjp_general(...)`
    → `rt.h2d(np.ascontiguousarray(gi.astype(np.float32)))` → `_acc`
  - CPU 分支原样保留。
- 浮点检查：CPU 分支照旧；CUDA 分支不查 dtype（假定 float32；文档注明）。

## V100 验证（`tests/test_einsum_cuda_r151.py`，28 个 parametrize case = 与 CPU test_einsum.py 同一份 CASES）

每个 case：CUDA 操作数 requires_grad → `T.einsum(sub, *ops)` → 随机 g 加权 `.sum().backward()`；
**值 + 每个操作数的梯度**都对拍 `torch.einsum`（CUDA，torch 2.6）。

**V100：62 passed**（28 CUDA einsum + 34 CPU einsum）。覆盖：`ij,jk->ik`、`bhid,bhjd->bhij`（attention）、
`...ij,...jk->...ik`（含 ellipsis 广播）、`...ii->...i`（对角）、`ii->i`/`ii->`/`iji->j`/`ijj->i`、
3 操作数、隐式输出、0-d 输出、size-1 广播、`i,j,k->ijk` 等。

### 首跑失败（测试自身的 bug，不是引擎）

28 个 case 全在 `r.grad.cpu()` 报 `NoneType`：参考端写成
`torch.from_numpy(a.copy()).requires_grad_(True).cuda()` → `.cuda()` 产生 **非叶子**（grad 为 None）；
值断言已全过。改 `torch.from_numpy(a.copy()).cuda().requires_grad_(True)`（R151b）→ 62 passed。

## 边界

- **host numpy**（D2H/H2D）：值/VJP 都在 CPU numpy 算；大张量有往返开销，不是 GPU kernel。
- CUDA 分支不检查 dtype（假定 float32；CPU 分支仍检查 float）。
- autograd 走通用 VJP（与 CPU 同一套），支持省略号/重复下标/size-1 广播/多操作数；0-d 输出也覆盖。
- 无性能测量（host−fallback，预期不如手写 matmul 路径）。
