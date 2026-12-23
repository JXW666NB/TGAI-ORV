# R104 — M2：通用 einsum（省略号 / 重复下标 / 任意操作数 / 广播 / autograd），统一两套旧实现

> 环境：本机 CPU，torch 2.13.0+cpu 作 oracle。
> 背景：ORV 之前**有两套行为不一致的 einsum**：
> * `T.einsum`（`__init__.py`）：不支持省略号、不支持重复下标（明确报错）、支持缺 label 的 VJP；
> * `nn_ops.einsum`（`tests/test_einsum.py` 测的那套）：只支持 **1~2 个操作数**、无重复下标。
> 现代注意力/张量代码里 `'...ij,...jk->...ik'` 之类到处是，所以本轮**统一并扩展**为通用 einsum。

## 1. 改动

`nn_ops.py` 的 einsum 重写为通用实现；`__init__.py` 的 `einsum` 改为委托 `nn_ops.einsum`
（删掉旧 `_split_einsum` / `_einsum_vjp`；`T.einsum` 与 `nn_ops.einsum` 现在是同一实现）。

实现：
1. **省略号展开**：`...` → 从字母表里取未用的字母（每个 term 的 ellipsis rank = ndim − 显式字母数；
   对齐到最大 rank 的**后缀**；隐式输出时 `...` 排最前 + 只出现一次的字母按字典序）。
2. **重复下标（对角）**：每个操作数先 `np.einsum('t2->uniq', arr)` 压缩（保序去重），
   如 `ii->i`、`iji->j`、`...ii->...i`。
3. **size-1 广播**：numpy einsum 不自动广播显式 label → 按全局 size（max，允许 1）逐操作数
   `np.broadcast_to`。
4. **前向**：`np.einsum(','.join(uniq_terms) + '->' + rhs, *arrays)`。
5. **反向（通用 VJP，逐操作数）**：
   `dL/dD_i = einsum(rhs(g) + 其它操作数 -> uniq_i)`；缺 label（只在该操作数出现、被求和掉的）
   补一个全 1 张量；广播过的 size-1 维把梯度 `sum(keepdims)` 回去；被对角压缩的按坐标
   scatter 回原形状。0-d 输出（`'i,i->'`）保持 0-d（与 torch 一致；`np.ascontiguousarray`
   对标量会把 shape 变 (1,)，已避开）。

## 2. 对拍结果（torch 2.13 CPU；`tests/test_einsum.py` **34 passed**）

28 组 equation（前向 + 全操作数梯度，`sum().backward()`）与 torch 完全一致：

- 常规：`ij,jk->ik`、`bij,bjk->bik`、`bhid,bhjd->bhij`、`i,i->`、`ij->ji`、`ij->`
- **省略号**：`...ij,...jk->...ik`（含 ellipsis 广播 `(3,4,5) × (2,3,5,6)`）、`...ii->...i`、
  `...ii->...`、`...ij->...ji`、`...->`、`...i,i->...`
- **重复下标**：`ii->i`、`ii->`、`iji->j`、`ijj->i`
- **3 操作数**：`ij,jk,kl->il`、`ij,jk,ki->`、`i,j,k->ijk`、`ab,bc,cd->ad`
- 隐式输出：`ij,jk`、`...ij,...jk`、`i,i`
- size-1 广播：`bij,bjk->bik` where b=1（两种位置）、`...ij,...ik->...jk`（1 vs 2 广播）

误差：前向 max rel ≤ 2.2e-7（多数 0.0）、梯度 ≤ 2e-7（多数 0.0）；shape 严格相等（含 0-d）。

错误路径：操作数个数不匹配 / 下标字母数≠ndim / 输出重复字母 / 输出字母不在输入 → ValueError。

其他：`test_hetero_rope.py`、`test_qk_clip.py`、`test_v3_attnres.py`（提到 einsum 的测试）10 passed。

## 3. 边界

- **CPU host（numpy）参考**；CUDA einsum 仍 NotImplementedError（明确报错）。
- 每个操作数先做 broadcast 拷贝（内存 O(广播后大小)），不是最优路径；未接 `einsum` 路径优化/收缩顺序。
- 只支持浮点（float32）；不支持 int/bool einsum。
- 省略号展开用 `A-Za-z` 52 字母；同一 equation 里标号较多时可能字母不够（明确报错）。
- 这次改掉了两条旧测试断言（「重复下标应报错」「>2 操作数应报错」）——它们描述的是旧限制，
  现在这两个形式是**支持**的并已加上 torch 对拍。
