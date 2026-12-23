# R106 — M2 batch 7：shape / view / stack / diagonal / mesh 原语（19 个，对拍 torch）

> 环境：本机 CPU，torch 2.13.0+cpu 作 oracle。新增 `python/tgai_go/train/shape_view.py`。
> 背景：ORV 之前 Tensor 只有 `reshape/view/permute/transpose/split/chunk/…`，没有 `squeeze/unsqueeze/
> flatten/tile/repeat/movedim/expand/unbind/diag/diag_embed/diagflat/meshgrid/vstack/hstack/column_stack/ravel/rot90/fliplr/flipud`
> 这些 PyTorch 常用形状视图/堆叠/对角原语（其中部分只在可选 `contrib` 插件里有）。

## 1. 新增 op（`T.<op>` / `T.functional.<op>` / `x.<op>()` 三处可用；CPU host）

| op | torch | 实现要点 |
|---|---|---|
| `squeeze(x, dim=None)` | `torch.squeeze` | 去 size-1 维（dim 指定或序列；非 1 维不删）→ `reshape`（自动可微） |
| `unsqueeze(x, dim)` | `torch.unsqueeze` | 插入 size-1 维（支持 0-d、负 dim `[-nd-1, nd]`） |
| `flatten(x, start_dim=0, end_dim=-1)` / `ravel(x)` | 同名 | 合并连续维 → `reshape` |
| `tile(x, dims)` | `torch.tile` | **块重复布局**：`x.reshape([1,s0,1,s1,…]) + zeros([r0,s0,r1,s1,…]) → reshape([r0*s0, r1*s1,…])`（broadcast 带 autograd） |
| `repeat(x, *repeats)` | `torch.repeat` | 同布局；repeats 长度 < ndim 时 **报错**（torch 同样报错，提示改用 tile） |
| `movedim(x, src, dst)` | `torch.movedim` | 剩余维原序保留 + moving 维按 dst 升序插回 → `permute` |
| `expand(x, *sizes)` | `torch.expand` | 只有 size 1 的维可扩展、`-1` 保持、前导新维可加；`xr + zeros(target)` 广播（自动可微） |
| `unbind(x, dim=0)` | `torch.unbind` | 沿 dim 索引切片 → tuple[Tensor]（自动可微，梯度正确聚合） |
| `diag(x, diagonal=0)` | `torch.diag` | 1-D→对角矩阵 / 2-D→取对角（offset 支持负）；自定义 backward（两方向对偶） |
| `diag_embed(x, offset=0)` | `torch.diag_embed` | 前导维保留 + 最后两维对角嵌入（正负 offset）；自定义 backward（对角 gather） |
| `diagflat(x, offset=0)` | `torch.diagflat` | flatten 后 diag |
| `meshgrid(*tensors, indexing="ij"\|"xy")` | `torch.meshgrid` | 1-D 坐标 → 网格 tuple；ij/xy 两模式；梯度经广播自动求和 |
| `vstack / hstack / column_stack` | `torch.vstack/hstack/column_stack` | 基于 `T.cat` 组合（1-D 升维/列向量规则）；自动可微 |
| `rot90(x, k=1, dims=(0,1))` | `torch.rot90` | `flip + permute` 组合（k mod 4，支持负 k）；自动可微 |
| `fliplr(x)` / `flipud(x)` | `torch.fliplr/flipud` | 分别翻转 **dim 1 / dim 0**（不是最后/倒数第二维——torch 实测 3-D 语义）；`T.flip` 自带 autograd |

## 2. 对拍（`tests/test_shape_view_batch7.py` **14 passed**）

- 每组前向 `allclose(rtol=1e-6/1e-5)` + **随机 g 反向**（不是全 1）对拍 torch 梯度。
- 覆盖：squeeze(dim)/unsqueeze(±dim)/flatten(range)/ravel；tile(1-D dims、3-D)、repeat(含 extra dim)、
  movedim(int、多 dim 元组、负 dim)、expand(-1、前导维)、unbind 梯度、diag(1-D/2-D、k=±)、diag_embed(±offset)、
  diagflat、meshgrid(ij/xy + 梯度)、vstack/hstack/column_stack 含 1-D 规则 + 梯度、rot90(k∈{0,1,2,3,-1}，2-D/3-D)、
  fliplr/flipud(2-D/3-D)。
- 错误路径：`repeat` repeats < ndim → RuntimeError；`expand` 非 1 维 → RuntimeError；`flipud` 1-D → RuntimeError。
- 方法存在性：15 个 Tensor 方法与 functional 函数；meshgrid/vstack/hstack/column_stack 为顶层函数。

## 3. 自审中发现并修掉的 bug

1. `movedim((0,1),(2,0))`：先 `pop(src)` 再按 `(dst, m)` 排序插入会把源顺序搞错 → 改为「保留剩余维原序 + moving 维按 dst 升序插回」。
2. `tile/repeat` 初版用 reshape 直接当重复（元素数不够报错）；改 broadcast 后又把布局弄成了元素广播 ——
   实测 torch tile 是**块重复**布局：resize 到 `[1,s0,1,s1,…]` 广播到 `[r0,s0,r1,s1,…]` 再 reshape 成 `[r0*s0, r1*s1,…]`。
3. `expand` 初版 `reshape` 不能放大 size-1 维（值不对/报错）→ 改用 `xr + zeros(target)` 广播（可微）。
4. `rot90` 调用了不存在的 `T.transpose` → 改用 `permute` 交换两轴。
5. `fliplr/flipud` 3-D 语义：我按"最后/倒数第二维"实现，但 torch 是 **dim 1 / dim 0** → 按 torch 实测修正。
6. `_norm_axis` 错误文案补「维度」二字（`test_contrib_ops::test_flip_dim_error_names_fix` 断言）。
7. 新 core 名（`squeeze/unsqueeze/flatten`）与 `contrib.autoload()` 撞名 → 同 R105 注册进 `ops_plugin._REGISTRY`
   （`source="core"`、`replaced_core=False`）并重置 `_CORE_NAMES`，contrib 跳过同名；回到 core 实现。

## 4. 回归

- 相关套件（contrib/op_plugins/api_completeness/nn_ops/batch6/einsum/batch7）合跑 **114 passed**。
- 全量：**1646 passed, 72 skipped, 23 failed** —— 23 个为同一批 pre-existing（缺 tools/tg_check.py、旧 CRLF 文档等），
  新增 14 个 batch7 测试全过（1632 → 1646），0 新增回归。

## 5. 边界（未做）

- ~~**CPU host only**~~ → **R109 已补 CUDA 路径**（19 个 op 全覆盖，V100 对拍 torch，见
  `ROUND109_CUDA_SHAPE_VIEW_20261223.md`：16 个用已有 CUDA 原语组合、diag 族 6 个新内核）。
- `expand` 用 `+ zeros` 广播会**物化**目标大小（不是真正 stride-0 视图）；`tile/repeat` 同样物化。显存/性能上非零拷贝。
- `rot90` 只接受 `dims=(0,1)` 这类两维，不做默认 dims 的长度检查之外的验证（torch 接受任意两个不同维）。
- `meshgrid` 只支持 1-D 输入（torch 支持任意形状广播）。
- `flatten` 对 0-d 输入返回 `(1,)`（同 torch）。
