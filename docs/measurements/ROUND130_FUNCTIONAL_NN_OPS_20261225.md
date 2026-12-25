# R130 — 函数式 nn 接口补充（`F.embedding` / `F.linear` / `F.dropout` / `F.gumbel_softmax`）

> 续 op parity 补齐：torch 的自定义模型代码常用 `F.embedding(x, W)` / `F.linear(x, W, b)` / `F.dropout` /
> `F.gumbel_softmax`；ORV 此前只有 `nn.Embedding / nn.Linear / nn.Dropout` **模块** —— 迁移代码要改写成模块才能跑。
> 本轮新增 `nn_functional_extra.py`（挂到 `T.*` 与 `T.functional.*`，`T.nn.functional is T.functional`）。

## 1. 新增

| API | 语义（torch 对齐） |
|---|---|
| `embedding(input, weight, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False)` | weight[idx]；**padding_idx 只把该行梯度置 0**（torch 实测：输出仍是 weight 行原值，不改输出）；越界→IndexError；float 索引→RuntimeError；`scale_grad_by_freq/sparse` 非默认→NotImplementedError；max_norm 正向按行缩放（torch 语义是 in-place 改 weight，本实现不改 weight 数据） |
| `linear(input, weight, bias=None)` | `x @ weight.T + bias`；1-D 输入支持（→[out]）；形状不符 RuntimeError；**autocast 生效**（`@` 已消费 `autocast_policy` → fp16 操作数舍入 + fp32 master；实测 fp16 vs fp32 差 >1e-5） |
| `dropout(input, p=0.5, training=True, inplace=False)` | training：keep=rand≥p，mask=keep/(1−p)；training=False 或 p=0 → 原样返回；p∉[0,1)→ValueError；inplace=True→NotImplementedError；梯度=同一 mask×1/(1−p) |
| `gumbel_softmax(logits, tau=1.0, hard=False, dim=-1)` | g=−log(−log(U+eps))；y=softmax((x+g)/tau)；hard：straight-through `one_hot(argmax(y)) + y − y.detach()`（梯度经 soft 分支）；tau≤0→RuntimeError；tau 小时 near one-hot |

## 2. 自审抓到并修的问题

1. **padding_idx 输出被错误置 0**（我最初按 nn.Embedding 的 "padding 行初始化 0" 想当然）：torch 实测 `F.embedding(w, padding_idx=0)`
   的**输出仍是 weight 行原值**，只把梯度置 0 → 改为显式 numpy 前向 + `np.add.at` scatter-add 反向并跳过 padding 行（grad=0，
   非 padding 行聚合正确：row0 出现两次 grad=2 ✓）。
2. **gumbel_softmax hard 分支手写 softmax-Jacobian 反向不完整** → 改 straight-through 组合 `y_hard + y − y.detach()`，梯度
   经 ORV softmax 自动正确。
3. **embedding 内残留 dead code（scale/rn 空块）** → 清理；max_norm 的反向未计缩放导数（文档注明）。
4. gumbel tau=0.05 测试断言 argmax 过强（Gumbel 噪声可翻盘，torch 也随机）→ 改 near one-hot（max>0.9、sum≈1）。

## 3. 验证（`tests/test_nn_functional_extra_r130.py` **6 passed**；torch 2.13）

- embedding：值/形状对拍；梯度对拍（重复 index 聚合、padding 行 grad 0）；越界 IndexError；float 索引 RuntimeError；
  numpy 索引也接受；padding_idx + 梯度对拍；max_norm 输出对拍（含 padding 行缩放）
- linear：值+梯度（x/w/b 三者）；1-D 输入；**autocast 下 fp16 舍入生效**；形状不匹配 RuntimeError
- dropout：约 50% 置零、非零=2.0（1/(1−p)）、eval/p=0 恒等、grad 取值 {0,2}
- gumbel_softmax：soft 输出行和 1、正值；hard 输出 one-hot 行且梯度有限；tau=0.05 near one-hot；tau=0 → RuntimeError
- 导出名 T.* 与 T.functional.*
- 全量：**1762 passed, 114 skipped, 23 failed**（23 = 同一批 pre-existing；较 R129 的 1756 +6 = 新测试）。

## 4. 边界

- `embedding` 的 CPU 路径是显式 numpy 前向 + scatter 反向；CUDA 走 ORV getitem+reshape（padding/max_norm 在 CUDA 未处理，未 V100 测）。
- max_norm：只正向缩放输出、不改 weight（torch in-place），反向未计 max_norm 的导数；`norm_type≠2` 的 max_norm 缩放用一般 p 范数。
- `dropout` 用 numpy 全局 RNG（`T.manual_seed` 可复现），不逐位同 torch；`inplace=True` 未实现。
- `gumbel_softmax` 用 numpy RNG；hard 的梯度为 straight-through 的近似。
- `linear` 的 autocast：CPU 侧通过 `@` 的 autocast 路径（fp16 舍入 + fp32 累加）；与 torch autocast 的 fp32 输出语义一致（ORV 主存储 fp32）。
