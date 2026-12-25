# R125 — 向量范数/距离/相似度算子（`vector_ops.py`：`vector_norm / norm / cosine_similarity / dot / vdot / pairwise_distance / pdist`）

> 续 op parity 补齐：审计发现没有 `T.norm`（只有 `Tensor.norm` p=2-only 与 `nn_ops.norm` p=2-only）、没有
> `T.vector_norm` / `cosine_similarity` / `dot` / `vdot` / `pairwise_distance` / `pdist`。这些是 LLM 训练/对齐常用
> （余弦相似度、范数、距离）。torch 2.13 CPU oracle 对拍。

## 1. 新增 `vector_ops.py`（组合实现，ORV autograd 自动可微）

| API | 语义（torch 对齐） |
|---|---|
| `T.vector_norm(x, ord=2, dim=None, keepdim=False)` | `torch.linalg.vector_norm`：ord=1/2/inf/-inf/0/"fro"(=2)；dim=None → 展平；dim int/tuple；keepdim；0 范数用常量 mask（同 torch 无梯度） |
| `T.norm(input, p='fro', dim=None, keepdim=False)` | 顶层 `torch.norm` 风格（p 同上）——**新顶层名**，不覆盖旧 `Tensor.norm`（p=2 only 契约保留）与 `nn_ops.norm`（测试锁 p=2 only） |
| `T.cosine_similarity(x1, x2, dim=1, eps=1e-8)` | 同 `torch.nn.functional.cosine_similarity`；分母 `clamp_min(eps)` → 零向量 → 0（同 torch）；输出比输入少 dim 维（squeeze） |
| `T.dot(x, y)` | 两个 1-D 张量的内积（标量）；非 1-D 或长度不匹配 → RuntimeError（torch） |
| `T.vdot(x, y)` | 展平后内积（可多维） |
| `T.pairwise_distance(x1, x2, p=2.0, eps=1e-6, keepdim=False)` | `(sum(|x1-x2|^p) + eps)^(1/p)`（同 torch F.pairwise_distance） |
| `T.pdist(x, p=2.0)` | 2-D 行对距离（i<j 扁平，与 torch 同序）；非 2-D → RuntimeError |

导出：`T.*` 顶层全部；`T.functional.*` 除 `norm` 外的 6 个 + `Tensor.vector_norm / cosine_similarity / dot / vdot /
pairwise_distance / pdist`（`Tensor.norm` 保持原实现不变）。

## 2. 验证（`tests/test_vector_ops_r125.py` **6 passed**，torch 2.13）

- vector_norm p=1/2/±inf/0 + dim=-1 → 与 `torch.linalg.vector_norm` 一致（rtol 1e-6）；dim=None 全张量；keepdim；dim=0
- `T.norm` p="fro"/1/2 dim=1 对拍 `torch.norm`；vector_norm 梯度对拍 torch；旧 `Tensor.norm(p=1)` 仍抛 NotImplementedError（未破坏）
- cosine_similarity：前向+梯度对拍 torch（rtol 1e-5）；零向量 → 0；默认 dim=1
- dot/vdot：11.0；dot 2-D 抛 RuntimeError；梯度 = b
- pairwise_distance 对拍 torch（1e-5，含 eps）；pdist p=2/p=1 对拍 torch、形状 (3,)、1-D 抛 RuntimeError
- 导出名检查（T / functional / Tensor）；Tensor.norm 未被覆盖
- 全量：**1729 passed, 114 skipped, 23 failed**（23 = 同一批 pre-existing；较 R124 的 1723 +6 = 新测试）。

## 3. 边界

- 名字冲突：`T.dist` 在本引擎已是分布式模块（`tgai_go.train.dist`）→ 不提供 `torch.dist` 同名顶层；需要两点距离用
  `(x-y).norm()` 或 `pairwise_distance`。`functional.norm` 未设（`nn_ops.norm` p=2-only 契约保留，测试 `test_nn_ops_batch2` 锁住）。
- `vector_norm` p=0 / inf 的梯度按 ORV 现有比较/max 语义（torch 对 p=0 无梯度；inf 的梯度落 argmax）。
- 全部组合实现，在 CUDA 张量上取决于底层的 abs/pow/sum/max/sqrt 是否支持（未在 V100 系统测）。
- pdist 用 Python 双层循环（O(n²) 算子调用）——功能对、大 n 慢（文档注明）。
