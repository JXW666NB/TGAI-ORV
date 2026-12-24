# R124 — 工厂/随机函数补齐（`T.empty` / `T.randint` / `T.randperm` / `T.rand_like` / `T.randn_like` / `T.normal`）

> 续 R121–R123 Tensor API 补齐：审计工厂函数发现缺 `empty`、`randint`、`randperm`、`rand_like`、`randn_like`、`normal`
> （只有 `rand/randn/zeros/ones/full/arange/linspace/eye/zeros_like/ones_like/full_like`）。
> 这是 PyTorch 迁移代码常见用法（`T.randint(0, vocab, (B, S))` 采样标签、`randperm` 打乱、`normal` 初始化）。

## 1. 新增（`__init__.py` 末尾 R124 块）

| API | 行为（torch 2.13 语义） |
|---|---|
| `T.empty(*size, dtype=None, device=None, requires_grad=False)` | 未初始化张量（float32 以 0 占位；不承诺与 torch 垃圾值相同） |
| `T.randint(low, high, size)` / `randint(high, size)` / `randint(low=, high=, size=)` | **int64**（缺省），`dtype=` 支持 int32 等；`high<=low` → RuntimeError；float dtype → TypeError；均匀分布 |
| `T.randperm(n, *, dtype=None, device=None, requires_grad=False)` | 0..n-1 随机排列（int64 / 可选 int32）；n=0 → 空；n<0 → RuntimeError |
| `T.rand_like(input, *, dtype=None, device=None, requires_grad=False)` | 同形状 [0,1) 均匀；设备同 input |
| `T.randn_like(input, ...)` | 同形状标准正态；设备同 input |
| `T.normal(mean, std, size=None)` | 标量 + size（元组或变参）→ N(mean,std)；张量形式 `normal(mean_t, std_t)` 同形/可广播（broadcast_shapes） |

随机数用全局 numpy RNG（`T.manual_seed(seed)` 已存在 → `np.random.seed`）；同 seed 下可复现（同 `rand/randn` 一致）。

## 2. 验证（`tests/test_factory_random_r124.py` **6 passed**）

- empty 形状/dtype/requires_grad
- randint：三种调用形式、int64/int32 dtype、范围 [0,10)、`high<=low` RuntimeError、float dtype TypeError、
  分布 sanity（4000 样本 4 桶，各 >900、均值 ≈1000±60）
- randperm：是排列（sorted==range）、int32 dtype、n=0 → []、不同 seed → 不同排列（n=16）
- rand_like/randn_like：形状/dtype、[0,1) 范围、非全零、requires_grad、同 seed 可复现
- normal：标量形式（size 元组、均值≈10±0.01）、张量形式（std=0 → 精准等于 mean）、可广播 `(3,)`+`(1,)`、非法入参 TypeError
- manual_seed 下 randn+randint 序列可复现
- 全量：**1723 passed, 114 skipped, 23 failed**（23 = 同一批 pre-existing；较 R123 的 1717 +6 = 新测试）。

## 3. 边界

- 随机数来自 numpy 全局 RNG（无 `torch.Generator` / 独立 CUDA 随机流；与 torch 不逐位相同，同 torch 一致的可复现性靠 seed）。
- `device="cuda"` 的随机张量：先生成 CPU numpy 再 `Tensor(data, device="cuda")`（h2d）—— 未在 V100 验证。
- `T.empty` 用 0 占位（torch.empty 是未初始化垃圾值）。
- `normal` 的 `out=` / `generator=` 参数接受但忽略（签名兼容）。
- `rand/randn` 的 `dtype=float16` 走 float32 存储（ORV 主存储 float32，同 R121 说明）。
