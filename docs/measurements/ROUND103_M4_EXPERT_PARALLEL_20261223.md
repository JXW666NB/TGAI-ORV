# R103 — M4：expert parallel（EP）MoE 参考 — 专家分片 + top-k 路由 + all-reduce 汇总，ORV autograd 对拍 dense MoE

> 环境：本机 CPU，torch 2.13.0+cpu 作 dense oracle。
> 背景：M4 已做 ZeRO-1/FSDP（R98）、TP（R99）、PP（R100）、CP/Ring（R101）；**EP 是最后空缺**。
> 本轮用 ORV autograd 做一个小 MoE 层的 **expert 分片参考**：每 rank 只持有自己的专家参数，
> 计算本 rank 的 partial 输出；partial 求和（all_reduce sum）= dense MoE 输出；反向只在本地
> 专家的图上反传，再对复制输入（x、gate）做 all_reduce sum。

## 1. 新增 `expert_parallel.py`（导出到 `tgai_go.train`）

- `ep_expert_range(rank, world, n_experts)`：专家按连续块分给各 rank（要求 E % world == 0）。
- `ep_init_params(seed, D=8, H=12, E=4)`：gate `Wg [E,D]` + 每专家 `[W1(H,D), b1(H), W2(D,H), b2(D)]`。
- **`ep_local_partial(x, gate_w, experts, expert_ids, top_k=2)`**（ORV autograd）：
  - `logits = x @ Wg^T` → `T.topk(logits, k, dim=-1)` → `w = softmax(vals, dim=-1)`（在 top-k 内归一）
  - 对本地每个专家 e：`pos = where(flat_idx == e)` → `tok = tokens_all[pos]` → `x[tok]`（**重复索引 gather**）
    → `tanh(x_e@W1^T+b1) @ W2^T + b2` → `* w[pos]` → `T.scatter_add(zeros, 0, tok[:,None]→[m,D], yw)` 累加；
    多个本地专家 partial 相加。
  - 用到的可微原语：`topk`（values 反传）、`softmax`、重复索引 `x[tok]`、`scatter_add`（src 梯度 gather）。
- **`ep_dense_reference_torch(...)`**：独立的 torch dense MoE oracle（全部专家单进程 + `index_add` 合并）。
- **`run_ep_same_math_selftest(world, top_k)`**：单进程 EP 模拟（各 rank partial 求和）vs torch dense：
  对拍 out、dX、dWg、全部专家 4 个参数梯度、loss。
- **`run_multiprocess_ep_selftest(world=2, top_k=2)`**：2 进程（`MultiProcessGroup`）——每 rank 建本地专家
  ORV 叶子 + 复制 gate；算 partial；`gp.all_reduce(partial,"sum")` 得 full out；对线性 probe
  loss `Σ out·G`（→ dL/dpartial = G）反传本地部分；`dx`,`dwg` 再 all_reduce(sum)；专家梯度留本地。

## 2. 结果（D=8, H=12, E=4, N=6 tokens, seed=0）

单进程 EP 模拟（world=1/2/4 × top_k=1/2 共 6 组，全部通过）：

| 指标 | 值 |
|---|---:|
| out rel | **1.30e-07** |
| dX rel | 1.53e-07 |
| dWg rel | 3.38e-07 |
| 专家梯度 max rel（4 参数 × 4 专家） | 2.12e-07 |
| loss rel | 8.31e-08 |

2 进程 EP（world=2, top_k=2）同样通过：out 1.30e-7 / dx 1.53e-7 / dwg 3.38e-7 / exgrad 2.12e-7 /
loss 8.31e-8；rank_experts `[[0,1],[2,3]]`；两个不同 OS pid；all_reduce 后两 rank loss 相同
（0.7171491980552673）。

## 3. 测试

- `tests/test_expert_parallel.py` **8 passed**：
  - `ep_expert_range` 分块/越界/不整除报错
  - `world∈{1,2,4}` × `top_k∈{1,2}` same-math：out/dx/dwg/expert_grad ≤1e-5、loss ≤1e-6、专家块是完整划分
  - 2 进程 same-math：全部 rel、pid 不同、rank 专家块、loss 两 rank 相同

## 4. 边界（未做 / 不夸大）

- **模拟式 EP**：所有 rank 持有全部 token 的复制输入 x，各自只算本地专家的 partial 再 all_reduce；
  **没有 token all-to-all dispatch**（真实 EP 把 token 发到专家所在 rank）、无 capacity factor、
  无 token drop、无 aux load-balancing loss。
- 单 token batch `[N,D]`（无 sequence/attention 交互）；gate 只有 top-k softmax（无 sigmoid/group-limited/bias）。
- 专家是 2 层 tanh MLP；CPU host 参考（`MultiProcessGroup` 队列+barrier，非 NCCL/GPU）；小 toy（E=4）。
- 数值来自 torch CPU oracle；不是分布式 GPU 实测。
