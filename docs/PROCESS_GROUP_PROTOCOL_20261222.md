# M4 起点：统一 ProcessGroup 协议（R61）

> 目标：为 FSDP/ZeRO、TP、PP、CP/Ring、EP 提供统一 collective 接口；不改动已验证的
> `dist.DataParallel`（host/NCCL 后端仍是默认 DP 路径）。

## 这次新增

`python/tgai_go/train/process_group.py`（`tgai_go.train` 导出 `ProcessGroup`、`ThreadedProcessGroup`）：

| 方法 | 语义（numpy 数组） |
|---|---|
| `all_reduce(arr, op="sum"|"mean")` | 所有 rank 同形状数组归约；按元素 sum/mean |
| `all_gather(arr)` | 返回按 rank 顺序的数组列表 |
| `reduce_scatter(arr, op="sum"|"mean")` | `arr` 第 0 维均分 world_size 块；rank r 返回所有 rank 对应块的归约 |
| `broadcast(arr, src=0)` | 返回 src 的数组（各 rank 同形状） |
| `barrier()` | 等所有 rank 到达 |

- `ProcessGroup(rank, world_size)`：抽象接口（未实现方法抛 `NotImplementedError`）。
- `ThreadedProcessGroup(rank, world_size, state)`：**同进程多线程参考实现**（真实 barrier，
  用于协议/代数测试）。`state = ThreadedProcessGroup.new_state(world_size)` 由所有 rank 共享。
- 校验：rank/world 范围；`sum/mean` 之外 op 明确报错；mean 需浮点；reduce_scatter 第 0 维整除；
  broadcast src 范围；all_reduce/all_gather 形状不一致报 ValueError。

### 已验证

`tests/test_process_group.py` **5 passed**：
- world=2/3 的 all_reduce sum & mean、all_gather、broadcast(src=1)、reduce_scatter sum & mean；
- barrier 与非法输入路径（op、int mean、reduce_scatter 不整除、rank/world 越界、共享 state mismatch）；
- world=1 快路径。

### 明确未做 / 不夸大

- **不是**多进程 / NCCL / 多卡实测；线程组只验证协议与 collective 数学，不覆盖跨进程内存/网络/GPU。
- **未接入**现有 `dist.DataParallel`，也未实现 FSDP/ZeRO、TP、PP、CP/Ring、EP 的层。
- 后续：把 host/NCCL DP 包装成同一 ProcessGroup 实现，补 2 进程 CPU 测试；再加 ZeRO/TP/PP 的
  `ProcessGroup` 消费者和 same-math 验收。

## R62 追加：张量并行 column/row linear 参考（`parallel_linear.py`）

在 `ThreadedProcessGroup` 上实现两套 TP 线性层前后向数学（numpy；未接 ORV autograd）：

| 函数 | 语义 |
|---|---|
| `column_parallel_linear(x,W,b,group)` | W 按输出维切分；本地 `x@W_r.T (+b_r)` |
| `column_parallel_backward(x,W,g_local,group)` | `grad_x = all_reduce(g_r@W_r, sum)`；本地 `grad_W_r=g_r.T@x`、`grad_b_r=sum(g_r)` |
| `row_parallel_linear(x_local,W_local,b,group)` | `y=all_reduce(x_r@W_r.T,sum)+b`（bias 各 rank 复制） |
| `row_parallel_backward(x_local,W_local,g,group)` | 本地 `grad_x_r=g@W_r`、`grad_W_r=g.T@x_r`；`grad_b` 仅 rank0 返回 |

`tests/test_parallel_linear.py` **7 passed**：world=1/2/4 的 column forward+backward、
row forward+backward 与完整线性层 same-math（输出 / grad_x / grad_W / grad_b，≤1e-5 rel）；
不整除/最后一维不匹配明确报错。

**边界**：线程模拟、numpy 参考；未接 ORV 张量/autograd、无真实多进程/多卡/NCCL 实测；
TP 只覆盖单个 linear 的数学，不含 sequence parallel / vocab parallel / 通信重叠。

## R68 追加：真实多进程 CPU ProcessGroup（`MultiProcessGroup`）

- `MultiProcessGroup(rank, world_size, queues, barrier, timeout=30)`：
  `multiprocessing` **spawn** 真 OS 进程；每个 rank 一个 queue 作 inbox，各 rank 把
  `(rank, obj)` 放进**每个** queue，barrier 后排好序从自己的 inbox 读取 world 条；
  barrier 双同步防串轮。数组经 Queue pickle（host copy）。
- `run_multiprocess_selftest(world_size=2, timeout=60)`：自检并汇总各 rank 结果
  （sum/mean/all_gather/broadcast/reduce_scatter），超时会 terminate 子进程并报错。
- `tests/test_process_group_mp.py` **1 passed**：2 个 OS 进程上
  sum=`[[3,3],[3,3]]`、mean=`1.5`、gather=`[[0,10],[1,11]]`、bcast=`[1,-1]`、
  reduce_scatter 各 rank `[[1,3],[5,7]]` / `[[9,11],[13,15]]`。
- **边界**：仅是 CPU + host 内存的多进程参考；无 GPU/NCCL、无共享内存零拷贝、无多机；
  未接 ORV autograd/训练循环，也不是现有 `dist.DataParallel` 的替代。

## R69 追加：TP linear 的真实多进程 same-math

- `run_multiprocess_tp_selftest(world_size=2, timeout=60)`：spawn 2 个 CPU 进程，
  在 `MultiProcessGroup` 上跑 column/row parallel linear 前向+反向
  （固定数据 seed 77：x [3,8], W [8,8], b [8], g [3,8]）。
- `tests/test_parallel_linear_mp.py` **1 passed**（0.66s）：跨进程结果满足
  column 局部 y 拼接 = `xW^T+b`、`gx_col = gW`（各 rank same）、`gw_col` 拼接 = `g^T x`、
  `gb_col` 拼接 = `sum(g)`；row 的 y 在各 rank 全量一致、`gx_row`/`gw_row` 拼接 = 全量梯度、
  `gb_row` 仅 rank0 且正确。
- **边界**：仍然只是 CPU host-copy 多进程数学参考；未接 ORV autograd/GPU/NCCL；
  无通信重叠、无 sequence/vocab parallel。

## R70 追加：ZeRO-1 Adam 分片状态 same-math + Threaded 组竞态修复

- `zero1.py::zero1_adam_step(params, grads, lr, group, state=None, step=None)`：
  - 全参数复制在各 rank；梯度 flatten + pad → `reduce_scatter(mean)` 得本 rank shard 平均梯度；
  - 仅对本 shard 做 Adam 更新（**m/v 状态只有 1/world**；state 含 m,v,step,chunk,total）；
  - `all_gather` 更新后的参数 shard → 重建全参数；padding 不参与真实参数；
  - 返回 `(new_params list, new_state)`，可接续多步；形状/数量/state/step 校验。
- `tests/test_zero1_adam.py` **4 passed**（world=1/2/3，两步 Adam）：
  参数、m、v、step 对完整 Adam 参考 same-math（≤2e-6）；m/v 状态分片拼接（trim padding）== 全量 m/v；
  `state["m"].size == ceil(total/world)`；world=1 退化正确。
- **同时修复** `ThreadedProcessGroup._exchange` 的连续 collective 竞态：原来只 barrier 一次，
  快线程可在慢线程 `list(slots)` 前覆盖 slot（ZeRO-1 连续 reduce_scatter→all_gather 暴露
  `(0,) vs (4,)` 形状错）；现加第二次 barrier，确保所有 rank 复制完再进入下一轮。
- **边界**：numpy/线程组数学参考；未接 ORV autograd/GPU/NCCL；未做梯度分区/参数分片（仅优化器状态分片，
  参数仍全量复制，相当于 ZeRO-1 的 optimizer-state sharding 子集）；无通信重叠。

## R71 追加：ZeRO-1 Adam 的真实 2 进程 same-math

- `run_multiprocess_zero1_selftest(world_size=2)`：spawn 2 个 CPU 进程，在 `MultiProcessGroup`
  上跑 `zero1_adam_step`（seed 78：params [(5,),(2,3)]，各 rank 本地梯度 = base + rank 噪声）。
- `tests/test_zero1_adam_mp.py` **1 passed**（0.67s）：各 rank 更新后参数 = 完整 Adam 参考
  （≤1e-6）；m/v shard 拼接（trim padding）== 全量 m/v；step=1、chunk=6、total=11；
  每 rank m/v 长度 6（1/world）。
- **边界**：CPU + host 内存多进程参考；未接 ORV autograd/GPU/NCCL；参数仍全量、无梯度分区/通信重叠。

## R72 追加：FSDP/ZeRO-3 风格参数分片参考（`fsdp.py`）

- `flat_param_shard(params, rank, world)`：全参数 flatten+pad，返回本 rank 连续参数 shard
  （长度 `ceil(total/world)`）。
- `fsdp_adam_step(param_shard, shapes, local_grads, lr, group, state=None, ...)`：
  1. `all_gather(param_shard)` 重建 padded 全参数（供 forward/backward 用；函数不保留全参数）；
  2. 本地全梯度 pad → `reduce_scatter(mean)` 得本 rank 梯度 shard；
  3. 仅用本地 param shard + m/v shard 做 Adam 更新；
  4. 返回 `(new_local_param_shard, new_state)`，可接续多步；state 含 m,v,step,chunk,total。
- `tests/test_fsdp_shard.py` **4 passed**（world=1/2/3，两步 Adam）：
  - shard 拼接（trim padding）== 全量初始参数；各 rank shard 长度 == ceil(total/world)；
  - all_gather 重建的更新参数、m/v 拼接、step 对完整 Adam same-math（≤2e-6）；
  - 错误 shard 长度 / grads 数量 / 形状 / step 校验。
- **边界**：numpy + ThreadedProcessGroup 数学参考；**未接 ORV autograd / 真正的 FSDP hooks、
  forward/backward prefetch、gradient checkpointing、CPU offload、GPU/NCCL**；
  无多进程 FSDP 测试（参数通信本身经 multi-process PG 已验证）。

## R73 追加：FSDP 参数分片的真实 2 进程 same-math

- `run_multiprocess_fsdp_selftest(world_size=2)`：spawn 2 个 CPU 进程；
  每 rank 由 `flat_param_shard` 只拿本地参数 shard → `fsdp_adam_step`（内部 all_gather 参数、
  reduce_scatter 梯度、本地 Adam）→ 再 all_gather 新 shard 重建完整参数。
  seed 79：params [(5,),(2,3)]、各 rank 本地梯度 = base + 噪声。
- `tests/test_fsdp_shard_mp.py` **1 passed**（0.73s）：all_gather 重建参数（trim 11）= 完整 Adam
  （≤1e-6）；m/v shard 拼接 == 全量 m/v；shard 大小 6、step=1、chunk=6、total=11。
- **边界**：CPU host-copy 多进程数学参考；未接 ORV autograd/FSDP hooks/offload/GPU/NCCL；
  无通信重叠；每步都全量 all_gather 参数（没有按层/预取优化）。
