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
