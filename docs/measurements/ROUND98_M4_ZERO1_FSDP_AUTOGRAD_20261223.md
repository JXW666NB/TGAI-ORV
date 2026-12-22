# R98 — M4：ZeRO-1 / FSDP 接到 ORV autograd + 真 2 进程 CPU 训练对拍

> 环境：本机 Windows CPU，`tgai_go.train`（无 GPU）。
> 背景：R70–R73 的 ZeRO-1/FSDP 只是 numpy 数学参考（`zero1_adam_step` / `fsdp_adam_step`），
> 未接 ORV autograd、没有真正“训练”。本轮把它们接上 ORV CPU Tensor，并跑通
> **2 个 OS 进程的 data-parallel 训练循环**，与单进程 full-batch Adam 对拍。

## 1. 改动

`zero1.py`：
- `zero1_adam_step_tensors(params, group, lr, state=None, ...)`：读 ORV CPU Tensor 的 `.grad`（ndarray）
  → 调既有 `zero1_adam_step`（reduce_scatter(mean) → shard Adam → all_gather）→ 新值原地写回
  `p.data[...]`（对象身份不变）。CUDA Tensor 明确 NotImplementedError。
- `_toy_init_params/_toy_data/_toy_loss/_toy_baseline`：tiny 2-layer tanh MLP（W1 15×8, b1 15, W2 4×15,
  b2 4 → **199 参数**；world=2 → chunk=100 + 1 padding），ORV autograd MSE loss。
- `_mp_zero1_train_worker` + `run_multiprocess_zero1_train_selftest(world_size=2, steps=3, lr=0.01)`：
  spawn 2 进程（`MultiProcessGroup`）；每 rank 用**自己的数据 shard**（4 样本；full batch 8）做
  forward/backward；`zero1_adam_step_tensors`；返回 losses / 最终 params / shard m,v / pid。

`fsdp.py`：
- `_mp_fsdp_train_worker` + `run_multiprocess_fsdp_train_selftest(...)`：每 rank 只存
  `flat_param_shard`（1/world 扁平参数）+ Adam m/v shard；每步 `all_gather` 重建 full 参数 →
  ORV autograd → `fsdp_adam_step`（reduce_scatter(mean) → 本地 shard Adam）；最后再 all_gather 重建
  全参数供对拍。

`__init__.py` 导出：`zero1_adam_step_tensors`、`run_multiprocess_zero1_train_selftest`、
`run_multiprocess_fsdp_train_selftest`。

**修了一个 selftest 死锁**：FSDP worker 的返回 dict 多一个 `shard` 字段，父进程先 `p.join(timeout)`
再读 `out_q` → 两个子进程卡在 `Queue.put` 的 pipe 缓冲、父进程卡在 join（实测 150s 超时）。
改为**边等边抽干 out_q**（`out_q.get(timeout=0.5)` 轮询直到收齐/超时，再 join）；ZeRO-1 同一模式也一并
加固。这是 Windows `multiprocessing.Queue` 的经典坑，后续返回大结果的 selftest 要照此写。

## 2. 结果（world=2，3 步，Adam lr=0.01，betas=(0.9,0.999)，eps=1e-8；每 rank 4 样本）

| 检查 | ZeRO-1 训练 | FSDP/ZeRO-3 训练 |
|---|---:|---:|
| loss_rel vs full-batch | **6.64e-08** | **6.64e-08** |
| max param rel vs full-batch | **1.55e-08** | **1.55e-08** |
| 每 rank loss（第 1 步） | rank0 1.63357 / rank1 1.03311 | 同左 |
| mean(rank losses) vs baseline | 1.33334267 → 1.23842937 → 1.79651392 vs 1.33334267 → 1.23842943 → 1.79651380 | 同左 |
| chunk / total | 100 / 199（ceil，含 1 padded slot） | 100 / 199 |
| m / v 长度（每 rank） | 100 / 100（= 全量 Adam 的一半） | 100 / 100 |
| 两 rank 的 m shard | 不相等（真分片） | 不相等 |
| pid | 两个不同的 OS 进程（≠ 父 pid） | 两个不同的 OS 进程 |
| 最终全参数 | 两 rank 一致（all_gather 后 replicated） | 两 rank 一致 |
| shard 切片 | — | shard0 == full[0:100]（逐位）；shard1[:99] == full[100:]，shard1[99] == 0.0（padding） |

- 数学等价性：每 rank 的 loss 是该 shard 的 batch-mean；`reduce_scatter(mean)` 得到
  `(g0+g1)/2` == full-batch mean gradient；分片 Adam 更新与 full-batch Adam 同式 →
  与单进程 full-batch Adam 的 losses/params 差在 1e-8 量级（float32 求和顺序差）。
- FSDP 与 ZeRO-1 两步 selftest 共用同一玩具模型/数据 → 数字相同（同一数学，不同的分片位置：
  ZeRO-1 参数全量 replicated、只分 Adam 状态；FSDP 参数本身也只存 1/world）。

## 3. 测试

- 新增 `tests/test_zero1_autograd_train.py`：**2 passed**
  - `test_zero1_tensors_world1_matches_manual_adam`：world=1（ThreadedProcessGroup）时
    `zero1_adam_step_tensors` 与手写 Adam **同式**（rtol 1e-6, atol 1e-7），state step/chunk/total 正确。
  - `test_zero1_autograd_train_multiprocess_same_math`：2 进程；loss_rel<1e-6、param rel<1e-5、
    mean loss == baseline、m shard 不等、pid 两个、参数两 rank 相等。
  - `test_fsdp_autograd_train_multiprocess_same_math`：同上 + shard 逐位切片断言、padding 0。
- 既有 M4 回归（process_group / zero1 / fsdp / MP）同跑：**19 passed**。

## 4. 边界（未做）

- 仍是 **CPU host 参考**：`MultiProcessGroup` = 队列 + barrier，经主机内存拷贝；**不是 NCCL/GPU**，
  也非多卡实测（本机只有 1 张 V100）。
- 小玩具 MLP（199 参数、2 层 tanh）、2 ranks、3 步；没有做 tensor-parallel、PP/CP/Ring/EP。
- 无通信重叠/prefetch/分桶；无 FSDP 参数分片 hook（每步手工 all_gather 重建）；无 mixed precision。
- ZeRO-1 的 `zero1_adam_step` 公式没有 weight decay（与本文件一直以来的 Adam 公式一致）。
- 这些是 **autograd 接入的端到端验证**，不是“多卡训练已支持”的声明；DP 主线仍是已验证的 `dist`。
