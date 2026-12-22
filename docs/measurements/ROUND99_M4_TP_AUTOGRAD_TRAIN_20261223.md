# R99 — M4：TP（tensor parallel）linear 接 ORV autograd + 2 进程 TP 训练对拍

> 环境：本机 Windows CPU，`tgai_go.train`（no GPU）。
> 背景：R62 的 `parallel_linear.py` 是 numpy 协议参考（`column_parallel_linear` 等），
> 没有 ORV autograd。本轮把两种 TP linear 模式做成可微的 ORV Tensor 包装，并跑通
> **2 进程 tensor-parallel 训练**（W1 列并行、W2 行并行），与单进程 full MLP 对拍。

## 1. 改动（`parallel_linear.py` + `__init__.py` 导出）

- `column_parallel_linear_tensor(x, weight_local, bias_local, group)`
  - x 复制 [N,in]；weight_local [out/world,in]；bias_local [out/world] 或 None
  - forward: `y_local = x @ W_local^T (+ b_local)`（本地，无通信）
  - backward: `grad_x = all_reduce(g @ W_local, sum)`；`grad_W_local = g^T @ x`；
    `grad_b_local = sum_rows(g)`
- `row_parallel_linear_tensor(x_local, weight_local, bias, group)`
  - x_local [N,in/world]；weight_local [out,in/world]；bias 全量 [out]（复制）或 None
  - forward: `partial = x_local @ W_local^T`；`y = all_reduce(partial, sum) (+ bias)` → 每 rank 同一份
  - backward: `grad_x_local = g @ W_local`；`grad_W_local = g^T @ x_local`；
    `grad_bias = sum_rows(g)`（g 在 all_reduce 后是复制值，所以各 rank 同值）
- 两者都是普通 ORV autograd 节点（`Tensor(..., _parents=..., _backward=bw)`，CPU host numpy）；
  **CUDA Tensor 明确 NotImplementedError**。
- `run_multiprocess_tp_train_selftest(world_size=2, steps=2, lr=0.01)`：2 进程 TP 训练
  - 玩具 2 层 tanh MLP：D=8, H=16, O=4；W1 [16,8] 按输出维切（每 rank [8,8]），b1 [16]→[8]；
    W2 [4,16] 按输入维切（每 rank [4,8]），b2 [4] 复制；全 rank 同一批数据。
  - ORV autograd → `T.optim.AdamW(lr=0.01, betas=(0.9,0.95), weight_decay=0)`，2 步。
  - 对拍：单进程 full MLP（同 init/数据/优化器）的 step-1 梯度 与 2 步后的参数。

## 2. 结果（world=2）

| 指标 | 值 |
|---|---:|
| loss_rel（每 rank loss 均值 vs full-batch） | **1.10e-07** |
| max_grad_rel（step-1 拼回的全梯度 vs full 梯度） | **1.19e-07** |
| max_param_rel（2 步 AdamW 后拼回的全参数 vs full 参数） | **1.86e-07** |
| losses（每 rank 相同） | 2.17496109 → 1.38931012 |
| baseline losses | 2.17496133 → 1.38931012 |
| pid | 2 个不同 OS 进程（≠父） |

- 权重确实分片：每个 rank 的 W1 是 [8,8]、b1 [8]、W2 [4,8]、b2 [4]；拼回 W1 [16,8] / W2 [4,16]
  后与 full 模型一致。
- gradient 对拍覆盖列并行（dX 的 all_reduce sum）与行并行（前向 all_reduce sum）两条通信路径。

## 3. 测试

- 新增 `tests/test_tp_autograd_train.py`：**2 passed**
  - `test_tp_world1_wrappers_equal_plain_linear`：world=1（ThreadedProcessGroup）时
    column/row 包装 == 普通 `x @ W.T + b`，dX/dW/db 也对得上（rtol 1e-6）。
  - `test_tp_autograd_train_multiprocess_same_math`：2 进程；loss/grad/param rel 阈值、
    loss 每 rank 相同、shard 形状、pid、拼回后梯度/参数与 full 一致。
- 回归：`test_parallel_linear.py` + `test_parallel_linear_mp.py`（8 passed）；M4 套件
  （process_group / zero1 / fsdp / 新 TP）合计 **21 passed**。

## 4. 边界（未做）

- 仍是 **CPU host 参考**：`MultiProcessGroup` = 队列 + barrier（主机内存拷贝），**不是 NCCL/GPU**。
- 只覆盖 linear 层的 column/row parallel；没有 sequence parallel、通信重叠、bucketing、prefetch。
- 玩具 MLP（D=8,H=16,O=4）、2 ranks、2 步、无 dropout/无扰动。
- 没有接 V3/实际模型；`T.optim.AdamW` 的 CPU 路径已用于对拍（两边一致）。
- `row_parallel` 的 bias 梯度在每 rank 同值（参考实现只给 rank0；autograd 版给所有 rank，因 g 已复制）。
