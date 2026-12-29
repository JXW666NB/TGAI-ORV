# 并行状态（R249，2026-12-29）：CPU 可验证部分已补齐，多卡 GPU/NCCL 仍未验证

> 本文只写 R249 实际跑过的证据。历史 DP 记录见 `DISTRIBUTED_STATUS_2026-11-13.md`；
> 未验证项单独列在 §4，**不要把参考实现/CPU 协议测试当多卡训练完成**。

## 1. 一句话结论

- **已实测**：ProcessGroup 契约现在有三档实现 —— 线程版、`multiprocessing` 队列版、**新增 `GlooProcessGroup`（`torch.distributed` gloo，真实 CPU 多进程 socket）**；同一套集合通信契约 + 一个 FSDP Adam 步在 2/3 进程上通过（`tests/test_process_group_gloo_r249.py`，4 passed）。
- **已实测**：FSDP / ZeRO-1 / TP（含 ORV CPU autograd 训练）/ EP 的多进程训练对拍仍全绿（`tools/verify_parallel.py --full` 6/6 PASS；并行相关 11 个测试文件 46 passed，新增后共 50 passed）。
- **未验证**：多卡 GPU/NCCL 集合通信、多卡训练加速比/显存、FSDP/ZeRO/TP/PP/CP/EP 接入 `v3_pretrain`。本机是 CPU-only Windows（torch 2.13.0+cpu，`nccl_backend=False`，`gpu_count=0`）；V100 只有单卡。**这些项保持待办，不计入本轮“已完成”。**

## 2. 新增内容（R249）

| 位置 | 内容 |
| --- | --- |
| `python/tgai_go/train/process_group.py` | `GlooProcessGroup`：把 `torch.distributed`（gloo）适配成 `ProcessGroup`；`torch_distributed_status()` 懒探测（不 eager import torch）；`run_multiprocess_gloo_selftest(world, include_fsdp=True)` 真实多进程自检 |
| `python/tgai_go/train/__init__.py` | 导出 `GlooProcessGroup` / `run_multiprocess_gloo_selftest` / `torch_distributed_status` |
| `tests/test_process_group_gloo_r249.py` | 2/3 进程 gloo 集合通信（sum/mean/all_gather/broadcast/reduce_scatter）+ FSDP 单步对拍（vs 纯 numpy 参考）+ 状态探测 + 未初始化报错；gloo 不可用时 skip |
| `tools/verify_parallel.py` | 一键并行验证报告：CPU 可验证层 + `--full` 跑 FSDP/ZeRO-1/TP/EP 多进程训练 selftest；显式输出 `gpu_nccl.verified=false` 及原因；`--json` 机读 |

`GlooProcessGroup` 的语义与 `ThreadedProcessGroup` / `MultiProcessGroup` 相同；数组经 numpy↔torch 拷贝（host 内存），不支持 CUDA 缓冲，fp16 自动升 fp32 传输后还原。它只是**第三方集合通信后端的协议一致性验证**，不是训练后端，不代表 NCCL/多卡 GPU 已验证。

## 3. 实测记录（2026-12-29，本机 Windows CPU）

环境：`python 3.12.10`，`torch 2.13.0+cpu`，`cuda_available=False`，`gpu_count=0`，`torch.distributed=True`，`gloo=True`，`nccl=False`。

```
# R249 新增：Gloo 协议一致性 + FSDP 单步
python -m pytest tests/test_process_group_gloo_r249.py -q
# -> 4 passed in 8.52s

# 既有并行参考实现 + 新测试
python -m pytest tests/test_process_group.py tests/test_process_group_mp.py \
  tests/test_fsdp_shard.py tests/test_fsdp_shard_mp.py \
  tests/test_parallel_linear.py tests/test_parallel_linear_mp.py \
  tests/test_pipeline_parallel.py tests/test_context_parallel.py \
  tests/test_expert_parallel.py tests/test_zero1_adam.py \
  tests/test_tp_autograd_train.py tests/test_process_group_gloo_r249.py -q
# -> 既有 11 文件 46 passed；加新文件后 50 passed

# 一键报告（默认：mp 队列集合通信 + gloo 集合通信/FSDP）
python tools/verify_parallel.py
#   mp_queue_collectives     PASS
#   gloo_collectives_fsdp    PASS
#   RESULT: OK

# 含 FSDP/ZeRO-1/TP/EP 多进程训练 selftest
python tools/verify_parallel.py --full --timeout 240
#   mp_queue_collectives     PASS 0.41s
#   gloo_collectives_fsdp    PASS 3.10s
#   fsdp_mp_train            PASS 0.61s   (loss_rel/max_param_rel < 1e-5)
#   zero1_mp_train           PASS 0.57s   (loss_rel/max_param_rel < 1e-5)
#   tp_mp_train              PASS 0.53s   (loss_rel/max_grad_rel/max_param_rel < 1e-5)
#   ep_mp                    PASS 0.48s   (out/dx/dwg/expert_grad/loss_rel 阈值通过)
#   [gpu/NCCL] verified=False: torch.distributed NCCL backend not available on this host
#   RESULT: OK
```

`tools/verify_parallel.py` 的已验证范围（明示）：
1. `ThreadedProcessGroup` 契约（`tests/test_process_group.py`）；
2. `MultiProcessGroup`：spawn CPU 进程 + mp queues 集合通信；
3. `GlooProcessGroup`：`torch.distributed` gloo 真实 socket 集合通信 + FSDP 单步；
4. FSDP/ZeRO-1/TP/EP/PP/CP 的 CPU 参考 same-math 套件（pytest；`--full` 重跑其中多进程训练自检）。

## 4. 仍未验证（待办，不计入完成）

| 项 | 当前状态 | 需要的条件 / 验证方式 |
| --- | --- | --- |
| 多卡 GPU NCCL 集合通信 | ❌ 未验证。本机 CPU torch 无 NCCL；单张 V100 无法跑 world≥2 的 GPU 集合通信 | ≥2 GPU 机器；实现 `NcclProcessGroup` 或让 `dist.py` NCCL 路径跑同一套契约/同 math 对拍 |
| 多卡训练加速比 / 显存 | ❌ 未验证。历史 2×5090 实测 DP 加速 1.10–1.25×（非本轮、非 V100）；5090 已不可用 | 双卡主机重测，并区分 host 中转 vs NCCL vs P2P |
| `dist_nccl.py` / `dist_p2p.py` | ❌ R249 未运行（之前单卡也无从验证 P2P） | 双卡 GPU 探针先数值对拍再谈性能 |
| FSDP/ZeRO/TP/PP/CP/EP → `v3_pretrain` | ❌ 未接入：目前是 numpy/ORV CPU autograd 参考实现 + ProcessGroup 协议，仅 `tests/test_v3_*` 之外的独立 selftest | 把 ProcessGroup 接进训练循环（先单卡 world=1 回归，再多卡） |
| 多机 / NVLink / InfiniBand | ❌ 未验证 | 多机环境另行立项 |

**结论口径**：本轮把“并行协议与参考数学”的可验证部分补齐到了「真实第三方 CPU 集合通信后端 + 多进程训练同 math 对拍」，可以在没有多卡的情况下持续防回归；但**多卡 GPU/NCCL 训练仍未验证，不能宣称已完成**。

## 5. 复现命令

```powershell
cd D:\DSH-Workspace\TGAI-对话档案\_tgai_orv
$env:PYTHONPATH="$PWD\python"
C:\Users\21233\AppData\Local\Programs\Python\Python312\python.exe -X utf8 tools\verify_parallel.py --full --timeout 240
C:\Users\21233\AppData\Local\Programs\Python\Python312\python.exe -X utf8 -m pytest tests\test_process_group_gloo_r249.py -q
```

> 注：`GlooProcessGroup` 依赖 torch 的 gloo 后端（CPU）。换到无 torch 或未编译 gloo 的环境时，工具会把 gloo 层标为 SKIP 并继续报告其他层；`--require-gloo` 可将其转为失败。
