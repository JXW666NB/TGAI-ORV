# Round 34：`grad_ckpt=1` + MoE aux/z-loss 的**静默梯度错误**修复；RoPE 表负结果（2026-12-21）

> 生产配方 `grad_ckpt=1` 且 `moe_aux_alpha=moe_router_z_loss=1e-4`。本轮对拍拍到：
> ORV **grad_ckpt 与 no-ckpt 梯度不一致**（max_abs **2.79e-4**，gnorm rel 1.64e-5），
> 定位为 checkpoint 前向在 **detached 输入** 上计算 aux/z-loss 并挂到外层 loss，
> 导致 aux 对上游激活的梯度在 checkpoint 路径被静默丢失；修复后恢复到 1e-7 级，
> 并通过 PyT ckpt 对拍。
>
> 证据：`docs/measurements/parity_20261221/r34_ckpt_aux_raw.txt`；
> 脚本：`grad_ckpt_parity_probe.py`；测试：`tests/test_v3_grad_ckpt_aux.py`。
> V100 备份：`v3_train_cli.py.bak_r34_ckptaux`、`v3_pretrain.py.bak_r34_ckptaux`。

## 1. 现象（小模型 d128/L4/E2/CSA+attn_res，PyT sorted，fp32，step0）

`grad_ckpt_parity_probe.py`（PyT `gradient_checkpointing=True`；ORV `cfg["grad_ckpt"]=True`）：

| 对比 | loss_rel | gnorm_rel | grads n | max_abs | max_rel | mean_eq |
|---|---:|---:|---:|---:|---:|---:|
| **ORV ckpt vs ORV no-ckpt（修前）** | 0.0 | **1.638e-5** | 100 | **2.7935e-4** | **5.881e-3** | 1.70% |
| **ORV ckpt vs PyT ckpt（修前）** | 0.0 | 1.644e-5 | 92 | 2.7931e-4 | 5.881e-3 | 0.81% |
| PyT ckpt vs PyT no-ckpt | 0.0 | 0.0 | 100 | 1.341e-7 | 1.08e-5 | 10.0% |
| ORV no-ckpt vs PyT no-ckpt | 0.0 | 5.54e-8 | 92 | 1.788e-7 | 1.03e-5 | 4.42% |

修前 worst：`blocks.0.attn.v_down.weight` 2.79e-4、`blocks.0.attn.kv_down.weight` 1.15e-4、
`embed.weight` 7.5e-5、`blocks.0.attn.o_proj.weight` 5.18e-5、layer0 experts 4.2e-5。

**定位实验**：
- `include_aux=False` 时 ORV ckpt vs no-ckpt：gnorm **bitwise equal**，grads max_abs **1.04e-7**
  → 错误完全来自 **aux/z-loss**。
- 设 `TG_ATTNRES_CKPT_LEGACY=1`（走旧 `_checkpoint_layer`）同样 2.79e-4 → 不是 catt
  residual 数学或 `_checkpoint_layer_multi` 多输入问题（顺手验证的 xs 去重实验无变化，已回退）。
- 根因：`_mlp_half` 在 checkpoint **detached 前向**里计算 `aux_terms` 并把它加入外层
  loss；这些 term 依赖 `router`/`ln2`，但输入已 detach ⇒ **aux 对上游激活（含 layer0 attn 等）
  的梯度丢失**；反向重算时 `_mlp_half` 再次执行又会往 `aux_terms` 追加重复项（虽然不影响已建 loss 值）。
  PyT 的 checkpoint 重算其 aux 梯度是完整的（PyT ckpt vs no-ckpt 只有 1e-7），所以这是 ORV 专属 bug。

## 2. 修复（通用 checkpoint 能力，不改数学）

- `v3_train_cli.py`：新增模块级 `_CKPT_AUX_CTX`；`_checkpoint_layer` / `_checkpoint_layer_multi`
  在前向 `fn(x.detach())` 时置 `{"mode":"fwd_detach"}`；反向重算 `fn(x)` 时置
  `{"mode":"recompute","capture":[]}`。`bw` 中若捕获到 aux terms：
  - 以 `aux_sum = sum(capture)` 与主输出 **联合反传**：
    `_comb = (sub * g).sum() + aux_sum; _comb.backward()`（`(sub*g).sum()` 对 sub 的梯度
    逐元素就是 g；只建一次图，避免两个 backward 互相消费 `_parents`；g 若是 GpuBuf 先包成 Tensor）。
  - 否则保持原 `sub.backward(g)`。
  - 捕获完恢复原 ctx；旧调用/正常路径不变。
- `v3_pretrain.py::_mlp_half`：
  - `fwd_detach` 时：`aux_terms.extend([t.detach() for t in terms])`（只保留数值供 loss 值/日志；
    不留部分梯度图，避免与外层重复计）。
  - `recompute` 时：`capture.extend(terms)`（完整重算图，交给 checkpoint bw 反传）。
  - 其它（no-ckpt / 普通前向）：原样 `aux_terms.extend(terms)`。
- 语义：aux 从 **detached 前向的数值** 只取 value；其梯度完整地在 checkpoint 重算图内反传
  到参数与上游输入；主输出梯度仍按 g 反传。数学与 no-ckpt/PyT 相同。

## 3. 修复后（同一 probe，`r34_ckpt_aux_raw.txt`）

| 对比 | loss_rel | gnorm_rel | grads n | max_abs | max_rel | mean_eq |
|---|---:|---:|---:|---:|---:|---:|
| **ORV ckpt vs ORV no-ckpt** | 0.0 | **6.58e-8** | 100 | **1.229e-7** | 5.69e-4 | 9.08% |
| **ORV ckpt vs PyT ckpt** | 0.0 | **1.04e-8** | 92 | **1.416e-7** | 1.87e-5 | 4.14% |
| PyT ckpt vs PyT no-ckpt | 0.0 | 0.0 | 100 | 1.341e-7 | 1.08e-5 | 10.0% |
| ORV no-ckpt vs PyT no-ckpt | 0.0 | 5.54e-8 | 92 | 1.788e-7 | 1.03e-5 | 4.42% |

- ORV ckpt vs no-ckpt：max_abs 2.7935e-4→**1.229e-7**（约 2270×），gnorm rel 1.64e-5→**6.58e-8**。
- ORV ckpt vs PyT ckpt：max_abs 2.79e-4→**1.416e-7**，gnorm rel 1.64e-5→**1.04e-8**。
- 测试：新增 `tests/test_v3_grad_ckpt_aux.py`（tiny 2 层 CSA+aux）**1 passed**；
  `test_ckpt_parallel_calls.py` 2 passed、`test_grad_ckpt_layers.py` 11 passed、
  `test_checkpoint_grad.py` 2 passed；13 文件 **77 passed, 1 failed**（无关 `test_schedule_cfg_and_resume_check`）。
- 该修复对生产 `grad_ckpt=1` 的 aux 梯度正确性是必需；此前无 ckpt 的 1.5B 2-step 对拍不受影响。

## 4. 负结果：RoPE 表 GPU 路径（已回退，不入库）

为压 hidden 残差，本轮尝试将 RoPE cos/sin 表改为 ORV CUDA `powf(theta,j)` + `cosf/sinf`
（新增 `pow_base_scalar` / `rope_cos_sin_gpu` 临时补丁），实测（`rope_table_exact_probe.py`）：

- GPU kernel 表 vs **CUDA 构造**的 PyTorch `RotaryPositionEmbedding` 表：**bitwise 1.0**。
- 但生产 trainer `train_v3.py:191` 为 `M.TGAIV3Model(cfg).to(self.dev)` ⇒ RoPE buffer 在
  **CPU 上计算**再 `.to(cuda)`；vs 生产 CPU 表：GPU kernel eq 0.834–0.859，
  而原 numpy 表 eq 0.878–0.889（更好）→ GPU 路径是**退化**，已全部回退（`.bak_r34_rope`）。
- 根因：PyTorch CPU `cos/sin`（向量化 Sleef 路径）与 CUDA `cosf/sinf`、numpy 均差 1 ulp；
  要逐位需复刻 torch CPU Sleef，收益仅 ~1e-7 且 Round22 已证 attention 残差由 SDPA 主导。
- 结论：**不采用 GPU RoPE 表**；保留原 numpy 表；该实验作为负结果记入
  `r34_rope_negative_raw.txt`，不再占用后续 round。

## 5. 文件/状态

- 修改：`python/tgai_go/train/v3_train_cli.py`、`v3_pretrain.py`；新增 `tests/test_v3_grad_ckpt_aux.py`。
- 备份：V100 `v3_train_cli.py.bak_r34_ckptaux`、`v3_pretrain.py.bak_r34_ckptaux`；
  RoPE 实验备份 `.bak_r34_rope`（已回退）。
- 未 push、未发版；V100 空着，推理仍停着。
