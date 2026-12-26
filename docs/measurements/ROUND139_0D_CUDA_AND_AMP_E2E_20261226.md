# R139 — 0-d CUDA 张量 shape bug 修复 + V100 真 AMP 端到端（autocast fp16 GEMM + GradScaler + AdamW）

> 为做「autocast + GradScaler 端到端」探针，先撞上 `cross_entropy(CUDA)` 返回 shape (1,) 的 bug →
> 定位到 **0-d CUDA 张量整体变 (1,)**（numpy `ascontiguousarray` 语义）→ 修。然后完成 AMP 端到端验证。

## 1. 0-d CUDA shape bug

**发现**：V100 探针：`T.nn.functional.cross_entropy(cuda_logits, y).shape == (1,)`（CPU 是 `()`），`float(loss.to_numpy())` 报
"only 0-dimensional arrays can be converted"。再探：
- `T.tensor(np.asarray(2.0, np.float32)).shape == ()`，但 `.cuda().shape == (1,)`
- `T.Tensor(np.asarray(2.0), device="cuda").shape == (1,)`
- `rt.h2d(np.asarray(2.0))` 的 `shape == (1,)`

**根因**：numpy `np.ascontiguousarray(0-d array)` 返回 **shape (1,)**。两处：
1. `cuda.py: h2d()` 的 `src = np.ascontiguousarray(np.asarray(arr), dtype=dtype)`
2. `Tensor.__init__` 的 cuda 分支 `arr = np.ascontiguousarray(np.asarray(data, dtype=np.float32))`

**修复**：`_raw if _raw.ndim == 0 else np.ascontiguousarray(_raw)`（0-d 本就无需连续化）。
**修后 V100**：`.cuda().shape == ()`；`T.Tensor(0d, device="cuda").shape == ()`；CE → shape `()` 值 0.40760612；
`x.mean()/x.sum()` 仍 `()`。回跑全部 CUDA 测试（R133/R135/R136/R137/R138 + stats/indexing/softmax/elementwise/
shape_view/adamw）**61 passed**（无回归）。
回归测试：`tests/test_cuda_0d_shape_r139.py`（2 tests）。

## 2. V100 真 AMP 端到端：autocast fp16 GEMM ＋ GradScaler ＋ AdamW

配置：B=1024, D=512, H=512, V=512（满足 ORV CUDA autocast 非转置 2D 的 `M*K*N >= 2^28` 门槛）；
模型 `h=relu(x@W1); logits=h@W2; CE`；AdamW lr=1e-3；3 步；同初始权重。

| 运行 | step0 | step1 | step2 | scale（3 步后） |
|---|---:|---:|---:|---|
| ORV fp32 | 6.238142 | 6.202179 | 6.166810 | – |
| ORV autocast fp16 | 6.238142 | 6.202179 | 6.166808 | – |
| **ORV autocast + GradScaler** | 6.238142 | 6.202179 | 6.166811 | **65536**（3 步 ok，skipped 0） |
| torch fp32 | 6.238143 | 6.202180 | 6.166809 | – |
| torch amp16 + GradScaler | 6.238281 | 6.238281 | 6.203125 | 65536→**32768**（step0 overflow → skip/backoff） |

- ORV autocast 只把 GEMM 输入舍入 fp16（fp32 累加/输出）→ 误差比 torch amp16 小，3 步无 overflow。
- torch amp16 第一步就 overflow（scale 65536→32768）并跳过一步 → 轨迹与 ORV 不可直接逐位比。
- ORV autocast vs fp32 的 loss 差很小（第 2 步 6.166808 vs 6.166810）；logits 数值差 >0 且 rel < 5e-3（测试断言）。

### 测试（`tests/test_amp_cuda_e2e_r139.py`，4 tests，V100 全过）

1. `test_cuda_autocast_fp16_gemm_engages`：fp32 vs autocast logits 有差且 rel<5e-3；
   **lazy_T 路径 `x @ W.T`**（K,N≥512）→ `_FP16_HITS[0] > 0`；非转置 2D 路径不打该计数器（用数值差验证）。
   （首跑失败：误以为非转置也计数 → 改测试用 lazy_T 计数 + 非转置看数值差。）
2. `test_cuda_gradscaler_autocast_steps_and_loss_decreases`：3 步 `scaler.scale(loss).backward(); step; update` 均 True；
   `steps==3, skipped==0, scale==65536`；loss 6.238→6.166 下降；参数全部 finite。
3. `test_cuda_gradscaler_overflow_skips_step_and_backs_off`：注入 inf 梯度 → `step` 返回 False、`skipped==1`、
   scale 65536→32768、权重未变；`update()` 不重复 backoff；之后正常 step 成功（steps==1，scale 保持 32768）。
4. `test_cuda_gradscaler_state_dict_tg_roundtrip`：growth_interval=2 → 2 步成功后 scale 131072；
   state_dict → `tg_save` → `tg_inspect()["mode"]=="safe"` → `tg_load` → 新 GradScaler.load_state_dict →
   scale / steps / growth_interval 一致。

**V100**：`tests/test_cuda_0d_shape_r139.py + tests/test_amp_cuda_e2e_r139.py` → **6 passed**（5.0s）。
本地（无 CUDA）：6 skipped。

## 3. 边界

- 只修了 `h2d` 与 `Tensor.__init__` 的 cuda 分支；别处 `ascontiguousarray` 若吃 0-d 仍可能升维（未审计）。
- AMP e2e 是小 MLP，不是 Qwen 全模型；本轮没测显存/速度数字（不声称）。
- overflow 用「注入 inf 梯度」模拟，不是真实 fp16 溢出；torch amp16 的 overflow 是真实发生的。
- autocast 目前只覆盖 matmul（2D 非转置、lazy_T、3D bmm 门槛）；其它算子仍 fp32。
- torch amp16 与 ORV amp 的轨迹差异（torch skip 一步）是语义差（更激进的低精），不算 bug。
