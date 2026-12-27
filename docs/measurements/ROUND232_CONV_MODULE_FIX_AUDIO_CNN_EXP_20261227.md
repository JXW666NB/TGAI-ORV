# R232 — 嵌套层模块注册修复 + conv2d CUDA im2col 向量化（31×）+ 音频 CNN 端到端实验

接 R231（新增 `grid_sample` 等算子）后，按「补算子做实验」跑一个 V100 上的端到端音频分类实验
（ORV `mel_spectrogram` → `power_to_db` → CNN → `cross_entropy`，与 PyTorch 同初值/同数据对照）。
实验过程中发现并修掉两个真实阻碍：

## 1. 发现与修复

### 1.1 `nn.Conv*` / `GroupNorm` / `AdaLNZero` / `Upsample` 不是 `nn.Module` 子类 → 嵌套后参数丢失

**现象**：把 `T.nn.Conv2d` 嵌进自定义 `nn.Module`（`AudioCNN.c1/c2`）后：

- `AudioCNN.parameters()` 只返回 `fc` 的 2 个参数（`conv` 权重不在列表里）；
- `move_module(model, "cuda")` 只搬了 `fc` 的参数，`conv1` 权重留 CPU → 前向在 CUDA `matmul` 报
  「matmul 不能混用 CPU 和 CUDA 张量」；
- `state_dict()` 也缺 `c1.*/c2.*`。

**根因**：`conv.py` 的 `Conv2d/Conv1d/Conv3d/ConvTranspose2d`、`norms.py` 的 `GroupNorm/AdaLNZero`、
`interp.py` 的 `Upsample` 都是普通 `object` 子类（自带 `parameters()`/`__call__`），不是 `nn.Module`。
`Module.__setattr__` 只把 `Parameter` 或 `Module` 实例登记到父模块，因此普通 object 子模块不会被
`named_parameters()`/`_mods` 递归收集。

**修复**（`python/tgai_go/train/conv.py`、`norms.py`、`interp.py`）：

- 7 个类改为 `nn.Module` 子类；`__init__` 调 `super().__init__()`；`__call__` 改为 `forward`
  （继承 `Module.__call__` → `forward`，行为不变）；原有自定义 `parameters()` 保留（对直接调用兼容）。
- 修复后嵌套模块：`named_parameters()` 含 `c1.weight/c1.bias/gn.weight/gn.bias/fc.weight/fc.bias/ada.mod.*`，
  `state_dict()` key 一致并可 `load_state_dict` 往返；`train()/eval()` 递归；`move_module(..., "cuda")` 把
  嵌套 conv 权重一起搬走，CUDA 前向/反向正常（`tests/test_module_conv_fixes_r232.py` 实测）。

### 1.2 `conv2d` CUDA 的 `_im2col_index_np` 是 Python 六重循环 → 训练 step 810 ms

**现象**：R232 音频 CNN（N=32, 输入 40×101, conv 1→8→16, k=3）在 V100 上 ORV 训练 **810.8 ms/step**，
PyTorch 6.4 ms/step（127×）。定位：`_conv2d_cuda_single` 每次前向/反向调用 `_im2col_index_np`，
旧实现 6 层 Python 循环构造 `N*OH*OW*C*kh*kw` 索引（本形状 fwd 约 3.5M 次迭代，backward 再重算）。

**修复**（`conv.py`）：改为 numpy 广播向量化 + 按 shape 缓存（16 条）：

- 列序严格保持 `[N, oh, ow, C, kh, kw]`（与 `_im2col` / `_col2im` 一致）；
- 与旧 Python 循环参考实现在 4 组配置（含 padding/stride=2/dilation=2）上 **idx 与 mask 逐元素相等**；
- 实测同一音频 CNN 训练 step：**810.8 ms → 25.97 ms（31.2× 提速）**；ORV vs PyTorch loss 仍几乎逐位一致。

> 这是对已有 CUDA conv2d 组合实现（`_im2col_index_np` + `gather_flat` + matmul）的索引构造优化，
> 不是新 CUDA 内核；大 kernel/大 batch 仍慢于 cuDNN（见 §3 诚实边界）。

## 2. R232 端到端实验：合成 4 类音频分类（V100，ORV vs PyTorch）

脚本：`tools/exp_r232_audio_cnn.py`；结果 JSON（本地 staging）：`r232_exp.json`。

- **数据**：16kHz / 1.0s 合成 4 类：低频音（180–300Hz + 谐波）、高频音（650–1100Hz + 谐波）、
  chirp（200–420Hz → 900–1500Hz）、带限噪声（14 个随机正弦 120–1800Hz）；随机相位/包络/增益/白噪；
  train 320 / val 96（各类均衡，固定种子，val 独立种子）。
- **前端（ORV）**：`T.mel_spectrogram(wave, sample_rate=16000, n_fft=512, win_length=512,
  hop_length=160, n_mels=40, power=2.0, center=True)`（R228）→ `T.power_to_db(mel, top_db=80.0)`（R231）
  → 用训练集全局 mean/std 标准化 → `[N,1,40,101]`。V100 上 320+96 条波形算特征 **224 ms**（一次）。
- **模型（1316 参数）**：`Conv2d(1→8,k3,p1) → ReLU → AvgPool2d(2,2)（R230 切片快路径）
  → Conv2d(8→16,k3,p1) → ReLU → AdaptiveAvgPool2d((1,1))（R230 gather 计划） → Linear(16→4)`。
- **训练**：AdamW(lr=3e-3, wd=1e-4)，batch 32，**400 steps**；ORV 与 PyTorch 使用**相同初始权重**
  （由 numpy 固定种子生成后分别载入）与**相同批次索引序列**（`step_batches` 预生成）。

**结果（V100，torch 2.6.0+cu124，`CUDA_LAUNCH_BLOCKING=1`）**：

| 指标 | ORV | PyTorch |
|---|---|---|
| loss（step 0 → step 399） | 1.3922 → **0.2090** | 1.3922 → **0.2089** |
| val accuracy（96 样本） | **97.9%**（94/96） | **97.9%**（94/96） |
| step 耗时（ms/step，含小模型主循环） | 24.27 | 2.22 |
| 同初值 loss 轨迹最大绝对差 / 末步差 | **1.23e-4 / 1.90e-5** | — |
| val acc 差 | **0.000** | — |

结论：
1. ORV 原生音频前端（mel + dB）+ CNN 训练闭环在 V100 上**真实收敛**（loss 1.39→0.21，val acc 97.9%）；
2. 同初值/同数据下 ORV 与 PyTorch **loss 轨迹几乎重合**（max|Δloss|=1.23e-4，final 1.9e-5），
   验证了 R228（mel）/R231（power_to_db）/R230（pool 快路径）/R231 前向反向与训练更新的正确性；
3. 速度上 ORV 该 tiny model 仍约 **10.9× 慢于 PyTorch**（24.27 vs 2.22 ms/step）；修 im2col 后已从
   810.8ms/step（127× 慢）降下来 31×，剩余差距主要来自 conv2d CUDA 的 gather+matmul 组合、
   Python 侧索引 h2d/算子调度， vs cuDNN。

> 早先 30 步/lr=1e-3 的试跑：loss 1.3922→1.3584、val acc 39.6%（ORV 与 PyTorch 仍逐位一致），
> 仅说明步数/学习率不足，未用于结论；150 步/lr=3e-3 中间点：loss 0.6605、acc 68.8%。
> 以上均在 V100 实跑。

## 3. 验证记录

**本地（Windows，torch 2.13.0+cpu / torchaudio 2.11）**
- `pytest tests/test_module_conv_fixes_r232.py -q` → **8 passed, 1 skipped**（skip=CUDA 项）
  - 7 类模块均为 `nn.Module` 子类；嵌套 Net 的 `named_parameters`/`state_dict`/`train()/eval()`；state_dict 往返；
    Conv1d/Conv3d/ConvTranspose2d 嵌套收集；`_im2col_index_np` 向量化 vs 暴力参考 4 配置 idx+mask 全等
- 全量相关回归（conv/group_norm/layernorm/interp/多模态/multimodal_data/diffusion_dit/R226/R228/R229/R230/R231/pool）
  → **250 passed, 1 skipped**
- R231 本地测试复跑 **29 passed**

**V100（driver 580.88，torch 2.6.0+cu124，`CUDA_LAUNCH_BLOCKING=1`）**
- `pytest tests/test_module_conv_fixes_r232.py -q` → **9 passed**（含嵌套 Conv/GroupNorm/Linear `move_module("cuda")`
  前向与反向）
- `pytest tests/test_r231_cuda.py tests/test_vision_video_ops_cuda_r229.py tests/test_audio_ops_cuda_r228.py
  tests/test_audio_ops_r228.py tests/test_vision_video_ops_r229.py tests/test_patch_grid_ops_r231.py
  tests/test_conv_transpose1d_fast_r230.py -q` → **135 passed, 1 skipped**（skip=R228 CPU 音频测试需 torchaudio）
- `python tools/op_healthcheck_r230.py --math` → **MATH SUMMARY: 41/41 OK**（conv 改动后复跑）

## 4. 诚实边界与下一步

- 实验是**合成数据 + tiny CNN（1316 参数）+ 单种子**，证明的是「前端+训练闭环正确、可收敛、与 PyTorch 对齐」，
  不等于真实语音任务/大模型性能；没有做超参搜索或多种子方差。
- step 耗时含大量小 batch Python/调度开销，不是稳态吞吐基准；ORV 仍落后 PyTorch ~10.9×，且未测更大模型/更大 batch。
- 修复只覆盖了常见层模块（Conv1d/2d/3d/ConvTranspose2d、GroupNorm、AdaLNZero、Upsample）；`mla.MLA` 等其它
  `object` 类未改（未在本次实验路径上）。
- conv2d CUDA 仍是 `im2col 索引 + gather_flat + matmul` 组合（无原生内核）；本轮只把主机侧索引构造向量化+缓存。
  下一步候选：缓存 CUDA 侧索引、减少 h2d、用 `R231 unfold` 统一 conv im2col / 原生 im2col+GEMM 内核；
  用真实小语料（ESC-50 等）与更长训练复验实验。
