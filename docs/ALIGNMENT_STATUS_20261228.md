# TGAI ORV 对齐现状审计（2026-12-28，R241 + R242）

> **2026-12-29 更新**：R249 后的最新三问复审见 [`PROGRESS_REVIEW_R250_20261229.md`](PROGRESS_REVIEW_R250_20261229.md)；
> R248 时点快照见 [`PROGRESS_REVIEW_20261229.md`](PROGRESS_REVIEW_20261229.md)（R243 后端能力契约、R244–R247 V100 硬件恢复、R248 `.TG` 解包路径安全修复与新审查发现）。
> 本文保留为 R241/R242 时点的详细审计底稿。

> 面向问题：① 与 PyTorch 的算子/模型/速度/数学对齐到哪；② `.TG` 是否对齐 `.pt`；
> ③ 新算子/新功能是否建立在后端抽象上；④ 单卡能否替代 PyTorch（新项目选型）。
> 口径：**已验证** = 仓库内有测试/实测且本轮复核；**部分** = 有实现/数学验证但缺端到端或条件不满足；
> **未验证/未实现** = 没有可复现证据，不当作能力。HEAD 基线 `e58f7cf`（R241），R242 为本轮修复。

## 0. 一句话结论

- **不是 PyTorch 的通用替代品**。在**受控单卡 LLM/MoE 训练**（已验证配方）上可用，V100 同 fp32 端到端约 1.01× PyT；
  但算子级速度不齐、AMP 质量未闭环、多模态/扩散只是最小骨架、TTS/STT/OCR 完全缺失、ROCm/Vulkan 训练后端未实现。
- **`.TG` 对常见 `.pt` 用途（state_dict/checkpoint/optimizer/任意对象/安全加载/互转）基本对齐**；但不是 `.pt` 二进制兼容格式，
  TorchScript、view/stride 元数据、`tg_pt` 的 bf16 等有明确边界。
- **新功能不在统一后端抽象上**：`backend.py` 只覆盖旧 dense 核心的 79 个方法；R226–R242 新算子与原生内核直接绑 CUDA/NVRTC。
- **单卡选型**：只适合“模型结构明确、训练配方在已验证范围内、愿意按 ORV API 重写/验收”的新项目；
  不能承诺任意 PyTorch 项目可直接替换，也不能承诺前沿多模态/扩散/语音/OCR 训练。

---

## 1. 算子、模型、速度、数学对齐

### 1.1 已实测可做的训练/组件

| 能力 | 实测证据 | 状态 |
|---|---|---|
| Qwen2.5-0.5B / Qwen3-0.6B 前向对齐 HF | logits rel 4.816e-6 / 4.294e-6 | 已验证 |
| Qwen2.5-0.5B / Qwen3-0.6B 微调 | 60 步留出 loss −50.0% / −53.2%（`docs/STATUS.md` §一，历史实测） | 已验证（旧版） |
| 自研 V3 1.5B MoE 满配置 | V100：B4×48/seq1024，3 步 fp32 96.83s；PyT fp32 95.69s（1.012×，3 步噪声内）；同配置 5090 数据见 R52 | 已验证（fp32） |
| 注意力/位置参考块 | MLA（含 gated/sink）、GQA/varlen、YaRN/LongRoPE、ALiBi、gated delta、selective SSM、AdaLN-Zero | 单块已验证；**未接完整前沿模型训练** |
| 最小图文 VLM | `multimodal.py::TinyVLM`（ViT→MLP projector→融合 Transformer→文本 CE）；CPU+V100 CUDA fwd/bwd 与 6 步训练 loss 4.12→1.67；npz 分片/变长 mask/`.TG` ckpt | **最小骨架**，非原生多模态 LLM |
| 最小图像 DiT | `diffusion_dit.py::DiT`：pixel-space、无条件 ε 预测、AdaLN-Zero、DDIM eta=0；CUDA fwd/grad 与 3 步训练实测 | **无条件玩具** |
| 扩散基础原语 | `diffusion.py`：linear/cosine/scaled_cosine/sigmoid schedule、q_sample、DDIM、timestep embedding、masked diffusion 权重 | 已验证（CPU 数学） |
| 音频 DSP | `audio_ops.py`：窗、FFT/STFT/iSTFT/Mel、dB；V100 R230 体检数学通过；R241 后 stft_mag/stft_power/istft 快于 torch | 已验证 |
| 音频分类实验 | R232/R234：合成数据 4 类 CNN（1316 参数），ORV vs PyT loss/acc 对齐；R234 后 4.58 ms/step vs PyT 2.20（2.08×） | 玩具实验，非真实语音任务 |
| 视觉/视频算子 | conv1d/2d/3d、conv_transpose1d/2d、pool/adaptive pool、GroupNorm/InstanceNorm、interpolate/bicubic/area、grid_sample、unfold/fold | 算子级已验证；**无完整视觉/OCR 模型** |

### 1.2 明确没有 / 不完整（不能对外说“可以训练前沿模型”）

- **TTS / STT / ASR / OCR**：全仓库非文档文件搜索 `ocr|tts|stt|whisper|asr|speech` **0 命中**；没有实现、没有测试、没有数据/评测。
  音频只有 DSP 前端与音频分类玩具，不是语音合成/识别。`src/mm/` 有 forward-only 的 C 推理模块（AudioCodec/DiT/VAE/图像音频输出），
  无 backward、未接训练，不能算 TTS/STT/OCR。
- **扩散图像生成**：缺 VAE/latent 空间训练、text/class conditioning、CFG、EMA、真实图像数据集与 2048+ 规模 DiT；当前只有
  像素空间无条件 DiT 玩具。音频/视频扩散无实现。
- **扩散语言模型**：只有 masked diffusion 概率/权重原语；无 LLaDA/Dream 级模型与训练验证。
- **原生多模态 LLM**：`TinyVLM` 缺真实图像 decode/图文配对管线、预训练视觉塔、对比/ITM 目标、多图交错样本、
  grad ckpt/AMP/DP 接入与评测；目前只有文本 CE。
- **其他前沿要素**：无 FP8 训练、无 MTP、无 DeepSeek Sparse Attention；gated delta / selective SSM 是参考实现不是精确 KDA/Mamba-2；
  group-limited 路由 helper 未接 `nn.MoE`；`nn.CausalSelfAttention` 仍强制 `d_head=d_model//n_heads`；
  SDPA lowmem 仅 `dh==64` 且不接受 mask（加掩码走物化路径）；无高阶 AD / vmap / torch.compile。
- **全量 parity 未建立**：`OP_COVERAGE.md` / `CAPABILITY_AUDIT.md` 是旧快照（例如仍写 `tril` 缺、测试 118 个；当前 `tests/test_*.py` 348 个），
  不能当作当前 98% 覆盖率的证明。`tools/op_healthcheck_r230.py` 只覆盖 41 个 math/30 个 speed 条目；
  大量新增 op 靠各轮 `tests/test_*` 对拍。**没有自动生成的全 PyTorch 算子 parity 门禁。**

### 1.3 数学对齐

- V100 `tools/op_healthcheck_r230.py --all`：**MATH 41/41 OK**（R241 复跑）。
- R233–R241 组合 CUDA 回归 **45 passed**；本地相关回归 **249 passed / 2 skipped**。
- R242 修复一个真实 SDPA 语义缺口：布尔 `attn_mask`（PyTorch：True=可见）此前未按 bool 语义转换（实测 0/1 掩码被直接相加，rel≈0.84）；
  现转成加性 0/-inf，且 4D 输入的 `[B,H,S,S]`/`[B,1,S,S]` 掩码会先广播展平。`tests/test_sdpa_mask_r242.py`
  本地 3 CPU 通过 / 2 CUDA skip；含既有 SDPA/ALiBi/多模态/segmask 的关联回归 **31 passed / 2 skipped**；V100 组合回归 **15 passed**（含 CUDA bool mask 与多模态 CUDA 回归）。
- 边界：上述只证明被覆盖的 op/shape/dtype；**不证明任意 PyTorch 模型/边界/NaN/空张量/非连续/别名语义全对齐**。
  `T.tensor(bool_array)` 默认仍是 float32（需 `dtype="bool"`），CUDA 端显式 `T.tensor(..., dtype="bool")` 构造仍是 float32（bool CUDA 只由比较/逻辑算子产生）；这是迁移坑。
- SDPA 仍只支持加性浮点 /（R242 起）布尔掩码；无任意 head_dim flash；`sdpa_lowmem` `dh=64` 硬约束。

### 1.4 速度（V100，torch 2.6.0+cu124）

| 口径 | 结果 | 解释 |
|---|---|---|
| V3 1.5B 满配置 fp32（R180） | ORV **96.83s** vs PyT **95.69s**（mean 1.012×；median 1.077×；3 步） | 同精度端到端基本打平（3 步噪声内） |
| V3 AMP（R181/R195） | ORV `--amp gemm` **70.96s** vs PyT amp16 **57.21s**（**1.24× 慢**） | 速度未对齐；默认 `min_out=262144` 10 步 loss gap 累积到 1.44e-2（PyT ≤6e-4），质量未过 |
| AMP 调参（R203/R243） | `min_out=5e6` 单步：总 gnorm 比 1.0068、median 0.27%；R243 blocking 前 7 步 loss 差 +5e-5→+1.27e-3（默认 262144 同步 +7.3e-3） | **10 步仍未闭环**：R243 step7 崩（`ewise_add_v4` rc=700，ECC=0）；acc1 10 步通过但 acc2 两次 step0 `cublasSgemm_v2 rc=13`；当前 V100/580.88 不稳定，5e6 未设为默认 |
| R230 30 项算子体检（R241） | median **1.49×**；8/30 ≤1.1×；13/30 >1.5×；6 项快于 torch | 不是“算子级全面对齐” |
| 快项 | stft_mag **0.63×**、stft_power **0.55×**、istft **0.62×**、avg_pool3d 0.91×、unfold 0.83×、interpolate area 0.96×；rfft/fft 1.3×、mel 1.1× | R238–R241 原生 FFT/STFT/快切片收益 |
| 慢项 | pixel_shuffle/pixel_unshuffle 2.9×、conv_transpose1d 2.77×、threshold/reciprocal/hardswish/hardsigmoid 2.5–2.7×、hypot 2.1×；conv2d 1.9–3.1×（R234）；音频 CNN 2.08×（R234） | 一元固定开销、conv 非 cuDNN 级、视觉/音频端到端仍有差距 |

结论：**“速度与 PyT 对齐”只在 V3 1.5B fp32 这一验证配置上成立；AMP 未对齐，算子/视觉/音频不全面对齐。**

---

## 2. 训练保障措施

| 项目 | 现状 | 证据/边界 |
|---|---|---|
| 梯度检查点 | ✅ 验证：数值与不检查点一致；B=4/S=512 0.5B 峰值 29.92 GiB→19.97 GiB；seq1024 1.5B 可跑 | `AMP_PLAN.md` §11、`GRAD_CKPT_ASSESSMENT.md`、`test_qwen_grad_ckpt.py`、`test_v3_grad_ckpt_aux.py`；**不缓存原始激活** |
| 梯度累积/裁剪/续训 | ✅：accum=48 已验证；R52 修了 checkpoint 内 MoE aux/z-loss 未按 1/accum 缩放的 bug；checkpoint/resume 轨迹一致 | `CHANGELOG.md` R52、`test_accum.py`、`test_resume.py`、`test_v3_grad_ckpt_aux.py`；改过 accum 需重验 |
| 优化器/调度 | ✅ AdamW/LAMB/Muon/Lion/SGD/Adafactor 等；state_dict 往返、与 torch AdamW 对拍 | `test_optimizer_parity.py`、`test_optim_state_dict_r132.py` |
| 确定性 | ✅ `TG_DETERMINISTIC=1` 下 v3_pretrain 两次独立进程 20 步 loss/gnorm 逐位相同（同机同驱动） | `DETERMINISM.md`；MoE `moe_permute`/CUDA Graph 路径与 cuBLAS 极端形状未保证 |
| GradScaler / AMP | ⚠ 部分：`GradScaler` API/状态机/overflow skip 可用；AMP 仅 GEMM 输入 fp16（参数/激活/梯度全 fp32），默认门槛下 10 步质量漂移；5e6 前 7 步明显更贴 fp32 但 10 步被 V100 不稳定打断；无激活低精存储/不省显存；bf16 CUDA 未做 | `amp_api.py`（docstring 明说非 torch.autocast）、`ROUND195`、`ROUND203`、`ROUND224`、`ROUND243`；不能称“真 AMP 已补齐” |
| 数据并行 | ⚠ 部分：2×5090 NCCL/host overlap 实测 seq512 1.10×、seq2048 1.25×（不线性）；2-rank 正确性/逐位一致；更早 2×3090 1.99× 数字已撤回 | `DP_OVERLAP_2026-11-21.md`、`DIST_CORRECTION_2026_11_18.md`；单卡不需要 |
| FSDP/ZeRO/TP/PP/CP/EP | ⚠ 参考/CPU 多进程 same-math 通过（`fsdp.py`/`zero1.py`/`parallel_linear.py`/`pp_schedule.py`/`context_parallel.py`/`expert_parallel.py`）；**未接生产训练、无 GPU/NCCL 实测** | `PROCESS_GROUP_PROTOCOL_20261222.md`、`ROADMAP_PRODUCTION_PARITY_20261222.md` |
| 多卡现状 | 单卡 V100 是当前主战场；5090 已失效 | AGENTS.md 环境事实 |

结论：**单卡核心训练保障大部分可用且经实测；AMP 质量/速度与分布式训练保障未完成，不能写“保障措施完成”。**

---

## 3. `.TG` 是否对齐 `.pt`

**定位**：`.TG` 采用双模——TG4 推理模型容器 + TGArchive 通用对象归档（同一 TG4 容器里的 `OBJ`/`PKL`/`OPT` section）。
**不是 `.pt` 的二进制兼容格式**；`torch.load(".TG")` 不可用；通过 `tg_pt.py` 做受支持对象的互转。

| `.pt` 常见用途 | `.TG` 对应 | 状态 |
|---|---|---|
| state_dict / checkpoint dict / 标量、tuple、None、OrderedDict | `tg_save` safe `OBJ`；`tg_load` | ✅ 已验证 |
| optimizer state（含 0-d step） | `tg_save(..., optimizer=)` → `SEC_OPT`；`tg_load(with_optimizer=True)` | ✅（`test_tg_model_opt_r215.py`） |
| 整个 ORV 模型 | `tg_save_model/tg_load_model`：safe class+config+state_dict；`tg_save(path, module)` 走 PKL 整对象 | ✅ ORV 模型；非任意 torch `nn.Module` |
| 任意 Python 对象、共享引用/循环引用 | `allow_objects=True`（pickle）；safe 支持 ndarray/基础容器/ref | ✅；PKL 与 `torch.load(weights_only=False)` 同信任边界 |
| `weights_only=True` 默认安全 | `tg_load` 默认 `weights_only=True, allow_objects=False`，遇 PKL 先拒；毒丸测试 | ✅ |
| map_location（str/dict/callable）、`mmap=True`、file-like | 已支持 | ✅（R214/R218/R219） |
| 原子写 | `.tmp` + `os.replace`（path 形式）；file-like 无法原子替换 | ✅ path；⚠ file-like |
| `.pt ↔ .TG` | `tg_pt.tg_to_pt` / `pt_to_tg` | ✅ tensor+基础容器；**bf16→fp32**；`torch` 自定义对象需 `weights_only=False` + `allow_objects=True` |
| `.TG → GGUF / HF` | `tg_export_gguf`（f32/f16/q8_0）、`tg_export_hf_dir` | ✅ dense Llama/Qwen2/Qwen3；**MoE 明确拒绝**；tiny/部分 V100 llama.cpp 加载；非通用转换器 |
| 非连续 stride / 共享 storage 视图元数据 | 只保存 C-order 值；stride/storage_offset/共享 storage 不保留 | ⚠ 值语义一致，视图元数据丢失 |
| `state_dict._metadata` | 未保存 | ⚠ 可忽略 |
| TorchScript `.pt`（`torch.jit.save`） | 不支持 | ❌ 范围外 |
| 实 `.pt` 验收 | V2.7 `last_step.pt` 61.6 MB → TG → 回 .pt，81 model tensors / 62 optimizer entries / config 0 mismatch | 文档 R219 有记录；本轮该用例因缺文件 skip |

测试：本轮定向跑 TG 相关套件 **65 passed / 1 skipped**；另有 **7 failed** 均因仓库缺测试辅助脚本 `tools/tg_check.py`、`tools/set_tg_version.py`（`tests/test_tg_check.py`、`tests/test_tg_version_bump.py`），不是 TGArchive 读写路径失败。
结论：**“常见 `.pt` 用途基本对齐并可互转”成立；“完全等价于 `.pt` / 任意 torch 模型无缝替换”不成立。**

---

## 4. 新算子/新功能是否建立在后端抽象上

**不是。只有旧 dense 训练核心路径走了 `backend.py` 抽象。**

- `backend.py`：79 个接口方法（54 core + 8 fallback + 17 optional）；`backend.available()` 当前只有 `['cuda']`；
  `backends/` 只有 36/54 core 的 `numpy_ref.py` 模板；ROCm/Vulkan 无训练后端实现/注册。
- 新算子 R226–R242 与新原生内核：直接经 `tgai_go.train._cuda()` → `CudaRuntime` / NVRTC / cuBLAS；
  `native_kernels.py` 中 176 处 `_cuda()`/`rt.*` 引用，11 组 `r233_*.cu` 源码；**没有 `backend.get()` 分派**。
- **R243 起**：`backend.py` 增加 `EXTENSION_CAPABILITIES`/`capabilities()/supports()/require_capability()`，
  `native_ready()` 先过 `native_kernels` 能力闸门。这是**能力契约的第一步**，R226–R242 算子尚未全部改为按后端分派。
- `TG_NO_NATIVE=1` / 编译失败/非 f32 时回退到旧 Python 组合实现或通用 `index_gather`/host fallback——是**同后端回退**，不是另一后端执行。
- Vulkan：只有插件级 elementwise（`ops_vk_ops`/`VulkanCompute`，预编译 SPIR-V / GLSL）与推理引擎 Vulkan 内核；**训练后端 0 个内核**（`ROADMAP_CUDA_TO_VULKAN.md`、`VULKAN_BACKEND.md`）；旧 `VULKAN_BACKEND.md` 里核显 elementwise 比 numpy 慢 20–150×，只证明 compute 通路正确。
- ROCm：只有 `BACKEND_PORTING.md` 的移植指南与设想；无实现、未验证。
- README 原文“同一份代码也支持 CPU 与 Vulkan 后端”容易误解为可训练——本轮已改为准确表述。

结论：**框架层有接口雏形，但新原生算子/多模态/音频新功能不是后端无关的；接 ROCm/Vulkan 训练需要重写这些内核层，工作量实质。**
