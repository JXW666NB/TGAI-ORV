# TGAI ORV 复盘复审（R250，2026-12-29）：R249 之后的三问审查与生产力路线

> 口径：**已验证** = 有测试/实测且本轮复核；**部分** = 有实现/数学验证但缺端到端或条件不满足；
> **未实现/未验证** = 没有可复现证据，不当作能力。
> 基线 HEAD `e8df382`（R249 P0/P1 已提交）；本轮为**只读审计 + 回归复跑**，未改功能代码、未启动 V100 训练或产线服务。
> 前序：`PROGRESS_REVIEW_20261229.md`（R248 时点快照）、`R249_P0_P1_20261229.md`（R249 交付）、
> `PARALLEL_STATUS_20261229.md`、`BACKEND_PORTING.md`、`TG_PT_ALIGNMENT.md`、`ALIGNMENT_STATUS_20261228.md`（底稿）。

## 0. 一页结论

**你校准后的总目标（本复盘评价口径）**：不是在当前资源下立刻全量训练 K3/V4.1 级模型，而是
“**资源到位时，理论上具备承接 K3/V4.1 规模全量训练的能力**”；先补齐 **通用算子库 + 严格 PyT 对齐 + 真 AMP + 多卡并行**
成为生产力工具，后续用 TGAI 模型训练/研究逐步点亮；`.TG` 成为**通用对象序列化格式 + 推理引擎模型容器**
（state_dict / 整模型 / 优化器 / 超参 / 任意 Python 对象，支持 GGUF/HF 等转换）；后端抽象为 ROCm/Vulkan 铺垫，
并为前沿架构、扩散（含扩散语言/图像）与多模态 LLM 铺路。

| 维度 | 当前状态（HEAD `e8df382`） | 判定 |
| --- | --- | --- |
| 通用算子库 + 严格 PyT 对齐 | 覆盖面广、V3/Qwen 等点对点对拍通过；但**无自动 parity 门禁**（`OP_PARITY_MATRIX.md` 仅 24 条手工条目，生成器不存在）；前沿原语缺 | 🟡 可用但未“严格对齐”闭环 |
| 真 AMP | `amp_api` 为 GEMM-cast + GradScaler/policy 契约层；`amp_mlp` 仅 MLP_FP16；**无全模型激活低精度 autocast 训练**；R243 5e6 仅完成 7/10 步（硬件故障中断，V100 R247 恢复后未重跑）；R181 amp gemm 70.96s vs PyT amp16 57.21s（慢 1.24×） | ❌ 未闭环 |
| 多卡并行（DP/FSDP/TP/PP/CP/EP/Ring） | DP 历史 2×5090 实测 1.10–1.25×；FSDP/ZeRO-1/TP/PP/CP/EP 为 CPU/numpy+ORV autograd 参考；R249 新增 **GlooProcessGroup**（真实 CPU 多进程 socket）与 `verify_parallel`；**GPU/NCCL 未验证、未接入 `v3_pretrain`** | 🟡 CPU 协议已验，GPU 道路未验/未接 |
| `.TG` 对齐 `.pt`（对象序列化 + 模型容器 + 转换） | R249 补齐 CRC32、优化器互转、单文件完整恢复、bf16 limitations、numpy 标量无损、auto-PKL 非静默、HF tokenizer、MoE/未知 arch 拒绝、恢复缺失 tools；仍非 `.pt` 二进制兼容，视图元数据/bf16 dtype/MoE 转换/TorchScript 等为明确边界 | 🟢 常见用途基本对齐（带边界） |
| 后端抽象（ROCm/Vulkan 铺垫） | R249 落地 `ops_provider`（复用 `dispatch`）+ 23 个 native cuda provider + 代表模块 `functional_batch_r226` 迁移 + CI 禁裸 CUDA 门禁（0 violation，allowlist 51 文件/1273 处）；剩余 **47 文件 190 处**待迁；无 ROCm/Vulkan 运行时，`numpy_ref` 仅 36/79 模板 | 🟡 地基+门禁已建，存量未迁完 |
| 前沿架构 | V3 1.5B 预设可训；MLA/gated delta/SSM 是参考块未接 V3；FP8/MTP/DSA/精确 KDA/Mamba-2 无；group-limited 路由 helper 未接 MoE | 🟡 仅已验证配方 |
| 扩散 | `diffusion.py`：4 种 beta schedule、NoiseSchedule/post-query/DDIM step/sinusoidal embedding、masked diffusion mask/weight 辅助；`diffusion_dit.py`：无条件 toy DiT（AdaLN-Zero、ε 训练、DDIM 采样）。**无 VAE/latent、conditioning、CFG、EMA、真实数据/评测、大 DiT、扩散 LM 训练器** | ❌ 距可训练有用扩散模型远 |
| 多模态 | `TinyVLM` = ViT 编码器 + projector + LM head（**带编码器，未接 V3**）；音频为 DSP + toy CNN；视频只有算子；无真实图像解码/真实 tokenizer/对比或 ITM；**与“无编码器进 V3 token 空间”目标不一致** | ❌/🟡 仅玩具骨架 |
| 训练保障 | grad ckpt、accum/clip、确定性、resume、优化器状态、CRC（R249）、单文件完整恢复（R249）、路径安全（R248）均有测试；缺自动 parity 门禁、多卡容错/断点续训真实验证 | 🟡 单卡保障较全 |
| 速度 / 数学对齐 | V3 1.5B 满配 fp32 对拍 PyT 1.012×（R180，V100）；Qwen/V3 logits 点对点对拍通过；AMP 慢 1.24×；R230 30 项算子 median 1.49×；R249 未做速度工作 | 🟡 仅特定配方+f32 对齐 |

**三问一句话回答：**
1. **算子/模型/扩散/多模态/速度**：能训“已验证配方的单卡 V3 1.5B fp32 LLM/MoE + Qwen 类微调”；**不能**宣称可训任意 2026 前沿模型、可训有用扩散模型或 TGAI V3 原生多模态，也不能说速度/数学已全面对齐 PyT。
2. **`.TG` vs `.pt`**：R249 后常见 `.pt` 用途（state_dict/checkpoint/优化器/整模型/任意对象/超参/加载语义/互转）**基本对齐且有测试**；但不是 `.pt` 二进制等价格式，仍有明确边界（见 §3）。
3. **后端抽象**：R248 时答案是“不算”；R249 后应准确表述为“**增量已受控、地基已铺、存量未迁完**”：provider/CI 已落地、1 个代表模块完成迁移，但 47 个 legacy 文件 190 处裸 CUDA 仍在，核心运行时/原生内核仍 CUDA-only，ROCm/Vulkan 仍无运行时。

---

## 1. R249 交付核验（本轮复跑，HEAD `e8df382`）

- 提交：`99e6156`（P0 provider + CI）、`2c8b02c`（P1 `.TG` + Gloo 并行）、`e8df382`（文档）；远端 `origin/main` 已核对。
- 本轮复跑：R249 新增测试 8 文件 **80 passed**（`test_tg4_crc_r249` / `test_optim_interop_r249` / `test_tg_full_resume_r249` / `test_tg_hf_tokenizer_r249` / `test_tg_export_r249` / `test_backend_provider_r249` / `test_backend_isolation_r249` / `test_process_group_gloo_r249`）。
- `tools/check_backend_isolation.py`：`OK — 0 violation(s)`，124 文件，allowlist 51 文件/1273 处；`ops_provider` 探测：23 op / 23 provider 全在 `cuda`；CPU 默认 `resolve("native.unary")→None`，strict → `ProviderError` 含「修法」；`numpy_ref` 解析为 `None`。
- `tools/verify_parallel.py --full`：6/6 PASS（mp 队列、gloo+FSDP、FSDP/ZeRO-1/TP/EP 多进程训练）；`gpu_nccl.verified=false`（torch 2.13.0+cpu，gpu_count=0）。
- 回归基线（R249 记录，代码未再改）：git 跟踪测试 + R249 新测试 **1000 passed / 217 skipped**；`39fd256` 基线 worktree 904 passed / 223 skipped。本地整个 `tests/`（359 文件，约 180 个未跟踪旧测试）有 12 项既有失败，与 R249 无关（见 `R249_P0_P1_20261229.md` §3）。
- **相对 R248 结论的变化**：
  - 问题 3：从“不算后端抽象” → “provider 层 + 门禁已落地，增量受控，存量 47 文件待迁”；
  - 问题 2：新增 CRC、优化器互转、单文件恢复、HF tokenizer、bf16/标量/auto-PKL、MoE 拒绝、tokens tools，原先列出的多项缺口关闭；
  - 问题 1：**没有变化**（R249 明确不新增算子/AMP/并行 GPU 工作）；V100 R247 已恢复，但 R243 AMP 5e6 10 步仍未重跑（本轮未授权/未启动）。

---

## 2. 审查问题 1：PyT 算子对齐、前沿架构、保障、扩散、速度

### 2.1 现有证据支持的能力

- **已验证训练配方**：V3 1.5B 预设（16L/16E top2、CSA4、MQA、QK-Norm、hetero-RoPE、BlockAttnRes、QK-Clip、aux-free routing、z-loss、SiTU-GLU）可训；V3 logits vs PyT 真 V3 rel 2.7e-6（4 层）/4.9e-6（20 层）（R35/R52 历史实测）；Qwen2.5/Qwen3 对拍 HF 4.8e-6/4.3e-6，历史微调留出 loss −50%/−53%。
- **算子面**：R226–R242 增补 16+ 通用算子、音频/视觉/视频算子、原生 CUDA 内核（conv/pool/bicubic/FFT/STFT/iSTFT/快切片等）；R248 本地 CPU 定向回归 **483 passed / 35 skipped**；`tests/test_op*.py` 16 个、`tests/test_native*.py` 9 个。V3 fp32 满配在 V100 与 PyT 打平（R180：96.83s vs 95.69s，mean 1.012×）。
- **训练保障**：grad ckpt（含 MoE aux/z-loss 修正）、accum/clip、确定性 20 步、resume、优化器状态、路径安全（R248）、单文件完整恢复 + CRC（R249）；测试覆盖 `test_grad_ckpt*`、`test_deterministic.py`、`test_resume.py`、`test_accum.py`、`test_clip_accum.py`、`test_tg_full_resume_r249.py` 等。

### 2.2 关键缺口（决定能否“资源到位即承接前沿/扩散/多模态”）

1. **没有自动严格 parity 门禁，且覆盖数字不可复现**：
   - `docs/OP_COVERAGE.md` 自报 Tier-1 62/63（98%）但注明“有入口≠语义完整”，且其生成器 `tools/pytorch_op_surface.py` **仓库中不存在**；`docs/OP_PARITY_MATRIX.md` 仅 24 条手工条目，配套 `tools/op_parity_matrix.py` **待实现**。目前只是分散测试，无法在 CI 上回答“某算子 shape×dtype×边界×梯度是否严格对齐 PyT”。
2. **2026 前沿架构原语缺失**：
   - 无 FP8 训练/量化、MTP（multi-token prediction）、DeepSeek DSA、精确 KDA、Mamba-2；`mla.py`/`linear_attn.py`/`ssm.py` 是参考块（未接 V3、非 fused）；`group_limited_topk` 仅 helper 未接 `nn.MoE`/V3；无通用 FlashAttention 级内核（fp16 TC 仅前向、lowmem 有头维限制）；FLA/线性注意力未接训练循环。
3. **真 AMP 未闭环**：
   - `amp_api.py` 文档自述：ORV 参数/激活/中间量仍 fp32，只有 GEMM 输入 fp16（fp32 累加）；`autocast_policy` 只是契约层；`amp_mlp` 仅 MLP 块 FP16；全模型 `--amp` 默认 off。
   - R243 5e6（min_out）blocking 只完成 step0–6（7 步，loss 差 +5.1e-5…+1.27e-3），step7 backward 崩；当时属 V100 硬件故障（R244–R247 已定位并恢复）。**V100 健康后尚未重跑 10 步闭环**，不能宣布 AMP 质量达标。
   - 速度：R181 `--amp gemm` 70.96s/步 vs PyT amp16 57.21s/步（**慢 1.24×**）；默认阈值 262144 同一步 loss 差 +7.30e-3，5e6 blocking 比 fp32 还慢约 1.18×。
4. **扩散**：
   - 只有 `diffusion.py` 的原语（4 种 beta schedule、NoiseSchedule posterior/q_sample/DDIM step、sinusoidal timestep embedding、masked diffusion mask/weights、space_timesteps、DDIM eta schedule）和 `diffusion_dit.py` 的**无条件 toy DiT**（AdaIN-Zero block、ε 训练、DDIM 采样，CPU 测试 loss 下降）。
   - 缺：VAE/latent 空间、图像/文本 conditioning、CFG、EMA、真实数据管线与评测、大 DiT/训练配方、音视频扩散；**扩散语言模型**只有 masked diffusion 的 mask/weight 辅助，无 LM 目标/训练器。
5. **多模态**：
   - `multimodal.py` 的 `TinyVLM` 是 **ViT 编码器 + ImageProjector + LM head**，不是“无编码器进 V3 token 空间”；`multimodal_train.py` 只做文本 CE 微调；无真实图像 decode/真实 tokenizer/对比学习/ITM；`audio_ops` 是 DSP + `exp_r232_audio_cnn.py` 合成 4 类 toy CNN，未进入 V3 向量空间；视频只有算子。
6. **速度/数学**：只有 V3 1.5B fp32 与 PyT 打平；R230 30 项算子 median 1.49×（8/30 ≤1.1×，13/30 >1.5×）；AMP、视觉、音频、融合注意力未全面对齐；R249 无速度改动。

### 2.3 判定

- **可宣称**：受控单卡 V3 1.5B fp32 LLM/MoE（已验证配方）可训；Qwen2.5/Qwen3 前向对齐与历史微调；一批训练算子/融合核有 PyT 对拍；V100 fp32 端到端≈PyT。
- **不可宣称**：可训练 2026 任意前沿架构（FP8/MTP/DSA/KDA/Mamba-2 缺失）；真 AMP 已闭环；扩散模型/扩散 LM 可训；TGAI V3 原生多模态可训；速度与数学全面对齐 PyT。
- **“资源到位就能承接 K3/V4.1 级”还差的四件事**：前沿原语与 fused kernel；真 AMP 质量+速度闭环；多卡 NCCL + FSDP/TP/PP 等真正接入训练；算子 parity 自动门禁（否则换模型/换卡时回归不可控）。

---

## 3. 审查问题 2：`.TG` 是否对齐 `.pt`

### 3.1 R249 后的对齐矩阵（当前 HEAD 核验）

| `.pt` 用途 | `.TG` 现状（R249 后） | 判定 |
| --- | --- | --- |
| U1 `state_dict` | `tg_save/tg_load` safe OBJ；ndarray/ORV Tensor/任意 dtype/0-d/空；共享引用/循环引用（R217） | ✅ |
| U2 完整 checkpoint dict | safe OBJ + 单文件 `tg_pack_checkpoint(_stream)`；`tg_pack_checkpoint` 非原子（见边界） | ✅ |
| U3 优化器状态 | ORV 各 optimizer 有 torch 风格 `state_dict/load_state_dict`（R132）；`tg_save(..., optimizer=...)`→SEC_OPT；**R249 新增 ORV↔torch AdamW 互转**（`optim_state_to_torch/from_torch`）；`test_optim_interop_r249` + R132 9 passed | ✅ |
| U4 scheduler / 标量 / 超参 | safe OBJ；**R249 numpy 标量无损 `npscalar`**、0-d 保持 shape=()；ARC metadata/limitations | ✅ |
| U5 整个模型 | `tg_save_model/tg_load_model`（safe class+config+state_dict）；`tg_save(module)` 走 PKL（R249 起 auto-PKL 有 warning + ARC 标记） | ✅（带信任边界） |
| U6 任意 Python 对象 | `allow_objects=True` PKL（同 `weights_only=False`）；safe 模式支持 dict/list/tuple/OrderedDict/bytes/ndarray/ORV Tensor/numpy 标量/共享引用/循环引用；不支持类型 R249 起 warning + `auto_pickle/fallback_reason`，可 `strict=True` 拒绝 | ✅（带信任边界） |
| U7 语料缓存 | `orv_corpus/1`（mmap `TGCorpus`）+ `orv_shard/1` | ✅ |
| U8 `weights_only=True` 默认安全 | 默认 `allow_objects=False`；遇 PKL 先拒；路径穿越修复（R248：arrays/json/blobs + Windows 分隔符） | ✅ |
| U9 `map_location` / `mmap` / file-like | str/dict/callable（R217–R219）；`mmap=True` 只读视图；file-like 读写（R218） | ✅ |
| U10 转换 | `.TG↔.pt`（`tg_pt.py`，真 V2.7 `last_step.pt` 81 权重/62 优化器项 0 mismatch，R219）；**R249 bf16→fp32 记录 limitations+warning+strict**；HF dense Llama/Qwen2/Qwen3（R249 新增 `tokenizer.json/tokenizer_config.json/special_tokens_map.json`，无 TOK 不写假 tokenizer，写盘前校验+tmp/replace 回滚）；GGUF f32/f16/q8_0 dense；**MoE/未知 arch/mistral 在写盘前拒绝** | ✅ dense；MoE 仅拒绝 |
| U11 原子写 | `tg_save` 路径已 `.tmp + os.replace`（本机核验）；HF 导出 R249 用 `*.tmp-export` + `os.replace` + 失败回滚；**stream/单文件 checkpoint 打包路径仍直接写目标**（未原子化） | 🟡 部分 |
| 完整性校验 | **R249 新增**：TG4 所有 writer 写 section CRC32；打开校验段表边界 + NAM/ARC/TRAIN/OPT/TOK，读取前校验 OBJ/PKL；WGT 不自动扫（显式 `verify_section/verify_all_crc`）；旧 `crc=0` 文件保持可读；篡改/截断拒绝 | ✅（WGT 显式） |
| TorchScript `.pt` | 不支持（范围外） | — |
| 视图元数据 | 非连续张量/共享 storage 只保**值语义**，stride/storage_offset/共享 storage 元数据不保留；`state_dict._metadata` 不保存 | ⚠ 已知边界 |

### 3.2 仍存在的 `.TG` 边界

- **非 `.pt` 二进制兼容**；不执行 pickle 反序列化代码（安全默认），任意对象必须显式 `allow_objects=True`（与 torch 同信任边界，但有明确 warning/marker）。
- **bf16**：数值可精确存为 fp32，但 dtype 标签丢失（无 `ml_dtypes` 依赖；ARC.limitations 明示 + warning + strict 可拒绝）；HF 导出权重统一 fp32；无 HF bf16 选项。
- **转换覆盖**：HF/GGUF 仅 dense llama/qwen2/qwen3；MoE 只做“提前拒绝、不写半成品”；tokenizer 是从 TOK 段**有记录推断**（无 token_type/post_processor/v3 扩展特殊表，`<bN>` byte fallback 不能完整复刻）；`tg_export_safetensors`/GGUF 权重与 tokenizer 元数据未扩展；`tools/amp_readiness.py`、`tools/sweep_report.py` 仍缺（与 `.TG` 无关，但本地测试目录有 9 项因此失败）。
- **原子性**：`tg_save`/HF 导出已原子；`tg_pack_checkpoint(_stream)` / `write_tg4_stream` 仍直接写目标（断电/中断可能留半文件；可后续统一 `.tmp + os.replace`）。
- **WGT CRC**：写入了但默认不扫（大模型推理性能权衡）；若需强完整性可显式 `verify_all_crc()`；可研究按需/分块校验。
- **工具链**：R249 恢复了 `tg_check.py`/`set_tg_version.py`/`tgop_pack.py`，相关 10 项测试转绿；但仍缺 `amp_readiness.py`/`sweep_report.py` 等本地工具（R250 未新增）。

### 3.3 判定

- 作为**通用对象序列化格式**：常见 `.pt` 用途基本对齐；R249 补齐了 R248 审查列出的完整性/优化器互转/恢复/tokenizer/bf16/标量等主要缺口。
- 作为**推理引擎模型容器**：TG4 自描述 section + NAM 名称表 + CRC + tokenizer + `tg_check` 形成生产可用闭环；WGT CRC 默认关闭、stream 非原子与 bf16 dtype 不保留是已知边界。
- **结论口径**：可说“`.TG` 对 `.pt` 常见用途基本对齐，R249 后达到可用于生产的状态字典/checkpoint/模型容器/转换”；**不能说**“与 `.pt` 完全等价/二进制兼容/所有转换（MoE/TorchScript/bf16）都已支持”。

---

## 4. 审查问题 3：新算子/新功能是否建立在后端抽象上

### 4.1 R249 后的真实状态

| 项 | R249 后事实 |
| --- | --- |
| provider 层 | 新增 `ops_provider.py`，复用 `dispatch` 表/缓存：`(op, backend, dtype, caps, cc, prio)` 解析，strict/回退，不静默跨后端；`backend` 导出别名；23 个 `native_kernels` 公开入口登记为 cuda 懒 provider（caps.native_kernels） |
| 已迁移模块 | `functional_batch_r226.py`（hardsigmoid/hardswish/softsign/reciprocal/threshold/glu/pad）：零 `native_kernels` import、零裸 CUDA、不在 allowlist；CPU 回退行为不变 |
| 门禁 | `tools/check_backend_isolation.py`：124 文件 **0 violation**；legacy allowlist **51 文件/1273 处**冻结（`cuda.py` 721、`native_kernels.py` 268、`__init__.py` 93、`ops_provider.py` 1、其余 47 文件 190）；新文件/新增必红；下降报 stale；已迁移模块必须零命中 |
| 存量待迁 | 47 个扩展/工具文件 190 处（其中 9 个 `native_import` 模块 23 处：audio_ops 10、vision_video_ops 5、layers_extra 2，activation_extra/conv/indexing/interp/pad/shape_extra 各 1） |
| 核心 79 方法后端 | `backend.py` 仍只有 CUDA 注册；`numpy_ref` 参考模板 36/79；`fp16_gemm`/`native_attention`/`moe_ops` 能力仅登记/探测未接路由 |
| 真实第二后端 | ROCm 0、Vulkan 训练 0（`ops_vk*.py` 是 Vulkan 插件/计算实现，不是训练后端；无硬件/训练验证） |

### 4.2 判定

- **不能说“目前所有新算子/新功能都建立在后端抽象上”**：正确口径是“**新增代码受 CI 约束（不能新增裸 CUDA/native 直导），provider 分派层已落地，1 个代表模块完成迁移；存量 47 个文件 190 处尚未迁完，核心运行时与原生内核仍 CUDA-only**”。
- **对 ROCm/Vulkan 的铺垫价值**：provider 层 + 能力表 + 冻结 allowlist 是必要前提——后续新增算子不会再加深 CUDA 耦合，迁移有统一入口与可验证契约；但 **仍缺真实运行时**：`native_kernels.py` 约 114 个 CUDA 内核/NVRTC 源、`_ptr/launch` 内部控制需 ROCm（HIP 源基本可复用，ops_native 文档）或 Vulkan（需 SPIR-V/离线编译，不能直接复用 `.cu`）对应实现；核心 79 方法后端也需第二实现。因此“铺路”成立，“已具备 ROCm/Vulkan 训练能力”不成立。
- **建议**：把“存量 47 文件迁移 + 9 个 native_import 优先”纳入算子立项首批；在迁移完成前，允许核心 `cuda.py/native_kernels.py/__init__.py` 作为唯一 CUDA 实现保留在 allowlist，但任何新算子必须 `ops_provider.register_provider/ resolve` + 对应后端 provider + `functional` 回退，且门禁阻止 allowlist 增长。

---

## 5. 对“为高级模型/新架构/扩散/多模态铺路”的评估与路线

### 5.1 R249 真正铺下的路

1. **后端插件化地基**（provider + CI allowlist）：后续加算子/新架构模块不必绑死 CUDA，可逐后端补 provider。
2. **`.TG` 生产化容器**（CRC、单文件恢复、优化器互转、tokenizer、bf16 边界、安全加载）：训练-保存-恢复-推理-HF/GGUF 导出链路更完整，支撑后续模型产出。
3. **并行协议与可验证工具**（GlooProcessGroup 真实第三方 CPU 集合通信 + 6 项 `verify_parallel`）：FSDP/ZeRO/TP/EP 的数学/协议层可回归；接多卡时只需补 GPU/NCCL 传输层与训练循环接线。
4. **PyT 工作流互操作**（optimizer state_dict 互转、`.pt` 往返、HF tokenizer）降低迁移/评估成本。

### 5.2 还差的“生产力工具”四块（按你的优先级）

| 优先级 | 工作 | 当前差距 | 下一步（先抄后优） |
| --- | --- | --- | --- |
| P0 | 通用算子库 + 严格 PyT 对齐 | 无自动 parity 门禁；生成器缺失；47 文件待迁；前沿原语缺 | 重建 `op_parity_matrix`/`op_surface` 工具 → shape×dtype×边界×梯度自动对拍门禁；以 PyT 为 oracle“先抄语义/公式/边界，再优化”；先迁 9 个 native_import 模块，再补 FlashAttention/fp8 等模型需要的高价值原语；保留 plugin 扩展 |
| P0 | 真 AMP | 仅 GEMM cast/MLP_FP16；5e6 10 步未闭环；慢 1.24× | 需你授权后先在健康 V100 重跑 R243 5e6 10 步；再实现激活/中间量低精度 autocast + GradScaler 端到端训练，与 PyT amp16 质量/速度对拍并给默认阈值 |
| P0 | 多卡并行（DP/FSDP/TP/PP/CP/EP/Ring） | CPU 参考 + Gloo 协议；无 NCCL/多卡；未接 `v3_pretrain` | 等 ≥2 GPU：实现 NCCL ProcessGroup（或经 torch.distributed nccl 适配同一契约），先 2 卡 same-math；把 FSDP/ZeRO1/TP/PP/CP/EP 接进 `v3_pretrain`（先 world=1 回归）；DP 已验证路径保留 |
| P1 | 扩散 / 多模态 | 原语+toy DiT / TinyVLM（ViT，非无编码器）/ 音频 toy CNN | 扩散：latent VAE+conditioning+CFG+EMA+真实数据+训练/评测，扩散 LM 补 masked objective/trainer；多模态：按“无编码器进 V3 token 空间”重新设计数据/tokenizer/解码器与训练目标，再接 V3 |

### 5.3 建议的“抄 PyT 但保持精简”的方法

- **语义 oracle 化**：每个算子/层的验收 = `tests` 对 PyT（CPU/CUDA）的 shape×dtype×边界×梯度对拍；先照搬 PyTorch 的数学/边界/默认值/错误语义，再写 ORV 精简实现；**不整包复制**，保持 plugin 扩展点与 provider 注册。
- **按需求精选**：优先训练 2026 主流 V3/Llama/Qwen 架构所需原语与 Flash/fused 性能瓶颈；扩散/多模态按阶段需求，不盲目铺满。
- **性能第二波**：先 parity 正确，再 profile → 自研/融合内核替换，保留“组合回退 + native provider + parity 测试”三件套（R249 provider 正是为此）。
- **并行照抄对象**：集合通信语义/算法（Ring all-reduce、reduce-scatter、TP/PP/FSDP/EP）可参照 PyT/标准协议，先接 ProcessGroup + CPU/Gloo 回归（已具备），再换 NCCL 传输；DP 保留已实测有收益的实现。
- **回归门禁**：parity gate、backend isolation gate（已有）、TG 兼容性/完整性测试（已有）、parallel conformance（已有 CPU 层）、性能基线快照。

### 5.4 建议的下一轮（R251+）顺序

1. **算子立项首批**（用户已定单独立项）：先做 parity 工具/自动门禁 + 47 文件迁移清单 + 9 个 `native_import` 模块；同时盘点“训练 2026 前沿模型”真正缺的原语（FP8/MTP/DSA/KDA/Mamba-2/FlashAttention 等）形成优先级。
2. **V100 重跑 R243 AMP 5e6 10 步**（需明确授权；V100 R247 健康）：先关闭质量疑问，再决定 AMP autocast 改造。
3. **多卡资源落实后**：NCCL ProcessGroup + 训练接入；在此之前继续用 `verify_parallel.py`/pytest 守 CPU 协议层。
4. **扩散/多模态**：先做 latent/conditioning 与无编码器多模态设计评审，避免在 toy 骨架上继续堆功能。
5. **`.TG` 收尾小项**：stream/单文件 checkpoint 打包原子化、bf16 保真选项（ml_dtypes/显式 dtype 标记）、MoE 转换（按后续模型需要）、WGT CRC 策略、真实大模型 HF/GGUF e2e。

---

## 6. 本轮证据与复现

```powershell
cd D:\DSH-Workspace\TGAI-对话档案\_tgai_orv
$env:PYTHONPATH="$PWD\python"
$py = "C:\Users\21233\AppData\Local\Programs\Python\Python312\python.exe"
& $py -X utf8 tools\check_backend_isolation.py
& $py -X utf8 tools\verify_parallel.py --full --timeout 240
& $py -X utf8 -m pytest tests\test_tg4_crc_r249.py tests\test_optim_interop_r249.py tests\test_tg_full_resume_r249.py tests\test_tg_hf_tokenizer_r249.py tests\test_tg_export_r249.py tests\test_backend_provider_r249.py tests\test_backend_isolation_r249.py tests\test_process_group_gloo_r249.py -q
```

本轮复跑结果：`backend-isolation OK — 0 violation(s)`；`verify_parallel --full` 6/6 PASS（`gpu_nccl.verified=false`）；R249 新测试 **80 passed**（26.48s）。V100 本轮未动；R247 恢复记录、R243 AMP 证据、R180/R181 速度、R230 算子计时见 `docs/measurements/ROUND*.md`。
