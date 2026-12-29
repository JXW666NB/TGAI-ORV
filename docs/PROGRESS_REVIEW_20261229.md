# TGAI ORV 进度复盘与三项审查（2026-12-29）

> **R249 后复审（R250）**：最新状态、三问结论与“生产力工具”路线见
> [`PROGRESS_REVIEW_R250_20261229.md`](PROGRESS_REVIEW_R250_20261229.md)。
> 本文保留为 R248 时点的审查快照（当时后端抽象“不算”、CRC/优化器互转/tokenizer 等尚未补）。

> 口径：**已验证** = 有测试/实测且本轮复核；**部分** = 有实现/数学验证但缺端到端或条件不满足；
> **未实现/未验证** = 没有可复现证据，不当作能力。基线 HEAD `53fb900`（R247 文档）+ 本轮 R248 修复。
> 本文替代 2026-12-28 的 `ALIGNMENT_STATUS_20261228.md` 作为当前进度快照（后者仍是详细审计底稿）。
> 审查方法：三路只读审查（算子/模型/扩散/多模态、`.TG`、后端抽象）+ 本地 CPU 回归 +
> R247 恢复后 V100 实测；V100 性能数字除 R247/R248 外均为 R180–R243 历史实测，本轮未重跑。

## 0. 一页结论

**目标定位**：在资源受限（1×V100 32GB）下，先建成“有资源时能承接 K3/V4.1 级训练”的通用引擎能力；
不是现在就做 K3/V4.1 全量训练。按 12-22 的《ORV 生产力路线》M0–M6：

| 里程碑 | 内容 | 当前状态 |
|---|---|---|
| M0 | 收口（R52 aux fix、step1 定位） | ✅ 基本完成 |
| M1 | `.TG` 通用序列化 + 推理模型容器 + HF/GGUF | 🟡 常见 `.pt` 用途基本对齐；安全/完整性、bf16、MoE 转换、恢复闭环仍有缺口 |
| M2 | 通用算子库 + 严格 PyT parity | 🟡 覆盖面大、V3 1.5B fp32 对拍成立；无自动 parity 门禁；前沿原语仍有缺；**新算子未走统一后端抽象** |
| M3 | 真 AMP（autocast + GradScaler） | 🟡 部分：GradScaler/policy/CPU 模拟/GEMM-cast 已有；**全模型 AMP 质量与速度未闭环**（R243 前 7 步；V100 已恢复，待重跑） |
| M4 | 并行（DP/FSDP/TP/PP/CP/EP/Ring） | 🟡 DP 有 2×5090 实测（1.10–1.25×）；FSDP/TP/PP/CP/EP 仅 CPU/协议参考，未接训练/NCCL |
| M5 | 前沿架构复现 | 🟡 V3 1.5B 预设可训；MLA/gated delta/SSM 等为参考块未接入；FP8/MTP/DSA/KDA/Mamba-2 无 |
| M6 | 后端（ROCm/Vulkan 训练） | 🔴 仅 R243 能力契约/闸门；无第二个可训练后端 |

**三问一句话回答：**
1. **算子/模型/扩散/多模态**：能训“已验证配方的单卡 V3 1.5B fp32 LLM/MoE + Qwen 类微调”，
   **不能**说“可训练任意 2026 前沿模型 / 扩散模型 / TGAI V3 原生多模态”（扩散只是无条件 toy DiT，多模态是带 ViT 的 TinyVLM，音频仅是 DSP+toy CNN）。
2. **`.TG` vs `.pt`**：常见用途（state_dict/checkpoint dict/优化器状态/ORV 整模型/任意对象/安全默认/map_location/mmap/file-like/原子写/真 `.pt` 往返）
   **基本对齐**，但不是 `.pt` 二进制等价，也有安全与保真缺口；**本轮已修复 checkpoint 解包路径穿越**，CRC 完整性校验仍缺。
3. **后端抽象**：**不算**。只有旧 dense 核心走 `backend.py`（79 方法，仅 CUDA 注册）；R226–R242 新算子/原生内核
   （`native_kernels.py` 约 180 处直接 `_cuda()/rt.*`，114 个内核）仍是 CUDA-only；R243 只是能力契约+一个闸门。接 ROCm/Vulkan 训练工作量实质。

---

## 1. 最近进展时间线（R226–R248）

| 轮次 | 内容 | 结果/边界 |
|---|---|---|
| R226–R230 | 通用 op 补批（16 个）、多模态 TinyVLM 可训练闭环、音频/视觉/视频算子、`op_healthcheck_r230` | math 41/41；30 项速度 median 1.49× |
| R231–R232 | patch/grid_sample/fold、自适应池化、dB；修复嵌套层 nn.Module 注册；音频 CNN 玩具实验 | 音频 CNN V100 val acc 97.9%，仍慢 2.08× |
| R233–R241 | 原生 CUDA 内核：elementwise/pool/conv/instance_norm/pad/unfold/glu/bicubic/ct1d/pool1d/amax/overlap-add/FFT/Mel/STFT/iSTFT/快切片 | V100 音频/FFT 部分反超 torch；回归 45 passed；math 41/41 |
| R242 | SDPA 布尔/4D mask 语义对齐 PyTorch + 四问审计 | 修复 rel≈0.84 的真语义缺口；本地 41 passed/2 skipped，V100 15 passed |
| R243 | AMP `min_out=5e6` 质量证据（前 7 步）、step1 漂移复核、**后端扩展能力契约** | 5e6 未闭环（step7 崩，卡不稳）；`capabilities/supports/require_capability` 落地，仅 `native_kernels` 闸门接入 |
| R244–R246 | V100 驱动/PCIe/GO 推理排查 | 580.88/573.96 均复现纯 torch 非法访存；PCIe DMA 13 GB/s 正常；GO GPU 失败/回退 CPU |
| R247 | 拆机重插 + 干净重装 573.96 + 完全冷启动后恢复 | 纯 torch fill/matmul 2048、数值对拍、PCIe、GO v4+fp16/v3+gpu.dll 全通过 |
| R248（本轮审查） | `.TG` checkpoint 解包路径穿越修复 + 回归测试；本复盘文档 | 新测试 9 项；TG 相关回归 35 passed / 26 文件 111 passed/1 skipped（3 项缺工具预存失败） |

**环境现状**：V100 已恢复（R247，`LastBoot=2026-12-29 11:52:40`，驱动 573.96，ECC volatile 0，Aggregate RF double-bit 历史 3 未增）；
本轮未启动训练/产线服务。R243 的 5e6 10 步闭环现在可以重跑（需用户授权）。

---

## 2. 审查问题 1：PyT 算子对齐 / 前沿架构 / 训练保障 / 扩散 / 多模态 / 速度

### 2.1 已验证可训的组件

- **V3 1.5B 预设**（`v3_pretrain.py::PRESET_V3_1_5B`）：16L/16E top2、CSA4、MQA、QK-Norm、异构部分 RoPE
  （θ local 1e4 / global 1.6e5）、BlockAttnRes、QK-Clip、aux-loss-free quantile bias、z-loss/aux、tie embedding、SiTU-GLU。
  `test_v3_15b_preset/attnres/csa/hetero_rope` 本轮通过；与 PyT 真 V3 对拍 logits rel 2.7e-6（4 层）/4.9e-6（20 层，历史文档 `V3_FAITHFUL_PARITY.md`）。
- **Qwen2.5/Qwen3 前向/微调**：前向对齐 HF logits rel 4.8e-6/4.3e-6；历史 60 步微调留出 loss −50%/−53%。
- **注意力/位置/路由参考块**：GQA/varlen、YaRN/LongRoPE（已接 Qwen RoPE）、ALiBi helper、
  MLA（`mla.py`）、gated delta（`linear_attn.py`）、selective SSM（`ssm.py`）、gated MLA、MoE 均衡/aux-free/z-loss。
- **优化器/基础层**：AdamW、Muon、LAMB、Lion、SGD、Adafactor；RMSNorm/LayerNorm、SwiGLU、CE、SDPA（加性/布尔 mask）、einsum、线性代数、FFT、conv/pool/bicubic 等。
- 本地 CPU 定向回归（约 60 个测试文件）：**483 passed / 35 skipped**（`ops-audit` 本轮实测）。

### 2.2 明确缺失/仅参考/未接入

- **FP8、MTP、DeepSeek Sparse Attention（DSA）、精确 KDA、Mamba-2**：全仓 grep 0 命中（KDA/Mamba 仅注释说明非精确实现）。
- **高阶 AD / vmap / torch.compile**：无。
- **group-limited routing**：仅 helper，未接 `nn.MoE`。
- **通用 FlashAttention 级内核**：只有 fp32 lowmem（`dh=64`、causal、无 mask，fwd/bwd，11.46 TFLOPS）
  与 fp16 Tensor Core **仅前向**（32.8 TFLOPS，`TG_ATTN_TC=1` 默认关、无反向）；`v3_pretrain` 主入口无 `--flash/--lowmem`。
- **未接完整前沿模型**：MLA / gated delta / SSM / ALiBi 都是参考块，没有组合成前沿模型训练闭环；
  “2026 前沿模型架构”需要的新原语（FP8、稀疏注意力、MTP、精确线性注意力、多模态 tokenizer 等）仍缺。
- **Parity 基础设施**：`OP_COVERAGE.md`/`CAPABILITY_AUDIT.md` 是旧快照（仍写“不做卷积/FFT/视觉”等，与 R228–R241 实际工作矛盾）；
  `tools/op_healthcheck_r230.py` 只覆盖 41 个 math / 30 个 speed 项；没有自动生成的“全 PyTorch 算子 parity 门禁”。
- 边界：现有 math 41/41、各轮 op 测试只证明被覆盖的 shape/dtype/用例；**不证明任意边界/NaN/空张量/非连续/别名语义全对齐**。
  SDPA 仍不支持任意 `head_dim` flash；lowmem `dh=64` 硬限制；`T.tensor(bool)` CUDA 构造仍为 float32。

### 2.3 训练保障措施

| 项 | 状态 | 证据/边界 |
|---|---|---|
| 梯度检查点 | ✅ 已验证 | 0.5B B4/S512 峰值 29.92→19.97 GiB；R52 修 checkpoint 内 MoE aux/z-loss 未按 1/accum 缩放 |
| 梯度累积/裁剪/续训 | ✅ | accum=48、clip、resume 测试；R52 修复后 gnorm step0 0.804523 vs PyT 0.804298（rel 2.8e-4） |
| 确定性 | ✅ | `TG_DETERMINISTIC=1` 20 步 loss/gnorm 逐位一致（同机同驱动） |
| 优化器 parity | ✅ | AdamW vs torch（CPU，多组 wd），state_dict 往返；CUDA 侧部分仅 V100 历史验证 |
| **真 AMP** | 🟡 部分 | `--amp gemm` 只把 GEMM 输入 fp16，参数/激活/梯度仍 fp32；默认 `min_out=262144` 10 步 loss 差 +1.44e-2；5e6 前 7 步差 +5e-5→+1.27e-3，step7 崩；AMP 70.96s vs PyT amp16 57.21s（慢 1.24×）；GradScaler 有但非 autocast 等价；无激活低精存储降显存 |
| DP | 🟡 部分 | `--dp` 已接；2×5090 seq512 1.10× / seq2048 1.25×（DP_OVERLAP）；2×3090 1.99× 已撤回；当前单 V100 |
| FSDP/ZeRO/TP/PP/CP/EP | 🟡 参考/CPU only | 单机多进程 same-math 通过（`test_fsdp_shard/tp_autograd_train/pipeline_parallel/context_parallel/expert_parallel/zero1_adam`）；未接 `v3_pretrain`，无 GPU/NCCL 实测 |

结论：**单卡核心训练保障大部分可用且有实测；真 AMP 与分布式训练保障未完成，不能称“保障措施完成”。**

### 2.4 扩散

- `diffusion.py`：linear/cosine/scaled_cosine/sigmoid 调度、q_sample、DDIM、timestep embedding、masked diffusion 权重
  （`test_diffusion_r117`，CPU 数学已验证）。
- `diffusion_dit.py`：pixel-space **无条件** ε 预测 DiT（AdaLN-Zero、DDIM η=0，默认 16px/d64），CPU/V100 fwd/grad + 3 步玩具训练。
- 缺：VAE/latent 空间、text/class conditioning、CFG、EMA、真实图像数据管线与解码、大 DiT 训练循环/ckpt、音频/视频扩散；
  扩散语言模型只有 masked diffusion 原语。⇒ **不是“可训练扩散模型”**，只是最小无条件玩具。

### 2.5 多模态 / 音频（是否支持 TGAI V3 原生多模态、无编码器）

- `multimodal.py::TinyVLM`：ViT → MLP projector → 融合 Transformer → **文本 CE**；npz 分片、变长 mask、`.TG` ckpt；
  `train_vlm` 只有 AdamW，无 grad ckpt/AMP/DP；6 步 loss 4.12→1.67（R227）。
  **它带 ViT 视觉塔，不是“无编码器”**；未接 V3；无真实图像 decode/tokenizer、对比/ITM 目标、多图交错样本、评测；数据全内存。
- 视频：只有 R229 算子（pool/conv_transpose/instance_norm 等），无视频模型/训练。
- 音频：只有 DSP 前端（窗/FFT/STFT/iSTFT/Mel/dB，R230 数学 41/41，R241 三项快于 torch）+ 合成 4 类 CNN 玩具（1316 参数，R232/R234）；
  **无 STT/TTS/ASR**，未进 V3，也没有“音频直接 patch/向量进入模型空间”的训练路径。
- ⇒ 不能宣称“支持 TGAI V3 原生多模态训练（图片/视频/音频进向量空间、无编码器）”。

### 2.6 速度与数学

- 仅 **V3 1.5B 满配 fp32** 成立：ORV 96.83s vs PyT 95.69s（mean 1.012×、median 1.077×，3 步，R180）。
- R230 30 项算子 speed：median 1.49×；8/30 ≤1.1×；13/30 >1.5×；6 项快于 torch（R241 后 stft_mag 0.63×、stft_power 0.55×、istft 0.62×）。
- AMP：ORV 70.96s vs PyT amp16 57.21s（慢 1.24×）；算子/视觉/音频端到端仍有 1.3–3× 差距。
- 数学：`op_healthcheck_r230 --all` 41/41 OK；R242 修复 SDPA bool/4D mask；但边界覆盖不等于全 PyT 语义。
- ⇒ “速度与 PyT 对齐”只在 V3 fp32 这一验证配置成立；AMP/算子/视觉/音频不全面对齐。

---

## 3. 审查问题 2：`.TG` 是否对齐 `.pt`

**定位**：`.TG` 是 TG4 容器（推理模型容器 + 通用对象归档 OBJ/PKL/OPT section）；不是 `.pt` 二进制兼容格式，
`torch.load(".TG")` 不可用；通过 `tg_pt.py` 做受支持对象的互转。

### 3.1 对齐矩阵（审查实测 + 回归）

| `.pt` 用途 | `.TG` | 状态 |
|---|---|---|
| state_dict / checkpoint dict（标量、tuple、None、OrderedDict） | safe OBJ | ✅ `test_tg_archive`、R211–R213 |
| 优化器状态（含 0-d step） | `tg_save(..., optimizer=)` / SEC_OPT | ◐ `.pt` 往返保真（R219 0 mismatch）；ORV 优化器 `step` 为 int、状态为 numpy，torch `load_state_dict` 直转失败（需手工转 tensor）；CUDA/多 param_group 未验 |
| 整个 ORV 模型 | `tg_save_model/tg_load_model`（class+config+state_dict）；PKL 整对象 | ◐ 恢复需现成实例；不含 optimizer/RNG；PKL 仅测 `T.nn.Linear`；真实 ORV/CUDA 模型未验 |
| 任意 Python 对象、共享引用/循环引用 | PKL（allow_objects=True）+ safe ref 节点 | ✅ 毒丸/共享/循环测试；set/dataclass 仅 PKL |
| `weights_only=True` 安全默认 | 默认 safe；遇 PKL 先拒 | ✅ |
| map_location str/dict/callable | ✅/◐ | cpu/cuda、dict、callable 基本通过；callable 遇循环引用 RecursionError、共享容器丢 identity（审查实测） |
| mmap=True / file-like | ✅ | R218；Windows file-like+mmap 临时文件泄漏（审查实测）；file-like 读是整块+临时文件，非流式 |
| 原子写 | ◐ | `tg_save`/`tg_pack_checkpoint` 用 `.tmp+os.replace`；`tg_pack_checkpoint_stream`/`write_tg4_stream`/`export.save_tg` 直接写 |
| `.pt ↔ .TG` 往返 | ✅ | R191 4 passed、R219 3 passed；真 V2.7 `last_step.pt` 61.7MB：81 weights/62 optimizer entries 0 mismatch；仅 dense strided 张量树；**bf16→fp32** |
| stride/共享 storage/`_metadata` | ◐/❌ | 只保 C-order 值；stride/storage 共享、`_metadata` 丢失 |
| TorchScript `.pt` | ❌ | 范围外；sparse/quantized 不支持 |

### 3.2 转换（GGUF/HF）

- **HF**：仅 dense Llama/Qwen2/Qwen3（含 QKV bias、Qwen3 q/k norm）；输出只有 `model.safetensors`+`config.json`，
  **无 tokenizer 文件、权重统一 fp32**；MoE/未知张量显式拒绝；`test_tg_hf_export` 5 passed（合成 tiny 夹具，非 ORV 训练产物）。
- **GGUF**：同 3 族 dense；f32/f16/q8_0；需非空 TOK；`test_tg_gguf_export` 5 passed（自研 GGUFReader 逐张量）。
  V100 llama.cpp 加载仅历史文档声称，本轮未复跑；无 Q4/K-quants；MoE 一律拒绝。
- 链路缺口：`pt_to_tg` 产物是归档，GO 不能当模型读；ORV `--ckpt-single-tg` 产物不能直接转 GGUF/HF；
  HF→TG4 无写入 API；`GGUF_TO_TG.md` 是旧 v3 GGUF→TG 工具，不是 TG4→GGUF 导出能力。

### 3.3 安全与完整性（本轮审查新发现）

- 安全默认：safe OBJ 用 JSON 白名单、不 unpickle；PKL 仅在 `allow_objects=True` 时走 `pickle.loads`（同 `torch.load(weights_only=False)` 信任边界）；
  `weights_only=False` 单独不生效；毒丸测试通过；`tg_inspect` 可先查 `requires_objects`。
- **已修复（R248）**：`tg_load_checkpoint` / `tg_unpack_checkpoint_stream` 此前只校验 `arrays` 路径，`json`/`blobs` 可写 `../` 越界；
  且旧检查用 `split("/")`，Windows `..\` 漏检。新增 `_safe_out_path`（拒绝对路径/盘符/UNC/空段/`.`/`..`/混合分隔符，并做 commonpath containment），
  两类解包入口的 arrays/json/blobs 全部走它。新测试 `tests/test_tg_checkpoint_path_safety_r248.py` 9 项 + 相关回归共 **35 passed**。
- **仍缺（高优先级）**：
  1. **section CRC32 恒为 0 且读取从不校验**（`tg4.py` `_SEC` 有 crc 字段但写 0、TG4 解析不验证）→ 篡改 OBJ blob 可静默读出错误值；
  2. `tg_save` 默认遇到 np 标量 / torch bf16 等无法 safe 编码的对象会**自动降级为 PKL**（`requires_objects=True`），需显式提示/更严格默认；
  3. 原子写未覆盖 stream/export 路径；
  4. 缺失 `tools/tg_check.py`、`tools/set_tg_version.py`、`tools/tgop_pack.py` 导致部分测试失败（非断言失败；26 个 TG 测试文件本轮 111 passed/1 skipped/3 缺工具失败）。

### 3.4 结论

`.TG` 对常见 `.pt` 用途**基本对齐、可互转**（尤其 state_dict/checkpoint/optimizer/任意对象/安全默认/真 `.pt` 往返），
但**不是 `.pt` 完全等价**；安全完整性（CRC）、bf16/stride/metadata 保真、torch 优化器直转、MoE/HF tokenizer 与恢复闭环是明确缺口。

---

## 4. 审查问题 3：新算子/新功能是否建立在后端抽象上

### 4.1 现状（审查实测数字）

- `backend.py`（316 行）：**79 方法 = 54 core + 8 fallback + 17 optional**；只注册 `cuda`，`available()==['cuda']`；
  CPU 是 Tensor 内的 numpy 分支，不是后端对象；`backends/numpy_ref.py` 36/79（36/54 core）仅作模板、未注册；
  Vulkan 训练后端 **0**（只有插件 elementwise + 推理 shaders）；ROCm **0** 代码（仅文档）。
- `__init__.py` 中 365 处 `rt.*` 调用使用 **127 个方法，其中 51 个不在 79 接口内**；扩展模块另用 31 个
  （`_ptr/launch/_load_optional_module/free_device_bytes/...`）⇒ 79 方法接口并未覆盖真实 CUDA 运行时。
- R226–R242 新算子/原生内核：`_cuda()` 直接调用全包 **168 处/38 文件**；`native_kernels.py` 152KiB/3798 行，
  11 组 `r233_*.cu`、66 个静态 `__global__` + 12×4 生成 = **114 个内核**；内部 `rt._ptr` 193 处、`rt.empty` 81 处；
  9 个模块 29 处导入 native_kernels（audio_ops 10、functional_batch_r226 7、vision_video_ops 5…）；
  `backend.get()` 仅在 `__init__` 1 处；`backend.supports` 仅 native_kernels 2 处。
- `losses_extra/numeric_ops/linalg_ops/misc_ops/functional_extra` 无直接 `_cuda()`，但走 Tensor 组合或 numpy+`_cuda()` 壳 →
  仍是**同后端回退**，不是跨后端执行。
- 插件 dispatch（627ns）仅测试使用；训练核心 0 使用；`plugin.backend()` 未接 `backend.py`；
  `ops_native` 仅 CUDA 支持源码编译（hip/musa/vulkan 只探测）；文档引用 `tools/backend_port.py` 仓库缺失；README 的 `ops_plugin.register(..., backends=...)` 参数不存在。
- **R243 能力契约**：`EXTENSION_CAPABILITIES` 4 项（fp16_gemm/native_kernels/native_attention/moe_ops）+
  `CAPABILITY_PROBES` + `capabilities()/supports()/require_capability()`；`report()` 带 capabilities。
  实际仅 `native_kernels.native_ready()` 用了 `supports("native_kernels")`（约 25 处）；`require_capability` 生产 0 调用；
  其余 3 项未接；探测只查方法是否存在（mock 可通过），无真实第二后端；`test_backend_capabilities_r243.py` 6 项 mock 测试。

### 4.2 结论与路线

**结论：当前不是“建立在后端抽象上”。** 旧 dense 张量层有缝，但 R226–R242 的扩展算子/原生内核/多模态/音频均为 CUDA-only；
每多一个新 op，CUDA 耦合就加深一层。接 ROCm/Vulkan 训练不是换库名，需要 provider 化并重写/home 迁移大量内核。

**建议（按优先级）：**
1. **P0：op 级能力注册 + provider 分派层**：`(op, backend, dtype, caps) → provider`；把 `native_kernels` 降为一个 provider；
   统一 backend / plugin / dispatch 三套能力模型；按 op group 扩展接口（ewise/pool/conv/norm/fft/audio/index/attention/f16-gemm）。
2. **P0：CI 硬门**：禁止扩展算子模块裸用 `_cuda()/_ptr/launch`；每个新算子必须有 spec + numpy/CPU 参考 + parity 用例 + 回退路径。
3. **P1：真实运行时协议补齐**：79→127+31 方法；补 `tools/backend_port.py`；接 fp16_gemm/native_attention/moe_ops 三个闸门并纠文档；
   让 `TG_BACKEND=cpu/numpy_ref` 真能过 doctor/accept（作为第二后端基线）。
4. **P1：拆 `native_kernels.py`** 为 `kernels/native/<group>` 薄注册表 + 每后端 provider（CUDA/HIP/Vulkan），懒加载。
5. **P2：Vulkan 最小 dense 闭环**（tiled GEMM、rmsnorm/softmax/emb/CE/AdamW fwd/bwd → tiny 对拍）；
   **ROCm/HIP 优先**（CUDA 源可复用，注意 wave64/intrinsic、rocBLAS/hipRTC 需从 0 写）；之后多厂商 DP（host-staged all-reduce）。

---

## 5. 下一阶段优先级（建议）

**立即（V100 已恢复，需用户授权后执行）**
1. **关闭 R243 AMP**：重跑 `5e6` blocking 10 步（质量 step0–9 loss/gnorm 对照 ORV fp32 与 PyT amp16）；
   同时攻 AMP 速度（70.96s vs PyT amp16 57.21s，慢 1.24×）。目标：质量在容差内、显存下降、速度≥或接近 PyT amp16，再决定默认阈值。

**P0（决定能否“通用/扩展”）**
2. **后端抽象改造**（见 §4.2 的 1–3）：先把 R226–R242 的扩展 op 分批纳入 provider 注册/分派与 CPU 参考回退；建立 CI 禁裸 CUDA。
3. **Parity 基础设施**：生成实时 `OP_PARITY_MATRIX`（自动扫描 API↔PyT↔tests↔last_result↔容差），补形状×dtype×边界自动用例；
   清理过期 `OP_COVERAGE/CAPABILITY_AUDIT`。
4. **前沿算子缺口按需点亮**：优先与 TGAI 后续模型相关的——MLA/gated MLA 接入完整模型、KDA/DeltaNet/Mamba-2 精确实现、
   DSA/稀疏注意力、group-limited routing 接 `nn.MoE`、MTP、FP8（看硬件资源）；每项须端到端 vs PyT 对拍。

**P1**
5. **`.TG` 收尾**：section CRC/HASH 校验 + 坏文件拒绝（接 R248 路径安全修复）；bf16 保真；torch 优化器 state_dict 双向；
   单文件 ORV 整模型+优化器+sched+RNG resume 2 步对拍（CUDA）；HF 补 tokenizer/bf16；MoE 转换或明确划界；补 `tools/tg_check.py` 等。
6. **并行**：争取 2+ GPU 资源（或先用 CPU 多进程/NCCL 模拟），把 FSDP/ZeRO、TP、PP、CP/Ring、EP 从参考协议接入 `v3_pretrain`，
   统一 ProcessGroup，做 same-math + 显存/吞吐账本。
7. **扩散/原生多模态最小闭环**：latent VAE + conditioning + CFG + EMA + 真实数据/评测；图像/视频/音频直接进入 V3 token 空间
   （用户要的“无编码器”路线；注意现有 TinyVLM 是 ViT 编码器+projector，不符合该目标，需新设计）。

**当前不能对外宣称**：K3/V4.1 全量训练、任意 2026 前沿架构训练、扩散模型可训练、TGAI V3 原生多模态训练、多后端训练、
`.TG` 与 `.pt` 完全等价、速度全面追平 PyTorch。

---

## 6. 审查证据与口径

- 只读审查：`ops-audit`（本地 CPU 回归 483 passed/35 skipped，约 60 文件）；`tg-audit`（核心 TG 11 文件 42 passed/1 skipped等）；
  `backend-audit`（AST/grep 实测）。
- 本轮新增修复：`python/tgai_go/train/tg_archive.py`（`_safe_out_path` + 两处解包全字段校验）、
  `tests/test_tg_checkpoint_path_safety_r248.py`（9 用例）；相关回归 35 passed；26 个 TG 测试文件 111 passed/1 skipped/3 缺工具失败（`tools/tgop_pack.py`）。
- 历史 V100 实测来源：`docs/measurements/ROUND180..ROUND247*.md`、`docs/ALIGNMENT_STATUS_20261228.md`、
  `docs/ROADMAP_PRODUCTION_PARITY_20261222.md`、`docs/TG_PT_ALIGNMENT.md`、`docs/BACKEND_PORTING.md`。
- 复核命令：`$env:PYTHONPATH="$PWD\python"; python -X utf8 -m pytest tests/test_tg_checkpoint_path_safety_r248.py -q`。
