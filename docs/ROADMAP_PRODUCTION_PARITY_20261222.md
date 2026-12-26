# ORV 生产力路线（2026-12-22 用户定调）

> 目标：资源受限（当前只有 1×V100 32GB 本地、1×RTX 5090 32GB AutoDL）下，先建成**理论/接口/实现上能承接前沿架构、可随 TGAI 后续模型训练逐步点亮**的通用 LLM 训练引擎；有资源时能扩展到 K3/V4.1 级训练。
> 根本原则：**PyTorch 是语义参考（oracle）**；缺的通用算子/模块**先照搬 PyT 语义与边界行为，再优化**；只做通用原语，不写论文硬编码；保持精简、可插件扩展；任何加速不得以质量/数学对齐为代价。
> 本文件是工程路线，不是能力声明；状态以 `docs/CAPABILITY_AUDIT.md` / `docs/OP_COVERAGE.md` / 实测报告为准。

## 0. 现在缺什么（R52 后的诚实盘点）

已验证：
- 1.5B V3 配方（16L/16E top2/CSA/global/AttnRes、Muon、QK-clip、fast CE、grad ckpt、fp32 主路径）单卡满配置 B4×48 seq1024 可多步（5090 10 步）且 step0 同初值 CE rel 7.1e-7 / gnorm rel 2.8e-4；seq1024 B1 strict 2-step loss rel ~1e-7。
- R51 速度修复、R52 accum>1 checkpoint aux 梯度缩放修复。

尚未有的能力（按影响排序）：
1. **通用算子/语义覆盖**：只有精选子集；无完整 dtype/broadcast/alias/边界契约；大量前沿原语缺失（见 §2）。
2. **真 AMP**：当前 `amp` 只 cast GEMM 输入，参数/激活/梯度仍 fp32，不省激活显存、无 GradScaler/overflow skip；不是 PyT autocast。
3. **多卡并行**：DP 有代码与单卡双进程验证；无 FSDP/ZeRO、TP、PP、CP/Ring、EP；无 NCCL；单卡以外没有已验证路径。
4. **`.TG` 通用序列化**：目前主要是推理引擎模型容器（TG4）；不能像 `torch.save` 那样无缝保存 state_dict / 整个模型 / 优化器状态 / 任意对象；TG↔GGUF/HF 转换链不完整。
5. **速度**：5090 同 fp32 满配置 37.5–39.4s/步 vs PyT fp32 29.34s/步（慢 ~1.28–1.34×）；峰值 32.1GB vs 25.9GB；bwd 24.84s 占 66%，fwd 11.19s 占 30%，opt 1.45s。
6. **后端抽象**：CUDA 耦合仍多；ROCm/Vulkan 仅探索/预研阶段，不能作为当前可依赖能力。
7. **验证/质量**：step1 仍有 gnorm 1.04–1.07% 漂移；需要权重级/优化器级 A/B；没有覆盖全算子的自动 parity 套件。

## 1. `.TG`：通用对象序列化 + 推理专用模型容器（双模）

用户定调：`.TG` 必须同时是：
1. **通用对象序列化格式**：支持 `state_dict`、整个模型、优化器状态、超参、任意 Python 对象（对标 `torch.save` 的通用性）；
2. **推理引擎专用模型容器**：TGAI GO 可直接加载、安全、快速、向后兼容现有 TG4；支持转 GGUF/HF。

建议把“一个文件格式”做成**两层级、同一容器规范**（不破坏现有 TG4 推理路径）：

- **TGModel 容器（inference-safe）**：
  - 现状 TG4（magic + section table + name table + 内置 tokenizer）保留；只允许张量/配置/分词器，解析不执行任意代码；
  - 加 schema 版本、可选 checksum；继续支持 `weights.tg` 直接推理；补齐 `TGModel → GGUF`、`TGModel → HF 目录(safetensors+config+tokenizer)`、`HF → TGModel`。
- **TGArchive 通用对象容器（new）**：
  - 一个自描述归档：`manifest`（格式版本、对象种类：state_dict/whole_model/optimizer/aribitrary、类路径、键/形状/dtype、元数据、依赖/版本）+ `tensors` 大块二进制区 + 可选 `pickle` 对象图区；
  - `weights_only`/`safe` 模式拒载对象代码，只允许张量+基础类型（对标 `torch.load(weights_only=True)`）；
  - `allow_objects=True` 时支持任意 Python 对象（与 `torch.load(weights_only=False)` 同样信任边界，文档明确安全警告）；
  - 统一 `save/load(obj, path)`；张量使用 ORV/numpy 张量原生存储（可零拷贝/按需加载），不是依赖 PyT pickle 的 torch storage tag；
  - 优化器状态、RNG、scheduler、data cursor 等可以装进同一个 TGArchive，不再散落 `train_state.json` + 多文件。
  - **兼容性**：`load` 按 magic/schema 分派 TG4 / TGArchive；旧 TG4 文件不改；`.pt`/`.safetensors` 通过 interop 读取，不把 `.pt` 直接当 `.TG`。

交付物（按顺序）：
1. `docs/TG_FORMAT_V2.md` 规范 + 兼容矩阵 + 安全边界 + 迁移规则。
2. `tg_archive.py`：`save/load`、safe/allow_objects 两模式、manifest/校验、roundtrip 测试（state_dict、optimizer、任意 dataclass/对象图、共享引用/循环、NaN/Inf、空张量、非连续、dtype）。
3. TGModel ↔ TGArchive 桥：`TGArchive(kind="model")` 导出 `TGModel`；TGModel→GGUF/HF；HF/GGUF→TGModel（跑通已有工具）。
4. 推理侧：TGAI GO 只打开 TGModel 路径，不进入 pickle；回归现有模型加载/生成。
5. 文档与测试：损坏文件/截断/版本过高/错误 magic/缺依赖类的可读错误。

## 2. 通用算子库 + 严格 PyT 对齐（先抄语义，再优化）

### 2.1 工作协议
- 从 PyT 源码/文档**逐函数照语义**（shape/dtype promotion/广播/非连续/空张量/NaN/Inf/边界/别名/在-place/autograd 梯度/高阶/错误类型）；先通过 parity，再谈融合/加速。
- 不是全抄：只补“通用、复用高、前沿架构需要的原语”；每个 op 保持最小 backend 接口，支持 plugin 注册/替换。
- 每个 op 有：参考 PyT 函数、ORV 实现、parity 测试（逐位或明确容差）、dtype/边界矩阵、状态标记（已验证/已实现未验证/未实现）。
- PyT 是 BSD-3；照搬源码必须保留版权/许可声明并集中记录到 `NOTICE_THIRD_PARTY.md`。
- 修改核心 op 前必须有当前 baseline 的 parity 数值；禁止用“快”换质量。

### 2.2 首批缺口（按前沿架构 + 当前 V3 需要）
- **规范/索引/线性代数**：完整 broadcasting、view/reshape/permute（零拷贝视图语义）、高级索引/布尔 mask、gather/scatter 通用化、einsum 边界；`svd/eigh/linalg`、FFT 系列。
- **注意力/位置**：通用 SDPA（任意 head_dim/变长 mask/因果+块对角、flash/lowmem 等价）、GQA/MQA 完整化、MLA/Gated MLA、KDA/DeltaNet/线性注意力、Mamba-2/SSM、RoPE/YaRN/LongRoPE/partial RoPE、ALiBi、注意力 mask 组合 API。
- **MoE**：任意 E/top-k/共享专家、group-limited routing、aux-free bias、容量/丢弃、sorted vs mask 两条路径 Math parity（当前 ORV 仅 mask/quantile 路由、PyT sorted 未逐位等同）；MTP。
- **序列化/卷积/归一化**：GroupNorm、Conv3d、ConvTranspose、upsample、depthwise/grouped conv、LayerNorm/RMSNorm 全 dtype、AdaIN/adaLN、时间/位置编码（扩散基础）。
- **扩散**：noise schedule、masked corruption/loss、时间嵌入、EMA、CFG、sampler 接口、标准 eval（独立于推理）。
- **优化器/精度**：AdamW/Adam 全语义（fused/foreach/state dict/capturable）、Muon 等已有；true autocast/GradScaler；loss scaling；bf16/fp16 state；梯度累积/裁剪语义（含 R52 此类 side-path 的全覆盖测试）。
- **视觉/多模态**：ViT/vision patch embed、2D/3D RoPE、multimodal projector、图像预处理；native vision 是 K3/V4.1 级必须具备的。

### 2.3 Parity 基础设施
- `tools/op_parity_matrix.py`：扫描 ORV API 与 PyT 对应函数，输出 `{op, ORV状态, PyT映射, tests, last_result, tolerance, owner}` → 生成 `docs/OP_PARITY_MATRIX.md`。
- 统一容差/判定：数学应逐位或 ≤1e-6（fp32），明确 fp16/bf16 容差；自动生成 shape×dtype×edge 用例；梯度用 `torch.autograd.gradcheck` 类似参考。
- 每周门禁：新增/修改 op 必须带 parity test；数据集/seed/环境/commit 记入证据。

## 3. 真 AMP（autocast + GradScaler）

- 目标：与 `torch.autocast` 等价的行为（GEMM/conv 等降精，norm/softmax/sum/CE 等保留 fp32；权重/优化器状态 fp32 master；激活可按 dtype 存放→省显存），加 PyT 式 `GradScaler`：动态 loss scale、overflow 检测、skip step、scale 更新、scheduler/state_dict 保存、resume。
- 先写契约/自动生成 micro-parity tests（与 PyT amp fp16 对照：前向/反向误差、overflow 分支、dtype 规则）；再集成 `v3_pretrain`，跑 5090 上同初值：质量与 fp32 路径的差在容差内、峰值显存显著下降、速度相对 plain-fp32 提升；与 PyT amp16 比速度/显存。
- 当前 R51 的 `amp` 仅 GEMM cast，**不算**真 AMP；文档不得混称。是否保留它作为 `amp=gemm`，另设 `amp=autocast`。
- **R82 进展（M3 基础设施）**：`T.GradScaler`(amp_api) 增加只读 `is_finite(params)`；新增 `T.clip_grad_norm_amp(params,max_norm,scaler)`（先 unscale 再 L2 裁剪；非有限梯度返回 `ok=False` 且回退 scale/不计 step）。`tests/test_amp_api.py` 补 NaN/-inf/+inf 跳过、连续 skip 回退与恢复、裁剪正确性测试（CPU；22 passed 含 amp_scaler）。**仍非 PyT 逐算子 autocast：GEMM-cast amp + MLP_FP16 激活低精是现有两条路径；逐算子 autocast、全模型显存/速度对照、v3_pretrain 集成仍待做。**
- **R86 进展（M3 策略契约）**：新增 `T.autocast_policy(enabled=True, dtype="fp16"|"bf16"|"fp32")` 上下文与 `T.autocast_dtype_for(op, dtype=None)` 查询：low-precision 表 {matmul,mm,bmm,addmm,linear,gemm,conv1d/2d/3d,conv_transpose2d} → autocast dtype；fp32 表 {softmax,log_softmax,layer_norm,group_norm,rms_norm,cross_entropy,logsumexp,sum,mean,norm,var,std,exp,log,sqrt,sigmoid,tanh} → fp32；其它 → fp32；支持嵌套/异常退出恢复/显式 dtype 覆盖/别名与非法值报错。`tests/test_autocast_policy.py` 5 passed（+ amp 22 = 27 passed）。**仍只是 policy/query 契约层：ORV kernel dispatch 尚未自动消费它；现有 GEMM-cast amp + amp_mlp MLP_FP16 仍是实际低精路径；全模型 autocast 显存/速度未验证。**
- **R87 进展（M3 CPU autocast 执行模拟器）**：`autocast_cpu.py` 新增 `T.autocast_cast/autocast_matmul/autocast_softmax/autocast_layernorm_row`：按 policy 把 low-precision op 操作数舍入到 fp16（或软件模拟 bf16 round-to-nearest）后 fp32 累加、master 输出 fp32；softmax/LayerNorm 等 fp32-policy op 保持 fp32。对拍 `torch.autocast('cpu', dtype=...)`：fp16 matmul rel ~1.8e-4（容差 5e-3）、bf16 rel ~6.9e-4（容差 2e-2）；softmax rel 6e-8；LayerNorm rel ≤1e-5；bf16 舍入与 torch.bfloat16().float() 逐位一致。`tests/test_autocast_sim.py` **5 passed**。**仍是 CPU numpy 参考模拟器：未接 ORV kernel dispatch，无激活显存节省，无 GPU 速度/显存实测。**
- **R88 进展（M3 Tensor 级 autocast matmul）**：`T.autocast_matmul_tensor(a,b,dtype)`：在 ORV fp32 master Tensor 上做 fp16/bf16 取舍入操作数的 2D matmul，输出 fp32 Tensor；自定义 `_backward` 接回 ORV autograd（`dA=g@round(B)^T, dB=round(A)^T@g`，对 fp32 masters）；fp16/bf16 前向与梯度对 fp16/bf16 舍入操作数参考逐位匹配（≤1e-5）；形状/设备校验。`tests/test_autocast_sim.py` **7 passed**。**仍 CPU host reference 的单个 matmul op：非自动 dispatch、无激活低精存储/显存节省、无 GPU 实测；CUDA 路径需接入 rt.fp16_gemm 后才能称真 AMP 全模型。**
- **R89 进展（组合层）**：`T.autocast_mlp_tensor(h,W1,W2,W3,dtype)`：SwiGLU MLP 组合（两次 autocast matmul + fp32 silu/逐元素乘 + 输出 autocast matmul），全 ORV autograd；对 fp16 舍入操作数 torch 参考：前向/ h/W1/W2/W3 梯度 rel ≤8e-4（容差 2e-3）；fp32 dtype 路径与普通公式 ≤1e-5。`tests/test_autocast_sim.py` **8 passed**。**仍 CPU host 参考组合；未接 Qwen25/V3 前向自动路径；无显存/速度测量。**
- **R90 进展（Qwen25 host 接入）**：`Qwen25` 新增 `cfg["MLP_AUTOCAST"]="fp16"|"bf16"|"fp32"`（默认关闭）：CPU 前向的 FFN 改走 `autocast_mlp_tensor`（fp16/bf16 舍入 matmul，fp32 silu/乘法，ORV autograd）；tiny Qwen25（V=64,D=32,L=2,NH=4,KV=2,FF=64, seq2x8）vs fp32 基线：**fp16** loss rel **1.1e-6**、logits rel **1.8e-4**、全参数梯度 max rel **6.3e-4**；**bf16** loss rel **5.1e-5**、logits rel **1.4e-3**（梯度容差 5e-2 内）；`tests/test_qwen_mlp_autocast_cpu.py` **3 passed**；Qwen25/Qwen3 forward/grad_ckpt 13 passed。**CPU host 参考路径；CUDA 上不启用（仍用 MLP_FP16/amp）；无激活低精存储/显存/速度收益；未接 V3 训练。**
- **R91 进展（autocast op 名单对拍 torch 2.13 CPU autocast(bf16)）**：实测对齐并补全 `autocast_dtype_for` 名单：low-precision 新增 `matvec`（`x@1D`）、`linear` 已含；fp32-only 新增 `softplus/gelu/silu`；实测 `torch.mv/addmv` 在该 CPU autocast 下仍返回 fp32（与 `x@1D` 不同，需注意）。`tests/test_autocast_policy.py` 新增 `test_autocast_policy_matches_torch_autocast_cpu_oracle`（16 个 op 实测）—— **6 passed**。**仍仅 policy 查询层 + CPU host autocast 参考；未接 CUDA kernel dispatch。**
- **R92 进展（真实 Tensor `@` 消费 policy）**：`Tensor.__matmul__` 在 CPU 环境下读取 `T.autocast_dtype_for("matmul")`：处于 `T.autocast_policy(dtype="fp16"/"bf16")` 作用域内且 2D×2D 时走 `autocast_matmul_tensor`（操作数舍入、fp32 累加/输出、ORV autograd）；作用域外/`fp32` 作用域仍走原 fp32 路径（逐位不变）；嵌套 fp16→bf16→退出恢复；CUDA 分支不变。`tests/test_autocast_sim.py` 增 2 例 → **10 passed**（policy/sim/Qwen 合计 19 passed）。**仍仅 CPU host 参考 matmul 路径；无激活显存节省/无 GPU 实测；linear/conv/matmul CUDA 未接入 policy。**
- **R93 进展（CUDA matmul 消费 policy）**：`Tensor._matmul_cuda` 入口在 `autocast_policy(dtype="fp16")` 作用域内临时打开 `rt.fp16_gemm`（2D×2D `X @ W^T`、K/N≥512 走已有 fp16-input GEMM，fp32 累加/master，反向沿用 use16 逻辑；不满足形状自动回 fp32），所有返回路径/3D/nD/惰性 T/2D 分支恢复原 `fp16_gemm` 状态。**V100 实测**（M=16,K=N=512）：`rt.fp16_gemm` 初始 False，进入 scope 后调用期间为 True、调用后/退出后恢复 False；前向 vs fp16-operand fp32-accum 参考 rel **5.1e-7**；作用域外 fp32 路径 rel 3.6e-7 vs 精确 fp32 且与初始一致；梯度形状正常。**仍非全模型/全算子 PyT autocast：只有 matmul(fwd fp16 GEMM 路径) 接入 policy；bf16 未接入 CUDA；无激活显存节省测量、无 PyT amp16 速度/显存对照、未接 V3 训练。**
- **R94 进展（全模型 autocast 对拍 + 反向捕获 + fp16 scratch 碰撞修复）**：① `Tensor._matmul_cuda` 在 forward 时捕获 autocast dtype（`_ac_fp16`），反向 `bw` 用它（或实时 `rt.fp16_gemm`）决定 `use16` → fwd/bwd 一致（PyTorch 每-op autocast 缓存语义；scope 外 `.backward()` 也成立）。② 修 `_fp16_scratch` 只按元素数 key 的隐藏 bug：N==K 方阵（D=512 的 q/k/v/out_proj）反向 g16/a16 撞同一 buffer → dW 变 `a^T@a`（V100：q/k_proj dW 2.3e-3→6.3e2）；改 `(n, slot)`（slot0 前向激活/反向 g，slot1 反向 a）→ 回到 1–2e-3；`tests/test_fp16_scratch_slots.py` 2 passed。**V100 tiny Qwen25 整模型**（PAR V=1024,D=512,L=2,NH=8,KV=8,FF=1536,B=2,S=128）：ORV fp32 vs torch fp32 logits 6.73e-7 / grad 5.14e-6；**ORV ac vs fp32：logits 6.61e-4、grad max 8.95e-3**（attn 1.84e-3 / mlp 4.47e-3 / other 8.95e-3）**优于 torch ac**（logits 8.82e-4、grad max 1.52e-2）；BIG（V=4096,D=1024,L=4,NH=16,KV=8,DH=64,FF=4096,B=4,S=256，71.3M 参数）step min：ORV fp32 **0.1038s** → ORV ac **0.0809s（1.28×）**（fwd 0.0387→0.0295、bwd 0.0647→0.0473；torch ac 0.0256s / 相对 torch fp32 2.13×）；峰值 1894.5→2082.7MB（**+9.9%**，只有 fp16 权重影子，**无激活低精存储**）；3 步 loss 与 fp32 差 ≤5e-3；GradScaler 整模型单步：scale 65536/4096 都 ok、skipped=0，`scaled_grad/scale` vs fp32 rel 1.22e-3（无 scaler 8.95e-3 → loss scaling 有效）。证据 `docs/measurements/ROUND94_V100_AMP_AUTOCAST_FULL_20261223.md`。**仍未做：bf16 CUDA、conv/bmm/attention/非转置 matmul 的 policy、V3 接入。** ⚠ R94 的 1.28× / 「远非 torch 2.1×」速度数字被 exact-CE 污染，**已作废 → 见 R96**。 组合（R94b）：autocast + `MLP_FP16`/`amp_mlp.enable(True)` → BIG peak_live **1873.5MB**（ac-only 2082.7 → 回到 fp32 1894.5 之下）、step 0.0813s 持平、grad max rel **1.43e-3**（好于 ac-only 8.95e-3，因 amp_mlp 反向内部 256× 缩放）。
- **R95 进展（M2 第四批 PyTorch 对齐原语）**：新增 `T.cumprod / T.triu / T.tril / T.diagonal / T.roll / T.linspace / T.logspace / T.eye`（`indexing.py`，CPU host 参考 + ORV autograd；CUDA 明确 NotImplementedError）。`tests/test_indexing_ops_batch4.py` **10 passed**（torch 2.13 CPU 对拍 前向 ≤1e-6 / 梯度 ≤1e-5；cumprod 含 0 元素 6 组特例 + 20 轮 fuzz；diagonal/roll fuzz 过）。**CUDA 未实现；linspace/logspace 无 start/end 求导；未优化性能。**
- **R96 进展（速度重测修正：R94 的 1.28× 被 exact-CE 污染）**：cProfile：默认 `_cross_entropy_cuda_numpy` fwd ~22ms + bwd ~52ms ≈ 74ms/步 主导 0.0809s；V3 用 `TG_CE_FAST=1`。V100 GEMM 微基准：ORV fp16 GEMM = torch half（(1024,1024,4096)：0.171 vs 0.898ms = 5.26×），fp32 也 = torch → GEMM 不是瓶颈。`TG_CE_FAST=1` 重测 BIG：ORV fp32 0.0460s → ORV ac **0.0219s（2.10×）**；torch fp32 0.0505s、torch ac 0.0266s → **ORV ac 快 1.21×**；ORV ac+MLP_FP16 0.0219s / 1873.5MB；分段 ORV ac fwd 0.0082 / bwd 0.0105 / opt 0.0027；PAR 小配置 ac 仍略慢（0.0072→0.0082）；fast-CE 重算精度 ORV ac logits 6.614e-4 / grad 9.276e-3 vs torch ac 8.820e-4 / 1.516e-2。**默认 exact-CE 不改**；证据 ROUND94 §10。
- **R97 进展（autocast 覆盖非转置 2D + 3D bmm）**：`_matmul_cuda` 的 3D bmm / 非转置 2D 分支消费 `_ac_fp16`；`cuda.py` 加 `cublasGemmStridedBatchedEx` fp16 绑定与 `gemm_f16_batched_{ab,nt,tn}_raw` / `gemm_f16_nn_ab_raw`。V100 sweep 定阈值：2D 非转置 MAC≥2^28（1.26–4.07×；更小反而 0.58–0.86×），3D bmm N≥256 且 MAC≥2^27（1.9–3.6×；p@v 的 N=64 无收益→回退 fp32）。Parity：fp16 路径 ac-vs-fp32 fwd ~3e-4 / dA,dB ~3e-4（torch ac ~4–5e-4）；ORV fp32 vs torch fp32 ≤4.2e-7；回退用例差 0。全模型 BIG 0.0219s 不变（与 R96 一致）。证据 `docs/measurements/ROUND97_V100_AMP_MATMUL_COVERAGE_20261223.md`。**未做：≥4D、conv、bf16 CUDA。**
- **R98 进展（M4：ZeRO-1/FSDP 接 ORV autograd + 2 进程 CPU 训练）**：`zero1_adam_step_tensors` + 2 进程训练 selftest（zero1 与 fsdp 各一）；tiny MLP 199 参数、3 步：loss_rel 6.64e-8 / max param rel 1.55e-8 vs full-batch Adam；真分片（m/v 100/rank、m 不等、FSDP shard==full 切片、pid 不同）；修 join-before-drain 队列死锁；`tests/test_zero1_autograd_train.py` 3 passed，M4 回归 19 passed。**仍 CPU host（队列+barrier，非 NCCL/GPU）；无 TP/PP/CP/EP。** 证据 `docs/measurements/ROUND98_M4_ZERO1_FSDP_AUTOGRAD_20261223.md`。
- **R99 进展（M4：TP linear 接 ORV autograd + 2 进程 TP 训练）**：`column_parallel_linear_tensor` / `row_parallel_linear_tensor`（ORV autograd 节点，CPU host；列并行 grad_x=all_reduce(g@W_local,sum)，行并行前向 all_reduce(sum)+bias）；`run_multiprocess_tp_train_selftest`（2 进程，W1 行切/W2 列切，2 层 tanh MLP，2 步 AdamW）：**loss_rel 1.10e-7 / max_grad_rel 1.19e-7 / max_param_rel 1.86e-7** vs full MLP；`tests/test_tp_autograd_train.py` 2 passed；M4 套件 21 passed。**仍 CPU host（非 NCCL/GPU）；仅 linear 层；无通信重叠。** 证据 `docs/measurements/ROUND99_M4_TP_AUTOGRAD_TRAIN_20261223.md`。
- **R100 进展（M4：PP 调度协议 + ORV autograd same-math）**：`pp_schedule.py`：gpipe/1f1b stage 序列、DAG 校验 + in-flight 统计、`run_pp_same_math_selftest`（3-stage MLP，M=4 microbatch，detached 边界 + 激活/梯度消息，2 步 AdamW）：grad_rel 2.98e-7 / loss_rel 2.11e-8 / param_rel 1.02e-6；1f1b max inflight == P、gpipe == M；修了 microbatch mean 未除 M 的 4× 梯度 bug（Adam scale 不变性会掩盖）。`tests/test_pipeline_parallel.py` 5 passed；M4 套件 34 passed。**单进程协议模拟（无多进程 p2p/NCCL/重叠）；toy 3-stage；无 interleaved 1F1B。** 证据 `docs/measurements/ROUND100_M4_PP_SCHEDULE_AUTOGRAD_20261223.md`。
- **R101 进展（M4：CP/Ring attention 参考 + Tensor.max -inf 修复）**：`context_parallel.py`：`ring_kv_order` + `ring_blockwise_attention`（块级 online softmax，causal 跳过 future 块 + 对角上三角 mask）；world∈{1,2,4,8}×causal∈{F,T} 对拍 full attention：out ≤3.2e-7、dq/dk/dv ≤4.1e-7。修 `Tensor.max/min` 遇 -inf → NaN（one-hot mask `-inf*0`）的 parity bug：CPU 路径改 numpy 求值 + `_reduce_values_grad` backward（CUDA 不动）。`tests/test_context_parallel.py` 8 passed + `tests/test_redux_neginf.py` 1 passed；相关回归 36 passed。**单进程算法参考（无多进程 KV ring 传输/梯度环传）；单 head；小规模。** 证据 `docs/measurements/ROUND101_M4_CP_RING_ATTENTION_20261223.md`。
- **R102 进展（M2 第五批数值/工具原语）**：`numeric_ops.py` 11 个 op（nan_to_num/isnan/isinf/isfinite/logcumsumexp/diff/bincount/searchsorted/addmm/outer/tensordot），CPU host + ORV autograd，对拍 torch 2.13：`tests/test_numeric_ops_batch5.py` 24 passed（前向 ≤1e-6、梯度 ≤2e-5；logcumsumexp ±1000 稳定；bincount weights 可微而 torch 无 autograd）。**CUDA 未支持。** 证据 `docs/measurements/ROUND102_M2_NUMERIC_OPS_BATCH5_20261223.md`。
- **R103 进展（M4：expert parallel MoE 参考）**：`expert_parallel.py`：`ep_expert_range` / `ep_local_partial`（topk 路由 + top-k softmax + `x[tok]` 重复索引 + 本地专家 tanh MLP + `scatter_add` 合并）/ dense torch oracle / 2 进程 selftest（partial all_reduce → full out；dX,dWg all_reduce；专家梯度本地）。world∈{1,2,4}×top_k∈{1,2}：out 1.30e-7 / dX 1.53e-7 / dWg 3.38e-7 / 专家梯度 2.12e-7 / loss 8.31e-8；`tests/test_expert_parallel.py` 8 passed。**模拟式 EP（无 token all-to-all / capacity / drop / aux loss）；单 token batch；CPU host。** 证据 `docs/measurements/ROUND103_M4_EXPERT_PARALLEL_20261223.md`。
- **R104 进展（M2：通用 einsum）**：`T.einsum` 与 `nn_ops.einsum` 统一为通用实现：省略号 / 重复下标 / 任意操作数 / size-1 广播 / 隐式输出 / 0-d / autograd；对拍 torch 2.13 `tests/test_einsum.py` 34 passed。**CPU host only。** 证据 `docs/measurements/ROUND104_EINSUM_GENERAL_20261223.md`。
- **R105 进展（M2 batch 6：elementwise 数学原语 + 精确 GELU 默认）**：`elementwise_math.py` 18 个 op（erf/erfc/sigmoid/log1p/expm1/log2/log10/rsqrt/square/sign/trunc/round/sinh/cosh/leaky_relu/isclose/allclose/gelu_exact），`T.*` / `functional.*` / `Tensor.*` 可用；**`F.gelu`/`x.gelu()` 默认改为精确 erf 版**（对齐 torch 默认；tanh 近似需显式参数）。`tests/test_elementwise_math_batch6.py` 11 passed；gelu 相关与 contrib/插件回归 74 passed；全量 1632 passed。**CPU host only；CUDA 未实现；erf 未向量化。** 证据 `docs/measurements/ROUND105_M2_ELEMENTWISE_MATH_GELU_EXACT_20261223.md`。
- **R106 进展（M2 batch 7：shape/view/stack/diag/mesh 原语）**：`shape_view.py` 19 个 op（squeeze/unsqueeze/flatten/ravel/tile/repeat/movedim/expand/unbind/diag/diag_embed/diagflat/meshgrid/vstack/hstack/column_stack/rot90/fliplr/flipud），`T.*`/`functional.*`/`Tensor.*`；torch 2.13 前向+随机 g 反向对拍 `tests/test_shape_view_batch7.py` 14 passed；相关回归 114 passed；全量 1646 passed。**CPU only；tile/repeat/expand 物化（非视图）。** 证据 `docs/measurements/ROUND106_M2_SHAPE_VIEW_BATCH7_20261223.md`。
- **R107 进展（M2 batch 8：比较/逻辑/顺序统计/NaN 归约/like 构造器）**：`stats_ops.py` 24 个 op（gt/ge/lt/le/eq/ne、logical_*、any/all、nansum/nanmean、kthvalue/median/nanmedian/quantile/nanquantile、equal、zeros_like/ones_like/full_like/empty_like + functional.masked_fill）；`tests/test_stats_ops_batch8.py` 9 passed。**CPU host only；quantile 无梯度；nanmedian(dim=) 未实现。** 证据 `docs/measurements/ROUND107_M2_STATS_COMPARE_BATCH8_20261223.md`。
- **R108 进展（elementwise 数学原语 CUDA 优先实现 —— 按用户新策略）**：`cuda.py` 加 29 个 kernel + `CudaRuntime` 方法；`elementwise_math.py` 新增 `_cuda_unary` 路由（CUDA → 内核；CPU numpy fallback）。V100 对拍 torch 2.6：随机形状前向+反向 ≤1e-6、多数逐位 0.0；V100 pytest 28 passed。`T.help` 新词条 `op:erf`/`op:gelu`/`api:gelu_exact`，`T.help.check()` ok=True（28/780）。**仅 16 个 elementwise op 有 CUDA 内核。** 证据 `docs/measurements/ROUND108_CUDA_FIRST_ELEMENTWISE_MATH_20261223.md`。
- **R109 进展（R106 shape/view 原语 CUDA 化）**：19 个 shape op 上 CUDA（16 个用已有原语组合 + diag 族 6 个新 CUDA 内核 `diag_1d/2d_fwd/bwd`、`diag_embed_fwd/bwd`；`_flip_dims` 负步长切片）；V100 对拍 torch.cuda：ferr 0.0 / gerr ≤2.4e-7；V100 pytest 47 passed。**R107 统计/比较仍 CPU-only。** 证据 `docs/measurements/ROUND109_CUDA_SHAPE_VIEW_20261223.md`。
- **R110 进展（R107 统计原语 CUDA 化第一批）**：`nansum/nanmean`（dim/keepdim）走 CUDA 组合路径（3 个新内核 `ewise_nan_to_zero/_bwd`、`ewise_notnan` + CUDA sum/div）；`*_like` 与 `equal` 支持 CUDA；**修 parity：nanmean 全 NaN 切片梯度 torch 为 nan → CPU/CUDA 都改 nan**。V100 `test_stats_ops_cuda.py` 4 passed。**比较/逻辑/any/all/kthvalue/median/quantile 仍 CPU-only。** 证据 `docs/measurements/ROUND110_CUDA_STATS_NAN_REDUCE_20261223.md`。
- **R111 进展（CUDA bool dtype + 比较/逻辑/any-all/masked_fill CUDA 化）**：`_dtype` slot + `_from_gpu(dtype=)` + `dtype`/`to_numpy` 支持 CUDA bool；4 个新内核 `ewise_cmp_tt/ts`、`ewise_logical_tt/not`；`stats_ops` 6 比较 + logical_* + any/all + masked_fill 走 CUDA；修 `Tensor.masked_fill` CUDA 分支 `1.0-mt` 混用 bug（改 `ones+mt*(-1)`）。V100 对拍 torch.cuda 通过，`test_stats_ops_cuda.py` 8 passed。**仍 CPU-only：kthvalue/median/quantile/nanmedian/nanquantile。** 证据 `docs/measurements/ROUND111_CUDA_BOOL_COMPARE_LOGICAL_20261223.md`。
- **R112 进展（索引/形状原语 CUDA 化）**：`flip/roll/triu/tril/diagonal`（`indexing.py`）+ `stack`（`__init__.py`）用已有 CUDA 原语组合实现（负步长切片/cat/mask 乘/permute）——无新内核；V100 对拍 torch.cuda ferr/gerr 0.0，`tests/test_indexing_cuda.py` 5 passed。**仍 CPU-only：kthvalue/median/quantile 等排序统计、argmax/argmin/prod/logsumexp/softmax/gather/scatter/topk/sort 等。** 证据 `docs/measurements/ROUND112_CUDA_INDEXING_FLIP_ROLL_TRI_DIAGONAL_20261223.md`。
- **R113 进展（softmax/log_softmax/logsumexp/cumsum CUDA 化）**：`indexing.py` 四函数加 CUDA 组合路径；修 logsumexp(dim=None) 梯度（改 per-axis 展平路径）与 cumsum helper 漏定义。V100 对拍 torch.cuda 26 组全过、`tests/test_softmax_cuda.py` 4 passed；全量 1663 passed / 111 skipped / 23 failed（同批 pre-existing）。**仍 CPU-only：argmax/argmin/amax/amin/prod/cumprod/nonzero/unique/masked_select/sort/argsort/topk/gather/scatter、排序统计 kthvalue/median/quantile 等。** 证据 `docs/measurements/ROUND113_CUDA_SOFTMAX_LOGSUMEXP_CUMSUM_20261223.md`。
- **R114 进展（`T.functional.softmax/log_softmax` CUDA 任意 dim）**：非 lastdim 回退 indexing 组合路径（lastdim 保原生内核）；V100 对拍通过；`tests/test_softmax_cuda.py` 5 passed。证据 `docs/measurements/ROUND114_FUNCTIONAL_SOFTMAX_CUDA_ANY_DIM_20261224.md`。
- **R115 进展（Tensor 方法 API 补齐）**：23 个索引/归约算子挂成 `Tensor` 方法（`x.argmax()`、`x.softmax()`、`x.sort()` 等；薄代理、同顶层实现）。修 contrib `roll` 撞名（functional.roll/flip 挂 core + 仅撞名者预登记）。本机 1666 passed / 113 skipped / 23 failed（同批 pre-existing）；V100 `test_tensor_methods_r115.py` 4 passed。证据 `docs/measurements/ROUND115_TENSOR_METHODS_API_20261224.md`。
- **R116 进展（functional nn 算子 batch 9）**：`layer_norm/rms_norm/elu/selu/mish/softplus/logaddexp/addcmul/addcdiv/clamp_min/clamp_max/frac/copysign/heaviside` 14 个 op；修 x=0 次梯度与 torch 不一致（激活改精确解析反向）；`tests/test_functional_extra.py` 8 passed；全量 1674 passed / 113 skipped / 23 failed（同批 pre-existing）。**CPU host/组合实现；未 CUDA 化。** 证据 `docs/measurements/ROUND116_FUNCTIONAL_NN_OPS_20261224.md`。
- **R117 进展（扩散模型/扩散语言模型基础原语 `diffusion.py`）**：噪声调度 linear/cosine/scaled_cosine/sigmoid + NoiseSchedule（后验/SNR/DDP/Min-SNR 权重）；q_sample/predict_x0/ddim_step；sinusoidal timestep embedding；masked diffusion mask 概率与权重；space_timesteps。`tests/test_diffusion_r117.py` 10 passed（独立公式对拍）。速度基准：q_sample≈1.0× torch、mask_probs 更快，embedding 优化后对单线程 torch 1.83×（R119 更正：R117 的 3.8× 为线程数不对等对比）。证据 `docs/measurements/ROUND117_DIFFUSION_PRIMITIVES_20261224.md`。
- **R118 进展（GradScaler 对齐 torch.amp API）**：`scaler.scale(loss)`、`is_enabled`、getter/setter、`update(new_scale)`、`enabled=False` 透传、`unscale_(optimizer)`、step 透传；与 ORV 旧 step 内 backoff/growth 语义不双计。既有 AMP 31 passed，新 `test_grad_scaler_torch_api_r118.py` 7 passed；全量 1691 passed / 113 skipped / 23 failed（同批 pre-existing）。证据 `docs/measurements/ROUND118_GRADSCALER_TORCH_API_20261224.md`。
- **R120 进展（真 AMP conv autocast）**：`T.autocast_policy` 接入 conv2d CPU 路径（操作数舍入 fp16/bf16、fp32 累加）；conv1d/nn.Conv2d 自动生效；无 autocast 不变。`tests/test_conv_autocast_cpu.py` 6 passed；全量 1697 passed / 113 skipped / 23 failed（同批 pre-existing）。CUDA conv 路径未接。证据 `docs/measurements/ROUND120_CONV_AUTOCAST_CPU_20261224.md`。
- **R121 进展（Tensor dtype 转换 API）**：`.half()/.bfloat16()/.float()/.double()/.int()/.long()/.bool()/.byte()` + `.to(dtype)`；torch 对拍：half/bf16 舍入逐位一致、int 截断、half 可微。`tests/test_tensor_dtype_cast_r121.py` 7 passed；全量 1704 passed / 113 skipped / 23 failed（同批 pre-existing）。**fp16/bf16 数值仍 float32 存储（dtype 标签，不省显存）；double 是标签。** 证据 `docs/measurements/ROUND121_TENSOR_DTYPE_CAST_20261225.md`。
- **R122 进展（Tensor 基础 API）**：item()/tolist()/len()/iter()/bool()/is_leaf/is_floating_point()/mT；torch 语义对拍 `tests/test_tensor_basic_api_r122.py` 7 passed；全量 1711 passed / 113 skipped / 23 failed（同批 pre-existing）。证据 `docs/measurements/ROUND122_TENSOR_BASIC_API_20261225.md`。
- **R123 进展（Tensor clone/就地写/grad-mode API）**：clone/requires_grad_/zero_/fill_/copy_/swapaxes/swapdims/split/chunk + T.is_grad_enabled/enable_grad/set_grad_enabled。6 passed 1 skipped；全量 1717 passed / 114 skipped / 23 failed（同批 pre-existing）。就地写仅 CPU。证据 `docs/measurements/ROUND123_TENSOR_INPLACE_GRADMODE_API_20261225.md`。
- **R124 进展（工厂/随机函数）**：T.empty/T.randint/T.randperm/T.rand_like/T.randn_like/T.normal；`tests/test_factory_random_r124.py` 6 passed；全量 1723 passed / 114 skipped / 23 failed（同批 pre-existing）。随机走 numpy 全局 RNG。证据 `docs/measurements/ROUND124_FACTORY_RANDOM_API_20261225.md`。
- **R125 进展（向量范数/距离/相似度）**：`T.vector_norm/norm/cosine_similarity/dot/vdot/pairwise_distance/pdist`（`vector_ops.py`，组合实现可微）；torch 对拍 6 passed；全量 1729 passed / 114 skipped / 23 failed（同批 pre-existing）。证据 `docs/measurements/ROUND125_VECTOR_NORM_DISTANCE_OPS_20261225.md`。
- **R126 进展（激活/数值补充）**：relu6/hardtanh/celu/tanhshrink/hardshrink/softshrink/logsigmoid/softmin/xlogy/xlog1py/logaddexp2/entr + 顶层 T.relu/T.tanh；边界梯度按 torch；entr x<0→−inf（初版错→修）。`tests/test_activation_extra_r126.py` 8 passed；全量 1737 passed / 114 skipped / 23 failed（同批 pre-existing）。证据 `docs/measurements/ROUND126_ACTIVATION_NUMERIC_EXTRAS_20261225.md`。
- **R127 进展（形状/索引补充）**：`shape_extra.py`：swapaxes/broadcast_to/broadcast_tensors/expand_as/view_as/unflatten/select/tensor_split/hsplit/vsplit；torch 对拍 6 passed；全量 1743 passed / 114 skipped / 23 failed（同批 pre-existing）。证据 `docs/measurements/ROUND127_SHAPE_INDEX_EXTRAS_20261225.md`。
- **R128 进展（通用损失函数）**：`losses_extra.py`：mse/l1/smooth_l1/huber/nll/kl_div/bce/bce_with_logits/one_hot/normalize（torch 对拍 7 passed）；修 loss 0-d shape、normalize 零行梯度 nan、整数 target 转 float、bce pos_weight。全量 1750 passed / 114 skipped / 23 failed（同批 pre-existing）。证据 `docs/measurements/ROUND128_LOSES_EXTRA_20261225.md`。
- **R129 进展（`T.linalg` 线性代数）**：det/inv/solve/cholesky（可微，梯度对拍 torch）/qr/svd/eigvalsh/eigh/eigvals/lstsq/pinv/matrix_rank/slogdet/norm/vector_norm；修 cholesky backward 公式与 2-D 矩阵 norm 语义。`tests/test_linalg_r129.py` 6 passed；全量 1756 passed / 114 skipped / 23 failed（同批 pre-existing）。证据 `docs/measurements/ROUND129_LINALG_20261225.md`。
- **R130 进展（函数式 nn：embedding/linear/dropout/gumbel_softmax）**：`nn_functional_extra.py`；embedding padding_idx 只置梯度 0（初版错置输出 0→修）；linear 吃 autocast；gumbel hard 改 straight-through。torch 对拍 6 passed；全量 1762 passed / 114 skipped / 23 failed（同批 pre-existing）。证据 `docs/measurements/ROUND130_FUNCTIONAL_NN_OPS_20261225.md`。
- **R131 进展（杂项通用算子）**：cummax/cummin/trace/argwhere/clip/signbit/triu_indices/tril_indices/block_diag/trapezoid/lgamma/digamma/erfinv/sinc/i0/histc/bucketize；修 signbit import、cummax 并列 index、trapezoid 2-D axis。torch 对拍 6 passed；全量 1768 passed / 114 skipped / 23 failed（同批 pre-existing）。证据 `docs/measurements/ROUND131_MISC_OPS_20261225.md`。
- **R132 进展（优化器 state_dict + .TG 往返）**：`_Optim.state_dict()/load_state_dict()`（AdamW/LAMB torch 键名；Muon/Adafactor/Lion/SGD ORV 属性名）；tg_save(safe)→tg_load→续训 == 未中断；tourch AdamW 交叉验证 6e-8。5 passed；全量 1773 passed / 114 skipped / 23 failed（同批 pre-existing）。证据 `docs/measurements/ROUND132_OPTIM_STATE_DICT_TG_20261225.md`。
- **R133 进展（V100 CUDA 实测 + 标量加减修复）**：UU 远程终端恢复 V100；torch 2.6 交叉 83 passed、CUDA 42 passed；修 `x+1`/`x-1`/`1-x`/`maximum|minimum(scalar)`/`cosine_similarity` 的 CUDA 混用报错；2 个 CUDA 测试 V100 passed；host-numpy 新算子 CUDA device-drop 待统一。
- **R134 进展（V100 ntfy ops 通道）**：`tools/v100_ops_agent.py` + `v100_ops_client.py`；V100 ping/exec 实测通过；`V100_OPS_ENSURE` 每 5 分钟保活；不再依赖 UU 窗口。
- **R135 进展（losses CUDA）**：mse/l1/smooth_l1/huber 的 CUDA tensor-op 组合路径（clamp 恒等式代 where）+ grad 对拍 torch.cuda；nll/kl_div/bce/bce_logits/normalize/one_hot 加 _cuda_guard。V100 11 passed；全量 1773 passed/120 skipped/23 failed。
- **R136 进展（CUDA where）**：`T.where` CUDA mask 组合 `x*m+y*(1-m)` + autograd；V100 3 个 CUDA where 测试与 torch.where 值/梯度对拍通过。
- **R137 进展（bce/kl_div CUDA + pos_weight 修正）**：bce_with_logits/binary_cross_entropy/kl_div CUDA 组合路径；修 bce_with_logits pos_weight 对 soft target 的 CPU 旧语义 bug。V100 17 passed；全量 1774 passed/128 skipped/23 failed。
- **R138 进展（nll_loss/normalize CUDA）**：one-hot mask nll_loss + CUDA 范数 normalize（零行 where 修 nan）；V100 14 passed；全量 1774 passed/132 skipped/23 failed；_cuda_guard 只剩 one_hot。
- **R139 进展（0-d CUDA shape + AMP e2e）**：修 `ascontiguousarray` 把 0-d CUDA 张量升成 (1,)（CE 返回标量、`.cuda()` 形状 ()）；V100 autocast fp16 GEMM + GradScaler + AdamW 端到端 3 步（overflow skip/backoff、state_dict tg 往返回归）；V100 6 passed；回退基线确认全量无回归（24 failed 同列表）。
- **R140 进展（AMP 速度/显存测量）**：默认 ORV 4.18 ms vs torch 0.67；默认 CE 是瓶颈（1.57ms）；TG_CE_FAST=1 → ORV 1.15–1.24，autocast 1.05–1.10×；autocast 不省显存（21.5 vs 19.0 MiB）。
- **R141 进展（CUDA conv autocast）**：修 CUDA conv2d padding 的 mask 设备 bug；CUDA conv 消费 autocast policy（fp16/bf16 操作数舍入 + STE）；V100 10 passed（4 新 + 6 CPU）。
- **R142 进展（activation CUDA + 梯度别名 bug）**：activation_extra 10 函数 CUDA 化；修 CPU+CUDA xlogy/xlog1py 梯度；修 `_acc` in-place 累加导致的共享梯度缓冲别名（a+b+|a−b| 梯度错）→ 改 out-of-place。V100 16 passed / 全 CUDA 71 passed。
- **R143 进展（dropout/gumbel CUDA + 探针）**：修 dropout/gumbel_softmax CUDA 设备混用；embedding CUDA 验证；列剩余 device-drop 清单（trace/linalg/lgamma…）；V100 17 passed。
- **R144 进展（misc_ops/linalg CUDA guard）**：`_np` 集中 guard → 13 个 misc + linalg 族 CUDA 输入抛 NotImplementedError（不再静默回 CPU）；V100 15 passed；全量 1773 passed/156 skipped/24 failed。
- **R145 进展（misc CUDA trace/trapezoid/block_diag）**：三个 device-drop 算子改 CUDA 组合实现（可微）；V100 12 passed；全量 1773 passed/159 skipped/24 failed。
- **R146 进展（bf16_act_store 验证）**：V100 A/B：mul 输出压缩 peak −8.3%、三元链 −15%；loss 差 0.5%/0.02%；3 CUDA tests passed。默认关闭、只 add/mul 输出。
- **R147 进展（signbit/argwhere CUDA）**：numpy 值 + CUDA bool/int64 壳；V100 14 passed；GitHub 不可达 → ntfy 上传。
- **R148 进展（misc_ops 余下 8 个 CUDA host fallback）**：lgamma/digamma/erfinv/sinc/i0/histc/cummax/cummin → CUDA 壳；misc guard 全清；V100 16 passed。
- **R149 进展（linalg CUDA）**：det/inv/solve/cholesky（GpuBuf 梯度→numpy→h2d）+ 非可微全量 host-fallback；guard 体系解除；V100 11 passed。
- **R150 进展（CUDA 回归审计）**：V100 `-k cuda` 105 passed/1 skipped；本地全量 1773/169/24（同基线）；R133–R149 总结与已知边界入档。
- **R151 进展（einsum CUDA）**：host-fallback（numpy 值 + CUDA Tensor；GpuBuf grad→VJP→h2d）；28 case 对拍 torch.einsum；V100 62 passed。
- **R152 进展（nonzero/unique/searchsorted CUDA）**：host-fallback 三个 + bucketize 随之可用；V100 8 passed。余：sort/argsort/topk/median/kthvalue/quantile/masked_select/gather。
- **R153 进展（sort/argsort/topk CUDA）**：host-fallback（values 可微 scatter，indices int64）；V100 11 passed。
- **R154 进展（kthvalue/median/quantile CUDA + 0-d quantile 修复）**：host-fallback 三个 + nanquantile；修 quantile 标量形状 (1,)→0-d；V100 11 passed。
- **R155 进展（gather/masked_select CUDA + index_select outer>1 修复）**：host-fallback 两个；修 index_select outer>1 返回 CPU 的 device drop；V100 3 passed（合跑 22）。
- **R156 进展（scatter_add/scatter/index_put CUDA + index_put grad 语义修复）**：host-fallback 三个；修 accumulate=False 梯度应为 0；V100 20 passed。
- **R157 进展（numeric_ops CUDA）**：nan_to_num/isnan/isinf/isfinite/logcumsumexp/diff host-fallback；addmm/outer/tensordot 解 guard 走组合；V100 4 passed。
- **R158 进展（prod/amax/amin/cumprod CUDA）**：host-fallback 四个；V100 3 passed；any/all 探针 ValueError 追查为CPU 同样现象（Tensor.__gt__ 返 ndarray），非 CUDA bug。
- **R159 进展（bincount CUDA）**：numeric_ops 最后一个 host-only op 接 CUDA；V100 2 passed；numeric_ops CUDA 全覆盖。
- **R160 进展（CUDA 回归审计 #2）**：V100 `-k cuda` 157 passed/1 skipped（+52）；本地 1773/221/24（同基线）；R151–R159 总结与剩余 gap 入档。
- **R161 进展（functional_extra CUDA）**：elu/selu/mish/softplus/logaddexp host-fallback；修 copysign 混用；修 heaviside device drop（+标量 values）；V100 2 passed。
- **R162 进展（nanmedian(dim=None) CUDA）**：host-fallback 实现 + 测试；V100 实测确认 torch grad 约定；**ntfy 429 → V100 验证待补**。
- **R163 进展（isclose CUDA）**：host-fallback 实现 + 测试；V100 验证 pending（ntfy daily quota，与 R162 一起排队）。
- **R164 状态快照**：本地全量 1773/225/24（同基线）；V100 验证排队（R162/R163 pending，ntfy daily quota）。
- **R165 进展（unique(dim=...) CPU）**：实现 dim 版 unique（PyT 对拍）；CUDA 走 R152 递归自动覆盖（待 V100）；本地 4 passed。
- **R166 进展（searchsorted out_int32）**：实现 int32 输出（CPU + CUDA 路径）；本地对拍 torch 通过；CUDA 用例待 V100。
- **R167 进展（nanmedian(dim) CPU）**：实现 dim/keepdim 版（values/indices/grad 对拍 torch）；本地 17 passed；CUDA dim 版仍未实现。
- **R168 进展（embedding scale_grad_by_freq CPU）**：实现频率缩放梯度（对拍 torch）；CUDA/scale 与 sparse 仍明确拒绝；本地 9 passed。
- **R169 进展（linalg.solve left=False）**：实现 X A = B（CPU+CUDA host-fallback）+ 梯度（对拍 torch）；本地 8 passed；CUDA 用例待 V100。
- **R170 进展（AvgPool count_include_pad=False）**：实现有效元素均值分母（值+grad 对拍 torch）；本地 20 passed。
- **R171 进展（BatchNorm track_running_stats=False）**：train/eval 都用 batch 统计且不更新 running；值+grad 对拍 torch；本地 23 passed。
- **R172 进展（AvgPool divisor_override）**：支持 divisor_override（int 分母）；值+grad 对拍 torch；本地 26 passed。
- **R173 进展（BatchNorm momentum=None）**：累积平均 + num_batches_tracked；对拍 torch；本地 19 passed。
- **R174 本地全量回归**：1809 passed / 228 skipped / 24 failed（同基线，+36 passed）；V100 待补队列 5 项。
- **R176 进展（pooling ceil_mode）**：MaxPool/AvgPool ceil_mode=True（ceil 尺寸+裁窗+inpad 分母）；值+grad 对拍 torch；本地 40 passed。
- **R177 进展（BatchNorm reset_running_stats）**：torch 同名方法；本地 20 passed。
- **R179 进展（V100 验证 + 2 个 bug 修复）**：pending 5 项全部 V100 通过；修 nanmedian lower-median 与 isclose inf 语义；全量 -k cuda 164 passed / 1 skipped。

## 4. 并行（DP/FSDP/TP/PP/CP/EP/Ring）

先做最小可用、然后扩展（当前只有单机单卡真机；无 2-GPU 可用资源，先做协议/模拟/单机多进程测试）：
1. **保留已验证的 DP**（共享内存/文件屏障；单卡双进程已验证）；把它纳入统一 `ProcessGroup` 后端接口。
2. **FSDP / ZeRO-1/2/3**（分片优化器→分片梯度→分片参数）优先（直接解决显存，收益最大）：参数 all-gather、梯度 reduce-scatter、优化器分片、checkpoint 分片、prefetch/overlap。
3. **TP**（按 head/hidden 切分 + 行列并行 fused）；**PP**（分阶段、微批调度、激活收发）；**CP/Ring**（长上下文：序列分块、KV 环传、Ulysses/ZigZag）；**EP**（MoE 专家分片、all-to-all、容量路由）。
4. 通信后端抽象：先接 NCCL（CUDA）/RCCL（ROCm）或自家传输；没有硬件时用单机多进程模拟；所有集合通信有正确性判据（如梯度/参数与单卡等价）。
5. 验收：2 卡（当获取资源后）DP/FSDP 与单卡 same math；通信/显存账本；大规模配置（如 30B/100B 模拟/分片）的显存估算与启动测试。

## 5. 后端抽象（为 ROCm / Vulkan 铺垫）

- 先约束，不急着做第二个后端：核心 `Tensor/autograd` 与 `Backend` 接口解耦（allocator、stream/event、GEMM、kernel registry、op dispatch、dtype/layout/capabilities、错误语义）；CUDA 特有代码收口到 `backend_cuda`；**禁止向核心层继续泄漏 cuda 符号**。
- Op registry 带后端/arch/dtype capability；插件 6 轴继续保留；缺后端时“明确报不可用”，不得静默回退错误语义。
- 契约测试（后端无关）：CPU 作为语义参考之一，CUDA 为性能/数值参考；ROCm 先做推理→训练，Vulkan 先做推理/小模型，按用户时间安排。

## 6. 速度（在 parity 之后；用 PyT 逻辑作 oracle）

当前 5090 满配置 phase：fwd 11.19s / bwd 24.84s / opt 1.45s（total 37.52s；PyT fp32 29.34s）。  
按用户建议：“先套用 PyT 的计算图/逻辑链，再在逻辑上找相同数据少算”：
1. **Checkpoint 重算缓存**：forward 与 backward recompute 的 QKV、QK-norm、RoPE 数值逐位相同；在显存预算内（当前只余 ~0.5GB，需按层/按比例）缓存这些中间量，跳过重算的 QKV 投影。要求：loss/gnorm/权重与不缓存逐位或 ≤当前容差一致；实测时间/显存。
2. **精确同值复用**：共享常量、公共注意力 mask/plan、RoPE 表、router top-k 结果、同层多分支相同 projection 等；只接受可证明等价。
3. **Python/launch 开销**：R51 cProfile 显示 Python launch 与 checkpoint bw 是大头；推进 CUDA Graph（静态形状、参数/激活复用）、更少/更融合 kernel、避免逐参数 Python 循环；先在小步测验证再上满配置。
4. **fast CE 继续保留**（已验证：6.55× 速、gnorm 逐位同、loss 差 2.2e-5）；严格对拍可切 exact。
5. **AMP** 是结构性收益（显存/算力），按 §3 单独验证；不能用 grad_ckpt 滥用/量化替代质量。
6. PyT fp32 对照（29.34s）作为同精度 speed oracle；PyT amp16 只作生产配方参考，不能混比宣称达标。

## 7. 里程碑（建议 6 阶段，先做 1–3）

| 阶段 | 交付 | 验收 |
|---|---|---|
| M0 收口（本轮） | R52 aux fix、step1 定位、report | exact CE 对照；step1 per-param；回归 |
| M1 通用序列化 | TGArchive 规范+实现+测试；TGModel↔HF/GGUF 打通 | roundtrip/ safe-mode/旧 TG4 回归/推理 GO 跑通 |
| M2 Parity 基座 | `op_parity_matrix` + 首批 20–30 通用 op（含前沿注意力/位置/归一化/MoE）+ 统一容差 | 每 op 用例与数值证据；无回归 |
| M3 真 AMP | autocast+GradScaler 契约/实现/集成；5090 对照 PyT amp16 质量/显存/速度 | overflow/skip/resume；显存降、误差在容差 |
| M4 并行 | 统一 ProcessGroup + FSDP/ZeRO + TP/PP/CP/EP/Ring 设计/单机测试 | 有 2+卡时 same math + 显存/吞吐 |
| M5 前沿架构复现 | 用通用原语复现 small K3/V4.1 关键块（KDA/Gated MLA/LatentMoE/稀疏 KV/视觉）；不硬编码论文 | ORV vs PyT 同实现误差；非“支持全规模”声明 |
| M6 后端 | ROCm/Vulkan 契约与首个后端路径 | 后端无关测试；性能/精度记录 |

## 8. 当前下一步（本轮后立即做）

1. 关闭 step1 剩余漂移：dump step0 后 ORV/PyT 权重，A/B `ns_dtype=fp32`、`moe_impl=sorted`；明确是 optimizer 还是路由/aux 路径；保持 R52 fix 的回归。
2. 写 `TG_FORMAT_V2.md` 规范 → 建 `tg_archive.py` 原型与测试（把 `.TG` 双模落地为可运行代码，先不破坏 TG4 推理）。
3. 建立 `OP_PARITY_MATRIX` 工具与首批 op（MLA/KDA/GroupNorm/Conv3d/YaRN/高级索引/FFT 等按实际依赖排序）。
4. 开始 autocast/GradScaler 设计；与用户确认资源（何时有 2-GPU 可测并行）。

> 说明：本路线由 2026-12-22 用户指示“通用算子 + 严格 PyT 对齐 + 真 AMP + 多卡并行；TG 通用序列化；先抄 PyT 再优化；后端抽象铺垫”整理。执行中以实测更新；不把规划当已完成。
