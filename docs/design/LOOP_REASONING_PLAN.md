# Loop 深度推理 / LoopCD 调研与 TGAI NB v2.7 实验设计

> **性质**：调研 + 方案设计文档。**未修改任何仓库文件、未使用 GPU**（只做了网络抓取与本地只读检查）。
> **生成时间**：2026-12-04（Asia/Shanghai）　**作者**：loop-research（子代理）
> **标注约定**：`[F]` = 已核实事实（附来源）；`[I]` = 推断/设计假设；`[U]` = 未能核实。
> **行号说明**：本地 GO 引擎行号基于 `D:\tgai_nlp\TGAI GO`（2026-10-18 版）。工作区 `_review\TGAI-GO`
> 里另有一份更新的 `tgai_engine.c`（2026-11-25，244,417 B），行号会漂移，**实现前必须以最新源码复核**。

---

## 0. TL;DR（先看这 10 条）

1. **视频提到的仓库真实存在**：`jasontitus/dsv41-loop-eval`，2026-12-01 创建、3 天 170 star、MIT，
   作者是**个人**而非 DeepSeek 官方；内容是"循环 adapter + 评测脚本"，**不是** DeepSeek 发布的模型能力。[F]
2. **Loop 的做法**：冻结 `DeepSeek-V4.1-Flash-1017`（README 自称 552B），只循环中间 12 层 `L24–L35`，
   `L0–L23` 前奏跑一次、`L36–L39` 收尾跑一次；深度 `T=1..8+`，每遍复用同一组 core 层，
   但**每遍有独立的 128-token SWA KV 缓存**（避免 pass1 污染 pass0 的窗口）。[F]
3. **Adapter 是必需的**：R5-A@300 仅 35.4M 参数（约 135 MiB FP32 / 71 MB BF16，占 552B 的 0.0064%），
   由"每遍入口 WorkspaceEntry（gs/gm 门控 + 低秩 A/B）" + "16 层 × 8 个挂点的 stem LoRA（rank r，scale=alpha/r=2.0）"组成；
   core LoRA 只在第 2 遍起生效，coda LoRA 只在 `T>1` 生效。[F]
4. **LoopCD 的真实公式不是"logits 加权"**：默认作用于**隐藏态**（coda 层之前），
   `pushed = mf + ω(mf − rf)`，再按 RMS 归一回 `mf` 的尺度；`rf` 默认是**上一遍** `s_{T-2}`（`ref=prev`），
   也可选**第一遍** `s_0`（`ref=first`）；默认 `ω=0.3`。[F]
5. **关键反直觉事实（会改变实验设计）**：门控/LoRA 全零时，`T=2` 与 `T=1` **逐位相同**——
   项目自己的"Gate 0"就是验证这件事。⇒ **没有训练过的 adapter，单纯"跑 depth=2"在数学上是空操作**，
   "免训练直接加循环"这条路在 V2.7 上不成立。[F]
6. **LoopCD 论文只在原生循环模型上验证**（Huginn / Ouro 等 4 个家族）：Ouro-2.6B AIME24 61.88→73.33（Logits 版），
   Huginn HumanEval 22.56→31.71（Hidden 版），并可"循环数减半仍追平满深度"。普通非循环 Transformer 不在验证范围。[F]
7. **项目自报成绩**（写在 `run_friend_eval` 里的参考基线，LiveCodeBench v6，n=33）：
   满精度基座 25/33(75.8%) → R5-A@300 loop=2 28/33(84.8%)，+3 题、平均 token 16,979→12,436。
   但 n=33、3 题≈9pp≈1.2σ，且各臂混淆了"精度/深度/adapter/CD/生成长度"，**不能当期望效应量**。[F]+[I]
8. **DeepInfer 是 DeepSeek 官方框架**（27,755 star，Apache-2.0，2026-10-16 创建），为 V4.1-Flash 生产服务；
   关键点：MoE 用 **EP+EPLB**（decode Wide-EP 64–128）、P/D 分离、**SWA bounded replay**、
   **paged KV**（block KV 落 3FS，SWA KV 在 host 内存）、DSpark+置信度投机验证、异步调度、确定性采样；
   它**起源于 vLLM 但已不是 vLLM 插件**，且只支持 SM100 / Ascend 950（V100 用不了）。[F]
9. **本地现状与任务书不一致**：TGAI NB V2.7 实测是 **~3.0B**（28 层/d=1024/16 头/8 专家 top-2/vocab 32779/θ=10000/head_dim=64/tied embed），
   **不是 0.5–1.5B**；且**本机没有 V2.7 权重**（只有 tokenizer 与训练代码），权威副本在 V100 NAS（当前不可达）。[F]
10. **建议顺序**：先做**实验 1（免训练、零/低额外前向的早退对比解码 + 朴素复跑对照）**，一晚内可证伪；
    只有在实验 1 观察到真实信号，才投入实验 2（约 1M 参数的小 adapter，V100 32GB 可训，估算 1–3 h/3k 步）。
    **先决条件**：root 先确认模型口径、给出 V2.7 权重路径与 V100 环境、确认评测集未被训练污染。

---

## 1. 事实核验（视频说法逐条）

### 1.1 仓库与定位

| 项 | 核实结果 | 证据 |
|---|---|---|
| 仓库存在 | ✅ `jasontitus/dsv41-loop-eval`，公开，MIT，default=main | <https://api.github.com/repos/jasontitus/dsv41-loop-eval> |
| "2026-12 热门" | ⚠️ 2026-12-01 创建、2026-12-02 最后 push、**170 star / 16 fork / 3 open issue**。3 天 170 star 算有热度，但**不是** DeepSeek 官方项目 | 同上 |
| 项目定位 | 描述原文：`DeepSeek-V4.1 Looped Reasoning (R5-A) 1-command eval kit for M3 Ultra & DGX Sparks` —— 是"安装器 + 评测套件" | 同上 |
| 与 DeepSeek 官方的关系 | ❌ 无官方关系。R5-A 权重在第三方 HF 账号 `sliderforthewin/Looped-DeepSeek-V4.1-Flash`（README 自述；HF 页本次抓取失败 [U]） | README |

### 1.2 循环怎么实现（来自 `vllm_loop/DESIGN.md` + `README`）

- **层划分**：`prelude L0–L23`（含全局压缩 MLA KV 源层 `L0–L20`）→ **`core L24–L35`（12 层，反复执行）** → `coda L36–L39`（执行一次）。[F]
- **深度参数**：vLLM 插件用环境变量 `DSV41_LOOP_DEPTH`（`1`=stock；`2…8+`）；macOS `sushi` 后端用 CLI `--loop <ckpt> --loop-depth <N>`。[F]
- **KV 隔离**：core 层每层只有 128-token 局部 SWA；当 `T>1` 时，每个 pass 分配独立的 `DeepseekV4SWACache`（约 0.8 MB/序列：12 层 × 128 token × 528 B），
  pass1 绝不覆盖 pass0 的窗口；index-source 层（24/28/32）在每个 pass 重跑 indexer 并覆写 `topk_indices_buffer`。[F]
- **边界状态**：上游 `DeepseekV4DecoderLayer` 把 FFN 的 `mhc_post` 延迟到下一层的 `mhc_shifted_post_pre`；循环边界（23→24、35→36）必须先"物化"
  4-stream 超连接状态 `h: [T, hc=4, D=5120]`（bf16），并显式携带 `pre_mix`。[F]
- **禁用旁路**：启用循环时强制关闭 specialized decode / SWA bounded replay / sequence parallel，并要求 `--enforce-eager`、`--no-swa-bounded-replay`。[F]
- **硬件门槛（说明这套东西离我们很远）**：vLLM 路径要求 4×≥94 GB（RTX PRO 6000 96GB / H100 NVL / H200）或 8×80 GB H100；
  4×80 GB H100 会因 SM90 把 MXFP8 反量化到 BF16 而 **OOM 约 240 MiB**；磁盘 ~500 GiB 权重 + 47.2 GiB/rank Engram offload。[F]

> **注**：视频里的 `TF_DS_DEPTH=2` 在 README / DESIGN / install_mac.sh / run_friend_eval / math_ops.py 中**均未出现** [U]。
> 实际存在的名字是 `DSV41_LOOP_DEPTH` 与 `--loop-depth`。`TF_DS_DEPTH` 可能是视频转述错误或别的项目变量，**不要照抄**。

### 1.3 Adapter（R5-A@300）结构（`math_ops.py` / `DESIGN.md`）

- **规模**：35.4M 参数，`~135 MiB FP32 / ~71 MB BF16`，`0.0064% of 552B`（README 自述；552B 未独立核实 [U]）。[F]
- **WorkspaceEntry（每遍一个，pass 1..passes-1；超出训练遍数时 `slot=min(p, trained_passes-1)`）**，fp32 内部计算、最后一次性 round 到 anchor dtype，`eps=1e-6`：
  ```
  ns = s / rms(s) ;  na = a / rms(a)
  s_hat = ns * (rms(a) / rms(ns))
  delta = concat([ns, na], -1) @ A @ B          # A:[2D,r] B:[r,D]
  out   = a + tanh(gs) * (s_hat - a) + gm * delta
  # gs, gm ∈ R^{hc×D}，初值 0 ⇒ 输出 == anchor（逐位）；zero_short_circuit 直接返回 anchor
  ```
  `a` = anchor（循环入口隐藏态），`s` = 上一遍 core 输出。[F]
- **Stem LoRA**：适配层 `L24–L39`（core 12 + coda 4），每层 **8 个挂点**：`wq_a / wq_b / wkv / wo_a(8 组) / wo_b / shared_experts.w1/w3/w2`；
  `scale = alpha/rank = 2.0`；`delta = (scale * ((x.float() @ A) @ B)).to(out.dtype)`，全部 fp32 中间量；
  **core LoRA 只在 pass≥1 激活，coda LoRA 只在 T>1 激活**（`control=True` 时例外）。[F]
- **导出格式**：`loop.json` + `entry.safetensors` + `core/adapter_config.json` + `coda/adapter_config.json`；
  也支持 trainer 目录（`loop_config.json` + `loop.safetensors`）。`_TARGET_TO_ATTR` 严格校验，缺一个 target 就报错（不静默丢）。[F]

### 1.4 LoopCD 的确切公式（**这是视频说法最需要纠正的地方**）

`math_ops.py::loop_cd(final, ref, omega)`，注释明确"exact match to `arXiv:2610.02185` / exl3_mlx.loop.loop_cd"：[F]

```python
# 仅当 T>=2 且 omega != 0.0；作用位置：最后一遍 core 输出 s_{T-1} 之后、进入 coda 层 36 之前
mf = final.float32 ; rf = ref.float32
pushed = mf + omega * (mf - rf)
out = pushed * (rms(mf) / rms(pushed))      # 把推远后的向量拉回 mf 的逐 token/流 RMS 尺度
out = out.to(final.dtype)                    # 只 round 一次
# ref = s_{T-2}（"prev"，默认）或 s_0（"first"）
```

- 它不是"对最终 logits 按权重校正"，而是**在隐藏态空间把最后一遍往"远离上一遍"的方向推，并保持范数**；Hidden 版**零额外输出前向**。
- 默认 `ω=0.3 / ref=prev`（`install_mac.sh` 的 `LOOP_CD_OMEGA:-0.3`、`run_friend_eval` 的 `--omega 0.3`）。
- 论文（arXiv:2610.02185, "Decoding Looped Transformers Better for (Almost) Free", 2026-10-01）另有一个 **LoopCD-Logits** 变体（logit 空间、需一次额外输出前向），
  但该仓库的插件只实现了 **Hidden** 版；Logits 版的逐字系数本次未抓取论文正文 [U]。论文主张：循环深度减半仍追平满深度，forward FLOPs −22.5%~48.2%。[F]

### 1.5 评测集与项目自报成绩

- 评测集：**LiveCodeBench v6**，`33` 道去重题（`all33`），子集 `smoke4 / lcb20 / r13 / lcb60 / fast4`；指标 **Pass@1（strict / lenient）**、平均 token、tok/s。[F]
- `run_friend_eval` 内置"参考基线"（**项目自报，未独立复现**，单位为通过题数/总数）：[F]

| 臂 | all33 | smoke4 | lcb20 | r13 | 平均 token |
|---|---:|---:|---:|---:|---:|
| Stock 1.75-bpw STQ（no loop） | 19/33 (57.6%) | 1/4 | 15/20 | 4/13 | 20,500 |
| R4-B'@200（loop=2, 1.75bpw） | 22/33 (66.7%) | – | – | – | 19,380 |
| R5-A@250（loop=2+CD, 1.75bpw） | 25/33 (75.8%) | 4/4 | – | – | 17,324 |
| **Stock 满精度（no loop）** | **25/33 (75.8%)** | 4/4 | 15/20 | 8/13 | **16,979** |
| **R5-A@300（loop=2, 满精度）** | **28/33 (84.8%)** | – | – | 11/13 (84.6%) | **12,436** |

- **正确读法**：同一精度档下的对比是 `75.8% → 84.8%`（+3 题、+9.1pp），但 n=33 时 1σ≈7.4pp，**这只有约 1.2σ**；
  而且 `R5-A@300` 是"loop=2（CD 关）"，`R5-A@250` 是"loop=2+CD"——**CD 的独立贡献在这张表里无法分离**；
  各臂还混着量化档（1.75bpw vs 满精度差 6 题）与不同 checkpoint。⇒ 只能当"存在一些正面信号"，**不能当效应量基准**。[I]
- 仓库里有 `Gate 0` 流程：`T=1 == T=2`（零门控/LoRA，3 条 greedy prompt）先验证，然后才跑正式评测。这从侧面证明 **T=2 的收益完全来自 adapter**。[F]

### 1.6 DeepInfer（`deepseek-ai/DeepInfer`）

| 问题 | 事实 | 来源 |
|---|---|---|
| 官方性 | ✅ DeepSeek 官方组织，Apache-2.0，27,755 star / 3,426 fork，2026-10-16 创建 | GitHub API |
| 与 vLLM 关系 | "originally built primarily on vLLM, with additional inspiration from SGLang/TensorRT-LLM" —— **起源于 vLLM 的自研框架，不是 vLLM 插件** | README |
| 支持模型 | 仅 `DeepSeek-V4.1-Flash`（默认 checkpoint `deepseek-ai/DeepSeek-V4.1-Flash-1017`） | README |
| Expert parallel | ✅ MoE 用 EP；decode 用 Wide-EP 64–128，EPLB（冗余专家 + 统计窗口重排）；prefill EP2–8/DP2–8 | README + QA |
| SWA | ✅ **SWA bounded replay**（重算最近 128 token，窗口截断；encoder/decoder 两处用）；SWA KV 存 host 内存，V4.1 存前 20 层，20×134×528 B=1,415,040 B/序列 | README + QA |
| Paged KV | ✅ 是 paged KV：block KV（主 KV + indexer K）落 3FS 存储集群、72h TTL；SWA KV **不进** paged block（在 state cache/host） | QA |
| MLA | ⚠️ README 未逐字写 "MLA"，但依赖 FlashMLA 且 V4.1 是 MLA 系 ⇒ **属合理推断** [I] | README |
| "MLP 定制" | ❌ 未发现 MLP 相关特性；同名相近的是 **Mega MoE / Mega Gate / Mega-MHC** 等融合内核 [I] | README |
| 其他 | DSpark + Confidence Head 变长投机验证（生产中 draft 5 token）、异步零开销调度、batch-invariant、确定性采样、结构化输出（regex/JSON schema/EBNF）；低精度：主 KV per-16 e4m3(=NVFP4 无全局 scale)、indexer MXFP4、MoE 专家 MXFP4 | README + QA |
| 硬件 | SM100 GPU / Ascend 950 NPU（aarch64）；CUDA≥13.2、Python 3.12、GCC≥13；**V100 不可用** | README |

> DeepInfer 与本任务的关系：**只借思路，不能借代码**（我们没有 552B 模型、没有 SM100、V4.1 的架构特性——超连接/Engram/MXFP4——V2.7 都没有）。
> 唯一值得借鉴的工程点是"SWA bounded replay / 只重算有界后缀"与"把 KV 分层管理"；这对 V2.7 的 8192 上下文推理有意义，但与"提升推理能力"是两笔账。

---

## 2. 本地现状（决定实验可行性的硬事实）

### 2.1 模型规格：**任务书的 "0.5–1.5B" 与实测不符**

| 项 | 实测值 | 来源 |
|---|---|---|
| 参数量 | **~3.01B**（档案）/ ORV 注释 3.033B | `项目档案\TGAI_模型历代记录.md`；`tgai_go/train/v27_train.py` 注释 |
| 结构 | 28 层、d_model=1024、16 头、head_dim=64、d_ff=4096、8 专家 top-2、`n_shared_experts=0`、tied embed、MHA（n_kv_heads=0） | `checkpoints\TGAI NB\TGAI NB 2.7\1_code`（`.TG` 头实测注释）；`tgai_go/train/v27.py` |
| 上下文 | 训练 2048→扩 8K；RoPE θ=**10000**（铁律） | 同上 |
| 词表 | 32779（9 标记：`<用户>/<TGAI>/<思考>/<回答>/<系统>/<记忆>/<工具表>/<TGH>/<工具结果>`） | 同上 |
| head_dim | 64 ⇒ **ORV 的 `sdpa_lowmem` 正好支持 `dh==64`**（唯一支持形状） | skill `orv-engine-dev` |

⇒ **若 root 的目标其实是更小模型（MINI 15 MB / V1 0.86B），实验 2 的显存/时间预算要整体重算**；本方案按 3.0B 设计。

### 2.2 权重与数据：本机目前**缺基座**

- `D:\tgai_nlp\checkpoints\TGAI NB\TGAI NB 2.7\` 只有：2 份 tokenizer、`1_code`（inference.py/model.py/train.py/sft_masked.py）、
  以及一个 `lora\_已清空_见V100.txt`（原文："此目录已被清空（2026-10-14 笔记本清理）。权威副本在 V100 NAS：`\\192.168.0.103\D$\tgai_nlp\...`"）。[F]
- 本机全盘 `*.TG` 只找到 MINI V1、Qwen2.5-0.5B、2 个 smoke 测试件——**没有 V2.7 的 `.TG` 或 `.pt`**。[F]
- NAS `\\192.168.0.103\D$` 当前 **不可达**（Test-Path 失败）。[F]
- 语料：`D:\tgai_stage2` 仅 **332 文件 / 0.09 GB**；`D:\tgai_nlp\data` **1,220 文件 / 1.10 GB**；
  `s4_friend\val_clean.jsonl` 6.9 MB / **6,453 条**（格式：`{"text":"<用户>\n…\n<TGAI><回答>\n…"}`，中英翻译/问答）。全量 8K 语料在云端 `/mnt/workspace/tgai_v27_pretrain`。[F]
- `val_clean.jsonl` 是否为 V2.7 的留出集 **未知**，有训练污染风险，实验前必须确认（见 §6）。[U]

### 2.3 推理引擎（GO）可插入点

- Python 层是 **ctypes 包 DLL**，`_engine.py::TGEngine.load()` 绑定 `tg_forward`（`_engine.py` L315-316）；
  `tg_forward` 每次只返回**最后一个位置**的 logits（`m->last_logits`）。[F]
- C 路径：`src/tgai_engine.c::tg_forward`（live 版 L4361；新版 L4576）→ embedding（L4413-4419）→
  `for i in [0,n_layers)` 调 `transformer_block`（L4435-4445）→ final_norm（L4458）→ LM head 只算 last row（L4466-4480）。[F]
- GPU（V100 实际会走）路径：`cuda/tgai_cuda_bridge.c::tg_engine_cuda_forward`（L141）→ `cuda/tgai_cuda.cu::tg_cuda_forward`（L1634）；
  同样只算最后一行（`d_logits [vocab]`，L1729-1743）。**CUDA 路径没有任何 dump/隐藏态输出**（cuda 目录 grep `DUMP|dump` = 0 命中）。[F]
- **现成的隐藏态导出设施（仅 CPU 路径）**：`tg_dump_f32(tag,p,n)` 由环境变量 `TGAI_DUMP_DIR` 控制（L3752-3763）；
  `TGAI_DUMP_EXTRA=1` 额外 dump 每层 `c_attnout{i}/c_partend{i}/…`（L3766-3783）；且有导出函数 `tg_dump_set_enabled(int)`（L3748）；
  主循环每层 dump `c_block{i}`（L4438-4444），final_norm 后 `c_finalnorm`（L4460）。**这是零改代码拿隐藏态的唯一现成路径，但只覆盖 CPU 后端。**[F]
- 生成/采样：`_session.py::generate()`（L44）在 prefill 后拿 `lp`（L161/L168），逐 token `tg_forward`（L366），
  采样统一进 `_sampling.py::sample_numpy()`（L133）。LoopCD 若上生产，最小改法是在 `generate()` 里"取两次前向 → 改 logits 向量 → 再进 sample_numpy"。[F]

### 2.4 训练引擎（ORV 1.0.20，`import tgai_go.train as T`）

- 纯 Python autograd + CUDA Driver/cuBLAS/NVRTC；**张量统一 fp32**，`param_dtype="fp16"` 会直接 `NotImplementedError`（低精度只在 GEMM 内部）。[F]
- `v27_train.py::V27Trainer`：按层组织、流式装载（`load_layer`）、**逐层反向**（`backward_and_step`）、
  `forward_all()` 把每层输入存到 **host numpy**（`xs[i]`），`fwd()` = `moe_part(fwd_attn(x,i,cos,sin),i)`；
  `loss_and_head_backward()` 里 `logits = head(final_norm(x_t))`、CE 后再 `backward()`。**这就是"ORV 哪个张量"的答案**（见 §3.2）。[F]
- `params_of(i)` 只收集 `requires_grad=True` 的参数 ⇒ **adapter-only 训练天然可行**（把基座参数 `requires_grad=False` 即可）。[F]
- 没有内置 LoRA（全包 grep 无 `class LoRA`）⇒ 需要自己用 `T.nn.Linear`/`T.Parameter` 写（`Parameter` 默认 `requires_grad=True`，
  `Linear(in,out,bias=True)` weight 形状 `[out,in]`）。[F]
- 有 `T.checkpoint(fn,*inputs)`（`__init__.py` L3301）与 `_checkpoint_layer`（`v3_train_cli.py` L737）；有 `T.tanh`、`T.sqrt`、`Tensor.mean(axis,keepdims)`、`T.cat`、`T.empty_gpu`（只分配设备内存、不建宿主副本，3B 装载必需）。[F]
- 实测参考（skill）：3B MoE 全参一步 709 ms / 峰值 24.78 GiB（V100 32GB，AdamW，fp32 全套）。[F]

---

## 3. 实验 1（免训练）：LoopCD 风格对比解码

### 3.0 先纠正一个会毁掉实验的前提

依据（三条互相印证）：
① `math_ops.py::entry_apply`：`gs=gm=0` 时 `out = af`（fp32 计算后 round 回 anchor dtype，即逐位等于 anchor）；
   `LoopAdapterBundle.zeroed()` 还把所有 entry 的 `is_zero` 预置为 True，运行时据此**短路直接返回 anchor**；同时 LoRA `B` 置零；
② `DESIGN.md §2.4`：短路条件即 "if gs == 0 and gm == 0 everywhere, return anchor bitwise"；
③ `DESIGN.md §2.6`：评测脚本**强制先跑 Gate 0**（`T=1 == T=2`，zeroed gates/LoRA，3 条 greedy prompt），
   `run_friend_eval` 里对应环境变量 `DSV41_LOOP_ZERO=1`。
⇒ **pass1 ≡ pass0 ⇒ 整个 T=2 ≡ T=1**。[F]

⇒ 任务书里"同一 prompt 跑 depth=1 与 depth=2 两遍，用隐藏态差异校正"**在 V2.7 上不能照抄**：
没有训练过的 adapter 时，两遍输出相同，差异恒为 0。**免训练能造出"弱/强对"的唯一办法是换弱遍的取法。**

因此实验 1 拆成 4 个臂（A/B/C 为待测，D 为负对照）：

| 臂 | 定义 | 额外前向 | 预期 | 作用 |
|---|---|---|---|---|
| **A 朴素复跑** | pass0 全 28 层；pass1 把 `core=L14..L21`（8 层）**直接作用在 pass0 的 core 输出 `s0` 上**（不做入口混合）；coda `L22..L27` 只跑一次。T=2 共 36 层前向（+28.6% FLOPs） | +8 层 | **大概率变差**（非循环训练 ⇒ OOD） | 测"直接加循环"的伤害，给实验 2 定基线 |
| **B B+LoopCD** | 在 A 的基础上，coda 入口前对 `s1` 做 LoopCD-Hidden：`ref = s0`（prev）或 `s0` 之前的早退态；`ω` 网格 | +8 层（同 A） | 若 A 的伤害能被部分抵消，就是信号 | **任务书要求的主实验**；同时验证"复跑+CD"是否有净收益 |
| **C 早退对比** | **单次前向**，取中间层输出 `h_k` 当弱遍（`k ∈ {20,22,24,26}`）；对 `h_28` 做 LoopCD-Hidden（ref=`h_k`）；或 logit 空间版 `logits_cd=(1+ω)logits_28−ω·logits_k` | **0（隐藏态现成）** | 最可能出正信号的一档（残差流是共用空间，浅/深态天然对齐 [I]） | 免训练主攻方向；也最便宜 |
| **D 负对照** | 零 adapter 的"重跑同一组层"（G 门控=0 语义） | +8 层 | **必须逐位等于 baseline** | 验证 harness 正确性 & 证明"视频里无 adapter 的 depth=2 是空操作" |

### 3.1 指标（"算不算变聪明"的量化口径，**先注册后测量**）

**主指标（Primary，两个都过才算数）**
1. **答案区 NLL / PPL**：held-out `val_clean.jsonl` 抽 500 条，`<TGAI><回答>\n` 之后才计入 loss（对齐 V2.7 的 answer-only 训练口径）；
   同一 tokenizer、同一切分、fp32、greedy 无关。报告相对变化 `ΔNLL%` 与**配对 bootstrap 95% CI（1000 次，按样本重采样）**。
2. **任务准确率**：独立 200–300 题 QA（见 §6，需 root 提供/确认未污染），贪心解码，规则判分（精确匹配/数字容差），人工抽查 50 条。
   口径：≥ +3pp 才记"生成能力提升"。

**次指标（诊断用，不用于宣称提升）**
- next-token top-1 一致率（vs baseline）、答案区 token 的平均 logit margin；
- 多样性：distinct-2/3、平均生成长度；重复率：3-gram 重复段比例、DRY 触发率（生产采样器默认开 DRY，评测时必须**关掉**所有惩罚，否则信号被污染）；
- 成本：墙钟、显存峰值（ORV `rt.pool_stats()["peak_live_bytes"]`）、每 token FLOPs。

**判定规则（防自欺）**

| 判定 | 条件 |
|---|---|
| ✅ 有效提升 | `ΔNLL% ≤ −1.0%` 且 CI 上界 < 0，**且** QA ≥ +3pp，**且** placebo（随机方向/随机早退层，同 RMS 幅度）收益 < 一半，**且** 重复率不恶化 |
| ⚠️ 仅"校准改善" | NLL 显著降但 QA 不涨 ⇒ 记为"分布更自信"，**不算变聪明** |
| ❌ 无效 | NLL 降幅 <1%、或 CI 含 0、或 QA 退化、或 placebo 同幅收益 |
| ❌ 有害 | A 臂 NLL 恶化 >2% ⇒ 结论"V2.7 不能直接加循环" |

**统计功效提示**：n=200 的 QA，精确匹配率 50% 时 1σ≈3.5pp，要检出 +5pp 需要 ~400 题；n=500 的 NLL 配对检验对 1% 相对差有较好功效。[I]

### 3.2 实现在哪（两条路，建议先走 ①）

**① 推荐：ORV 离线 harness（不改原生引擎、不改生产代码）**

- 数据结构：`V27Trainer` 现有 `forward_all()` 已把每层输入缓存为 `xs[i]`（numpy，fp32）。
  于是 **`s0 = xs[22]`（core 输出，进入 coda 的输入）、`h_k = xs[k]`（早退弱遍）、`h_final = xs[28]`（final_norm 之前）** 全部白拿。
- 取 logits：`logits = model.head(model.final_norm(T.tensor(h)))`，与 `loss_and_head_backward()` 中 L404-409 完全同一路径；
  要逐位置 logits 就**不要**走 `tg_forward`（GO 只给最后一行），ORV 一次前向给全 `[S, V]`。
- LoopCD 实现（新增 `scripts/loop_eval.py`，不碰 `tgai_go` 包）：
  ```python
  def rms(x):                       # fp32，eps=1e-6，与 entry_apply 一致
      return T.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-6)
  def loop_cd_hidden(final, ref, omega):
      mf, rf = final, ref                       # ORV 张量本来 fp32
      pushed = mf + omega * (mf - rf)
      return pushed * (rms(mf) / rms(pushed))
  ```
  A 臂复跑：`s1 = core_layers(s0)`（把 `fwd` 限定在 `14..21`，cos/sin 复用同一次 forward 的表）；
  B/C/D 臂按上表。**存疑点 [I]**：`loop_cd` 的 rms 是「逐 token、逐流」的（repo 的 `_rms` 沿最后一维），V2.7 只有单流，直接沿 `D` 维即可。
- 评估循环：teacher-forced、`B=2..4`、`S=1024`；A/B 臂每样本 36 层、C/D 臂 28 层。预计 500 样本 × 2 臂 ≈ 1–2 h（V100 实测算力见 §4.5 [I]）。

**② 生产路径（只有实验 1/2 出正信号后才做）**

- 需要原生改动（按 `tgai-inference-ops` 流程走）：
  1. C 侧：`TGModel` 增 `hidden_loop` 环形缓冲（存 core 输出 / 早退层输出，`[seq, d]` fp32）；
     `transformer_block` 循环里按 `i` 选择写入（现有 `tg_dump_f32` 的调用点就是现成插入位置，L4048/4110/4438）；
  2. 新 C API：`tg_forward_loopcd(m, ids, seq, cache, pos, omega, ref_kind, out_corrected_logits)`（CPU 先做，CUDA 后做）；
     CUDA 路径在 `tgai_cuda.cu::tg_cuda_forward` 的 L1726-1735（final_norm / head 之间）插同样逻辑；
  3. Python：`_engine.py` 加 ctypes 绑定；`_session.py::generate()` 在 prefill（L161/168）后改调新 API；
  4. 采样前**不要**叠加 repeat/dry（评测口径），`_sampling.py::sample_numpy` 支持 `p` 里全 0 惩罚。
- 注意：GO 只返回 last-row logits，所以 LoopCD 必须发生在"head 之前"（改隐藏态）或"head 之后"（额外存弱遍 logits）——两者都要动原生层。**别指望在 Python 层硬凑。**

### 3.3 超参网格（先小网格确认方向，再扩）

| 维度 | 取值 | 说明 |
|---|---|---|
| `ω` | 0.1 / 0.2 / 0.3 / 0.5 / 1.0 | 0.3 是项目默认；**ω=0 必须逐位 == baseline**（gate） |
| `ref`（A/B 臂） | `prev`(s0) / `first` | 对齐 repo 的两种语义 |
| 早退点 k（C 臂） | 20 / 22 / 24 / 26 | 越浅越"弱"，但分布偏移越大 |
| 校正空间 | hidden（推荐） / logits（`(1+ω)f − ωr`，可选 top-p 0.9 plausibility mask） | 论文两版对应的近似 |
| 数据切分 | 先 150 条调网格，再 350 条确认（**同一网格不许在确认集上再调**） | 防过拟合评测集 |

---

## 4. 实验 2（小 adapter 训练）：R5-A 式 stem loop adapter on V2.7

### 4.1 层划分（28 层，按 3.0B 的实际深度）

```
prelude = L0..L13   (14 层，冻结，只跑一遍)
core    = L14..L21  ( 8 层，跑 T 遍；T=2 时 +8 层前向 = +28.6% FLOPs)
coda    = L22..L27  ( 6 层，跑一遍；训练时按 T>1 激活 LoRA)
```
[I] 选中间 8 层而不是 12 层：28 层的模型里 12 层循环会吃掉 43% 深度、OOD 风险与成本都过高；8 层是"够深但不过分"的折中。
备选网格：core=L10..L17 / L18..L25，各跑 500 步小实验比较（见 §4.7 消融）。

### 4.2 结构（把 V4.1 的 4-stream 超连接退化成单残差流）

- **WorkspaceEntry（每遍一个，只用于 pass≥1）**，单流 `D=1024`：
  ```text
  gs, gm ∈ R^D  (初值 0)      A ∈ R^{2D×r_e}, B ∈ R^{r_e×D}   (r_e = 32)
  ns = s/rms(s); na = a/rms(a); s_hat = ns*(rms(a)/rms(ns))
  delta = cat([ns,na],-1) @ A @ B
  out = a + tanh(gs)*(s_hat - a) + gm*delta
  ```
  参数：`2*1024 + 2048*32 + 32*1024 = 100,352`。
- **LoRA**：`rank=8`、`scale=2.0`、fp32、只挂 **attention 的 4 个站点** `q_proj/k_proj/v_proj/out_proj`（各 1024×1024）：
  - core 层（8）：只在 pass≥1 生效；coda 层（6）：只在 `T>1` 生效；prelude **不挂**（冻结）。
  - 参数：`4 站点 × (1024×8 + 8×1024) × (8+6) 层 = 917,504`。
- **合计 ≈ 1.02M 参数（0.034% of 3.0B）**，fp32 权重 4 MB；Adam m/v 8 MB。[I]
- **不挂 MoE 专家**：V2.7 无 shared expert，8 个路由专家 × 多层的 LoRA 参数量与风险都大；v1 先不动 MoE（消融里再试）。
- **初始化**：`gs=gm=0`、`B=0` ⇒ adapter 是严格恒等（逐位 == 基座），这是 Gate 0。

### 4.3 训练目标

```
L = L_lm(pass-T logits, y)                       # 主：answer-only CE（SFT 部分）/ 全位置 CE（continue-pretrain 部分）
  + λ_c * L_cons                                 # 可选：|| h_pass1 − sg(h_pass2) ||²（T=3 时）或 KL 对称化
  + λ_g * mean(|tanh(gs)| + |gm|)                # 门稀疏：别让 adapter 变成"恒等的大改"
  + λ_r * relu( ||out−a|| / ||a|| − ρ )²         # 残差预算：单遍偏移不超过 ρ=0.5
```
- v1 建议 `λ_c = 0`（先只做 LM loss，最稳）；循环一致性作为 v2 消融（防止"第二遍只是重复第一遍"）。
- 数据混合：70% SFT（`<用户>/<TGAI>` 格式、answer-only mask）+ 30% 纯文本续写（全位置 loss），seq=1024 打包。
- 采样：`T ∈ {2}` 训练；评测额外测 `T=3`（entry 槽按 `min(p, passes-1)` clamp ⇒ 支持深度外推）——**这是"是否真学到循环"的关键测试**。

### 4.4 数据（本机可得部分）

- `D:\tgai_nlp\data`（1.10 GB，1220 文件）+ `D:\tgai_stage2`（0.09 GB，332 文件）+ `s4_friend/val_clean.jsonl`（**只做验证，不进训练**）。
- 8K 全量语料在云端；若要在 V100 上训，需 root 先确认 V100 机器上有语料副本，或从云端拉一份（体积按 8K packed 估 >100 GB，需另议）。
- 小 adapter 数据需求低：**0.5–2 GB 去重后语料足够做 2–5k 步**（每步 1024 token，2k 步 = 2M token）。[I]

### 4.5 V100 32GB 显存/算力预算（fp32，基座冻结）

| 项 | 估算 | 依据 |
|---|---|---|
| 基座权重 | 3.03B × 4 B ≈ **12.1 GiB**（冻结，不存梯度/优化器） | ORV 张量统一 fp32 [F] |
| adapter | 4 MB 权重 + 4 MB 梯度 + 8 MB Adam | §4.2 |
| 激活（逐层 `T.checkpoint`） | 每层输入 `[1,1024,1024]`fp32=4 MiB × 34 次层调用 ≈ 136 MiB 常驻；重算峰值 ~1–2 GiB | [I] |
| LM head logits | `[1024, 32779]` fp32 ≈ 134 MiB（可切块） | [I] |
| **预计峰值** | **13–16 GiB**（32 GB 有余量；需实测 `rt.pool_stats()`） | [I] |
| 步时 | 参考：3B 全参 fwd+bwd 709 ms（V100 实测）；adapter-only 少了大量 dW，但多了 T=2 的 8 层 ⇒ 估 **0.8–1.5 s/步**；3k 步 ≈ **1–1.5 h** | [F]+[I] |
| 备注 | ① 开 `T.amp()` 时门槛 `m*n≥262144`：主干 GEMM 满足，但 adapter 的 `[S,1024]×[1024,32]` 只有 32k ⇒ **adapter 走 fp32**，符合数值要求；② V100 无 bf16，权重按 fp32 载入（内存换数值正确） | [F] |

### 4.6 ORV 需要的最小改动（**不碰 ORV 核心语义**）

1. 新增 `loop_adapter.py`：`WorkspaceEntry`、`LoRALinear` 包装（用 `T.nn.Linear` + `T.Parameter` + `T.cat/T.tanh/T.sqrt/Tensor.mean`，全部 fp32；**禁止 Python 逐元素**）。
2. 新增 `v27_loop_train.py`：复用 `V27Trainer.load_all/attach_head` 装基座 → `requires_grad=False`（除 adapter）→
   `x = embed(ids)` → `for i in 0..13: x = fwd(x,i)` → `anchor=x` → `for i in 14..21: x=fwd(x,i)`（pass0）→
   `x = entry(anchor, x)` → `for i in 14..21: x=fwd(x,i)`（pass1）→ `for i in 22..27: x=fwd(x,i)`（coda）→ `head(final_norm(x))` → CE；
   每次 `fwd` 用 `T.checkpoint(fn, x)` 包一层（`__init__.py:L3301`）；优化器只传 adapter 参数。
3. 新增 `loop_eval.py`：同一前向定义，T=1/2/3 三档 + 早退/对比解码（实验 1 也复用它）。
4. 导出：adapter 存 `npz`（`ckpt.save` 或 `np.savez`）+ `loop_config.json`（core/prelude/coda 层号、rank、scale、D）；
   若要进 GO 引擎推理，再按 §3.2 ② 的原生路径实现（或在 ORV 里先做"离线推理服务"验证价值，不建议一上来改引擎）。
5. **一行都不用改**：ORV 核心算子、CUDA 内核、GO 引擎（实验 2 的评测可全在 ORV 内完成）。

### 4.7 基线与消融（**必须全跑，否则不知道收益从哪来**）

| 臂 | 内容 | 作用 |
|---|---|---|
| B0 | 基座 `T=1`（同一 harness、同一 fp32、同一 eval） | 基线 |
| B1 | **零 adapter + T=2**（Gate 0） | 必须逐位 == B0；证明 pipeline 无 bug |
| B2 | 只加 **同参数量普通 LoRA**，`T=1`（无循环） | 分离"多参数/多训练"的贡献 |
| B3 | 只加 **循环**（LoRA 挂 core/coda，但 **entry 恒等**） | 分离 entry 的贡献 |
| B4 | 完整 adapter，`T=2` | 主实验 |
| B5 | B4 的 `T=3` 外推 | 是否真学到"可迭代精化" |
| B6 | 随机冻结 entry（不训练）+ T=2 | placebo |

**判定**：`B4` 相对 `B0` 的答案区 NLL 相对下降 ≥3%（95% CI 上界<0）且 QA ≥+3pp 且重复率不恶化 且 `B5` 不比 `B0` 差 >1% ⇒ 记"有提升"；
若 `B4 ≈ B2`（普通 LoRA 同效）⇒ 结论是"只是多参数"，**循环结构无额外价值**；若 `B4` NLL 降但 QA 降 ⇒ 判定失败（PPL 陷阱）。

---

## 5. 风险与限制（按严重度排序）

1. **V2.7 不是为循环训练设计的（最高风险）**。V4.1 有 hyper-connection（`hc=4`）、stem 划分、Engram、MHC 等为多遍执行准备的结构；
   V2.7 只有单残差流 + 标准 MoE。直接"复跑 8 层"是 OOD 状态，**实验 1-A 大概率变差**；实验 2 的 entry/LoRA 能否学出"第二遍有用"是未知数。
   **缓解**：Gate 0 + placebo + B2/B3 消融；任何一步不过就不进下一步。
2. **LoopCD 在非循环模型上的意义存疑**。论文全部实验在原生循环模型（Huginn/Ouro 等）上；非循环模型没有"第二遍"，
   我们的早退-对比（C 臂）只是同精神的近似（DoLa 式），**收益预期应显著低于论文**；若 C 臂无信号，说明该思路不迁移，及时止损。
   另外论文的 Hidden 版假设 ref/final 在同一表示空间——对残差流成立，但**这是我们能给出的最接近的论证，不是论文结论** [I]。
3. **V100 无 bf16 的数值影响**。V2.7 权重以 BF16 存储（`.TG` `weight_dtype=6`），V100 只有 fp16/fp32：
   - GO 引擎 CUDA 路径混用 fp32/fp16（`tg_enable_bf16_direct` 等开关），ORV 全程 fp32 ⇒ **两条路径的数值基线不同，不能跨引擎比较**；
   - LoopCD 的 rms 归一是 fp32 内部计算（repo 语义），V100 上照做即可；但隐藏态的**尺度统计**与 bf16 训练时不同，
     `ω` 的最佳值可能偏移 ⇒ 网格必须重扫，不能照抄 0.3；
   - fp16 累加的精度风险在长 K 的 dW 上（ORV 记录：相对误差 3e-4→2e-2），但本方案**基座冻结**，不产生基座 dW，风险主要落在 adapter 的小 GEMM（k=1024/2048，可接受）。
4. **项目自报成绩的可信度有限**：n=33、+3 题≈1.2σ、量化档差 6 题、CD 与 depth 混淆、单机单次、无多种子。
   本方案把"期望效应"设为 0，按"证伪优先"设计；若最终只有 +1~2% NLL，按 §3.1 规则**判定为无提升**。
5. **评测集污染风险**：`val_clean.jsonl` 可能进过 V2.7 训练；若用它测出提升，不能排除记忆。必须换独立留出 + 规则化 QA（§6）。
6. **成本/时间**：实验 1 约 1–2 h × 5 臂 ≈ 半天；实验 2 训练 1–1.5 h/3k 步 × 2–3 种子 + 评测 ≈ 1–2 天（含调试）。
   都是单卡可承受量级，但**必须在训练进程独占 GPU 的窗口内做**（项目铁律：训练期间禁止别的 GPU 任务）。
7. **工程债务**：若最终要上生产，GO 原生改动（隐藏态缓冲 + LoopCD + CUDA 路径）是一次"改引擎"级动作，需发布流程
   （`tgai-inference-ops`：修复 → 更新 GitHub/PyPI → 推理恢复上线）。**不要在没有离线正信号前动引擎。**

---

## 6. 需要 root（主代理/用户）先做的事

按优先级，**P0 不做完，后两步无法开工**：

1. **P0 校正口径**：确认目标模型到底是 **V2.7（3.0B）** 还是更小的 NB（0.5–1.5B 级是哪个版本？MINI 15MB / V1 0.86B？）。
   本方案按 3.0B 写；若换模型，§4.2/§4.5 参数与预算要重算。
2. **P0 给权重与机器**：
   - V2.7 基座权重路径（`.pt`/`.tg` 均可，ORV 支持两者；NAS `\\192.168.0.103\D$` 当前不可达）；
   - 一台可用 V100 32GB 主机 + ORV 1.0.20 环境 + 允许在其上跑训练/推理（**需要明确授权**，本子代理不碰 GPU）；
   - V100 侧是否有 `D:\tgai_stage2` 同源语料副本（本机只有 1.19 GB）。
3. **P0 评测集**：确认 `val_clean.jsonl`（6453 条）**是否参与过 V2.7 训练**；若参与过，需提供/指定一份未污染留出集；
   另准备 200–300 条规则可判的 QA（数学/常识/指令遵循，答案唯一），本方案的所有"变聪明"判定都依赖它。
4. **P1 决策**：是否同意"**先只做实验 1（C 臂优先）**、实验 1 无信号即停"的路线（省 GPU 时间、最快证伪）。
5. **P2**：若实验 1/2 出信号，再批准一次 GO 原生改动窗口（C + ctypes + PyPI 发布），在此之前不改生产引擎。

---

## 附录 A：来源 URL 清单

| 用途 | URL | 状态 |
|---|---|---|
| 项目主页 | <https://github.com/jasontitus/dsv41-loop-eval> | ✅ 200 |
| 仓库元数据（创建/star/license） | <https://api.github.com/repos/jasontitus/dsv41-loop-eval> | ✅ 200 |
| README（层次/adapter/安装） | <https://raw.githubusercontent.com/jasontitus/dsv41-loop-eval/main/README.md> | ✅ 200 |
| 插件设计（三臂/公式/内核） | <https://raw.githubusercontent.com/jasontitus/dsv41-loop-eval/main/vllm_loop/DESIGN.md> | ✅ 200 |
| 精确数学（loop_cd/entry_apply/LoRA） | <https://raw.githubusercontent.com/jasontitus/dsv41-loop-eval/main/vllm_loop/dsv41_loop/math_ops.py> | ✅ 200 |
| macOS 安装（sushi 参数/默认 ω） | <https://raw.githubusercontent.com/jasontitus/dsv41-loop-eval/main/install_mac.sh> | ✅ 200 |
| 评测网格与自报基线 | <https://raw.githubusercontent.com/jasontitus/dsv41-loop-eval/main/run_friend_eval> | ✅ 200 |
| LoopCD 论文 | <https://arxiv.org/abs/2610.02185> | ✅ 200（只有摘要；正文未抓） |
| DeepInfer 主页 | <https://github.com/deepseek-ai/DeepInfer> | ✅ 200 |
| DeepInfer README | <https://raw.githubusercontent.com/deepseek-ai/DeepInfer/main/README.md> | ✅ 200 |
| DeepInfer 部署 Q&A（EP/SWA/KV/FP4） | <https://raw.githubusercontent.com/deepseek-ai/DeepInfer/main/doc/inference_deployment_qa.md> | ✅ 200 |
| DeepInfer 元数据 | <https://api.github.com/repos/deepseek-ai/DeepInfer> | ✅ 200 |
| R5-A 权重 | <https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash> | ❌ 抓取失败（README 引用，未独立核实） |
| 基座 V4.1-Flash | <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017> | ❌ 抓取失败（DeepInfer README 引用） |

## 附录 B：事实 / 推测 / 未核实（速查）

- **[F] 已核实**：仓库存在与元数据；层划分 L24–35/L36–39；`DSV41_LOOP_DEPTH`/`--loop-depth`；每 pass 独立 SWA KV；
  WorkspaceEntry / LoRA 8 站点 / scale=2.0 / 分遍激活；LoopCD-Hidden 公式与 `ω=0.3/ref=prev`；LiveCodeBench v6 33 题与自报基线；
  Gate 0（T=1==T=2）存在；arXiv 2610.02185 摘要与两个数字；DeepInfer 官方性/特性/硬件；本地 V2.7 规格、权重缺失、语料体量、ORV/GO 接口位置。
- **[I] 推测/设计假设**：实验 1 的 C 臂（早退对比）可能有效；A 臂会变差；core=L14..21 是合适切分；adapter ≈1.02M 参数足够；
  显存 13–16 GiB、步时 0.8–1.5 s；V2.7 单流可承载 entry 公式；DeepInfer "MLA" 由 FlashMLA 推得。
- **[U] 未核实**：视频里的 `TF_DS_DEPTH=2`（所有已抓文件均无）；552B 参数量（仅 README 自述）；LoopCD-Logits 的逐字公式；
  R5-A 的 HF 权重内容；`val_clean.jsonl` 是否训练污染；V100 主机与 NAS 的当前状态。

## 附录 C：复现命令草案（开发时用，未执行）

```powershell
# 0) 只读核对（任何机器）
python -c "import tgai_go.train as T; T.help(tag='内核', s='flash')"   # ORV 自省，不占 GPU

# 1) 实验 1（ORV 离线，单卡 V100；先跑 D 臂 gate，必须逐位相等）
python scripts/loop_eval.py --model <V2.7.pt|.tg> --arm D --samples 20 --seq 256 --dtype fp32
python scripts/loop_eval.py --model <...> --arm C --k 22 --omega 0.1,0.2,0.3,0.5 --split tune
python scripts/loop_eval.py --model <...> --arm C --omega <best> --split confirm

# 2) 实验 2（ORV，adapter-only；基座冻结）
python scripts/v27_loop_train.py --model <...> --data D:\tgai_nlp\data --seq 1024 --steps 3000 `
  --core 14-21 --coda 22-27 --rank 8 --entry-rank 32 --scale 2.0 --lr 2e-4 --amp 0
python scripts/loop_eval.py --model <...> --adapter runs/loop_s1.npz --arm T2 --split confirm
python scripts/loop_eval.py --model <...> --adapter runs/loop_s1.npz --arm T3 --split confirm

# 3) Gate 0 断言（必须位级相等；不相等先查 dtype/随机性）
#    B1(zero adapter,T=2) vs B0(T=1): max|Δlogit| == 0（允许 ≤1e-5 浮点重排误差，需说明）
```

---

*本文档为调研/设计稿：所有"预期收益"均为待验证假设；任何数字在实测前不得对外引用。*
