# ORV 研究级自审：第三方文献对照、与 PyTorch 差距、四项扩展能力（2026-12-22）

> 回答用户四个问题：① 图像/音频/视频扩散；② 扩散语言模型；③ 傻瓜式任意规模训练；
> ④ 用 ORV 发明新 LLM 架构/验证新算法、推动科学研究。
> 方法：① 2026-12-22 联网检索论文/官方文档；② 直接读本仓库源码与最新实测（本会话 R31–R50）；
> ③ 用当前公开 API 实测面（`dir(T.nn)` / `dir(T.nn.functional)` / `T.preset`）核对，不凭记忆。
> **边界**：文献只能验证“机制/设计是否合理”，不能代替对本实现正确性的第三方复现；本次没有找到
> 任何引用 TGAI / ORV 的独立论文、独立基准或第三方评测。下面的结论必须分“外部文献支持”与
> “仅本仓库自测”两类看。

> **⚠ Round 51 更新（2026-12-22，用户追问“满配置慢 10 倍绝对不行”后修复）**：本文 §2.2/§0 的
> “满配置 fast 313.78s / exact 594.49s，慢 PyT 5.6–10.6×”是 **修复前** 口径。Round 51 已修
> 两处根因（CUDA `Tensor.detach` 的 D2H+H2D 拷贝→零拷贝；fast CE 扩展到含 ignore 的 chunk）
> 并复测：**满配置 fast step0 94.73–95.09s（qkoff 稳态 90.05s），对 PyT amp16 56.22s 约 1.6–1.7×
> （非同一精度），对 ORV exact 594.49s 为 6.3×**；exact 路径语义未改、仍是严格对拍路径。
> 详见 `ROUND51_SPEED_FIX_20261222.md`。其余“扩散/傻瓜式/科研”结论不受影响。

---

## 0. 一句话结论

| 问题 | 结论 |
|---|---|
| 我们的总体情况是否属实、合理？ | **设计选择大多有文献依据**（QK-Clip、MoE aux/z-loss、Muon、QK-Norm、partial RoPE、SWA、MQA、AttnRes 等）；**关键 bug 的数学机理有文献/官方文档旁证**；但 **TGAI V3 整体与 ORV 尚无第三方验证**，目前只是“自测 + 文献一致性”。 |
| 与 PyTorch 的差距 | 1.5B/seq1024 的**短程数值对拍很强**（loss rel 8e-8、gnorm ~1e-6、step1 loss 逐位）；但**满配置速度 5.6–10.6× 慢、显存更紧（32.6 vs 25.9 GB）、无真 AMP、无 TP/PP/FSDP/ZeRO、生态/算子面远窄**；满配置多步因主机重启未验证。 |
| ① 图像/音频/视频扩散 | **目前不具备经过验证的扩散训练能力**；只有 Conv1d/2d、BatchNorm、Pool、SDPA 等零散原语，可拼 toy 去噪器；缺 GroupNorm、Conv3d、ConvTranspose/上采样、时间条件模块、扩散损失/调度/采样器、EMA/CFG、VAE/数据管线、AMP/分布式。 |
| ② 扩散语言模型 | **没有内置支持**；masked-diffusion LM 的核心原语部分具备（non-causal SDPA、attn_mask、cross_entropy ignore），可写小规模 toy；但缺 masked-loss/schedule/sampler/block-causal mask 高层、非 causal 低显存注意力、分布式与评测；无 LLaDA/Dream 级验证。 |
| ③ 傻瓜式适配 | **仅玩具级“几行代码”成立**（`T.preset.transformer` + `T.fit`）；**不是**“只给语料，1.5B/5B/7B/100B 任意调参”的傻瓜式。**1.5B 需要 v3_pretrain 的专用预设+大量显存/数据/并行知识；5B/7B 单卡 32GB 不可行；100B 没有 TP/PP/FSDP/ZeRO/EP，根本不可训。** |
| ④ 发明新架构/新算法，推动科学研究 | **是“单卡、中小规模、LLM 形态”的良好原型平台**（纯 Python autograd、自定义 Module、插件 6 轴、DPO/GRPO、多优化器、可复现对拍）；**不是**前沿规模研究平台：缺分布式/真 AMP/高阶 AD/vmap/FFT/SVD/Conv3d、算子覆盖与速度差距大、无标准评测、无独立用户/论文/第三方复现。**“推动科学研究”目前是潜力，不是已证事实。** |

---

## 1. 第三方文献对照：我们的情况是否“属实且合理”

### 1.1 有直接文献/官方文档支持的（合理）

| 我们的做法/发现 | 第三方依据 | 判读 |
|---|---|---|
| RMSNorm：`x / sqrt(mean(x²)+eps) * w`，eps≈1e-6 | [RMSNorm, Zhang & Sennrich 2019](https://arxiv.org/abs/1910.07467)；Llama/torchtune 参考实现 `rsqrt(mean(x²)+eps)` | 公式标准；eps 是必需项 |
| 真实数据 pad 行（嵌入=0）经 RMSNorm 反向在 n=0 产生 0/0 NaN；必须对零/近零行保护 | [Near-Zero Token Embeddings Silently Stall Training in Gated Sequence Models](https://arxiv.org/abs/2611.04449) 指出近零嵌入 + RMSNorm floor 会放大反向、导致数值问题 | **机制合理**；我们的 0/0 是更极端的显式 NaN；修复（n>0 分支）数学正确（非零行不变） |
| grad_ckpt 内 aux/z-loss 梯度会丢（要返回/重算全部 loss 项）；修复后 gnorm 变大 | [Chen et al. 2016, Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174)；[Korthikanti et al. 2022, Reducing Activation Recomputation](https://arxiv.org/abs/2205.05198)；[PyTorch checkpoint 文档](https://docs.pytorch.org/docs/main/checkpoint.html)（reentrant/non-reentrant 语义差异） | 已知机制；R34 修复后旧 R17 gnorm 4.67874 与 aux-off 4.67874 相对差 2.6e-7，闭环 |
| QK-Clip / per-head QKmax，阈值 τ=100、α=0.5 | [Kimi K2: Open Agentic Intelligence（MuonClip 的 QK-clip）](https://arxiv.org/abs/2507.20534)；[Kimi K2 官方博客](https://www.kimi.ai/blog/kimi-k2) | **直接支持**（per-head max logit 超 τ 则按 γ^(1/2) 缩放 Wq/Wk；τ=100、α≈0.5 是常见实现值） |
| MoE aux loss + router z-loss | [Switch Transformers](https://arxiv.org/abs/2101.03961)；[ST-MoE（router z-loss）](https://arxiv.org/abs/2202.08906)；[DeepSeek-V3（aux-loss-free bias）](https://arxiv.org/abs/2412.19437) | 组合有充分文献；**1e-4 是超参选择**，不是标准常数，需自有消融 |
| Muon（momentum + Newton-Schulz 正交化 + match_rms_adamw + fp16 NS/state） | [Muon is Scalable for LLM Training (Moonlight)](https://arxiv.org/abs/2502.16982)；Kimi K2（MuonClip） | 方法合理；**具体 lr=0.042 / wd=0.1 / ns_steps=5 / fp16 NS** 需自身对拍与消融，文献不替我们保证 |
| QK-Norm（q/k 在 RoPE 前 RMSNorm） | [Query-Key Normalization for Transformers (Henry et al. 2020)](https://arxiv.org/abs/2010.04245) | 直接支持；≥1.5B 训练稳定性的常见做法 |
| partial rotary（0.25，非全维 RoPE） | [RoFormer](https://arxiv.org/abs/2104.09864)；[GPT-NeoX-20B 配置 `rotary-pct 0.25`](https://aclanthology.org/2022.bigscience-1.9.pdf) | 直接支持（GPT-NeoX 用 0.25 partial） |
| MQA / GQA / SWA（128 窗口 + 全局层交替） | [Fast Transformer Decoding（MQA）](https://arxiv.org/abs/1911.02150)；[GQA](https://arxiv.org/abs/2305.13245)；[Mistral 7B（SWA）](https://arxiv.org/abs/2310.06825) | 机制有支持；**窗口=128 与 3:1 配比是我们的设计选择**，不是标准；window 4096 更常见 |
| AttnRes（跨层注意力残差） | [Attention Residuals (arXiv:2603.15031)](https://arxiv.org/abs/2603.15031)；相关：[DenseFormer](https://arxiv.org/abs/2402.02622)、[Hyper-Connections](https://arxiv.org/abs/2409.19606) | **名字/机制吻合**（Block AttnRes 分块聚合）；`attn_res_block=2` 是具体选择；相关但非相同 |
| 1.5B/16E/top2、KV 低秩压缩 + 压缩稀疏注意力（CSA 3:1 + 全局 GQA） | 相关的：[DeepSeek-V2 MLA](https://arxiv.org/abs/2405.04434)、[Native Sparse Attention](https://arxiv.org/abs/2502.11089)、[DeepSeekMoE](https://arxiv.org/abs/2401.06066) | **方向合理**；但 **“CSA 3:1 + 我们的具体压缩/分段实现”没有找到同名论文；不是第三方验证过的标准结构** |
| 1.5B/32GB step0 能跑、step 时间量级、显存紧 | 模型状态（权重+梯度+Adam m/v）是大头、激活重算可省显存：[ZeRO](https://arxiv.org/abs/1910.02054)、[Megatron-LM](https://arxiv.org/abs/1909.08053)、[Korthikanti 2022](https://arxiv.org/abs/2205.05198)；PyTorch 的 autocast+GradScaler 语义见 [AMP examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html) | 我们的实测（ORV peak 32,555–32,625 MiB vs PyT ~25.92 GB）与“模型状态主导、AMP 省激活”一致 |
| PyTorch 2 的速度/编译优势（我们的速度差距背景） | [PyTorch 2 torch.compile 论文介绍](https://pytorch.org/blog/pytorch-pytorch-2-paper-tutorial/)；[torchtitan（FSDP2/TP/PP/CP）](https://pypi.org/project/torchtitan/0.4.0/) | ORV 无 torch.compile、无 4D 并行，差距合理 |

### 1.2 **没有**第三方验证、不能宣称“已被验证”的

1. **TGAI V3 1.5B 的模型质量**：本次未做也不存在公开的 MMLU/HellaSwag/GSM8K/HumanEval/WikiText PPL
   等标准评测；没有第三方复现过它的 loss/评测曲线。**“引擎与 PyT 对拍” ≠ “模型质量被验证”**。
2. **ORV/TGAI 的独立第三方评测**：本次网络搜索 `tgai-orv`/`tgai_go`/`TGAI V3` 只返回本项目自己的
   PyPI/仓库页；没有发现独立论文、独立 benchmark、外部审稿或第三方复现。无法声称“已第三方验证”。
3. **满配置长程训练**：ORV 满配置只有 step0（exact/fast 各成功一次）+ B1 seq1024 2-step；满配置
   2-step 尝试触发 V100 主机非正常重启（R45）；无收敛曲线、无 100+ step 稳定性证据。
4. **CSA + AttnRes + hetero RoPE + quantile MoE 整套组合**：单项有文献/相近工作，但组合与 quantile
   平衡的具体实现没有外部对照实验。**属“设计合理”，非“已被验证”**。
5. **文献支持的是机制，不是本实现**：所有数值/性能正确性仍以本仓库测试与对拍为准；第三方需重跑。

### 1.3 我们的“旧说法”需要修正的地方
- `docs/GAP_VS_PYTORCH.md`（2026-11-02 快照）里“ORV 全面更快/更省”只适用于特定小配置
  （846M/seq512 等历史测量）；**最新 1.5B 满配置：ORV exact 594.49s / fast 313.78s
  vs PyT 56.22s/步（PyT amp16）；ORV peak 32.6GB vs PyT 25.9GB。** 不能引用旧结论代替现配置。
- `docs/QUICKSTART_CUSTOM_MODEL.md` / `docs/GENERALITY_GAPS.md` / `docs/PLUGINS.md` 与当前代码
  已有不少不一致：代码现在有 `Conv1d/Conv2d`、`attn_mask`（加性）等；`CAPABILITY_AUDIT.md` 的
   计数也是旧快照。**文档漂移本身就是第三方复现风险**，需按版本重新生成/校订。
- `T.preset.Transformer` 的 docstring 写“LLaMA/GPT 同族”，但当前实现**没有位置编码/RoPE**（仅 pre-LN
  + causal attention + SwiGLU，tied embedding）。它只能当玩具/最小示例，不能当生产 LLM 预设。

---

## 2. 与 PyTorch 的差距自审（以本会话最新实测为准）

### 2.1 数值正确性（当前强项）
- 1.5B `save_v3_1_5b`、seq1024、B1、ce_chunk512、grad_ckpt、sorted MoE：2-step strict（同初始权重/
  同数据/同优化器状态）：step0 total rel **8.14e-8**，step1 loss **逐位**；gnorm rel **1.006e-6 / 8.20e-7**；
  2-step 权重 max_rel **1.645e-3**（PyT 自身 run-to-run 在 8e-4~1.7e-3 间波动）。
- fast CE：2-step loss rel 1.95e-6/1.74e-6，gnorm rel ~1e-6；B4 accum1：loss rel 1.31e-6、gnorm 逐位。
- 控制变量：base 两次逐位一致；旧 R17 vs 当前 B4 accum1 gnorm rel 9.1e-5；gnorm 0.8199→1.019 归因 R34
  修复前 aux 梯度丢失（旧 4.67873998 = aux-off 4.67873876，rel 2.6e-7）；速度回退主因是 exact numpy CE
  （旧 R17 9.30s vs 当前 exact 15.47–17.60s；fast 10.12s≈旧 1.09×）。
- **证据**：`ACCEPTANCE_MATRIX_20261221.md`、`CONTROLLED_ABLATION_ROUND48_20261221.md`、`r43_*`、`r48_*`。

### 2.2 差距清单（按严重度）
| 维度 | ORV 现状 | PyTorch 生产 | 判读 |
|---|---|---|---|
| 满配置速度 | exact 594.49s/步；fast 313.78s（PyT 的 10.6× / 5.6×） | 56.22s/步（amp16） | **大差距**；exact 为 bitwise 用 numpy CE 是主因；fast 恢复一半，但仍慢 ~5.6×；ORV 无 compile、host-bound |
| 满配置峰值显存 | 32,555（exact）/32,625（fast）MiB；pool live 18.05 GiB | ~25.92 GB | **ORV 多 ~6.6GB、几乎贴顶（余 143–213 MiB）**；无真 fp16 激活存储；grad_ckpt 必需 |
| 混合精度 | `--amp off/gemm/mlp/both/tf32` 只 cast GEMM 输入；参数/激活/梯度 fp32；无 GradScaler 语义 | autocast fp16 + GradScaler | **无生产等价 AMP**；本会话全为 amp off；PyT amp16 本身 run-to-run 非确定 |
| 分布式 | **有 `T.DUO` 整机规划/启动器 + host/NCCL DP + ZeRO-1/2 库（zero.py）**；docs 有 2×3090/4090/5090 的 DP/ZeRO-2 实测；**无 TP/PP/FSDP/ZeRO-3/EP 训练接线**；T.DUO 的 zero1/2/EP 目前只进计划/摘要，**未传给 worker**（详见 §6） | FSDP2/TP/PP/CP 等 | **100B 仍不可训**；DP 每卡完整副本不解决显存；ZeRO-1/2 只省状态/梯度 |
| 算子/API | ~105 CUDA 内核、公开 `nn.functional` 仅 12 项；无 Conv3d/ConvTranspose/GroupNorm/upsample/FFT/SVD；`permute`/reshape 真拷贝；无 view、无高阶 AD、无 vmap、无 torch.compile | 2000+ 算子、完整 view/stride、高阶 AD、compile | 限制新架构/扩散/科研表达力 |
| 数据/易用性 | 生产 v3_pretrain 吃 `input_ids/labels/seg_id` 的 packed npz/bin（需外部打包）；`T.fit` 内存型玩具 API；纯 Python BPE 慢；无标准 eval harness | DataLoader/tokenizers/datasets/lm-eval 生态 | “只给语料”不成立 |
| 可观测性/确定性 | QKmax/gnorm/BPB/6σ、val/BPK、checkpoint/resume 已有；固定 seed 下 base 逐位复现 | 生态成熟 + 大量调试/评测工具 | ORV 自建可用；缺第三方评测集成 |
| 长程稳定性 | 仅 step0 + 2-step 小负载；满配置 2-step 主机 reboot | 生产 300+ 步日志 | **未验证** |
| 第三方验证 | 未发现 | 大量论文/外部复现 | **缺** |

---

## 3. 四个扩展自审

### 3.1 ① 是否有能力训练扩散模型（音频/图片/视频）？

**结论：目前没有“扩散模型训练能力”的产品级证据；只有部分原语可拼 toy 去噪器。**
- 代码实际有：`T.nn.Conv1d/Conv2d`（Conv2d 含 stride/padding/dilation/groups）、`BatchNorm1d/2d`、
  `MaxPool/AvgPool 1d/2d`、`Dropout`、`Linear`、`Embedding`、`RMSNorm/LayerNorm`、`SDPA`（支持
  `attn_mask` 加性掩码，但会物化 `[BH,S,S]`，lowmem 仅 causal & dh=64）、`einsum`、`topk`、`where`、
  复合适量运算。
- 缺：`Conv3d`、`ConvTranspose`/`upsample`/`interpolate`、`GroupNorm`（U-Net/DiT 常用，[GroupNorm](https://arxiv.org/abs/1803.08494)）、
  diffusion 专用时间嵌入/adaLN-zero、加噪调度（DDPM/flow matching）、MSE loss 公开入口（`T.nn.functional`
  里没有 `mse_loss`；内部 `nn_ops.mse_loss` 不是公开 facade）、EMA/CFG、sampler、VAE、视频 3D 自编码器、
  图像/音频/视频数据管线、标准评测（FID/FVD/CLAP 等）。
- 文献需求背景：[DDPM](https://arxiv.org/abs/2006.11239)、[DiT](https://arxiv.org/abs/2212.09748)、
  [Flow Matching](https://arxiv.org/abs/2210.02747)、[Sora（视频扩散 transformer）](https://openai.com/index/video-generation-models-as-world-simulators/)、
  [AudioLDM 2](https://arxiv.org/abs/2308.05734)、[DiffWave](https://arxiv.org/abs/2009.09761)、
  [Latte](https://arxiv.org/abs/2401.03048)、[Open-Sora](https://arxiv.org/abs/2412.20404)。
  这些都不是“一个 transformer 就能训”，需要上述模块/数据/采样/评测整套。
- **可以做什么**：用现有层手写一个 MNIST 级 MLP 或小 Conv2d U-Net toy 去噪器（用 `(pred-x0)**2`
  均值手写 loss），证明 autograd 能反传；但**没有测试、没有实测、没有 FID、无时间嵌入/采样器**，
  不能对外称“支持扩散模型”。音频可用 Conv1d toy；视频缺 3D 卷积/时空注意力与显存条件，单卡 32GB
  更困难。**要做需至少补：GroupNorm、upsample/ConvTranspose、MSE 公开 API、时间嵌入/adaLN、EMA、
  数据与评测；随后与 PyTorch DDPM/DiT 小规模对拍。**

### 3.2 ② 是否有能力训练扩散语言模型？

**结论：没有内置/验证支持；小规模 masked-diffusion 实验可手工拼，但缺关键效率与整套训练/采样。**
- 文献要求：[LLaDA](https://arxiv.org/abs/2502.09992)（masked diffusion、双向 attention）、
  [Dream 7B](https://arxiv.org/abs/2508.15487)、[Mercury](https://arxiv.org/abs/2506.17298)、
  [Gemini Diffusion](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-diffusion/)。
- ORV 已有：non-causal `SDPA`（`causal=False`）与加性 `attn_mask`；`cross_entropy(ignore_index=...)`
  可算 masked token loss；`T.nn.Module` 可写时间步条件网络；可复用 tokenizer/数据。
- 缺：masked-diffusion 的 forward corruption / loss mask 生成器、时间步/噪声 schedule、并行解码
  sampler、prompt 侧 causal + 目标侧双向的 block-causal mask 高层 API、双向非 causal 低显存注意力
  （当前 non-causal/带 mask 走物化 `[BH,S,S]`，seq1024、H16、B4 单层就 ~256MB+ 且反向更多）、
  `LLaDA`/`Dream` 预设、块大小/长度课程、评测（GSM8K/HumanEval 等）。
- 结论：可写 1M–100M 小 toy 验证“masked diffusion 能学”，但**当前不是扩散语言模型训练平台**；
  要验证 LLaDA 级效果需要上述全套 + 多卡/长上下文/AMP。

### 3.3 ③ “傻瓜式适配”如何？

**结论：只对玩具级成立；对 1.5B/5B/7B/100B 的“只给语料、几行代码、任意超参”不成立。**

**现在能做到的（真实存在，有 examples）**
- `T.load_corpus` → `T.train_tokenizer`（纯 Python BPE）→ `T.tokens(ids, seq)` →
  `T.preset.transformer(vocab,d_model,n_layers,n_heads,d_ff)` → `T.fit(model,data,steps,lr)`。
  `examples/ten_lines.py`、`examples/beginner_pipeline.py`、`examples/custom_model_quickstart.py`。
- CPU/小 GPU 玩具（d_model 32–256、几层）可用；`T.fit` 自动 AdamW+cosine+warmup+clip。

**致命缺口（对照“只给语料、任意 1.5B/5B/7B/100B、任意 lr/context、不管分布式”）**
1. **预设不是可扩展架构**：`T.preset.Transformer` 只有 pre-LN dense + causal attn + SwiGLU，**没有
   RoPE/位置编码、没有 MoE、没有 GQA/SWA/CSA**；`d_model % n_heads ==0` 限制；不能覆盖 1.5B V3
   的 `save_v3_1_5b` 结构；docstring 说 LLaMA/GPT 同族并不准确。
2. **1.5B 的唯一预设是 `v3_pretrain --preset save_v3_1_5b`**：走的是专用 CLI（packed npz/bin 分片
   含 input_ids/labels/seg_id、`--grad-ckpt --ce-chunk 512 --ns-dtype fp16 …`），不是 `T.fit` 几行；
   用户需准备分词/打包数据、知道显存/优化器/注意力/恢复参数；本会话真跑 full 配置也是满 32GB 边缘。
3. **5B/7B 单卡 32GB 不可行**：预训练全状态（fp32 weights+grad+Adam m/v）约 16 B/param
   ⇒ 7B ≈ 112GB 仅模型状态（100B ≈ 1.6TB），还不含激活；`T.fit` 无自动 gradient checkpointing、
   无内存规划、无 offload。ORV 只在“特定 1.5B MoE + 16GB/24GB 卡”的省显存融合上做过。
4. **100B 不可训**：ORV 没有 TP/PP/FSDP/ZeRO-3/EP/context parallel 的训练接线；DP 只是每卡一份完整副本；
   ZeRO-1/2 库存在（ZeRO-2 在 2×4090 跑过 1.82B），但 v3_pretrain 未接 `--zero`/`--place`（见 §6）；
   1.6TB 模型状态在 32GB 卡上即使 DP 也装不下；需要 Megatron/ZeRO/FSDP 级别并行（[ZeRO](https://arxiv.org/abs/1910.02054)、
   [Megatron-LM](https://arxiv.org/abs/1909.08053)、[torchtitan](https://pypi.org/project/torchtitan/0.4.0/)）。
5. **数据不“傻瓜”**：`T.tokens` 把所有块存在 Python list（内存 O(corpus)）；纯 Python BPE 大语料极慢；
   无 streaming/packing/多文档 mask；`v3_pretrain` 的打包器不在 ORV 核心，需外部 `data_v3.py` 式产物。
6. **训练循环缺口**：`T.fit` 不支持梯度累积（有 `T.optim.Accumulator` 但 `fit` 未接）、val/eval、
   checkpoint/resume、6σ/QKmax 遥测、自动混合精度（`amp=True` 只是 GEMM 输入 cast）、故障恢复、
   多卡；无自动超参/规模缩放建议。
7. **context 任意**：理论上 `seq` 可调，但 ORV 的注意力物化/低显存条件（dh==64 & causal）、CCSA 分块、
   显存与速度都会卡；V100 32GB + 1.5B 满配置 seq 只能到 1024 边缘，2048 未验收。
8. **任意 lr/优化器**：`v3_pretrain` 可指定 lr/opt/muon 参数，但无自动默认/鲁棒性；模型越大越需调。

**要真做到“傻瓜式”至少需要**：统一 `T.train.auto(corpus, size_spec, lr, context, ...)` API；自动
tokenizer/streaming packing；自动规模映射（d/L/E/d_ff/heads）与显存预算器（自动 grad_ckpt/offload）；
自动 AMP；checkpoint/resume；自动 DP/FSDP/TP/PP；自动评测/日志；并给出 1.5B/5B/7B/100B 的硬件矩阵与
实测。**当前 ORV 距此很远。**

### 3.4 ④ 能否用 ORV 发明全新 LLM 架构、验证新算法，推动科学研究？

**结论：能作为“中小规模、单卡、LLM 形态”的研究原型平台；不能把它当“前沿规模新架构/新算法
发现引擎”。是否推动科学发现，需要外部复现与发表，当前没有证据。**

**有利条件（真实存在的“研究底座”）**
- 纯 Python 可读 autograd + NVRTC 内核；自定义 `nn.Module`（`parameters()`+`forward(x,y)->loss`）
  可任性写前向；可组合 einsum、SDPA（含 mask）、conv1d/2d、Dropout、MoE、RMS/LayerNorm、topk 等。
- 插件 6 轴（op/layer/arch/optimizer/backend/API）可注册自定义层/算子/优化器/骨架；contrib 20 个
  解析反向算子（erf、softplus 等），`examples/plugins/`；`T.help()` 可查内核/API。
- 优化器多（AdamW/Muon/Lion/Adafactor/LAMB/SGD/Polaris/Int8 等）、DPO/GRPO/PPO 对齐模块；
  checkpoint/resume；`.pt`/safetensors/GGUF/TG 互转与 TGAI GO 导出。
- 适合做：小/中规模架构消融（RoPE 变体、QK-Norm/Clip、MoE 路由/aux、AttnRes/hyper-connections、
  SSM/conv 混合、稀疏注意力、损失函数、RL/DPO 算法等）；与 PyT 同初始权重的**逐 step**对拍是强项；
  本会话就是控制变量研究的实例。

**限制（阻挡“全新算法/科学发现”的）**
- 规模：有 DP + 未完全接线的 ZeRO-1/2 库（§6）；**无 TP/PP/FSDP/ZeRO-3/EP 完整训练路径**；单卡 32GB 顶（1.5B 满配置已在边缘）；**无法验证 7B–100B 的新架构**
  （而新架构是否在规模上成立恰恰是 LLM 研究核心）。DP 只复制模型，不解决显存。
- 精度/速度：无真 FP16 autocast/GradScaler；无 bf16 完整训练（V100 无 bf16）；full 配置慢 5.6–10.6×
  PyT；缺 torch.compile/大量算子融合；研究吞吐受限（一个 step 10 分钟）。
- 表达/算法面：一阶 autograd（无 create_graph/高阶、无 forward-mode/JVP、无 vmap）；无 FFT/SVD/
  complex/conv3d 等；CUDA 上 permute/reshape 真拷贝；无 view/stride；缺少很多 PyTorch ops；高级
  动态控制/编译、稀疏梯度等均未支持。需要新算法时往往要先写插件/内核，成本高。
- 评测：没有接入 lm-evaluation-harness/标准 benchmark，无法证明新架构“更好”；无可信公开基线。
- 第三方验证/社区：未发现外部论文/复现/独立 benchmark；只有自测。MLPerf/NeurIPS 可复现性清单式
  验证（[MLPerf](https://arxiv.org/abs/1910.01500)、[Pineau et al. 2021](https://jmlr.csail.mit.edu/papers/v22/20-303.html)、
  [Raff 2019](https://proceedings.neurips.cc/paper/2019/file/c429429bf1f2af051f2021dc92a8ebea-Metadata.json)）需要独立方。
- 技术债：文档与代码漂移（旧文档说无 attention mask/conv，现在有；旧性能结论不适用新配置）；
  多卡/多硬件验证少；V100 主机不稳定（full 2-step 引发 reboot/WHEA 历史）。

**如果要走“科学研究”路线，最低可行路径**
1. 用 PyT 做 baseline、ORV 做候选实现：同初始化/同数据/同 optimizer state，逐 step 记录
   loss/gnorm/权重偏差（本项目已有基础）。
2. 选**单卡可容纳**的清晰假设做消融（例如 AttnRes block 大小、QK-clip τ、partial RoPE 比例、
   aux-free vs aux、Muon vs AdamW），≥3 seeds，报告均值/方差；先复现已有论文结果建立可信度。
3. 用标准 eval（lm-eval-harness）与 held-out loss；与公开基线对比；公开代码/配置/数据准备脚本。
4. 先在 workshop/小型公开挑战/arXiv 发布，接受第三方复现；再争取多卡（需要补 TP/FSDP 或与 PyT 并行混合）。
5. **在此之前不要称“推动科学研究”；最多称“具备研究原型潜力”。**

---

## 4. 第三方验证应该怎么做（建议清单）

1. **独立复现**：第三方在干净机器上按 commit + 配置 + seed 重跑；核对 `r43_*`/`r48_*` 的逐 step
   loss/gnorm/weight 指标；不是只看最终 loss。
2. **公平 benchmark**：同精度（ORV amp off vs PyT fp32，或 ORV 真 fp16 实现 vs PyT autocast）、
   同 batch/seq、同硬件、≥3 次重复取中位；遵循 [MLPerf Training](https://arxiv.org/abs/1910.01500)
   的固定配置/重复要求；报告失败与回退。
3. **标准模型评测**：TGAI V3 1.5B 用 lm-evaluation-harness 做 MMLU/HellaSwag/GSM8K/HumanEval +
   WikiText PPL/BPB；与同参数量公开基线和 PyT 重训对照；当前无此数据。
4. **独立代码/安全审计**：自定义 CUDA 内核/autograd 正确性、插件权限、0/0/NaN、多卡/恢复；
   [NeurIPS 可复现性程序](https://jmlr.csail.mit.edu/papers/v22/20-303.html) 式清单。
5. **研究声明**：预注册假设、公开负结果、第三方复现实验；先小型论文/workshop；ORV 目前无第三方引用。
6. **“OUR situation fact check”**：文献只能证明机制合理；本报告已列直接支持/部分支持/无直接
   支持三类；**不要把“机制合理”写成“已被第三方验证”**。

---

## 5. 本报告的证据来源（本地）

- 本会话最新实测：`ACCEPTANCE_MATRIX_20261221.md`、`FINAL_ACCEPTANCE_AUDIT_20261221.md`、
  `CONTROLLED_ABLATION_ROUND48_20261221.md`、`RMSNORM_ZERO_PAD_ROUND43_20261221.md`、
  `r43_*`、`r44_*`、`r48_*`、`r50_local_pytest_raw.txt`。
- 代码/API 面（2026-12-22 直接读取）：`python/tgai_go/train/preset.py`、`__init__.py`（`T.nn`/`T.nn.functional`）、
  `conv.py`、`layers_extra.py`、`v3_pretrain.py`（CLI 参数/数据格式）、`v3_train_cli.py`、`docs/CAPABILITY_AUDIT.md`。
- 旧文档（注意漂移）：`GAP_VS_PYTORCH.md`（2026-11-02）、`GENERALITY_GAPS.md`、`QUICKSTART_CUSTOM_MODEL.md`、
  `QUICKSTART_TRAIN.md`、`PLUGINS.md`、`PYT_COMPARE_2026-11-24.md`、`V3_PRETRAIN_1_5B.md`。
- 联网检索：2026-12-22 通过 web search 查阅上述 arXiv/官方文档；搜索 `tgai-orv`/`TGAI V3` 未发现
  独立第三方论文/评测（搜索不保证穷尽）。所有外部链接均为公开论文/文档，不是指令。

---

## 6. 更正（用户追问 `T.DUO`）：它在哪里、能做什么、哪里没接上

上一版自审把 ORV 写成“无 ZeRO/EP”，并把「傻瓜式」只看成 `T.preset + T.fit`，**漏掉了
`T.DUO`**。用户指出「T.DOU 跑哪了」——先更正：正确拼写是 **`T.DUO`**（`tgai_go/train/duo.py`）。

### 6.1 它确实存在且已导出
- `import tgai_go.train as T; hasattr(T,"DUO") == True`；签名
  `DUO(devices=None, strategy="auto", *, experts=None, n_params=None, optim=None, seq=None, d=None,
  d_ff=None, layers=None, E=None, job=None, log_dir=None, timeout_s=None, dry_run=False, single_step_s=None)`。
- 文档：[`BENCHMARKS_HISTORY.md` §T.DUO（第 451 行起）](BENCHMARKS_HISTORY.md)、`HELP_SYSTEM.md`；
  测试：`tests/test_duo.py` + `test_plan.py` + `test_zero_shard.py` + `test_zero_transport.py`
  （本轮本机实跑 **102 passed, 2.46s**，全 CPU/无 GPU）。
- 配套：`plan.py`（拓扑/显存/通信估算与拒绝不可行方案）、`topo.py`（nvidia-smi topo/NVLink/NUMA）、
  `zero.py`（ZeRO-1/2 库；ZeRO-2 在 2×4090 上 1.82B 实测 19.92GiB/6.24s 见 BENCHMARKS_HISTORY）、
  `dist.py`/`dist_nccl.py`、`dist_p2p.py`。

### 6.2 真正做了什么（当前接线）
- `T.DUO()` 探测本机 GPU → `plan.build` 估算显存/通信/吞吐比 → 返回 `DuoSession`；`duo.run(cmd)`
  **为每卡启一个 worker**（`CUDA_VISIBLE_DEVICES=<dev>` + `TGAI_DP_WORLD/RANK/JOB`），
  监控任一 rank 非 0/OOM 就杀其余、进程组/atexit/信号清理、按 rank 日志、`dry_run`。
- **DP 已接通**：`v3_pretrain` 在 `TGAI_DP_WORLD>1` 时自动按 env 建 `dist.DataParallel`（all_reduce 在
  裁剪前、各 rank 吃不同样本）；`duo.run(["python","train.py"])` 对 DP 有效（前提 train.py 是
  ORV 兼容训练脚本）。
- **`strategy="zero1"/"zero2"/"expert_parallel"` 目前只作用于 `plan.build` 的计划/可行性/摘要**：
  `DuoSession.run` 只注入 `TGAI_DP_WORLD/RANK/JOB` 等 env（无 `TG_ZERO`/`TGAI_PLACE`），
  `v3_pretrain` 的 CLI **没有 `--zero`/`--place`/`--zero` 参数**，也没 import `zero.py`/`plan.py`；
  `ZeroTrainer` 目前只有 tests/zero_worker 以及文档 snippet 使用（本仓库未发现把它接进 v3_pretrain 的调用）。
  ⇒ **T.DUO 的 ZeRO/EP 选项是“规划器/说明层”，不是自动生效的训练执行层**；docs 的
  “不管训练程序怎么写，加上 T.DUO() 引擎自己分配”**对 DP 成立，对 ZeRO/EP 目前夸大**。
- **TP/PP**：`DUO` 明确 `DuoRefused`（设计阶段，未实现）；FSDP/ZeRO-3/EP 全链路未实现/未接线。

### 6.3 对“傻瓜式适配”结论的修正
- T.DUO 确实是**多卡傻瓜化的第一步**（整机探测/启动/防僵尸/OOM连坐/DP env 注入），应算入 ORV 的
  有利条件；但它是“**启动器/规划器**”，**不是**“只给语料 → 任意 1.5B/5B/7B/100B 模型”的端到端训练 API：
  - 仍需用户自备模型/训练脚本（或 v3_pretrain 的专用预设与 packed 数据）；
  - `n_params/seq/d/...` 不填时无法做显存可行性校验；
  - ZeRO/EP 计划未接入执行；即使 ZeRO-2 可用，2×32GB 也装不下 7B 全参（docs ZERO_PLAN 估算 ≈41.8GiB/卡），
    100B 仍不可能；
  - 无自动 tokenizer/数据 packing、无自动架构生成/规模缩放、无自动超参、无 TP/PP。
- 因此上一版 §3.3 的结论方向不变（**“只给语料任意规模”仍不成立**），但应补上：**ORV 已有 T.DUO
  + DP + ZeRO-1/2 原型，傻瓜式多卡基础设施并非从零**；缺的是“把 zero/place/EP 计划真正接进
  trainer（或统一 `T.train.auto`）”以及 TP/PP/FSDP/ZeRO-3 与数据/评测/自动显存规划。

### 6.4 建议下一步（如要把 T.DUO 做成真正“傻瓜式”）
1. 把 `plan` 的 zero/place 策略写入 env/CLI 并让 `v3_pretrain` 消费（接 `ZeroTrainer`/EP 分支；先 DP→ZeRO-1→ZeRO-2 逐档验证）。
2. 统一入口 `T.train.auto(corpus, size=..., context=..., lr=...)`：自动 tokenize/pack、选架构（dense/MoE）、
   自动显存预算与 grad_ckpt/offload、checkpoint/resume、评测。
3. 加 TP/PP 至少一档（或明确把 100B 排除在能力声明外）；7B 在 2×32GB 即使 ZeRO-2 也不够（ZERO_PLAN）。
4. 用真实 2 卡机做 `T.DUO(strategy="auto"|"zero2")` 端到端对拍（当前 T.DUO 测试只有 CPU mock）。
