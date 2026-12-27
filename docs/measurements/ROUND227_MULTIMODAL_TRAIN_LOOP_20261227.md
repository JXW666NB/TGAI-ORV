# R227 — 多模态可训练闭环：mask-aware TinyVLM + npz 图文数据集 + train_vlm + .TG ckpt（V100 CUDA 实测）

接 R189（ViT/TinyVLM）/ R190（DiT）/ R193（collate+CE）/ R225–R226（算子补齐）。本轮把「最小多模态骨架」推进到
**能在 CPU 与 V100 CUDA 上跑通训练循环、padding 语义正确、checkpoint 可存可载**，并在过程中修掉 3 个会卡住训练的真 bug。

## 新增 / 修改

| 文件 | 内容 |
|---|---|
| `python/tgai_go/train/multimodal.py` | `ViTBlock.forward(x, attn_mask=)`（加性 0/-inf 掩码）；`TinyVLM.forward/text_logits(..., image_mask=None, attention_mask=None)`：把 padding 图与 padding 文本 token 从注意力 key 中屏蔽（`_seq_key_mask` + `_additive_key_mask`，整行全 mask 保护避免 NaN）；无 mask 时仍走原路径（不物化 mask，保留低显存快路径） |
| `python/tgai_go/train/multimodal_data.py` | `vlm_text_loss(model, batch, ignore_index=-100, device="cpu")`：把 `image_mask` / `attention_mask` 传给模型；`device="cuda"` 时图像上 GPU、ids 留 CPU（Embedding CUDA 路径自己 h2d 下标） |
| `python/tgai_go/train/multimodal_train.py`（新） | `save_image_text_shard`（packed npz：images [N,C,H,W] + 变长文本 ids_flat/ids_offsets + 可选 labels）；`ImageTextDataset`（多分片、兼容 fixed-width ids）；`iter_batches`；`move_module`（ORV Module 无 .to()，原地搬 cpu/cuda）；`train_vlm`（AdamW + 可选 grad clip + epoch 重洗牌/固定 batch 列表）；`save_vlm_checkpoint`/`load_vlm_checkpoint`（`tg_save_model`/`tg_load_model`，安全 .TG） |
| `python/tgai_go/train/norms.py` | **修 bug①**：`LayerNorm` 原来不是 `nn.Module`（普通 object）→ 挂在 Module 里时 weight/bias 不注册：`parameters()` 缺 16 个 LN 参数、`state_dict()` 不含、训练永远停在 gamma=1/beta=0；改 `nn.Module` 子类（`forward`），TinyVLM 参数 45→61、state_dict 含 16 个 LN 张量 |
| 同上 | **修 bug②**：`inv = 1.0 / (var+eps).sqrt()` 在 CUDA 上走 `__rtruediv__` 混 CPU/CUDA 报错（`div 不能混用 CPU 和 CUDA 张量`）→ 改 `xc / (var+eps).sqrt()`（Tensor/Tensor，与 group_norm 一致） |
| `python/tgai_go/train/cuda.py` | **修 bug③**：fused AdamW 指针表原来按 Python `id(buffer)` 缓存；每步 backward 重建 grad buffer，旧对象释放后 `id` 复用 → 命中陈旧设备指针表 → V100 偶发 `cuLaunchKernel(adamw_update_multi_torch) rc=700 illegal memory access`。改按真实 `(p.ptr, g.ptr, m.ptr, v.ptr)` 判等（`adamw_multi` 与 `adamw_multi_torch` 两处） |
| `python/tgai_go/train/diffusion_dit.py` | `TimestepEmbedder` CUDA-safe：sinusoidal emb 在 CPU 算常量，模型在 CUDA 时先把 emb 搬过去，避免 `fc1(emb)` 混设备 |
| `tests/test_multimodal_r227.py`（新） | 6 测：padded batch == 逐样本无 padding（logits、loss、逐参数梯度）；ViTBlock key mask 隐藏 padding key + 全 mask 行有限；分片/数据集/iter_batches；train_vlm 损失下降 + .TG checkpoint 往返；固定 batch 列表训练 |
| `tests/test_multimodal_cuda_r227.py`（新） | 4 测（无 CUDA skip）：masked TinyVLM CUDA vs CPU 前向+梯度；CUDA train_vlm 6 步 + CUDA→CPU checkpoint 加载；fused AdamW 在 grad buffer 换地址下 == per-tensor；DiT CUDA vs CPU 前向/梯度 + 3 步 ε 训练 |
| `tools/r227_cuda_probe.py`（新） | 诊断脚本：V100 上 fused=False / fused=True 各跑 6 步 TinyVLM 训练 |

## 验证（实测）

- **本地 CPU**（torch 2.13）：
  - `pytest tests/test_multimodal_r227.py tests/test_multimodal_r189.py tests/test_multimodal_data_r193.py tests/test_diffusion_dit_r190.py -q` → **21 passed**
  - 加 `tests/test_multimodal_cuda_r227.py` → **21 passed + 3 skipped**（本地无 CUDA）
  - LayerNorm 改动回归（autocast_sim / checkpoints / interop / norm 相关）→ **69 passed, 3 skipped**
- **V100（driver 580.88，`CUDA_LAUNCH_BLOCKING=1`，torch 2.6）**：
  - `pytest tests/test_multimodal_cuda_r227.py tests/test_multimodal_r227.py -q` → **10 passed**，连跑两次均 **10 passed**
  - 旧回归：`test_multimodal_r189.py + test_multimodal_data_r193.py + test_diffusion_dit_r190.py + test_adamw_cuda_exact.py` → **17 passed**
  - 诊断脚本：`fused=False OK losses=[4.1241, 3.6394, 2.9073, 2.4379, 1.7637, 1.6735]`；`fused=True OK losses=[4.1241, 3.6394, 2.9073, 2.4379, 1.7636, 1.6735]`
  - CUDA 路径：TinyVLM masked fwd/bwd 与 CPU rel < 3e-5（loss rel < 1e-4）；DiT 前向 rel < 3e-5、梯度 allclose(rtol=1e-3, atol=1e-4)；CUDA 训练 6 步 loss 4.12 → 1.67。

## 离「原生多模态训练」还差什么（诚实清单）

**现在能做**：在 ORV 上训练一个小型 **图文 VLM**（ViT→MLP projector→图文拼接融合 Transformer→文本 CE）和 **无条件 DiT**（ε 预测 + DDIM 采样），有 mask 正确的变长 batch、npz 分片数据集、单进程训练循环、.TG checkpoint，CPU 与 V100 CUDA 均实测通过。

**还不能叫「原生多模态可训练」——缺**：
1. **真实数据管线**：图像解码（JPEG/PNG/WebP）、真实图文配对数据集/流式分片、分词器与对话模板/多图或交错图文样本；当前 ids 是预 tokenize 整数、npz 全量进内存、数据集每样本单图。
2. **模型能力**：预训练视觉编码器或更强 ViT（2D 位置编码/分辨率插值、QK-norm、register token 等）；多图/交错图文（当前融合 Transformer 支持多图，但数据集不支持多图样本）；SDPA 加性 mask 走物化路径（无 flash，长序列显存高）。
3. **训练目标**：目前只有文本 CE；没有 image-text 对比/对齐损失（CLIP 式）、没有 ITM；DiT 仅无条件 ε 预测，缺 **text conditioning / CFG / class conditioning**、VAE/latent 空间（现在是像素空间）。
4. **训练系统**：`train_vlm` 是单进程小模型循环（无 gradient checkpointing、AMP/GradScaler、分布式 DP/FSDP、调度器、恢复训练、评估/采样闭环）；接大模型需并入 `v3_pretrain` 训练栈。
5. **评测与安全**：多模态评测基准、幻觉/安全过滤。

**下一步建议**：优先 ① 文本条件 DiT（text token 走 cross-attn 或 concat 进 DiT）+ CFG；② 真实图文数据加载（图像解码 + 配对分片 + 真实 tokenizer）；再把 `TinyVLM`/DiT 接进 v3 训练栈（grad ckpt/AMP/DP）。
