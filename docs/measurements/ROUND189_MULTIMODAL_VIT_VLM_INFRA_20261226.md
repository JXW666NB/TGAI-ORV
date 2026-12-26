# R189 — 多模态基建第一块：patchify → ViT → 投影 → 图文融合 Transformer → LM（可训，6 测通过）

优先级 ⑤「多模态 > 图像生成 > 扩散语言模型」的第一块可训地基。

## 新增 `python/tgai_go/train/multimodal.py`（~290 行）

| 部件 | 说明 |
|---|---|
| `patchify(images, P)` | `[B,C,H,W] → [B,N,C*P*P]`（纯 reshape/permute，等价 Conv2d kernel=stride=P；不整除报 ValueError） |
| `PatchEmbed` | patchify + `Linear(C·P² → d)` |
| `ViTBlock` | 预 LN + **双向** SDPA（`causal=False`）多头注意力 + 2 层 MLP（gelu） |
| `VisionTransformer` | PatchEmbed + 可学习 pos_embed（`T.nn.Parameter`）+ depth 个 ViTBlock + 末 LN；`pooled()` 均值池化 |
| `ImageProjector` | vision d → LM d（LN + 2 层 MLP，LLaVA connector 最小形态） |
| `build_image_text_sequence` | 图像 token 拼在文本 embedding 前 → `seq [B,Ni+Nt,d]` + `image_mask` / 文本 mask |
| `TinyVLM` | ViT → projector → `[图 token ‖ 文本 embed]` → **融合 Transformer** → LM head；`text_logits()` 取文本位置 |

## 踩到的 3 个 ORV 点（代码里已注明）

1. **`Module` 只注册直接赋值的 Module/Parameter** —— `self.blocks = [ViTBlock(...)]` 普通 list 不入 `_mods`
   → `parameters()` 少了整塔（smoke 里 9 个参数，应为 21）→ 必须 `T.nn.ModuleList(...)`。
2. **拼接后必须有融合 Transformer**：直接在拼好的 seq 上做 LM head 时，文本位置 logits 只依赖文本 embedding
   → vision 塔梯度全 0（实测 max|grad|=0）→ 加 `fusion`（ViTBlock 双向注意力）后 vision 梯度非 0 (max 0.24)。
3. `Tensor.sum(axis=1)` 用 `axis`（不是 dim）；`T.cat(..., dim=1)` 用 dim；`named_parameters()` 是 generator（用 list()）。

## 验证（本地 CPU，`tests/test_multimodal_r189.py`，**6 passed**）

- `patchify` 与 numpy patch-extract oracle 逐元素相等（atol=0）；不整除抛 ValueError ✓
- `VisionTransformer` 前向形状 (2,4,32)、pooled 与 `y.mean(axis=1)` 一致；backward 所有参数有 grad ✓
- `build_image_text_sequence` 的 shape / image_mask / text_mask 正确 ✓
- 文本 logits 随像素改变（融合注意力生效）✓
- **TinyVLM 可训**：固定 batch，AdamW lr 2e-3，12 步 CE 3.9724 → 0.6361（单调降）✓
- state_dict 键含 vision.pos_embed / fusion.m0.q_proj.weight ✓

## 下一步
- 图文数据（图像 + 文本 token → 掩码/标签）、变长序列 padding、跨模态注意力 mask、grad-ckpt 接训练循环；
- 更大 d/深度 + CUDA 实测（本轮未在 V100 跑过该模块，仅 CPU）。
