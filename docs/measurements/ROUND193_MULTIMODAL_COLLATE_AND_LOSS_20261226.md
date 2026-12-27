# R193 — 多模态批处理（图文 collate/pad/mask + TinyVLM loss）：可训练循环的最后一截

接 R189（TinyVLM）/ R190（DiT）。本轮补多图/变长文本的 batch 拼装与文本 CE：
**新增 `python/tgai_go/train/multimodal_data.py`**（~80 行）+ `tests/test_multimodal_data_r193.py`（3 测）。

## API
- `collate_image_text(samples, pad_id=0, ignore_index=-100, n_images_max=None)`
  - 输入样本 `{"images": [np(C,H,W), ...], "ids": [...], "labels": [...]}`
  - 输出 numpy batch：`images [B,Nmax,C,H,W]`（空位 0）、`image_mask [B,Nmax]`、
    `ids [B,Tmax]`（空位 pad_id）、`labels [B,Tmax]`（padding→ignore_index）、`attention_mask [B,Tmax]`
- `vlm_text_loss(model, batch, ignore_index=-100)`：把 batch 喂 `TinyVLM.text_logits` → `cross_entropy(ignore_index=)`（ORV `cross_entropy` 支持 ignore_index，直接可用）

## TinyVLM 扩展：多图
- `TinyVLM.forward` 现在接受 **5D** `images [B,N,C,H,W]`：flatten → vision → projector → `[B, N*Ni, d_lm]`（与文本 concat）；
  4D 老路径不变；`text_logits` 的文本切分按 `N*Ni` 计算。
- 已知限制：padding 图（补 0）目前也会产生 image token（尚未做 image token 的 attention mask）→ 留待上层。

## 验证（本地，3 passed；+R189 6 + R190 6 = **15 passed**）
- collate：shape `[2,2,3,8,8]`、`image_mask [[T,F],[T,T]]`、ids/labels padding、attention_mask 正确；单图输入自动升 4D→5D ✓
- `vlm_text_loss` + backward：loss 有限 >0，参数有非零 grad ✓
- 修的两个小坑：`vlm_text_loss` 里 `B,T,V = …` **把模块别名 T 遮住了**（`T.tensor` → int has no attr）→ 改名 S；
  最初 `vlm_text_loss` 把 images 摊平 4D 与新 5D 分支打架 → 改直接传 5D。


## R227 addendum（2026-12-27）
- 已知限制「padding 图也会产生 image token」**已修**：`TinyVLM.forward/text_logits` 接受 `image_mask` / `attention_mask`，用加性 0/-inf key mask 屏蔽 padded 图与 padded 文本 token；padded batch 与逐样本无 padding 的 logits / loss / 梯度一致（`tests/test_multimodal_r227.py`）。
- 新增 `multimodal_train.py`（npz 分片/数据集/训练循环/.TG checkpoint），并修 `LayerNorm`（Module 注册 + CUDA）与 AdamW fused 指针表陈旧指针 bug；V100 CUDA 10 passed。详见 `ROUND227_MULTIMODAL_TRAIN_LOOP_20261227.md`。
