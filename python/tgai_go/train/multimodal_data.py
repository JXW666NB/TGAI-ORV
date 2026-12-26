# -*- coding: utf-8 -*-
"""R193 — 多模态（图文）批处理：pad / mask / collate（接 R189 的 TinyVLM）。

样本：``{"images": [np.ndarray(C,H,W), ...], "ids": [...], "labels": [...]}``（id 为 int；
labels 里被忽略的位置写 ``ignore_index`` 或由 padding 自动生成）。
输出 batch（numpy）：
  images        [B, Nmax, C, H, W]   （空位补 0）
  image_mask    [B, Nmax] bool       （该样本实际有几张图）
  ids           [B, Tmax] int64      （空位补 pad_id）
  labels        [B, Tmax] int64      （空位 pad→ignore_index）
  attention_mask[B, Tmax] bool       （真实文本 token）
"""
import numpy as np

__all__ = ["collate_image_text", "vlm_text_loss"]


def collate_image_text(samples, pad_id=0, ignore_index=-100, n_images_max=None):
    if not samples:
        raise ValueError("collate_image_text: 空 batch")
    imgs_all = [np.asarray(s["images"], dtype=np.float32) for s in samples]
    if imgs_all and imgs_all[0].ndim == 3:
        imgs_all = [x[None] if x.ndim == 3 else x for x in imgs_all]
    # 每个 sample 的 images 可能是 list/np.ndarray；统一成 [n_i, C,H,W]
    per = []
    for x in imgs_all:
        a = np.asarray(x, dtype=np.float32)
        if a.ndim == 5:                       # [1, n, C,H,W]
            a = a[0]
        if a.ndim == 3:                        # 单张图 [C,H,W]
            a = a[None]
        per.append(a)
    n_max = int(n_images_max) if n_images_max is not None else max(len(a) for a in per)
    shp = per[0].shape[1:]
    images = np.zeros((len(samples), n_max) + shp, np.float32)
    image_mask = np.zeros((len(samples), n_max), bool)
    for i, a in enumerate(per):
        n = min(len(a), n_max)
        images[i, :n] = a[:n]
        image_mask[i, :n] = True
    texts = [np.asarray(s["ids"], dtype=np.int64).reshape(-1) for s in samples]
    t_max = max(1, max(len(t) for t in texts))
    ids = np.full((len(samples), t_max), int(pad_id), np.int64)
    labels = np.full((len(samples), t_max), int(ignore_index), np.int64)
    attn = np.zeros((len(samples), t_max), bool)
    for i, s in enumerate(samples):
        t = texts[i]
        n = len(t)
        ids[i, :n] = t
        attn[i, :n] = True
        if "labels" in s:
            lb = np.asarray(s["labels"], dtype=np.int64).reshape(-1)
            labels[i, :min(n, len(lb))] = lb[:min(n, len(lb))]
        else:
            labels[i, :n] = t
    return {"images": images, "image_mask": image_mask, "ids": ids,
            "labels": labels, "attention_mask": attn}


def vlm_text_loss(model, batch, ignore_index=-100):
    """TinyVLM 的文本 CE loss：text_logits 对 labels（ignore_index 位置不算）。"""
    import tgai_go.train as T
    imgs = T.tensor(batch["images"])              # [B,N,C,H,W]（TinyVLM 支持多图）
    ids = T.tensor(batch["ids"])
    lg = model.text_logits(imgs, ids)                      # [B, S, V]
    B, S, V = int(lg.shape[0]), int(lg.shape[1]), int(lg.shape[2])
    tgt = T.tensor(np.asarray(batch["labels"], np.int64).reshape(-1))
    return T.nn.functional.cross_entropy(lg.reshape(B * S, V), tgt, ignore_index=ignore_index)
