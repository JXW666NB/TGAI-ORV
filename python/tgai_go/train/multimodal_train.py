# -*- coding: utf-8 -*-
"""R227 — 多模态可训练闭环：npz 图文数据 → collate → masked TinyVLM → 训练循环 → .TG checkpoint。

接 R189（TinyVLM）/ R190（DiT）/ R193（collate + loss）补齐「真正能跑起来的一步」：

  * ``save_image_text_shard(path, images, ids_list, labels_list=None)``
        写 packed npz 分片：images [N,C,H,W] float32；文本变长 → ids_flat + ids_offsets
        （labels 同理；不给 labels 则默认 = ids）。
  * ``ImageTextDataset(paths)``        读一个或多个分片；``dataset[i]`` → collate 可吃的样本。
  * ``iter_batches(dataset, ...)``     按 batch_size 取样 + ``collate_image_text``（pad/mask）。
  * ``move_module(model, device)``     原地把参数搬 cpu/cuda（ORV 的 Module 没有 .to()）。
  * ``train_vlm(model, data, ...)``    AdamW + 可选 grad clip；data 可以是 dataset 或 batch 列表。
  * ``save_vlm_checkpoint / load_vlm_checkpoint``  → ``tg_save_model / tg_load_model``（.TG）。

已知边界（写清楚，避免误当完整训练器）：
  * 每个样本目前是**单图 + 一段文本**（多图 batch padding 由 TinyVLM 的 image_mask 支持，
    但分片格式没有多图字段；需要时上层自己拼 batch 调 train_vlm）。
  * 文本 ids 是**已 tokenize 的整数**；本模块不含图像解码（JPEG/PNG）/分词器。
  * 数据全部读入内存（小规模实验/冒烟用）；大规模数据需要流式/多进程 loader（尚未做）。
"""
import os

import numpy as np

import tgai_go.train as T
from .multimodal_data import collate_image_text, vlm_text_loss

__all__ = ["save_image_text_shard", "ImageTextDataset", "iter_batches",
           "move_module", "train_vlm", "save_vlm_checkpoint",
           "load_vlm_checkpoint"]


def save_image_text_shard(path, images, ids_list, labels_list=None):
    """把一个图文分片写成 npz（safe，无 pickle）。

    images: [N,C,H,W] 或 list(C,H,W)；ids_list: list(seq[int]) 或 [N,T] ndarray；
    labels_list: 同 ids_list，可选（None → 训练时用 ids 当 labels）。
    返回实际写出的路径。
    """
    imgs = np.asarray(images, dtype=np.float32)
    if imgs.ndim == 3:
        imgs = imgs[None]
    if imgs.ndim != 4:
        raise ValueError("save_image_text_shard: images 需要 [N,C,H,W]，收到 %r" % (tuple(imgs.shape),))
    N = int(imgs.shape[0])
    if isinstance(ids_list, np.ndarray) and ids_list.ndim == 2:
        ids_rows = [np.asarray(r, np.int64) for r in ids_list]
    else:
        ids_rows = [np.asarray(r, np.int64).reshape(-1) for r in ids_list]
    if len(ids_rows) != N:
        raise ValueError("ids_list 有 %d 条，images 有 %d 张" % (len(ids_rows), N))
    ids_offsets = np.zeros(N + 1, np.int64)
    for i, r in enumerate(ids_rows):
        ids_offsets[i + 1] = ids_offsets[i] + len(r)
    ids_flat = (np.concatenate(ids_rows).astype(np.int64) if ids_rows
                else np.zeros(0, np.int64))
    out = {"images": imgs, "ids_flat": ids_flat, "ids_offsets": ids_offsets}
    if labels_list is not None:
        if isinstance(labels_list, np.ndarray) and labels_list.ndim == 2:
            lab_rows = [np.asarray(r, np.int64) for r in labels_list]
        else:
            lab_rows = [np.asarray(r, np.int64).reshape(-1) for r in labels_list]
        if len(lab_rows) != N:
            raise ValueError("labels_list 有 %d 条，images 有 %d 张" % (len(lab_rows), N))
        for i, (r, lab) in enumerate(zip(ids_rows, lab_rows)):
            if len(lab) != len(r):
                raise ValueError("第 %d 条样本 labels 长度 %d != ids 长度 %d"
                                 % (i, len(lab), len(r)))
        lab_offsets = np.zeros(N + 1, np.int64)
        for i, r in enumerate(lab_rows):
            lab_offsets[i + 1] = lab_offsets[i] + len(r)
        out["labels_flat"] = (np.concatenate(lab_rows).astype(np.int64) if lab_rows
                              else np.zeros(0, np.int64))
        out["labels_offsets"] = lab_offsets
    p = os.fspath(path)
    np.savez(p, **out)
    return p


class ImageTextDataset:
    """读 `save_image_text_shard` 写出的 npz 分片（支持多分片）。"""

    def __init__(self, paths):
        if isinstance(paths, (str, os.PathLike)):
            paths = [paths]
        paths = list(paths)
        if not paths:
            raise ValueError("ImageTextDataset: 至少给一个 npz 分片路径")
        imgs_all, ids_all, labels_all = [], [], []
        for p in paths:
            z = np.load(os.fspath(p), allow_pickle=False)
            imgs = np.asarray(z["images"], np.float32)
            if imgs.ndim == 3:
                imgs = imgs[None]
            if imgs.ndim != 4:
                raise ValueError("%s: images 需要 [N,C,H,W]，收到 %r" % (p, tuple(imgs.shape)))
            N = int(imgs.shape[0])
            if "ids_flat" in z and "ids_offsets" in z:
                off = np.asarray(z["ids_offsets"], np.int64).reshape(-1)
                flat = np.asarray(z["ids_flat"], np.int64).reshape(-1)
                if len(off) != N + 1 or int(off[0]) != 0 or int(off[-1]) != len(flat) \
                        or np.any(np.diff(off) < 0):
                    raise ValueError("%s: ids_offsets 形状/单调性不合法" % p)
                ids_rows = [flat[int(off[i]):int(off[i + 1])] for i in range(N)]
            elif "ids" in z:
                arr = np.asarray(z["ids"], np.int64)
                if arr.ndim != 2 or int(arr.shape[0]) != N:
                    raise ValueError("%s: ids 需要 [N,T]，收到 %r" % (p, tuple(arr.shape)))
                ids_rows = [arr[i] for i in range(N)]
            else:
                raise ValueError("%s: 缺 ids（需要 ids_flat/ids_offsets 或 ids）" % p)
            if "labels_flat" in z and "labels_offsets" in z:
                loff = np.asarray(z["labels_offsets"], np.int64).reshape(-1)
                lflat = np.asarray(z["labels_flat"], np.int64).reshape(-1)
                if len(loff) != N + 1 or int(loff[0]) != 0 or int(loff[-1]) != len(lflat) \
                        or np.any(np.diff(loff) < 0):
                    raise ValueError("%s: labels_offsets 形状/单调性不合法" % p)
                lab_rows = [lflat[int(loff[i]):int(loff[i + 1])] for i in range(N)]
            elif "labels" in z:
                arr = np.asarray(z["labels"], np.int64)
                if arr.ndim != 2 or int(arr.shape[0]) != N:
                    raise ValueError("%s: labels 需要 [N,T]，收到 %r" % (p, tuple(arr.shape)))
                lab_rows = [arr[i] for i in range(N)]
            else:
                lab_rows = [r.copy() for r in ids_rows]
            imgs_all.append(imgs)
            ids_all.extend(ids_rows)
            labels_all.extend(lab_rows)
        if len(imgs_all) == 1:
            self.images = np.ascontiguousarray(imgs_all[0], np.float32)
        else:
            self.images = np.ascontiguousarray(np.concatenate(imgs_all, axis=0), np.float32)
        self.ids = ids_all
        self.labels = labels_all

    def __len__(self):
        return int(self.images.shape[0])

    def __getitem__(self, i):
        return {"images": self.images[i], "ids": self.ids[i], "labels": self.labels[i]}


def iter_batches(dataset, batch_size=4, shuffle=True, seed=0, pad_id=0,
                 ignore_index=-100):
    """按 batch_size 遍历数据集；每个 batch 是 `collate_image_text` 的 dict（numpy）。"""
    n = len(dataset)
    if n <= 0:
        raise ValueError("iter_batches: 空数据集")
    bs = int(batch_size)
    if bs < 1:
        raise ValueError("iter_batches: batch_size 必须 >= 1，收到 %r" % (batch_size,))
    order = np.arange(n)
    if shuffle:
        np.random.default_rng(int(seed)).shuffle(order)
    for start in range(0, n, bs):
        samples = [dataset[int(i)] for i in order[start:start + bs]]
        yield collate_image_text(samples, pad_id=pad_id, ignore_index=ignore_index)


def move_module(model, device="cpu"):
    """原地把 Module 的参数搬到 `"cpu"` / `"cuda"`（并清掉 grad），返回 model。

    ORV 的 Module 没有 `.to()/.cuda()`；Tensor.to() 又是叶子级搬迁，不能用来搬参数。
    这里直接改参数对象的 device/_gpu/data 字段（与 load_state_dict 的做法一致）。
    """
    dev = str(device)
    if dev not in ("cpu", "cuda"):
        raise ValueError("move_module: device 只支持 'cpu'|'cuda'，收到 %r" % (device,))
    if dev == "cuda":
        try:
            rt = T._cuda()
        except Exception as exc:                      # noqa: BLE001
            raise RuntimeError("move_module: 没有可用 CUDA 设备（%r）" % (exc,)) from exc
        for p in model.parameters():
            if getattr(p, "device", "cpu") == "cuda":
                continue
            arr = np.ascontiguousarray(np.asarray(p.data, np.float32))
            p._gpu = rt.h2d(arr)
            p.device = "cuda"
            p.data = None
            p.grad = None
            p._lazy_T = None
            p._lazy_shape = None
    else:
        for p in model.parameters():
            if getattr(p, "device", "cpu") != "cuda":
                p.grad = None
                continue
            arr = np.ascontiguousarray(np.asarray(p.to_numpy(), np.float32))
            p.data = arr
            p.device = "cpu"
            p._gpu = None
            p.grad = None
            p._lazy_T = None
            p._lazy_shape = None
    return model


def train_vlm(model, data, *, steps=1, batch_size=4, shuffle=True, seed=0,
              lr=2e-3, weight_decay=0.01, device="cpu", ignore_index=-100,
              pad_id=0, grad_clip=None, log_every=0):
    """TinyVLM 训练循环（单进程；CPU 或 CUDA）。

    data: ``ImageTextDataset``（按 epoch 重新 shuffle 取 batch）或 batch 列表/可迭代对象
          （循环使用，适合固定 batch 的过拟合/冒烟测试）。
    返回 ``{"losses": [...], "steps": n, "device": dev}``；loss 是每步的标量均值。
    """
    dev = str(device)
    n_steps = int(steps)
    if n_steps < 1:
        raise ValueError("train_vlm: steps 必须 >= 1，收到 %r" % (steps,))
    move_module(model, dev)
    opt = T.optim.AdamW(model.parameters(), lr=float(lr),
                        weight_decay=float(weight_decay))
    losses = []
    if isinstance(data, ImageTextDataset):
        epoch = 0
        it = iter_batches(data, batch_size=batch_size, shuffle=shuffle,
                          seed=seed + epoch, pad_id=pad_id, ignore_index=ignore_index)
        fixed = None
    else:
        fixed = list(data)
        if not fixed:
            raise ValueError("train_vlm: data 为空")
        it = None
    for step in range(n_steps):
        if fixed is None:
            try:
                batch = next(it)
            except StopIteration:
                epoch += 1
                it = iter_batches(data, batch_size=batch_size, shuffle=shuffle,
                                  seed=seed + epoch, pad_id=pad_id,
                                  ignore_index=ignore_index)
                batch = next(it)
        else:
            batch = fixed[step % len(fixed)]
        opt.zero_grad()
        loss = vlm_text_loss(model, batch, ignore_index=ignore_index, device=dev)
        loss.backward()
        if grad_clip is not None:
            T.clip_grad_norm_(model.parameters(), float(grad_clip))
        opt.step()
        lv = float(np.asarray(loss.to_numpy()).reshape(-1)[0])
        losses.append(lv)
        if log_every and ((step + 1) % int(log_every) == 0 or step == 0):
            print("[vlm] step %d/%d loss=%.4f" % (step + 1, n_steps, lv), flush=True)
    return {"losses": losses, "steps": n_steps, "device": dev}


def save_vlm_checkpoint(path, model, *, config=None, metadata=None):
    """保存模型 state_dict 到安全的 `.TG`（tg_save_model）。"""
    return T.tg_save_model(path, model, config=config, metadata=metadata)


def load_vlm_checkpoint(path, model):
    """把 `.TG` checkpoint 载入给定结构的模型（tg_load_model）。"""
    return T.tg_load_model(path, model=model)
