# -*- coding: utf-8 -*-
"""R227: 多模态可训练闭环 — padding-mask 正确性 + npz 图文数据集 + 训练循环 + .TG checkpoint。

CPU-only small tensors; V100 CUDA 路径见 test_multimodal_cuda_r227.py。
"""
import numpy as np
import pytest

import tgai_go.train as T
from tgai_go.train import multimodal as MM
from tgai_go.train.multimodal import TinyVLM
from tgai_go.train.multimodal_data import collate_image_text, vlm_text_loss
from tgai_go.train.multimodal_train import (
    ImageTextDataset, iter_batches, load_vlm_checkpoint, move_module,
    save_image_text_shard, save_vlm_checkpoint, train_vlm,
)

VOCAB, D_LM, IMG, PATCH, D_VIS, HEADS = 50, 24, 8, 4, 32, 4


def _new_vlm():
    return TinyVLM(vocab_size=VOCAB, d_lm=D_LM, img_size=IMG, patch_size=PATCH,
                   d_vision=D_VIS, depth=1, n_heads=HEADS, depth_fusion=1)


def _grads_np(model):
    out = {}
    for n, p in model.named_parameters():
        g = p.grad
        if g is None:
            out[n] = None
        else:
            out[n] = np.asarray(g.to_numpy() if hasattr(g, "to_numpy") else g, np.float32)
    return out


def _make_padded_batch(seed=7):
    rng = np.random.default_rng(seed)
    s = [
        {"images": [rng.normal(size=(3, IMG, IMG)).astype(np.float32)],
         "ids": [1, 2, 3], "labels": [2, 3, 4]},
        {"images": [rng.normal(size=(3, IMG, IMG)).astype(np.float32),
                    rng.normal(size=(3, IMG, IMG)).astype(np.float32)],
         "ids": [5, 6, 7, 8, 9], "labels": [6, 7, 8, 9, 10]},
    ]
    return s, collate_image_text(s, pad_id=0, ignore_index=-100)


def test_masked_padded_batch_equals_unpadded_per_sample():
    np.random.seed(0)
    samples, batch = _make_padded_batch()
    vlm = _new_vlm()
    imgs = T.tensor(batch["images"])
    logits = vlm.text_logits(imgs, batch["ids"], image_mask=batch["image_mask"],
                             attention_mask=batch["attention_mask"]).to_numpy()
    assert logits.shape == (2, 5, VOCAB)
    # 每个样本单独（无 padding）跑 → 与 padded batch 的有效文本位置一致
    for i, s in enumerate(samples):
        n_img = len(s["images"])
        L = len(s["ids"])
        xi = T.tensor(batch["images"][i:i + 1, :n_img])
        idi = batch["ids"][i:i + 1, :L]
        ref = vlm.text_logits(xi, idi, image_mask=np.ones((1, n_img), bool),
                              attention_mask=np.ones((1, L), bool)).to_numpy()
        np.testing.assert_allclose(logits[i, :L], ref[0], rtol=1e-5, atol=1e-5)
    # 不用 mask 时 padding 会污染有效位置 → 证明这个测试真的在测 mask
    nomask = vlm.text_logits(imgs, batch["ids"]).to_numpy()
    assert not np.allclose(logits[0, :3], nomask[0, :3], atol=1e-4)


def test_masked_loss_and_grads_equal_unpadded_sum():
    np.random.seed(0)
    samples, batch = _make_padded_batch()
    vlm1 = _new_vlm()
    sd = {k: v.copy() for k, v in vlm1.state_dict().items()}
    loss = vlm_text_loss(vlm1, batch, ignore_index=-100)
    loss.backward()
    g1 = _grads_np(vlm1)

    vlm2 = _new_vlm()
    vlm2.load_state_dict(sd)
    total_valid = sum(len(s["ids"]) for s in samples)
    total = None
    for i, s in enumerate(samples):
        n_img, L = len(s["images"]), len(s["ids"])
        xi = T.tensor(batch["images"][i:i + 1, :n_img])
        idi = batch["ids"][i:i + 1, :L]
        # collate 的 labels 在有效位置与 samples[i]["labels"] 一致（无 ignore）
        b = {"images": batch["images"][i:i + 1, :n_img],
             "ids": idi,
             "labels": batch["labels"][i:i + 1, :L],
             "image_mask": np.ones((1, n_img), bool),
             "attention_mask": np.ones((1, L), bool)}
        li = vlm_text_loss(vlm2, b, ignore_index=-100) * (float(L) / float(total_valid))
        total = li if total is None else total + li
    total.backward()
    g2 = _grads_np(vlm2)
    rel = abs(float(loss.to_numpy()) - float(total.to_numpy())) / max(1e-9, abs(float(total.to_numpy())))
    assert rel < 1e-5, rel
    for n in g1:
        a, b = g1[n], g2[n]
        if a is None or b is None:
            assert a is None and b is None, n
            continue
        # 逐参数 grad：大梯度看相对误差，近零梯度（bias 的 1e-9 量级）看绝对误差
        assert np.allclose(a, b, rtol=2e-4, atol=1e-5), (
            n, float(np.abs(a - b).max()), float(np.abs(b).max()))


def test_vitblock_key_mask_hides_padding_keys_and_fully_masked_row_finite():
    rng = np.random.default_rng(1)
    blk = MM.ViTBlock(16, 2)
    x = rng.normal(size=(1, 4, 16)).astype(np.float32)
    km = np.array([[True, True, False, True]])
    am = T.tensor(MM._additive_key_mask(km, 2))
    xa = x.copy(); xb = x.copy()
    xa[0, 2] = 0.0; xb[0, 2] = 50.0          # 改被 mask 掉的 key token
    ya = blk(T.tensor(xa), attn_mask=am).to_numpy()
    yb = blk(T.tensor(xb), attn_mask=am).to_numpy()
    np.testing.assert_allclose(ya[0, [0, 1, 3]], yb[0, [0, 1, 3]], rtol=1e-6, atol=1e-6)
    assert np.abs(ya[0, 2] - yb[0, 2]).max() > 1e-4    # 它自己的 query 变了，行 2 应该变
    # 整行被 mask → 不能 NaN
    am_all = T.tensor(MM._additive_key_mask(np.zeros((1, 4), bool), 2))
    y_all = blk(T.tensor(x), attn_mask=am_all).to_numpy()
    assert np.isfinite(y_all).all()


def test_dataset_shard_roundtrip_and_iter_batches(tmp_path):
    rng = np.random.default_rng(2)
    images = rng.normal(size=(3, 3, IMG, IMG)).astype(np.float32)
    ids = [[1, 2, 3], [4, 5, 6, 7, 8], [9, 10]]
    labels = [[2, 3, 4], [5, 6, 7, 8, 10], [10, 0]]
    p = save_image_text_shard(str(tmp_path / "s.npz"), images, ids, labels)
    ds = ImageTextDataset(p)
    assert len(ds) == 3
    assert ds[1]["images"].shape == (3, IMG, IMG)
    assert ds[1]["ids"].tolist() == [4, 5, 6, 7, 8]
    assert ds[1]["labels"].tolist() == [5, 6, 7, 8, 10]
    batches = list(iter_batches(ds, batch_size=2, shuffle=False))
    assert len(batches) == 2
    b0 = batches[0]
    assert b0["images"].shape == (2, 1, 3, IMG, IMG)
    assert b0["image_mask"].tolist() == [[True], [True]]
    assert b0["ids"].shape == (2, 5)
    assert b0["ids"][0].tolist() == [1, 2, 3, 0, 0]
    assert b0["labels"][0].tolist() == [2, 3, 4, -100, -100]
    assert b0["attention_mask"].tolist() == [[True, True, True, False, False],
                                             [True, True, True, True, True]]
    # 不给 labels → labels == ids
    p2 = save_image_text_shard(str(tmp_path / "s2.npz"), images[:1], [[7, 8]])
    ds2 = ImageTextDataset([p2])
    assert ds2[0]["labels"].tolist() == [7, 8]
    # 兼容 fixed-width ids [N,T] 布局
    np.savez(str(tmp_path / "fixed.npz"), images=images[:2],
             ids=np.array([[1, 2], [3, 4]], np.int64))
    ds3 = ImageTextDataset(str(tmp_path / "fixed.npz"))
    assert ds3[0]["ids"].tolist() == [1, 2]
    assert ds3[0]["labels"].tolist() == [1, 2]


def test_train_vlm_loss_decreases_and_checkpoint_roundtrip(tmp_path):
    np.random.seed(3)
    rng = np.random.default_rng(11)
    N = 8
    images = rng.normal(size=(N, 3, IMG, IMG)).astype(np.float32)
    ids_list = [[i % 7 + 1, (i * 3) % 17 + 1, 7 % VOCAB, 2, 9 % VOCAB] for i in range(N)]
    labels_list = [[(v + 1) % VOCAB for v in row] for row in ids_list]
    p = save_image_text_shard(str(tmp_path / "train.npz"), images, ids_list, labels_list)
    ds = ImageTextDataset(p)
    vlm = _new_vlm()
    res = train_vlm(vlm, ds, steps=20, batch_size=4, shuffle=True, seed=0,
                    lr=3e-3, device="cpu")
    losses = res["losses"]
    assert len(losses) == 20 and all(np.isfinite(losses))
    assert losses[-1] < losses[0] * 0.8, (losses[0], losses[-1])

    ck = str(tmp_path / "vlm.tg")
    save_vlm_checkpoint(ck, vlm, config={"vocab_size": VOCAB, "d_lm": D_LM,
                                         "img_size": IMG, "patch_size": PATCH})
    vlm2 = _new_vlm()
    load_vlm_checkpoint(ck, vlm2)
    b = next(iter_batches(ds, batch_size=2, shuffle=False))
    l1 = float(vlm_text_loss(vlm, b).to_numpy())
    l2 = float(vlm_text_loss(vlm2, b).to_numpy())
    assert abs(l1 - l2) < 1e-5
    # state_dict 键对齐（vision / fusion 都在）
    sd = vlm.state_dict()
    assert any(k.startswith("vision.") for k in sd)
    assert any(k.startswith("fusion.") for k in sd)


def test_train_vlm_accepts_fixed_batch_list():
    np.random.seed(4)
    rng = np.random.default_rng(5)
    vlm = _new_vlm()
    imgs = rng.normal(size=(2, 3, IMG, IMG)).astype(np.float32)
    ids = np.array([[1, 2, 3, 4], [5, 6, 7, 1]], np.int64)
    batch = collate_image_text([
        {"images": [imgs[0]], "ids": [1, 2, 3, 4], "labels": [2, 3, 4, 1]},
        {"images": [imgs[1]], "ids": [5, 6, 7, 1], "labels": [6, 7, 1, 5]},
    ], pad_id=0, ignore_index=-100)
    res = train_vlm(vlm, [batch], steps=5, lr=2e-3, device="cpu", grad_clip=1.0)
    assert res["steps"] == 5 and all(np.isfinite(res["losses"]))
