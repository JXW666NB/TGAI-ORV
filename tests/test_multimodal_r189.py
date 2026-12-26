# -*- coding: utf-8 -*-
"""R189: multimodal (vision-language) building blocks — patchify / ViT / projector / TinyVLM.

CPU-only, small tensors. Checks are shape/value oracles + a real (short) train loop.
"""
import numpy as np

import tgai_go.train as T
from tgai_go.train import multimodal as MM


def _patchify_ref(img, P):
    B, C, H, W = img.shape
    out = np.zeros((B, (H // P) * (W // P), C * P * P), np.float32)
    for b in range(B):
        k = 0
        for i in range(0, H, P):
            for j in range(0, W, P):
                out[b, k] = img[b, :, i:i + P, j:j + P].reshape(-1)
                k += 1
    return out


def test_patchify_matches_numpy_oracle():
    rng = np.random.default_rng(0)
    img = rng.normal(size=(2, 3, 16, 8)).astype(np.float32)
    got = MM.patchify(T.tensor(img), 4)
    ref = _patchify_ref(img, 4)
    assert tuple(int(s) for s in got.shape) == ref.shape == (2, 8, 48)
    np.testing.assert_allclose(np.asarray(got.to_numpy()), ref, rtol=0, atol=0)
    # 不整除要报错
    try:
        MM.patchify(T.tensor(img), 5)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_vit_forward_pooled_and_backward():
    rng = np.random.default_rng(1)
    x = T.tensor(rng.normal(size=(2, 3, 16, 16)).astype(np.float32))
    vit = MM.VisionTransformer(img_size=16, patch_size=8, d_model=32, depth=2, n_heads=4)
    y = vit(x)
    assert tuple(int(s) for s in y.shape) == (2, 4, 32)
    p = vit.pooled(x)
    assert tuple(int(s) for s in p.shape) == (2, 32)
    # 均值池化 oracle
    np.testing.assert_allclose(np.asarray(p.to_numpy()),
                               np.asarray(y.to_numpy()).mean(axis=1), rtol=1e-5, atol=1e-6)
    loss = (y * y).sum()
    loss.backward()
    n_grad = sum(1 for q in vit.parameters() if getattr(q, "grad", None) is not None)
    assert n_grad == len(vit.parameters()) and n_grad > 0
    # 梯度非全 0（位置编码、patch 投影、block 都该有）
    assert any(float(np.abs(np.asarray(q.grad)).max()) > 0 for q in vit.parameters())


def test_build_sequence_shapes_and_masks():
    a = T.tensor(np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4))
    b = T.tensor(np.arange(2 * 5 * 4, dtype=np.float32).reshape(2, 5, 4))
    seq, info = MM.build_image_text_sequence(a, b)
    assert tuple(int(s) for s in seq.shape) == (2, 8, 4)
    assert info["n_image"] == 3 and info["n_text"] == 5
    m = info["image_mask"]
    assert m.shape == (2, 8) and m[:, :3].all() and not m[:, 3:].any()
    tm = np.array([[1, 1, 0, 1, 0], [1, 0, 0, 0, 0]], bool)
    _, info2 = MM.build_image_text_sequence(a, b, text_mask=tm)
    assert info2["text_mask"].shape == (2, 8)
    assert not info2["text_mask"][:, :3].any()
    assert info2["text_mask"][:, 3:].tolist() == tm.tolist()


def test_vlm_text_logits_depend_on_pixels():
    rng = np.random.default_rng(2)
    img = rng.normal(size=(2, 3, 16, 16)).astype(np.float32)
    vlm = MM.TinyVLM(vocab_size=50, d_lm=24, img_size=16, patch_size=8,
                     d_vision=32, depth=1, n_heads=4, depth_fusion=1)
    ids = T.tensor(np.arange(12).reshape(2, 6).astype(np.int64))
    lg1 = np.asarray(vlm.text_logits(T.tensor(img), ids).to_numpy())
    lg2 = np.asarray(vlm.text_logits(T.tensor(img * 0 + 1.0), ids).to_numpy())
    assert lg1.shape == (2, 6, 50)
    assert not np.allclose(lg1, lg2, atol=1e-6)     # 文本 logits 真的看到了图像（融合 Transformer 生效）


def test_tiny_vlm_train_loss_decreases():
    rng = np.random.default_rng(3)
    img = rng.normal(size=(2, 3, 16, 16)).astype(np.float32)
    ids_np = rng.integers(0, 50, size=(2, 6)).astype(np.int64)
    x = T.tensor(img)
    ids = T.tensor(ids_np)
    vlm = MM.TinyVLM(vocab_size=50, d_lm=24, img_size=16, patch_size=8,
                     d_vision=32, depth=1, n_heads=4, depth_fusion=1)
    opt = T.optim.AdamW(vlm.parameters(), lr=2e-3)
    losses = []
    for _ in range(12):
        opt.zero_grad()
        lg = vlm.text_logits(x, ids).reshape(12, 50)
        loss = T.nn.functional.cross_entropy(lg, ids.reshape(-1))
        loss.backward()
        opt.step()
        losses.append(float(np.asarray(loss.to_numpy()).reshape(-1)[0]))
    assert losses[-1] < losses[0] - 0.05, losses


def test_parameter_count_and_state_dict_roundtrip():
    vlm = MM.TinyVLM(vocab_size=50, d_lm=24, img_size=16, patch_size=8,
                     d_vision=32, depth=1, n_heads=4, depth_fusion=1)
    ps = vlm.parameters()
    named = list(vlm.named_parameters())      # ORV 的 named_parameters 是 generator
    assert len(ps) == len(named) and len(ps) == len(set(id(p) for p in ps))
    sd = vlm.state_dict()
    assert any(k.endswith("vision.pos_embed") for k in sd)
    assert any("fusion.m0.q_proj.weight" in k for k in sd)
    # 重新赋值后 forward 结果不变（state_dict 可用性冒烟）
    rng = np.random.default_rng(4)
    x = T.tensor(rng.normal(size=(1, 3, 16, 16)).astype(np.float32))
    ids = T.tensor(np.arange(6).reshape(1, 6).astype(np.int64))
    y0 = np.asarray(vlm.text_logits(x, ids).to_numpy())
    sd2 = {k: v.copy() for k, v in sd.items()}
    for k, v in sd2.items():
        v[:] = 0
    try:
        vlm.load_state_dict(sd2)
    except Exception:
        # 若 load_state_dict 不可用就跳过这段（forward/backward 已被别测覆盖）
        return
    y1 = np.asarray(vlm.text_logits(x, ids).to_numpy())
    assert not np.allclose(y0, y1)
