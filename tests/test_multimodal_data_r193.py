# -*- coding: utf-8 -*-
"""R193: multimodal (image-text) collate + TinyVLM text-loss plumbing."""
import numpy as np

import tgai_go.train as T
from tgai_go.train.multimodal import TinyVLM
from tgai_go.train.multimodal_data import collate_image_text, vlm_text_loss


def _sample(n_img, Tlen, seed=0):
    rng = np.random.default_rng(seed)
    return {"images": [rng.normal(size=(3, 8, 8)).astype(np.float32) for _ in range(n_img)],
            "ids": list(range(1, Tlen + 1)),
            "labels": list(range(1, Tlen + 1))}


def test_collate_shapes_masks_and_padding():
    s = [_sample(1, 3, 0), _sample(2, 5, 1)]
    b = collate_image_text(s, pad_id=0, ignore_index=-100)
    assert b["images"].shape == (2, 2, 3, 8, 8)
    assert b["image_mask"].tolist() == [[True, False], [True, True]]
    assert b["ids"].shape == (2, 5)
    assert b["ids"][0].tolist() == [1, 2, 3, 0, 0]
    assert b["labels"][0].tolist() == [1, 2, 3, -100, -100]
    assert b["attention_mask"].tolist() == [[True, True, True, False, False],
                                            [True, True, True, True, True]]
    # 图像 padding 为 0
    assert np.all(b["images"][0, 1] == 0)


def test_collate_auto_nothing_and_single_image_shape():
    img = np.zeros((3, 8, 8), np.float32)
    b = collate_image_text([{"images": img, "ids": [1, 2]}])
    assert b["images"].shape == (1, 1, 3, 8, 8)
    assert b["image_mask"].all()


def test_vlm_text_loss_and_backward():
    rng = np.random.default_rng(2)
    s = [{"images": [rng.normal(size=(3, 8, 8)).astype(np.float32)],
          "ids": [1, 2, 3, 4],
          "labels": [2, 3, 4, -100]},
         {"images": [rng.normal(size=(3, 8, 8)).astype(np.float32),
                     rng.normal(size=(3, 8, 8)).astype(np.float32)],
          "ids": [5, 6, 7, 8, 9],
          "labels": [6, 7, 8, 9, 10]}]
    b = collate_image_text(s, pad_id=0, ignore_index=-100)
    vlm = TinyVLM(vocab_size=50, d_lm=24, img_size=8, patch_size=4,
                  d_vision=32, depth=1, n_heads=4, depth_fusion=1)
    loss = vlm_text_loss(vlm, b)
    lv = float(np.asarray(loss.to_numpy()).reshape(-1)[0])
    assert np.isfinite(lv) and lv > 0
    loss.backward()
    assert any(p.grad is not None and float(np.abs(np.asarray(p.grad)).max()) > 0
               for p in vlm.parameters())
