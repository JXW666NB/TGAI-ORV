# -*- coding: utf-8 -*-
"""R227 diagnostic: CUDA TinyVLM train step — fused AdamW vs per-tensor AdamW.

Run on V100 with CUDA_LAUNCH_BLOCKING=1 and PYTHONPATH=<repo>/python.
"""
import tempfile
import numpy as np

import tgai_go.train as T
from tgai_go.train.multimodal import TinyVLM
from tgai_go.train.multimodal_train import (
    ImageTextDataset, save_image_text_shard, train_vlm,
)

VOCAB, D_LM, IMG, PATCH, D_VIS, HEADS = 50, 24, 8, 4, 32, 4


def make_ds(tmp):
    np.random.seed(3)
    rng = np.random.default_rng(11)
    N = 8
    images = rng.normal(size=(N, 3, IMG, IMG)).astype(np.float32)
    ids_list = [[i % 7 + 1, (i * 3) % 17 + 1, 7 % VOCAB, 2, 9 % VOCAB] for i in range(N)]
    labels_list = [[(v + 1) % VOCAB for v in row] for row in ids_list]
    p = save_image_text_shard(tmp + "/train.npz", images, ids_list, labels_list)
    return ImageTextDataset(p)


def new_vlm():
    return TinyVLM(vocab_size=VOCAB, d_lm=D_LM, img_size=IMG, patch_size=PATCH,
                   d_vision=D_VIS, depth=1, n_heads=HEADS, depth_fusion=1)


def main():
    tmp = tempfile.mkdtemp(prefix="r227_probe_")
    ds = make_ds(tmp)
    rt = T._cuda()

    for fused in (False, True):
        np.random.seed(3)
        rt.fused_adamw = fused
        vlm = new_vlm()
        try:
            res = train_vlm(vlm, ds, steps=6, batch_size=4, shuffle=True, seed=0,
                            lr=3e-3, device="cuda", grad_clip=1.0)
            print("fused=%s OK losses=%s" % (fused, [round(v, 4) for v in res["losses"]]), flush=True)
        except Exception as exc:                     # noqa: BLE001
            print("fused=%s FAIL %s: %s" % (fused, type(exc).__name__, str(exc)[:300]), flush=True)
            import traceback
            traceback.print_exc()
            # 粘性错误后上下文可能坏了；这一轮只能退出（下面不再继续跑 GPU）
            return


if __name__ == "__main__":
    main()
