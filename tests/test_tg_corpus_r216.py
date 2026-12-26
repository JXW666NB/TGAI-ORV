# -*- coding: utf-8 -*-
"""R216: .TG corpus caches — tokenized window cache (V2.7-style) + V3 shard container."""
import os

import numpy as np

import tgai_go.train as T
from tgai_go.train import v3_pretrain as VP


def test_tg_save_corpus_roundtrip_views(tmp_path):
    rng = np.random.default_rng(0)
    inp = rng.integers(0, 50, size=(5, 8)).astype(np.int16)
    tgt = inp.copy()
    msk = (rng.random((5, 8)) > 0.5).astype(np.float16)
    seg = np.zeros((5, 8), np.int32)
    p = str(tmp_path / "corpus.tg")
    T.tg_save_corpus(p, inp, tgt, masks=msk, seg_id=seg, vocab=50,
                     meta={"seed": 7, "note": "tiny"})
    insp = T.tg_inspect(p)
    assert insp["is_tg_archive"] and insp["mode"] == "safe"
    assert insp["metadata"]["format"] == "orv_corpus/1"
    assert insp["metadata"]["count"] == 5

    c = T.tg_load_corpus(p)
    assert len(c) == 5 and c.seq_len == 8 and c.meta["vocab"] == 50
    assert c.meta["seed"] == 7
    np.testing.assert_array_equal(c.inputs, inp)
    np.testing.assert_array_equal(c.targets, tgt)
    np.testing.assert_array_equal(c.masks, msk)
    np.testing.assert_array_equal(c.seg_id, seg)
    x, y, m = c[2]
    np.testing.assert_array_equal(x, inp[2])
    np.testing.assert_array_equal(m, msk[2])
    c.close()


def test_tg_corpus_no_masks_and_generic_tg_load(tmp_path):
    inp = np.arange(12, dtype=np.int32).reshape(3, 4)
    p = str(tmp_path / "c2.tg")
    T.tg_save_corpus(p, inp, inp.copy())
    c = T.tg_load_corpus(p)
    assert c.masks is None and c.seg_id is None
    x, y, m = c[1]
    np.testing.assert_array_equal(x, inp[1])
    assert m is None
    c.close()
    # generic tg_load also decodes it as a plain dict (safe)
    d = T.tg_load(p)
    assert d["format"] == "orv_corpus/1"
    np.testing.assert_array_equal(d["arrays"]["inputs"], inp)


def test_tg_shard_npz_equals_original_in_PackedCorpus(tmp_path):
    rng = np.random.default_rng(1)
    ids = rng.integers(0, 40, size=(6, 16)).astype(np.int16)
    npz = str(tmp_path / "s0.npz")
    np.savez(npz, input_ids=ids)
    tgp = str(tmp_path / "s0.tg")
    T.tg_pack_shard(tgp, npz)

    si = VP.probe_shard(tgp, seq=8)
    assert si.fmt == "tg" and si.n_rows == 6 and si.width == 16 and si.n_windows == 12
    a = VP.PackedCorpus([npz], seq=8, seed=3)
    b = VP.PackedCorpus([tgp], seq=8, seed=3)
    assert a.total_windows == b.total_windows == 12
    for _ in range(5):
        xa, ya, sa = a.take(2)
        xb, yb, sb = b.take(2)
        np.testing.assert_array_equal(xa, xb)
        np.testing.assert_array_equal(ya, yb)
        np.testing.assert_array_equal(sa, sb)


def test_tg_shard_bin_stream_and_dir_glob(tmp_path):
    toks = np.arange(64, dtype=np.uint16)
    binp = str(tmp_path / "stream.bin")
    toks.tofile(binp)
    tgp = str(tmp_path / "stream.tg")
    T.tg_pack_shard(tgp, binp, bin_dtype="uint16")
    si = VP.probe_shard(tgp, seq=8)
    assert si.fmt == "tg" and si.n_rows is None and si.n_tokens == 64 and si.n_windows == 8
    c = VP.PackedCorpus([tgp], seq=8, seed=0)
    k = int(c.window_order(0, 0)[0])
    x, y, s = c.take(1)
    np.testing.assert_array_equal(x[0], toks[k * 8:(k + 1) * 8].astype(np.int64))
    # directory scan picks up .tg
    got = VP.expand_data_paths([str(tmp_path)])
    assert tgp in got
