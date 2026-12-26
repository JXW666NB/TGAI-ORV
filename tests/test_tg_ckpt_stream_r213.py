# -*- coding: utf-8 -*-
"""R213: streaming (memory-bounded) .TG checkpoint pack/unpack."""
import json
import os

import numpy as np

import tgai_go.train as T


def _mk_ckpt(root):
    os.makedirs(os.path.join(root, "params"), exist_ok=True)
    os.makedirs(os.path.join(root, "opt"), exist_ok=True)
    np.save(os.path.join(root, "params", "000000_emb.npy"),
            np.arange(24, dtype=np.float32).reshape(2, 3, 4))
    np.save(os.path.join(root, "params", "000001_w.npy"),
            np.linspace(-1, 1, 10, dtype=np.float16))
    np.save(os.path.join(root, "opt", "000000_t.npy"),
            np.array([7, 8, 9], dtype=np.int64))
    with open(os.path.join(root, "opt", "t.txt"), "wb") as f:
        f.write(b"7\n")
    with open(os.path.join(root, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"step": 7, "kind": "ckpt"}, f)
    with open(os.path.join(root, "train_state.json"), "w", encoding="utf-8") as f:
        json.dump({"step": 7, "data": {"offset": 192}, "f": 0.5}, f)


def test_stream_pack_roundtrip_and_compat(tmp_path):
    ck = str(tmp_path / "step_000007")
    _mk_ckpt(ck)
    tgp = str(tmp_path / "s.tg")
    T.tg_pack_checkpoint_stream(tgp, ck)
    insp = T.tg_inspect(tgp)
    assert insp["is_tg_archive"] and insp["mode"] == "safe"
    assert insp["metadata"].get("streamed") is True

    out = str(tmp_path / "restored")
    sm = T.tg_unpack_checkpoint_stream(tgp, out)
    assert sm["n_arrays"] == 3 and sm["n_json"] == 2 and sm["n_blobs"] == 1

    for rel in ("params/000000_emb.npy", "params/000001_w.npy", "opt/000000_t.npy"):
        a = np.load(os.path.join(ck, rel))
        b = np.load(os.path.join(out, rel))
        np.testing.assert_array_equal(a, b)
        assert a.dtype == b.dtype
    with open(os.path.join(out, "meta.json"), encoding="utf-8") as f:
        assert json.load(f) == {"step": 7, "kind": "ckpt"}
    with open(os.path.join(out, "train_state.json"), encoding="utf-8") as f:
        d = json.load(f)
        assert d["data"] == {"offset": 192} and d["f"] == 0.5
    with open(os.path.join(out, "opt", "t.txt")) as f:
        assert f.read() == "7\n"

    # same manifest layout -> the normal (in-memory) reader also works
    obj = T.tg_load_checkpoint(tgp)
    np.testing.assert_array_equal(obj["arrays"]["params/000000_emb.npy"],
                                  np.arange(24, dtype=np.float32).reshape(2, 3, 4))
    assert obj["json"]["meta.json"]["step"] == 7
    assert obj["blobs"]["opt/t.txt"] == b"7\n"


def test_nonsnap_stream_equivalence(tmp_path):
    ck = str(tmp_path / "step_000003")
    _mk_ckpt(ck)
    a = str(tmp_path / "a.tg")
    b = str(tmp_path / "b.tg")
    T.tg_pack_checkpoint(a, ck)
    T.tg_pack_checkpoint_stream(b, ck)
    oa = T.tg_load_checkpoint(a)
    ob = T.tg_load_checkpoint(b)
    assert set(oa["arrays"]) == set(ob["arrays"])
    for k in oa["arrays"]:
        np.testing.assert_array_equal(oa["arrays"][k], ob["arrays"][k])
    assert oa["json"] == ob["json"] and oa["blobs"] == ob["blobs"]
