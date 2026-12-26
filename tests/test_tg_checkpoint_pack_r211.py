# -*- coding: utf-8 -*-
"""R211: one-file `.TG` checkpoint pack (V3-style checkpoint directory <-> single TG archive)."""
import json
import os

import numpy as np

import tgai_go.train as T


def _mk_ckpt(root):
    os.makedirs(os.path.join(root, "params"), exist_ok=True)
    os.makedirs(os.path.join(root, "opt"), exist_ok=True)
    np.save(os.path.join(root, "params", "000000_emb.npy"),
            np.arange(12, dtype=np.float32).reshape(3, 4))
    np.save(os.path.join(root, "params", "000001_ln_f.npy"),
            np.array([1.0, 2.0], np.float32))
    np.save(os.path.join(root, "opt", "000000_m.npy"),
            np.array([0.5, -0.5], np.float32))
    with open(os.path.join(root, "opt", "t.txt"), "w") as f:
        f.write("7\n")
    with open(os.path.join(root, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"step": 7, "kind": "ckpt", "tensors": 2}, f)
    with open(os.path.join(root, "train_state.json"), "w", encoding="utf-8") as f:
        json.dump({"step": 7, "data": {"offset": 192}, "optimizer_t": 7}, f)


def test_pack_checkpoint_single_tg_roundtrip(tmp_path):
    ck = str(tmp_path / "step_000007")
    _mk_ckpt(ck)
    tgp = str(tmp_path / "step_000007.tg")
    T.tg_pack_checkpoint(tgp, ck)
    insp = T.tg_inspect(tgp)
    assert insp["is_tg_archive"] and insp["mode"] == "safe" and not insp["requires_objects"]
    assert insp["metadata"].get("format") == "orv_checkpoint_dir/1"
    assert insp["metadata"].get("n_arrays") == 3

    out = str(tmp_path / "restored")
    obj = T.tg_load_checkpoint(tgp, out_dir=out)
    assert obj["format"] == "orv_checkpoint_dir/1"
    assert set(obj["arrays"]) == {
        "params/000000_emb.npy", "params/000001_ln_f.npy", "opt/000000_m.npy"}
    np.testing.assert_array_equal(obj["arrays"]["params/000000_emb.npy"],
                                  np.arange(12, dtype=np.float32).reshape(3, 4))

    # materialized directory is equivalent
    for rel in ("params/000000_emb.npy", "params/000001_ln_f.npy", "opt/000000_m.npy"):
        np.testing.assert_array_equal(np.load(os.path.join(out, rel)),
                                      np.load(os.path.join(ck, rel)))
    with open(os.path.join(out, "meta.json"), encoding="utf-8") as f:
        assert json.load(f) == {"step": 7, "kind": "ckpt", "tensors": 2}
    with open(os.path.join(out, "train_state.json"), encoding="utf-8") as f:
        assert json.load(f)["data"] == {"offset": 192}
    with open(os.path.join(out, "opt", "t.txt")) as f:
        assert f.read() == "7\n"


def test_load_checkpoint_rejects_other_archive(tmp_path):
    p = str(tmp_path / "obj.tg")
    T.tg_save(p, {"a": 1})
    try:
        T.tg_load_checkpoint(p)
        raise AssertionError("expected TGArchiveError")
    except ValueError:
        pass
