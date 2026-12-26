# -*- coding: utf-8 -*-
"""R212: --ckpt-single-tg plumbing — resolve_resume accepts a single .TG ckpt; rotate cleans the .tg."""
import json
import os

import numpy as np

import tgai_go.train as T
from tgai_go.train import ckpt
from tgai_go.train import v3_pretrain as VP


def _mk_ckpt(d, step):
    os.makedirs(os.path.join(d, "params"), exist_ok=True)
    os.makedirs(os.path.join(d, "opt"), exist_ok=True)
    np.save(os.path.join(d, "params", "000000_w.npy"), np.arange(4, dtype=np.float32))
    np.save(os.path.join(d, "opt", "000000_m.npy"), np.zeros(4, np.float32))
    with open(os.path.join(d, "train_state.json"), "w", encoding="utf-8") as f:
        json.dump({"schema": 1, "step": step, "data": {"offset": 1}}, f)
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"step": step, "kind": "ckpt"}, f)


def test_resolve_resume_accepts_single_tg_checkpoint(tmp_path):
    ck = str(tmp_path / "step_000009")
    _mk_ckpt(ck, 9)
    tgp = str(tmp_path / "step_000009.tg")
    T.tg_pack_checkpoint(tgp, ck, metadata={"step": 9, "kind": "v3_ckpt"})
    d = VP.resolve_resume(tgp)
    with open(os.path.join(d, "train_state.json"), encoding="utf-8") as f:
        assert json.load(f)["step"] == 9
    np.testing.assert_array_equal(np.load(os.path.join(d, "params", "000000_w.npy")),
                                  np.arange(4, dtype=np.float32))


def test_rotate_removes_sibling_single_tg(tmp_path):
    root = str(tmp_path)
    for step in (1, 2):
        d = ckpt.checkpoint_dir(root, step)
        _mk_ckpt(d, step)
        T.tg_pack_checkpoint(d + ".tg", d)
    rm = ckpt.rotate(root, keep=1)
    assert len(rm) == 1
    assert not os.path.exists(rm[0])
    assert not os.path.exists(rm[0] + ".tg")
    assert os.path.exists(os.path.join(root, "step_000002", "meta.json"))
    assert os.path.exists(os.path.join(root, "step_000002.tg"))
