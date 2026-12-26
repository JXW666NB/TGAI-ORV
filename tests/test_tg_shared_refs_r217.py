# -*- coding: utf-8 -*-
"""R217: safe OBJ preserves shared references / cycles (torch.save-style identity)
+ torch-style dict map_location."""
import os

import numpy as np

import tgai_go.train as T


def test_shared_ndarray_identity_preserved(tmp_path):
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    p = str(tmp_path / "s.tg")
    T.tg_save(p, {"a": arr, "b": arr, "l": [arr, 1]})
    o = T.tg_load(p)
    assert o["a"] is o["b"]
    assert o["l"][0] is o["a"]
    np.testing.assert_array_equal(o["a"], arr)


def test_shared_containers_and_cycles(tmp_path):
    shared = [1, 2]
    d = {"x": shared, "y": shared}
    d["self"] = d                      # cycle (torch.save/pickle keeps it)
    lst = []
    lst.append(lst)                    # list cycle
    p = str(tmp_path / "c.tg")
    T.tg_save(p, {"d": d, "lst": lst, "t": (1, 2)})
    o = T.tg_load(p)
    assert o["d"]["x"] is o["d"]["y"]
    assert o["d"]["self"] is o["d"]
    assert o["lst"][0] is o["lst"]
    assert o["t"] == (1, 2)


def test_shared_tuple_reference(tmp_path):
    t = (1, 2)
    p = str(tmp_path / "t.tg")
    T.tg_save(p, {"a": t, "b": t})
    o = T.tg_load(p)
    assert o["a"] == o["b"] == (1, 2)


def test_tied_weight_style_roundtrip(tmp_path):
    w = np.random.default_rng(0).normal(size=(4, 4)).astype(np.float32)
    sd = {"embed.weight": w, "head.weight": w}
    p = str(tmp_path / "m.tg")
    T.tg_save(p, sd)
    o = T.tg_load(p)
    assert o["embed.weight"] is o["head.weight"]


def test_map_location_dict_cpu_compat(tmp_path):
    p = str(tmp_path / "m.tg")
    T.tg_save(p, {"a": np.arange(3, dtype=np.float32)})
    o = T.tg_load(p, map_location={"cuda:0": "cpu"})
    np.testing.assert_array_equal(o["a"], np.arange(3, dtype=np.float32))
    o = T.tg_load(p, map_location={})
    np.testing.assert_array_equal(o["a"], np.arange(3, dtype=np.float32))
    try:
        T.tg_load(p, map_location={"cuda:0": "meta"})
        raise AssertionError("expected NotImplementedError")
    except NotImplementedError:
        pass

def test_tg_save_atomic_write(tmp_path, monkeypatch):
    p = str(tmp_path / "a.tg")
    T.tg_save(p, {"v": 1})
    import tgai_go.tg4 as tg4mod
    def boom(path, *a, **k):
        with open(path, "wb") as f:
            f.write(b"garbage")
        raise RuntimeError("boom")
    monkeypatch.setattr(tg4mod, "write_tg4_stream", boom)
    try:
        T.tg_save(p, {"v": 2})
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
    assert not os.path.exists(p + ".tmp")
    assert T.tg_load(p) == {"v": 1}
