# -*- coding: utf-8 -*-
"""R218: torch.load-compatible file-like objects + mmap=True zero-copy arrays."""
import io
import os

import numpy as np

import tgai_go.train as T


def test_tg_save_load_filelike_bytesio():
    buf = io.BytesIO()
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    T.tg_save(buf, {"a": arr, "s": "hi", "step": 3})
    buf.seek(0)
    o = T.tg_load(buf)
    assert o["s"] == "hi" and o["step"] == 3
    np.testing.assert_array_equal(o["a"], arr)


def test_tg_save_load_real_file_object(tmp_path):
    p = str(tmp_path / "x.tg")
    arr = np.linspace(0, 1, 5, dtype=np.float32)
    with open(p, "wb") as f:
        T.tg_save(f, {"w": arr})
    with open(p, "rb") as f:
        o = T.tg_load(f)
    np.testing.assert_array_equal(o["w"], arr)
    # file-like also written via the generic path (path still valid)
    assert T.tg_inspect(p)["is_tg_archive"]


def test_tg_load_mmap_true_returns_views(tmp_path):
    p = str(tmp_path / "m.tg")
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    b = np.ones(5, dtype=np.float32)
    T.tg_save(p, {"a": a, "b": a, "nested": {"c": b}})
    o = T.tg_load(p, mmap=True)
    np.testing.assert_array_equal(o["a"], a)
    np.testing.assert_array_equal(o["nested"]["c"], b)
    assert o["a"] is o["b"]                    # shared ref still preserved
    assert o["a"].flags.writeable is False     # mmap view -> read-only
    assert o["nested"]["c"].flags.writeable is False
    # default load copies -> writable, same values
    o2 = T.tg_load(p)
    assert o2["a"].flags.writeable is True
    np.testing.assert_array_equal(o2["a"], a)
    # scalar / str values still fine
    p2 = str(tmp_path / "m2.tg")
    T.tg_save(p2, {"s": "x", "n": 7, "f": 1.5, "l": [1, 2], "t": (1,)})
    o3 = T.tg_load(p2, mmap=True)
    assert o3["s"] == "x" and o3["n"] == 7 and o3["l"] == [1, 2] and o3["t"] == (1,)
