# -*- coding: utf-8 -*-
"""R52 / M1: `.TG` dual-mode general object serialization tests (CPU, no CUDA)."""
from collections import OrderedDict
import os

import numpy as np
import pytest

from tgai_go import tg4
from tgai_go.train import tg_save, tg_load, tg_inspect


def test_state_dict_safe_roundtrip_and_inspect(tmp_path):
    sd = OrderedDict()
    sd["w"] = np.arange(12, dtype=np.float32).reshape(3, 4)
    sd["noncontig"] = np.arange(12, dtype=np.float32).reshape(4, 3).T
    sd["half"] = np.array([1.5, -2.25], dtype=np.float16)
    sd["i64"] = np.array([1, -5, 2**40], dtype=np.int64)
    sd["bool"] = np.array([True, False, True])
    sd["empty"] = np.zeros((0, 5), dtype=np.float32)
    sd["scalar"] = np.array(3.25, dtype=np.float32)
    p = str(tmp_path / "state.tg")
    tg_save(p, sd, metadata={"run": "unit"})

    inf = tg_inspect(p)
    assert inf["container"] == "TG4" and inf["is_tg_archive"]
    assert inf["mode"] == "safe" and not inf["requires_objects"]
    assert inf["has_obj"] and not inf["has_pickle"]
    assert inf["metadata"] == {"run": "unit"}
    assert inf["n_tensors"] == 0

    out = tg_load(p)  # defaults: weights_only=True, allow_objects=False
    assert isinstance(out, OrderedDict) and list(out) == list(sd)
    for k in sd:
        assert out[k].dtype == sd[k].dtype, k
        assert out[k].shape == sd[k].shape, k
        np.testing.assert_array_equal(out[k], sd[k])
    # no pickle section can ever be executed in this file
    assert not tg_inspect(p)["has_pickle"]


def test_primitive_nested_object_safe(tmp_path):
    obj = {"a": [1, 2.5, None, True, "x", b"\x00\xff"],
           ("tuple", 1): ("nested", [np.array([1, 2], np.int32)])}
    p = str(tmp_path / "obj.tg")
    tg_save(p, obj)
    out = tg_load(p)
    assert out["a"][0] == 1 and out["a"][2] is None and out["a"][4] == "x"
    assert out["a"][5] == b"\x00\xff"
    assert out[("tuple", 1)][0] == "nested"
    np.testing.assert_array_equal(out[("tuple", 1)][1][0], np.array([1, 2], np.int32))
    assert tg_inspect(p)["mode"] == "safe"


class _Node:
    def __init__(self, name):
        self.name = name
        self.next = None
        self.shared = None


def test_arbitrary_object_auto_pickle_and_cycle(tmp_path):
    a, b = _Node("a"), _Node("b")
    a.next, b.next = b, a              # cycle
    a.shared = b.shared = [1, 2, 3]     # shared reference
    p = str(tmp_path / "pkl.tg")
    tg_save(p, {"root": a})
    inf = tg_inspect(p)
    assert inf["mode"] == "pickle" and inf["requires_objects"] and inf["has_pickle"]

    with pytest.raises(TypeError, match="allow_objects=True"):
        tg_load(p)                      # default safe load must refuse before unpickling
    out = tg_load(p, allow_objects=True)["root"]
    assert out.name == "a" and out.next.next is out
    assert out.shared is out.next.shared and out.shared == [1, 2, 3]


_POISON_FILE = None


def _poison_marker(path):
    with open(path, "w", encoding="utf-8") as f:
        f.write("EXECUTED")
    return "poisoned"


class _Poison:
    def __reduce__(self):
        return (_poison_marker, (_POISON_FILE,))


def test_pickle_never_loaded_in_safe_mode(tmp_path, monkeypatch):
    global _POISON_FILE
    marker = str(tmp_path / "poison.executed")
    _POISON_FILE = marker
    p = str(tmp_path / "poison.tg")
    tg_save(p, _Poison(), allow_objects=True)
    assert not os.path.exists(marker)   # save called __reduce__ but not the callable
    with pytest.raises(TypeError, match="allow_objects=True"):
        tg_load(p)
    assert not os.path.exists(marker), "safe tg_load must not execute pickled callable"
    assert tg_load(p, allow_objects=True) == "poisoned"
    assert os.path.exists(marker)


def test_allow_objects_false_refuses_unsafe(tmp_path):
    class X:
        pass
    with pytest.raises(TypeError):
        tg_save(str(tmp_path / "x.tg"), X(), allow_objects=False)


def test_plain_tg4_model_is_not_archive(tmp_path):
    cfg = dict(n_layers=1, d_model=8, n_heads=1, head_dim=8, d_ff=16, vocab=32,
               max_seq=16, n_kv_heads=1, n_experts=1, n_activated=1, arch=0,
               weight_dtype=tg4.DT_FP32)
    p = str(tmp_path / "model.tg")
    tg4.write_tg4(p, {"w": np.ones((8, 8), np.float32)}, cfg, tok=b"")
    inf = tg_inspect(p)
    assert inf["container"] == "TG4" and not inf["is_tg_archive"]
    with pytest.raises(ValueError, match="普通 TGModel"):
        tg_load(p)
    # and it still reads as a normal TG4 model
    with tg4.TG4(p) as r:
        np.testing.assert_array_equal(r.get("w"), np.ones((8, 8), np.float32))


def test_missing_or_truncated_file_errors(tmp_path):
    p = str(tmp_path / "missing.tg")
    with pytest.raises(Exception):
        tg_load(p)
    q = str(tmp_path / "state.tg")
    tg_save(q, {"x": np.arange(4, dtype=np.float32)})
    with open(q, "rb") as f:
        data = f.read()
    t = str(tmp_path / "truncated.tg")
    with open(t, "wb") as f:
        f.write(data[:17])
    with pytest.raises(Exception):
        tg_load(t)
