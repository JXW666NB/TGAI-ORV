# -*- coding: utf-8 -*-
"""R52: TG4 section table is the extension point for TG general-object storage.

These tests only verify the container extension plumbing (no object unpickling):
writers accept optional sections, readers expose raw bytes, old files still read.
The general-object codec is specified in docs/TG_DUAL_MODE_GENERAL_OBJECT_20261222.md.
"""
import numpy as np
import pytest

from tgai_go import tg4


CFG = dict(
    n_layers=1, d_model=8, n_heads=1, head_dim=8, d_ff=16, vocab=32,
    max_seq=16, n_kv_heads=1, n_experts=1, n_activated=1, arch=0,
    weight_dtype=tg4.DT_FP32,
)


def _check(path, tensors, extras):
    with tg4.TG4(path) as r:
        assert sorted(r.names()) == sorted(tensors)
        for k, v in tensors.items():
            np.testing.assert_array_equal(r.get(k), v)
        for typ, data in extras:
            assert r.has_section(typ)
            assert r.raw_section(typ) == data
        assert not r.has_section(4242)
        assert r.raw_section(4242) is None


def test_write_tg4_extra_sections(tmp_path):
    tensors = {"a": np.arange(12, dtype=np.float32).reshape(3, 4),
               "b": np.array([1.5, -2.0], dtype=np.float32)}
    extras = [(tg4.SEC_OBJ, b'{"kind":"state_dict"}'),
              (tg4.SEC_PICKLE, b"\x80\x04not-actually-unpickled")]
    p = str(tmp_path / "x.tg")
    tg4.write_tg4(p, tensors, CFG, arc={"x": 1}, extra_sections=extras)
    _check(p, tensors, extras)
    # JSON helper still reads legacy/normal sections; optional raw sections untouched
    with tg4.TG4(p) as r:
        assert r.json_section(tg4.SEC_ARC) == {"x": 1}


def test_write_tg4_stream_extra_sections(tmp_path):
    tensors = {"a": np.arange(6, dtype=np.float32).reshape(2, 3)}
    extras = [(tg4.SEC_OBJ, b"safe-obj"), (tg4.SEC_PICKLE, b"pickle-bytes")]
    p = str(tmp_path / "s.tg")
    tg4.write_tg4_stream(p, iter([("a", tensors["a"])]), CFG,
                         arc={"k": "v"}, train={"step": 3}, extra_sections=extras)
    _check(p, tensors, extras)
    with tg4.TG4(p) as r:
        assert r.json_section(tg4.SEC_TRAIN) == {"step": 3}


def test_extra_sections_reject_base_and_duplicate(tmp_path):
    p = str(tmp_path / "bad.tg")
    tensors = {"a": np.zeros(2, np.float32)}
    with pytest.raises(ValueError, match="基础 section"):
        tg4.write_tg4(p, tensors, CFG, extra_sections=[(tg4.SEC_NAM, b"x")])
    with pytest.raises(ValueError, match="重复"):
        tg4.write_tg4(p, tensors, CFG,
                      extra_sections=[(tg4.SEC_OBJ, b"1"), (tg4.SEC_OBJ, b"2")])
    with pytest.raises(ValueError, match="基础 section"):
        tg4.write_tg4_stream(p, iter([("a", tensors["a"])]), CFG,
                             extra_sections=[(tg4.SEC_WGT, b"x")])


def test_old_tg4_without_extra_still_reads(tmp_path):
    """Backward compatibility: files written without extra_sections are unchanged in parsing."""
    p = str(tmp_path / "old.tg")
    tensors = {"w": np.ones((4, 4), np.float32)}
    tg4.write_tg4(p, tensors, CFG, tok=b"")
    with tg4.TG4(p) as r:
        assert r.names() == ["w"]
        np.testing.assert_array_equal(r.get("w"), tensors["w"])
        assert not r.has_section(tg4.SEC_OBJ)
        assert not r.has_section(tg4.SEC_PICKLE)


def test_write_tg4_opt_section(tmp_path):
    """SEC_OPT: optimizer-state JSON section (design doc §2 id 6) via opt= on both writers."""
    tensors = {"w": np.arange(4, dtype=np.float32)}
    opt = {"kind": "optimizer", "class": "Muon", "state_keys": ["m", "v"], "step": 3}
    p = str(tmp_path / "w.tg")
    tg4.write_tg4(p, tensors, CFG, train={"step": 3}, opt=opt)
    with tg4.TG4(p) as r:
        assert r.json_section(tg4.SEC_OPT) == opt
        assert r.json_section(tg4.SEC_TRAIN) == {"step": 3}
        np.testing.assert_array_equal(r.get("w"), tensors["w"])
    p = str(tmp_path / "s.tg")
    tg4.write_tg4_stream(p, iter([("w", tensors["w"])]), CFG,
                         train={"step": 3}, opt=opt)
    with tg4.TG4(p) as r:
        assert r.json_section(tg4.SEC_OPT) == opt
        np.testing.assert_array_equal(r.get("w"), tensors["w"])
