# -*- coding: utf-8 -*-
"""R214: tg_load(map_location='cuda') — arrays come back as ORV CUDA tensors."""
import numpy as np
import pytest

import tgai_go.train as T


def _cuda_ok():
    try:
        T._cuda()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _cuda_ok(), reason="no CUDA runtime on this host")
def test_tg_load_map_location_cuda(tmp_path):
    p = str(tmp_path / "obj.tg")
    T.tg_save(p, {"a": np.arange(6, dtype=np.float32).reshape(2, 3),
                  "step": 3,
                  "nested": {"b": np.ones(2, np.float32)}})
    o = T.tg_load(p, map_location="cuda")
    assert isinstance(o["a"], T.Tensor) and o["a"].device == "cuda"
    np.testing.assert_array_equal(o["a"].to_numpy(),
                                  np.arange(6, dtype=np.float32).reshape(2, 3))
    assert isinstance(o["nested"]["b"], T.Tensor) and o["nested"]["b"].device == "cuda"
    assert o["step"] == 3
    # default still numpy on cpu
    o2 = T.tg_load(p)
    assert isinstance(o2["a"], np.ndarray)


def test_tg_load_map_location_rejects_unknown(tmp_path):
    p = str(tmp_path / "o.tg")
    T.tg_save(p, {"a": np.arange(3, dtype=np.float32)})
    try:
        T.tg_load(p, map_location="meta")
        raise AssertionError("expected NotImplementedError")
    except NotImplementedError:
        pass
