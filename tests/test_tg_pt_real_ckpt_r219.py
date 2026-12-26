# -*- coding: utf-8 -*-
"""R219: real V2.7 `.pt` checkpoint roundtrip (.pt → .TG → .pt byte-value equal) +
map_location callable + torch 0-d tensor shape across tg_pt."""
import os

import numpy as np
import pytest

import tgai_go.train as T
from tgai_go.train import tg_pt

REAL_PT = r"D:\tgai_nlp\checkpoints\TGAI MINI\last_step.pt"


def _eq(a, b, path=""):
    """Recursive compare: torch.Tensor vs numpy ndarray (value+shape)."""
    import torch
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        assert tuple(a.shape) == tuple(b.shape), (path, a.shape, b.shape)
        assert a.dtype == b.dtype, (path, a.dtype, b.dtype)
        assert torch.equal(a, b), path
        return
    if isinstance(a, torch.Tensor) and isinstance(b, np.ndarray):
        arr = a.detach().cpu().numpy()
        assert tuple(arr.shape) == tuple(b.shape), (path, arr.shape, b.shape)
        assert np.array_equal(arr, b), path
        return
    if isinstance(a, dict):
        assert list(a) == list(b), path
        for k in a:
            _eq(a[k], b[k], path + "/" + str(k))
        return
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _eq(x, y, path + "/%d" % i)
        return
    assert a == b or (isinstance(a, float) and isinstance(b, float)
                      and abs(a - b) < 1e-12), (path, a, b)


@pytest.mark.skipif(not os.path.exists(REAL_PT), reason="real V2.7 .pt not present")
def test_real_v27_checkpoint_pt_tg_pt_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    ref = torch.load(REAL_PT, map_location="cpu", weights_only=True)
    tgp = str(tmp_path / "ck.tg")
    tg_pt.pt_to_tg(REAL_PT, tgp, weights_only=True)
    obj = T.tg_load(tgp)
    _eq(ref, obj)

    pt2 = str(tmp_path / "back.pt")
    tg_pt.tg_to_pt(tgp, pt2)
    ref2 = torch.load(pt2, map_location="cpu", weights_only=True)
    _eq(ref, ref2)


def test_tg_pt_preserves_zero_dim_tensor_shape(tmp_path):
    torch = pytest.importorskip("torch")
    sd = {"step": torch.tensor(3.0), "w": torch.arange(4, dtype=torch.float32),
          "b": np.zeros((2, 2), np.float32)}
    np_obj = tg_pt.to_numpy_tree(sd)
    assert np_obj["step"].shape == ()
    back = tg_pt.to_torch_tree(np_obj)
    assert tuple(back["step"].shape) == ()          # 0-d shape kept (was (1,) before R219)
    assert float(back["step"]) == 3.0


def test_map_location_callable(tmp_path):
    p = str(tmp_path / "c.tg")
    T.tg_save(p, {"a": np.arange(4, dtype=np.float32), "n": 2})
    seen = []

    def ml(arr, loc):
        seen.append((tuple(arr.shape), loc))
        return None

    o = T.tg_load(p, map_location=ml)
    np.testing.assert_array_equal(o["a"], np.arange(4, dtype=np.float32))
    assert seen == [((4,), "cpu")]

    # callable may map to a new array
    o2 = T.tg_load(p, map_location=lambda arr, loc: arr.astype(np.float64))
    assert o2["a"].dtype == np.float64
    assert o2["n"] == 2
