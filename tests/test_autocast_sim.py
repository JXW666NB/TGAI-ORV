# -*- coding: utf-8 -*-
"""R87 / M3: CPU autocast execution simulator — dtype/numerics vs torch.autocast('cpu')."""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402

torch = pytest.importorskip("torch")


def _rel(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    return float(np.abs(a - b).max()) / max(1e-9, float(np.abs(b).max()))


@pytest.mark.parametrize("dt,torch_dt,tol", [("fp16", torch.float16, 5e-3), ("bf16", torch.bfloat16, 2e-2)])
def test_autocast_matmul_matches_torch_cpu(dt, torch_dt, tol):
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, (5, 3)).astype(np.float32)
    b = rng.normal(0, 1, (3, 4)).astype(np.float32)
    o = T.autocast_matmul(a, b, dtype=dt)
    with torch.autocast("cpu", dtype=torch_dt):
        y = torch.from_numpy(a.copy()) @ torch.from_numpy(b.copy())
    yf = y.float().numpy()
    assert o.shape == yf.shape and o.dtype == np.float32
    rel = _rel(o, yf)
    assert rel <= tol, (dt, rel)
    # fp32 (no autocast) is exactly the fp32 matmul
    o32 = T.autocast_matmul(a, b, dtype="fp32")
    np.testing.assert_allclose(o32, a @ b, rtol=1e-6, atol=1e-6)


def test_autocast_softmax_is_fp32_policy():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 2, (4, 5)).astype(np.float32)
    s = T.autocast_softmax(a)
    ts = torch.softmax(torch.from_numpy(a.copy()), dim=-1)
    assert s.dtype == np.float32
    assert _rel(s, ts.numpy()) <= 1e-6
    # in fp16 autocast scope, softmax output dtype is still fp32 under our policy
    with T.autocast_policy(dtype="fp16"):
        assert T.autocast_dtype_for("softmax") == "fp32"
        assert T.autocast_dtype_for("matmul") == "fp16"
        s2 = T.autocast_softmax(a)
        assert s2.dtype == np.float32
        m2 = T.autocast_matmul(a, a.T)
        assert m2.dtype == np.float32  # master output stays fp32, like fp32-accumulate ORV


def test_autocast_layernorm_row_matches_torch():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, (3, 6)).astype(np.float32)
    w = rng.normal(1, .1, (6,)).astype(np.float32)
    b = rng.normal(0, .1, (6,)).astype(np.float32)
    o = T.autocast_layernorm_row(x, w, b, eps=1e-5)
    t = torch.nn.functional.layer_norm(torch.from_numpy(x), (6,),
                                       torch.from_numpy(w), torch.from_numpy(b), eps=1e-5)
    assert _rel(o, t.numpy()) <= 1e-5


def test_autocast_cast_rounding():
    a = np.array([1.0001, -0.3333, 3.14159], np.float32)
    h = T.autocast_cast(a, dtype="fp16")
    np.testing.assert_allclose(h, a.astype(np.float16).astype(np.float32), rtol=0, atol=0)
    b = T.autocast_cast(a, dtype="bf16")
    np.testing.assert_allclose(b, torch.from_numpy(a.copy()).bfloat16().float().numpy(), rtol=0, atol=0)
    f = T.autocast_cast(a, dtype="fp32")
    np.testing.assert_array_equal(f, a)
