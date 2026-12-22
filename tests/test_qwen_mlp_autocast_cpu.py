# -*- coding: utf-8 -*-
"""R90 / M3: Qwen25 CPU host forward with cfg['MLP_AUTOCAST'] (Tensor-level autocast MLP)."""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402
from tgai_go.train import qwen as Q  # noqa: E402


def _rel(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    return float(np.abs(a - b).max()) / max(1e-9, float(np.abs(b).max()))


def _run(cfg, w, ids, ac):
    c = dict(cfg)
    if ac is not None:
        c["MLP_AUTOCAST"] = ac
    m = Q.Qwen25(c, {k: v.copy() for k, v in w.items()})
    for p in m.params():
        p.grad = None
    out = m.forward(ids)
    loss = (out * out).mean()
    loss.backward()
    return out, float(loss.to_numpy()), [None if p.grad is None else np.asarray(p.grad).copy() for p in m.params()]


@pytest.mark.parametrize("ac", ["fp16", "bf16"])
def test_qwen25_cpu_mlp_autocast_matches_fp32_baseline(ac):
    cfg = dict(V=64, D=32, L=2, NH=4, KV=2, FF=64, THETA=1e6, EPS=1e-6, TIE=False)
    w = Q.make_random_weights(cfg, seed=0)
    ids = np.random.default_rng(0).integers(0, cfg["V"], size=(2, 8)).astype(np.int64)
    o0, l0, g0 = _run(cfg, w, ids, None)
    o1, l1, g1 = _run(cfg, w, ids, ac)
    # autocast dtype parsing (fp16/bf16) works via cfg
    assert _rel(l1, l0) <= (2e-4 if ac == "fp16" else 2e-3), (ac, _rel(l1, l0))
    assert _rel(o1.data, o0.data) <= (5e-4 if ac == "fp16" else 5e-3)
    for a, b in zip(g1, g0):
        if a is None or b is None:
            assert a is None and b is None
            continue
        assert _rel(a, b) <= (5e-3 if ac == "fp16" else 5e-2), (ac, _rel(a, b))


def test_qwen25_cpu_mlp_autocast_default_off_and_invalid_value():
    # default (no MLP_AUTOCAST) runs the plain path, same as MLP_AUTOCAST="fp32"
    cfg = dict(V=32, D=16, L=1, NH=2, KV=1, FF=32, THETA=1e6, EPS=1e-6, TIE=False)
    w = Q.make_random_weights(cfg, seed=1)
    ids = np.random.default_rng(1).integers(0, cfg["V"], size=(2, 6)).astype(np.int64)
    o0, _, _ = _run(cfg, w, ids, None)
    o32, _, _ = _run(cfg, w, ids, "fp32")
    np.testing.assert_allclose(o0.data, o32.data, rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError):
        _run(cfg, w, ids, "int8")
