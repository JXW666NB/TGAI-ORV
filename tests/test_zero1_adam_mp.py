# -*- coding: utf-8 -*-
"""R71 / M4: ZeRO-1 Adam same-math over a real 2-process CPU MultiProcessGroup."""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402


def test_zero1_adam_multiprocess_same_math():
    res = T.run_multiprocess_zero1_selftest(2, timeout=90)
    assert len(res) == 2 and all(r.get("ok") for r in res), res
    rng = np.random.default_rng(78)
    shapes = [(5,), (2, 3)]
    params = [rng.normal(0, .5, s).astype(np.float32) for s in shapes]
    base = [rng.normal(0, .5, s).astype(np.float32) for s in shapes]
    gs = [[base[i] + rng.normal(0, .1, s).astype(np.float32) for i, s in enumerate(shapes)]
          for _ in range(2)]
    pflat = np.concatenate([p.reshape(-1) for p in params])
    gmean = np.mean([np.concatenate([g.reshape(-1) for g in gr]) for gr in gs], axis=0)
    lr, b1, b2, eps = 0.01, 0.9, 0.999, 1e-8
    m = (1 - b1) * gmean
    v = (1 - b2) * gmean * gmean
    new = pflat - lr * (m / (1 - b1)) / (np.sqrt(v / (1 - b2)) + eps)
    ref = [new[0:5].reshape(5,), new[5:11].reshape(2, 3)]
    for r in res:
        for a, b in zip(r["params"], ref):
            np.testing.assert_allclose(np.asarray(a), b, rtol=1e-6, atol=1e-6)
        assert r["step"] == 1 and r["chunk"] == 6 and r["total"] == 11
    m_cat = np.concatenate([np.asarray(r["m"]) for r in res])[:11]
    v_cat = np.concatenate([np.asarray(r["v"]) for r in res])[:11]
    np.testing.assert_allclose(m_cat, m, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(v_cat, v, rtol=1e-6, atol=1e-6)
    assert all(len(r["m"]) == 6 for r in res)
