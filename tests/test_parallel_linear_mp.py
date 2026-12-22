# -*- coding: utf-8 -*-
"""R69 / M4: Tensor-parallel column/row linear same-math over real 2-process CPU group."""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402


def test_tp_column_row_linear_multiprocess_same_math():
    res = T.run_multiprocess_tp_selftest(2, timeout=90)
    assert len(res) == 2 and all(r.get("ok") for r in res), res
    rng = np.random.default_rng(77)
    x = rng.normal(0, .5, (3, 8)).astype(np.float32)
    W = rng.normal(0, .5, (8, 8)).astype(np.float32)
    b = rng.normal(0, .2, (8,)).astype(np.float32)
    g = rng.normal(0, .5, (3, 8)).astype(np.float32)
    y_ref = x @ W.T + b
    for r in res:
        # column-parallel: local shard, but grad_x is already all-reduced on every rank
        np.testing.assert_allclose(r["gx_col"], g @ W, rtol=1e-5, atol=1e-5)
        # row-parallel: full output replicated on every rank
        np.testing.assert_allclose(r["yrow"], y_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.concatenate([r["ycol"] for r in res], axis=1),
                               y_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.concatenate([r["gw_col"] for r in res], axis=0),
                               g.T @ x, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.concatenate([r["gb_col"] for r in res], axis=0),
                               g.sum(axis=0), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.concatenate([r["gx_row"] for r in res], axis=1),
                               g @ W, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.concatenate([r["gw_row"] for r in res], axis=1),
                               g.T @ x, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(res[0]["gb_row"], g.sum(axis=0), rtol=1e-5, atol=1e-5)
    assert res[1]["gb_row"] is None
