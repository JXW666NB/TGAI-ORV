# -*- coding: utf-8 -*-
"""R99 / M4: tensor-parallel linear wired to ORV autograd.

- world=1: column/row parallel tensor wrappers reduce to plain linear (+ grads).
- world=2 (real CPU processes): 2-layer tanh MLP, W1 column-sharded, W2 row-sharded,
  all ranks same data.  Step-1 grads and 2 AdamW steps compared against a
  single-process full MLP (same init/data/optimizer).
"""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402
from tgai_go.train.parallel_linear import (  # noqa: E402
    column_parallel_linear_tensor, row_parallel_linear_tensor)
from tgai_go.train.process_group import ThreadedProcessGroup  # noqa: E402


def test_tp_world1_wrappers_equal_plain_linear():
    gp = ThreadedProcessGroup(0, 1, ThreadedProcessGroup.new_state(1))
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (4, 8)).astype(np.float32)
    W = rng.normal(0, .4, (6, 8)).astype(np.float32)
    b = rng.normal(0, .2, (6,)).astype(np.float32)
    g = rng.normal(0, 1, (4, 6)).astype(np.float32)

    for parallel, plain in (
            (column_parallel_linear_tensor, lambda a, w, bb: a @ w.T + bb),
            (row_parallel_linear_tensor, lambda a, w, bb: a @ w.T + bb)):
        xt = T.tensor(x.copy(), requires_grad=True)
        wt = T.tensor(W.copy(), requires_grad=True)
        bt = T.tensor(b.copy(), requires_grad=True)
        y = parallel(xt, wt, bt, gp)
        (y * T.tensor(g)).sum().backward()

        x2 = T.tensor(x.copy(), requires_grad=True)
        w2 = T.tensor(W.copy(), requires_grad=True)
        b2 = T.tensor(b.copy(), requires_grad=True)
        y2 = plain(x2, w2, b2)
        (y2 * T.tensor(g)).sum().backward()

        np.testing.assert_allclose(y.to_numpy(), y2.to_numpy(), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(xt.grad, x2.grad, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(wt.grad, w2.grad, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(bt.grad, b2.grad, rtol=1e-6, atol=1e-6)


def test_tp_autograd_train_multiprocess_same_math():
    r = T.run_multiprocess_tp_train_selftest(2, 2, 0.01, timeout=150)
    assert r["loss_rel"] < 1e-5
    assert r["max_grad_rel"] < 1e-5
    assert r["max_param_rel"] < 1e-5
    pids = [x["pid"] for x in r["rank_results"]]
    assert len(set(pids)) == 2 and all(p != os.getpid() for p in pids)
    # output is replicated: every rank sees the same loss values
    l0 = r["rank_results"][0]["losses"]
    l1 = r["rank_results"][1]["losses"]
    np.testing.assert_allclose(l0, l1, rtol=0, atol=1e-7)
    np.testing.assert_allclose(r["losses_mean"], r["baseline"]["losses"], rtol=1e-5, atol=1e-6)
    # truly sharded weights: W1 [16,8] -> per rank [8,8]; W2 [4,16] -> per rank [4,8]
    for rank in (0, 1):
        sh = r["rank_results"][rank]["params"]
        assert np.asarray(sh[0]).shape == (8, 8)
        assert np.asarray(sh[1]).shape == (8,)
        assert np.asarray(sh[2]).shape == (4, 8)
        assert np.asarray(sh[3]).shape == (4,)
    # reconstructed gradients equal the full-model gradients
    np.testing.assert_allclose(r["grad0_W1"], r["base_grad0"][0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(r["grad0_W2"], r["base_grad0"][2], rtol=1e-5, atol=1e-6)
    # reconstructed W1 has the full [16,8] shape and matches baseline after 2 steps
    assert r["rec_W1"].shape == (16, 8) and r["rec_W2"].shape == (4, 16)
    np.testing.assert_allclose(r["rec_W1"], r["baseline"]["params"][0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(r["rec_W2"], r["baseline"]["params"][2], rtol=1e-5, atol=1e-6)
