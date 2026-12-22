# -*- coding: utf-8 -*-
"""R62 / M4: Tensor-parallel column/row linear same-math tests on ThreadedProcessGroup."""
import os
import sys
import threading

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402


def _run(world, fn, timeout=10.0):
    state = T.ThreadedProcessGroup.new_state(world)
    groups = [T.ThreadedProcessGroup(r, world, state) for r in range(world)]
    out = [None] * world
    errs = []

    def worker(r):
        try:
            out[r] = fn(groups[r], r)
        except BaseException as exc:                 # noqa: BLE001
            errs.append((r, exc))

    ths = [threading.Thread(target=worker, args=(r,), daemon=True) for r in range(world)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(timeout)
    assert not any(t.is_alive() for t in ths), "TP 测试线程死锁"
    if errs:
        raise errs[0][1]
    return out


@pytest.mark.parametrize("world", [1, 2, 4])
def test_column_parallel_forward_backward(world):
    rng = np.random.default_rng(0)
    N, I, O = 3, 6, 8
    x = rng.normal(0, 1, (N, I)).astype(np.float32)
    W = rng.normal(0, 1, (O, I)).astype(np.float32)
    b = rng.normal(0, 1, O).astype(np.float32)
    g = rng.normal(0, 1, (N, O)).astype(np.float32)

    def fwd(gp, r):
        return T.column_parallel_linear(x, W, b, gp)
    ys = _run(world, fwd)
    full = np.concatenate(ys, axis=-1)
    np.testing.assert_allclose(full, x @ W.T + b, rtol=1e-5, atol=1e-5)

    def bwd(gp, r):
        c = O // world
        return T.column_parallel_backward(x, W, g[:, r * c:(r + 1) * c], gp)
    out = _run(world, bwd)
    gx_all = out[0][0]
    np.testing.assert_allclose(gx_all, g @ W, rtol=1e-5, atol=1e-5)
    gw = np.concatenate([o[1] for o in out], axis=0)
    gb = np.concatenate([o[2] for o in out], axis=0)
    np.testing.assert_allclose(gw, g.T @ x, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(gb, g.sum(axis=0), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("world", [1, 2, 4])
def test_row_parallel_forward_backward(world):
    rng = np.random.default_rng(1)
    N, I, O = 3, 8, 6
    x = rng.normal(0, 1, (N, I)).astype(np.float32)
    W = rng.normal(0, 1, (O, I)).astype(np.float32)
    b = rng.normal(0, 1, O).astype(np.float32)
    g = rng.normal(0, 1, (N, O)).astype(np.float32)

    def fwd(gp, r):
        c = I // world
        return T.row_parallel_linear(x[:, r * c:(r + 1) * c], W[:, r * c:(r + 1) * c], b, gp)
    ys = _run(world, fwd)
    for y in ys:
        np.testing.assert_allclose(y, x @ W.T + b, rtol=1e-5, atol=1e-5)

    def bwd(gp, r):
        c = I // world
        return T.row_parallel_backward(x[:, r * c:(r + 1) * c], W[:, r * c:(r + 1) * c], g, gp)
    out = _run(world, bwd)
    gx = np.concatenate([o[0] for o in out], axis=-1)
    np.testing.assert_allclose(gx, g @ W, rtol=1e-5, atol=1e-5)
    gw = np.concatenate([o[1] for o in out], axis=1)
    np.testing.assert_allclose(gw, g.T @ x, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out[0][2], g.sum(axis=0), rtol=1e-5, atol=1e-5)
    if world > 1:
        assert out[1][2] is None


def test_parallel_linear_validation():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, (2, 4)).astype(np.float32)
    W = rng.normal(0, 1, (5, 4)).astype(np.float32)
    with pytest.raises(ValueError, match="整除"):
        _run(3, lambda gp, r: T.column_parallel_linear(x, W, None, gp))
    with pytest.raises(ValueError, match="最后一维"):
        _run(2, lambda gp, r: T.row_parallel_linear(x[:, :2], W[:, :3], None, gp))
