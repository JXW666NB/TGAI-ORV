# -*- coding: utf-8 -*-
"""R61 / M4: ProcessGroup protocol + threaded reference collective algebra tests."""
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
    assert not any(t.is_alive() for t in ths), "ProcessGroup 测试线程死锁"
    if errs:
        raise errs[0][1]
    return out


def test_process_group_validation_and_abstract():
    g = T.ProcessGroup(0, 1)
    with pytest.raises(NotImplementedError):
        g.all_reduce(np.zeros(2, np.float32))
    with pytest.raises(ValueError):
        T.ProcessGroup(1, 1)
    with pytest.raises(ValueError):
        T.ProcessGroup(0, 0)
    with pytest.raises(ValueError):
        T.ThreadedProcessGroup(0, 2, T.ThreadedProcessGroup.new_state(3))
    s1 = T.ThreadedProcessGroup.new_state(1)
    g1 = T.ThreadedProcessGroup(0, 1, s1)
    assert g1.all_gather(np.ones(2, np.float32))[0].tolist() == [1.0, 1.0]
    assert g1.broadcast(np.ones(2, np.float32), src=0).tolist() == [1.0, 1.0]
    with pytest.raises(ValueError):
        g1.broadcast(np.ones(2, np.float32), src=1)


def test_all_reduce_sum_and_mean_two_ranks():
    for op in ("sum", "mean"):
        def fn(g, r):
            x = np.full((2, 3), float(r + 1), np.float32)
            return g.all_reduce(x, op=op)
        out = _run(2, fn)
        ref = np.sum([np.full((2, 3), float(r + 1), np.float32) for r in range(2)], axis=0)
        if op == "mean":
            ref = ref / 2
        for o in out:
            np.testing.assert_allclose(o, ref, rtol=0, atol=1e-6)


def test_all_gather_and_broadcast():
    def fn(g, r):
        x = np.arange(6, dtype=np.float64).reshape(2, 3) + 10.0 * r
        gathered = g.all_gather(x)
        return [gathered, g.broadcast(x, src=1)]
    out = _run(3, fn)
    for r in range(3):
        gs, bc = out[r]
        assert len(gs) == 3
        for i in range(3):
            np.testing.assert_array_equal(gs[i], np.arange(6, dtype=np.float64).reshape(2, 3) + 10.0 * i)
        np.testing.assert_array_equal(bc, np.arange(6, dtype=np.float64).reshape(2, 3) + 10.0)


def test_reduce_scatter_two_ranks_and_mean():
    W, chunk, cols = 2, 2, 3
    def fn(g, r):
        x = np.full((W * chunk, cols), float(r + 1), np.float32)
        return g.reduce_scatter(x, op="sum")
    out = _run(W, fn)
    for r in range(W):
        np.testing.assert_allclose(out[r], np.full((chunk, cols), 3.0, np.float32), atol=1e-6)

    def fn2(g, r):
        x = np.stack([np.full((2, cols), float(r + 1), np.float32)] * 2, axis=0)
        return g.reduce_scatter(x, op="mean")
    out2 = _run(W, fn2)
    for r in range(W):
        np.testing.assert_allclose(out2[r], np.full((1, 2, cols), 1.5, np.float32), atol=1e-6)


def test_reduce_scatter_validation_and_barrier():
    def fn(g, r):
        g.barrier()
        try:
            g.reduce_scatter(np.zeros((3, 2), np.float32))
            return "no-error"
        except ValueError:
            return "ValueError"
    out = _run(2, fn)
    assert out == ["ValueError", "ValueError"]

    def fn_badop(g, r):
        return g.all_reduce(np.zeros(2, np.float32), op="prod")
    with pytest.raises(ValueError, match="sum.*mean"):
        _run(2, fn_badop)

    def fn_int_mean(g, r):
        return g.all_reduce(np.ones(2, np.int32), op="mean")
    with pytest.raises(ValueError, match="浮点"):
        _run(2, fn_int_mean)
