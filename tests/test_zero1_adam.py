# -*- coding: utf-8 -*-
"""R70 / M4: ZeRO-1 Adam sharded-state same-math on ThreadedProcessGroup."""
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
    if errs:
        raise errs[0][1]
    assert not any(t.is_alive() for t in ths), "ZeRO1 测试线程死锁"
    return out


def _flat(arrs):
    return np.concatenate([a.reshape(-1) for a in arrs])


def _split(flat, shapes):
    out = []; off = 0
    for s in shapes:
        n = int(np.prod(s)); out.append(flat[off:off + n].reshape(s).copy()); off += n
    return out


@pytest.mark.parametrize("world", [1, 2, 3])
def test_zero1_adam_two_steps_same_math(world):
    rng = np.random.default_rng(0)
    shapes = [(5,), (2, 3)]
    params = [rng.normal(0, .5, s).astype(np.float32) for s in shapes]
    g1 = [rng.normal(0, .5, s).astype(np.float32) for s in shapes]
    g2 = [rng.normal(0, .5, s).astype(np.float32) for s in shapes]
    gs1 = [[g + rng.normal(0, .1, g.shape).astype(np.float32) for g in g1] for r in range(world)]
    gs2 = [[g + rng.normal(0, .1, g.shape).astype(np.float32) for g in g2] for r in range(world)]
    lr, b1, b2, eps = 0.01, 0.9, 0.999, 1e-8

    def step1(gp, r):
        return T.zero1_adam_step(params, gs1[r], lr, gp)

    out1 = _run(world, step1)
    new1 = out1[0][0]
    for r in range(world):
        for a, b in zip(out1[r][0], new1):
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)
    gm1 = _flat([np.mean([gs1[r][i] for r in range(world)], axis=0) for i in range(len(shapes))])
    pflat = _flat(params)
    m1 = (1 - b1) * gm1; v1 = (1 - b2) * gm1 * gm1
    p1 = pflat - lr * (m1 / (1 - b1)) / (np.sqrt(v1 / (1 - b2)) + eps)
    for a, b in zip(new1, _split(p1.astype(np.float32), shapes)):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)
    # optimizer state is sharded: concat rank chunks == full m/v (trim padding)
    m_cat = np.concatenate([s["m"] for s in (o[1] for o in out1)])[:pflat.size]
    v_cat = np.concatenate([s["v"] for s in (o[1] for o in out1)])[:pflat.size]
    np.testing.assert_allclose(m_cat, m1, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(v_cat, v1, rtol=1e-6, atol=1e-6)
    assert all(o[1]["m"].size == (pflat.size + world - 1) // world for o in out1)

    def step2(gp, r):
        return T.zero1_adam_step(new1, gs2[r], lr, gp, state=out1[r][1])

    out2 = _run(world, step2)
    new2 = out2[0][0]
    gm2 = _flat([np.mean([gs2[r][i] for r in range(world)], axis=0) for i in range(len(shapes))])
    m2 = b1 * m1 + (1 - b1) * gm2
    v2 = b2 * v1 + (1 - b2) * gm2 * gm2
    p2 = p1 - lr * (m2 / (1 - b1 ** 2)) / (np.sqrt(v2 / (1 - b2 ** 2)) + eps)
    for a, b in zip(new2, _split(p2.astype(np.float32), shapes)):
        np.testing.assert_allclose(a, b, rtol=2e-6, atol=2e-6)
    assert all(o[1]["step"] == 2 for o in out2)


def test_zero1_validation():
    g = T.ThreadedProcessGroup(0, 1, T.ThreadedProcessGroup.new_state(1))
    p = [np.zeros((2, 2), np.float32)]
    with pytest.raises(ValueError, match="形状不一致"):
        T.zero1_adam_step(p, [np.zeros((3,), np.float32)], .1, g)
    with pytest.raises(ValueError, match="数量不一致"):
        T.zero1_adam_step(p, [], .1, g)
