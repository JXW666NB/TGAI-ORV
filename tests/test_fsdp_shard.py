# -*- coding: utf-8 -*-
"""R72 / M4: FSDP/ZeRO-3-style flat param sharding same-math (ThreadedProcessGroup)."""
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
    assert not any(t.is_alive() for t in ths), "FSDP 测试线程死锁"
    return out


def _flat(arrs):
    return np.concatenate([a.reshape(-1) for a in arrs])


def _split(flat, shapes):
    out = []; off = 0
    for s in shapes:
        n = int(np.prod(s)); out.append(flat[off:off + n].reshape(s).copy()); off += n
    return out


@pytest.mark.parametrize("world", [1, 2, 3])
def test_fsdp_param_sharding_two_steps_same_math(world):
    rng = np.random.default_rng(0)
    shapes = [(5,), (2, 3)]
    params = [rng.normal(0, .5, s).astype(np.float32) for s in shapes]
    g1 = [rng.normal(0, .5, s).astype(np.float32) for s in shapes]
    g2 = [rng.normal(0, .5, s).astype(np.float32) for s in shapes]
    gs1 = [[g + rng.normal(0, .1, g.shape).astype(np.float32) for g in g1] for r in range(world)]
    gs2 = [[g + rng.normal(0, .1, g.shape).astype(np.float32) for g in g2] for r in range(world)]
    pflat = _flat(params)
    chunk = (pflat.size + world - 1) // world
    shards = [T.flat_param_shard(params, r, world) for r in range(world)]
    assert all(s.size == chunk for s in shards)
    gathered = np.concatenate([s for s in shards])[:pflat.size]
    np.testing.assert_array_equal(gathered, pflat)
    lr, b1, b2, eps = 0.01, 0.9, 0.999, 1e-8

    def step1(gp, r):
        ns, st = T.fsdp_adam_step(shards[r], shapes, gs1[r], lr, gp)
        full = np.concatenate(gp.all_gather(ns))[:pflat.size]
        return full, ns, st

    out1 = _run(world, step1)
    gm1 = _flat([np.mean([gs1[r][i] for r in range(world)], axis=0) for i in range(len(shapes))])
    m1 = (1 - b1) * gm1; v1 = (1 - b2) * gm1 * gm1
    p1 = pflat - lr * (m1 / (1 - b1)) / (np.sqrt(v1 / (1 - b2)) + eps)
    for r in range(world):
        np.testing.assert_allclose(out1[r][0], p1, rtol=1e-6, atol=1e-6)
        assert out1[r][1].size == chunk
        assert out1[r][2]["step"] == 1 and out1[r][2]["chunk"] == chunk
    np.testing.assert_allclose(np.concatenate([o[2]["m"] for o in out1])[:pflat.size],
                               m1, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.concatenate([o[2]["v"] for o in out1])[:pflat.size],
                               v1, rtol=1e-6, atol=1e-6)

    def step2(gp, r):
        ns, st = T.fsdp_adam_step(out1[r][1], shapes, gs2[r], lr, gp, state=out1[r][2])
        full = np.concatenate(gp.all_gather(ns))[:pflat.size]
        return full, ns, st

    out2 = _run(world, step2)
    gm2 = _flat([np.mean([gs2[r][i] for r in range(world)], axis=0) for i in range(len(shapes))])
    m2 = b1 * m1 + (1 - b1) * gm2
    v2 = b2 * v1 + (1 - b2) * gm2 * gm2
    p2 = p1 - lr * (m2 / (1 - b1 ** 2)) / (np.sqrt(v2 / (1 - b2 ** 2)) + eps)
    for r in range(world):
        np.testing.assert_allclose(out2[r][0], p2, rtol=2e-6, atol=2e-6)
        assert out2[r][2]["step"] == 2


def test_fsdp_shard_validation():
    g = T.ThreadedProcessGroup(0, 1, T.ThreadedProcessGroup.new_state(1))
    p = [np.zeros((2, 2), np.float32)]
    sh = T.flat_param_shard(p, 0, 1)
    with pytest.raises(ValueError, match="param_shard 长度"):
        T.fsdp_adam_step(sh[:3], [(2, 2)], [np.zeros((2, 2), np.float32)], .1, g)
    with pytest.raises(ValueError, match="local_grads 数量"):
        T.fsdp_adam_step(sh, [(2, 2)], [], .1, g)
    with pytest.raises(ValueError, match="形状"):
        T.fsdp_adam_step(sh, [(2, 2)], [np.zeros((4, 1), np.float32)], .1, g)
    with pytest.raises(ValueError, match="step"):
        T.fsdp_adam_step(sh, [(2, 2)], [np.zeros((2, 2), np.float32)], .1, g, step=2)
