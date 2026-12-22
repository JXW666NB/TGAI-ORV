# -*- coding: utf-8 -*-
"""R98 / M4: ZeRO-1 wired to ORV autograd.

- world=1: zero1_adam_step_tensors must equal manual Adam (same formula).
- world=2 (real CPU processes, MultiProcessGroup): each rank trains on its own
  data shard via ORV autograd; reduce_scatter(mean) → sharded Adam → all_gather.
  Compared against a single-process full-batch Adam run: loss/params must match.
"""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402
from tgai_go.train import zero1 as Z  # noqa: E402
from tgai_go.train.process_group import ThreadedProcessGroup  # noqa: E402


def _manual_adam_step(p0, g, lr=0.01, b1=0.9, b2=0.999, eps=1e-8, t=1):
    m = (1 - b1) * g
    v = (1 - b2) * g * g
    mhat = m / np.float32(1.0 - b1 ** t)
    vhat = v / np.float32(1.0 - b2 ** t)
    return p0 - np.float32(lr) * mhat / (np.sqrt(vhat) + np.float32(eps))


def test_zero1_tensors_world1_matches_manual_adam():
    init = Z._toy_init_params()
    shards, full = Z._toy_data(1, 1)
    x, y = full[0]
    params = [T.tensor(w.copy(), requires_grad=True) for w in init]
    loss = Z._toy_loss(params, x, y)
    loss.backward()
    grads = [np.asarray(p.grad, np.float32).copy() for p in params]

    gp = ThreadedProcessGroup(0, 1, ThreadedProcessGroup.new_state(1))
    st = T.zero1_adam_step_tensors(params, gp, 0.01)

    ref = [_manual_adam_step(p0, g) for p0, g in zip(init, grads)]
    for p, r in zip(params, ref):
        np.testing.assert_allclose(np.asarray(p.data), r, rtol=1e-6, atol=1e-7)
    assert st["step"] == 1 and st["chunk"] == 199 and st["total"] == 199
    assert len(st["m"]) == 199 and len(st["v"]) == 199
    # state is the full-parameter Adam state when world == 1
    assert np.allclose(st["m"], np.concatenate([((1 - 0.9) * g).reshape(-1) for g in grads]),
                       rtol=1e-6, atol=1e-8)


def test_zero1_autograd_train_multiprocess_same_math():
    r = T.run_multiprocess_zero1_train_selftest(2, 3, 0.01, timeout=150)
    # 199 params over 2 ranks -> chunk 100 with 1 padded slot; state is sharded
    assert r["total"] == 199 and r["chunk"] == 100
    assert r["m_sizes"] == [100, 100] and r["v_sizes"] == [100, 100]
    assert r["n_params"] == 4
    # really 2 distinct OS processes (not a single-process simulation)
    pids = [x["pid"] for x in r["rank_results"]]
    assert len(set(pids)) == 2 and all(p != os.getpid() for p in pids)
    # mean of per-rank shard losses == full-batch loss
    np.testing.assert_allclose(r["losses_mean"], r["baseline"]["losses"], rtol=1e-5, atol=1e-7)
    assert r["loss_rel"] < 1e-6
    assert r["max_param_rel"] < 1e-5
    # each rank's Adam state shard is different (真分片，不是各自算全量)
    m0 = np.asarray(r["rank_results"][0]["m"])
    m1 = np.asarray(r["rank_results"][1]["m"])
    assert not np.array_equal(m0, m1)
    assert all(x["step"] == 3 for x in r["rank_results"])
    # both ranks end with the replicated (all_gathered) params
    p0 = np.concatenate([np.asarray(a, np.float32).reshape(-1)
                         for a in r["rank_results"][0]["params"]])
    p1 = np.concatenate([np.asarray(a, np.float32).reshape(-1)
                         for a in r["rank_results"][1]["params"]])
    np.testing.assert_array_equal(p0, p1)


def test_fsdp_autograd_train_multiprocess_same_math():
    r = T.run_multiprocess_fsdp_train_selftest(2, 3, 0.01, timeout=150)
    assert r["total"] == 199 and r["chunk"] == 100
    assert r["m_sizes"] == [100, 100] and r["v_sizes"] == [100, 100]
    pids = [x["pid"] for x in r["rank_results"]]
    assert len(set(pids)) == 2 and all(p != os.getpid() for p in pids)
    np.testing.assert_allclose(r["losses_mean"], r["baseline"]["losses"], rtol=1e-5, atol=1e-7)
    assert r["loss_rel"] < 1e-6
    assert r["max_param_rel"] < 1e-5
    m0 = np.asarray(r["rank_results"][0]["m"])
    m1 = np.asarray(r["rank_results"][1]["m"])
    assert not np.array_equal(m0, m1)
    assert all(x["step"] == 3 for x in r["rank_results"])
    # shards are exactly the rank's slice of the (padded) reconstructed full params
    rr = r["rank_results"]
    p0 = np.concatenate([np.asarray(a, np.float32).reshape(-1) for a in rr[0]["params"]])
    p1 = np.concatenate([np.asarray(a, np.float32).reshape(-1) for a in rr[1]["params"]])
    np.testing.assert_array_equal(p0, p1)
    sh0 = np.asarray(rr[0]["shard"], np.float32)
    sh1 = np.asarray(rr[1]["shard"], np.float32)
    assert sh0.size == 100 and sh1.size == 100
    np.testing.assert_array_equal(sh0, p0[:100])
    np.testing.assert_array_equal(sh1[:99], p0[100:])
    assert sh1[99] == 0.0           # padded slot of world=2 shard stays zero
