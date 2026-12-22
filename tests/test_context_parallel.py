# -*- coding: utf-8 -*-
"""R101 / M4: context-parallel (ring attention) blockwise online-softmax reference."""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402


def test_ring_kv_order_covers_all_blocks():
    for w in (1, 2, 3, 4, 8):
        for r in range(w):
            order = T.ring_kv_order(r, w)
            assert sorted(order) == list(range(w))
            assert order[0] == r
    assert T.ring_kv_order(0, 4) == [0, 3, 2, 1]


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("causal", [False, True])
def test_ring_attention_same_math(world, causal):
    r = T.ring_attention_same_math_selftest(world=world, seq=16, dim=8,
                                           causal=causal, seed=0)
    assert r["out_rel"] < 1e-5
    assert r["dq_rel"] < 1e-5
    assert r["dk_rel"] < 1e-5
    assert r["dv_rel"] < 1e-5


def test_ring_causal_is_block_causal():
    rng = np.random.default_rng(1)
    S, D, W = 8, 4, 2
    qn = rng.normal(0, .3, (S, D)).astype(np.float32)
    kn = rng.normal(0, .3, (S, D)).astype(np.float32)
    vn = rng.normal(0, .3, (S, D)).astype(np.float32)

    q = T.tensor(qn.copy()); k = T.tensor(kn.copy()); v = T.tensor(vn.copy())
    out1 = np.asarray(T.ring_blockwise_attention(q, k, v, W, causal=True).to_numpy())

    # change only the future half of v: earlier query block must be unchanged (causal)
    vn2 = vn.copy(); vn2[S // 2:] += 5.0
    out2 = np.asarray(T.ring_blockwise_attention(
        T.tensor(qn.copy()), T.tensor(kn.copy()), T.tensor(vn2.copy()), W, causal=True).to_numpy())
    np.testing.assert_array_equal(out1[:S // 2], out2[:S // 2])
    assert not np.allclose(out1[S // 2:], out2[S // 2:])

    # non-causal: the same change affects the earlier block too
    out3 = np.asarray(T.ring_blockwise_attention(q, k, T.tensor(vn2.copy()), W, causal=False).to_numpy())
    out4 = np.asarray(T.ring_blockwise_attention(q, k, v, W, causal=False).to_numpy())
    assert not np.allclose(out3[:S // 2], out4[:S // 2])
