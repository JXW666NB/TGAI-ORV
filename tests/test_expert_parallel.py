# -*- coding: utf-8 -*-
"""R103 / M4: expert-parallel (EP) MoE reference vs torch dense MoE oracle.

EP: experts split across ranks (contiguous blocks); each rank computes its
partial output with ORV autograd (gate top-k + softmax + routed expert MLP +
scatter-add combine); partials are summed (all_reduce) -> dense MoE output.
Backward: dX and dWg all-reduced (replicated inputs), expert grads local.
"""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402


def test_ep_expert_range_partitions_experts():
    assert T.ep_expert_range(0, 2, 4) == [0, 1]
    assert T.ep_expert_range(1, 2, 4) == [2, 3]
    assert T.ep_expert_range(0, 1, 4) == [0, 1, 2, 3]
    assert T.ep_expert_range(3, 4, 4) == [3]
    with pytest.raises(ValueError):
        T.ep_expert_range(0, 3, 4)
    with pytest.raises(ValueError):
        T.ep_expert_range(2, 2, 4)


@pytest.mark.parametrize("world", [1, 2, 4])
@pytest.mark.parametrize("top_k", [1, 2])
def test_ep_same_math(world, top_k):
    r = T.run_ep_same_math_selftest(world=world, top_k=top_k, seed=0)
    assert r["out_rel"] < 1e-5
    assert r["dx_rel"] < 1e-5
    assert r["dwg_rel"] < 1e-5
    assert r["expert_grad_rel"] < 1e-5
    assert r["loss_rel"] < 1e-6
    # expert blocks partition all experts
    flat = [e for ids in r["rank_experts"] for e in ids]
    assert sorted(flat) == [0, 1, 2, 3]


def test_ep_multiprocess_same_math():
    r = T.run_multiprocess_ep_selftest(world=2, top_k=2, seed=0, timeout=150)
    assert r["out_rel"] < 1e-5
    assert r["dx_rel"] < 1e-5
    assert r["dwg_rel"] < 1e-5
    assert r["expert_grad_rel"] < 1e-5
    assert r["loss_rel"] < 1e-6
    assert r["rank_experts"] == [[0, 1], [2, 3]]
    pids = [x["pid"] for x in r["rank_results"]]
    assert len(set(pids)) == 2 and all(p != os.getpid() for p in pids)
    # all-reduced loss identical on both ranks
    losses = [x["loss"] for x in r["rank_results"]]
    np.testing.assert_allclose(losses[0], losses[1], rtol=0, atol=1e-7)
