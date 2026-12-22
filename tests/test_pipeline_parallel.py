# -*- coding: utf-8 -*-
"""R100 / M4: pipeline-parallel schedule reference + ORV-autograd same-math test."""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402


def test_pp_schedule_valid_and_inflight_bounds():
    for (P, M) in [(2, 4), (3, 6), (4, 8), (3, 1), (3, 2), (2, 2)]:
        for policy in ("gpipe", "1f1b"):
            s = T.make_pp_schedule(P, M, policy)
            order = s["order"]
            assert len(order) == 2 * P * M
            assert len(set(order)) == len(order)
            assert set(order) == {(op, st, m) for op in ("F", "B")
                                  for st in range(P) for m in range(M)}
        g = T.make_pp_schedule(P, M, "gpipe")
        o = T.make_pp_schedule(P, M, "1f1b")
        assert g["max_inflight_overall"] == M          # GPipe: all M in flight
        assert o["max_inflight_overall"] <= P          # 1F1B bound
        if M >= P:
            assert o["max_inflight_overall"] == P


def test_pp_schedule_rejects_bad_order():
    # swap F/B for the same (stage, mb) -> backward before forward (in-flight < 0)
    bad = [[("B", 0), ("F", 0)], [("F", 0), ("B", 0)]]
    with pytest.raises(ValueError):
        T.validate_pp_schedule(bad, 2, 1)
    # missing an event
    with pytest.raises(ValueError):
        T.validate_pp_schedule([[("F", 0), ("B", 0)], [("F", 0)]], 2, 1)


@pytest.mark.parametrize("policy", ["gpipe", "1f1b"])
def test_pp_same_math(policy):
    r = T.run_pp_same_math_selftest(3, 4, policy, steps=2, lr=0.01)
    assert r["grad_rel"] < 1e-5
    assert r["loss_rel"] < 1e-6
    assert r["param_rel"] < 1e-5
    assert r["max_inflight_overall"] == (4 if policy == "gpipe" else 3)
    assert r["n_events"] == 2 * 3 * 4


def test_pp_gpipe_and_1f1b_agree():
    a = T.run_pp_same_math_selftest(3, 4, "gpipe", steps=2, lr=0.01)
    b = T.run_pp_same_math_selftest(3, 4, "1f1b", steps=2, lr=0.01)
    np.testing.assert_allclose(a["pp_losses"], b["pp_losses"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(a["base_losses"], b["base_losses"], rtol=1e-6, atol=1e-7)
    assert abs(a["param_rel"] - b["param_rel"]) < 1e-6
