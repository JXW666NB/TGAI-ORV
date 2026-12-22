# -*- coding: utf-8 -*-
"""R79 / M2: group-limited MoE routing helper parity (torch reference, CPU)."""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402

torch = pytest.importorskip("torch")


def _torch_gl(z, top_k, n_groups, topk_groups, score):
    Tn, E = z.shape
    S = E // n_groups
    zg = z.reshape(Tn, n_groups, S)
    if score == "max":
        gs = zg.max(dim=-1).values
    elif score == "mean":
        gs = zg.mean(dim=-1)
    else:
        kk = 2 if S >= 2 else 1
        gs = torch.topk(zg, kk, dim=-1).values.sum(dim=-1)
    go = torch.argsort(-gs, dim=1, stable=True)[:, :topk_groups]
    keep = torch.zeros(Tn, n_groups, dtype=torch.bool)
    keep.scatter_(1, go, True)
    mask = keep.repeat_interleave(S, dim=1)
    masked = z.masked_fill(~mask, float("-inf"))
    idx = torch.argsort(-masked, dim=1, stable=True)[:, :top_k]
    return idx, masked


@pytest.mark.parametrize("E,G,top_k,topg,score", [
    (12, 3, 4, 2, "max"),
    (12, 3, 4, 2, "top2sum"),
    (12, 3, 4, 2, "mean"),
    (8, 4, 2, 1, "max"),
    (8, 2, 5, 2, "max"),
])
def test_group_limited_topk_matches_torch(E, G, top_k, topg, score):
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1, (7, E)).astype(np.float32)
    idx, masked = T.group_limited_topk(z, top_k, G, topg, score=score)
    ti, tm = _torch_gl(torch.from_numpy(z.copy()), top_k, G, topg, score)
    np.testing.assert_array_equal(idx, ti.numpy())
    np.testing.assert_allclose(masked, tm.numpy(), rtol=0, atol=0, equal_nan=True)
    # 每组只允许一个整组被选中（除非 topg == G）
    for r in range(z.shape[0]):
        chosen = idx[r]
        groups = chosen // (E // G)
        assert len(set(groups.tolist())) <= topg


def test_group_limited_ties_and_validation():
    z = np.zeros((2, 6), np.float32)
    idx, masked = T.group_limited_topk(z, 2, 3, 1, score="max")
    assert idx.tolist() == [[0, 1], [0, 1]]
    assert np.isneginf(masked[:, 2:]).all()
    # 全部组都选 → 退化为普通 top-k
    z2 = np.random.default_rng(1).normal(0, 1, (3, 6)).astype(np.float32)
    idx2, m2 = T.group_limited_topk(z2, 3, 3, 3)
    assert np.isfinite(m2).all()
    ref2 = np.argsort(-z2, axis=1, kind="stable")[:, :3]
    np.testing.assert_array_equal(idx2, ref2)
    with pytest.raises(ValueError, match="\\[T,E\\]"):
        T.group_limited_topk(np.zeros(6, np.float32), 2, 2, 1)
    with pytest.raises(ValueError, match="整除"):
        T.group_limited_topk(np.zeros((2, 7), np.float32), 2, 3, 1)
    with pytest.raises(ValueError, match="top_k"):
        T.group_limited_topk(np.zeros((2, 6), np.float32), 7, 3, 1)
    with pytest.raises(ValueError, match="topk_groups"):
        T.group_limited_topk(np.zeros((2, 6), np.float32), 2, 3, 4)
    with pytest.raises(ValueError, match="score"):
        T.group_limited_topk(np.zeros((2, 6), np.float32), 2, 3, 1, score="sum")
    with pytest.raises(ValueError, match="超过选中"):
        T.group_limited_topk(np.zeros((2, 9), np.float32), 9, 3, 1)
