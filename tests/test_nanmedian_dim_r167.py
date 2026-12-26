# -*- coding: utf-8 -*-
"""R167: torch.nanmedian(dim=..., keepdim=...) CPU — values/indices + grad vs torch.

Skip nothing (pure CPU).
"""
import numpy as np
import pytest
import torch

import tgai_go.train as T

X = np.array([[3.0, 1.0, np.nan, 0.5],
              [np.nan, np.nan, 2.0, 4.0]], np.float32)


@pytest.mark.parametrize("dim,keepdim", [(1, False), (1, True), (0, False), (0, True), (-1, False)])
def test_nanmedian_dim_values_indices_vs_torch(dim, keepdim):
    t = T.tensor(X.copy())
    r = T.nanmedian(t, dim=dim, keepdim=keepdim)
    tx = torch.tensor(X.copy())
    tr = torch.nanmedian(tx, dim=dim, keepdim=keepdim)
    np.testing.assert_allclose(r.values.to_numpy(), tr.values.numpy(), equal_nan=True)
    np.testing.assert_array_equal(r.indices.to_numpy(), tr.indices.numpy())


def test_nanmedian_dim_grad_vs_torch():
    for dim, keepdim in ((1, False), (1, True), (0, False)):
        x = T.tensor(X.copy(), requires_grad=True)
        r = T.nanmedian(x, dim=dim, keepdim=keepdim)
        w = np.random.default_rng(1).normal(size=tuple(r.values.shape)).astype(np.float32)
        (r.values * T.tensor(w)).sum().backward()
        tx = torch.tensor(X, requires_grad=True)
        tr = torch.nanmedian(tx, dim=dim, keepdim=keepdim)
        (tr.values * torch.from_numpy(w)).sum().backward()
        np.testing.assert_allclose(np.asarray(x.grad, np.float32), tx.grad.numpy(), rtol=1e-5, atol=1e-6)


def test_nanmedian_dim_all_nan_slice():
    a = np.array([[np.nan, np.nan], [1.0, 5.0]], np.float32)
    r = T.nanmedian(T.tensor(a.copy()), dim=1)
    tr = torch.nanmedian(torch.tensor(a.copy()), dim=1)
    np.testing.assert_allclose(r.values.to_numpy(), tr.values.numpy(), equal_nan=True)
    np.testing.assert_array_equal(r.indices.to_numpy(), tr.indices.numpy())
    assert np.isnan(r.values.to_numpy()[0])
    assert r.indices.to_numpy()[0] == 0
