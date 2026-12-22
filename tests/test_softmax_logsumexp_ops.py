# -*- coding: utf-8 -*-
"""R84 / M2: torch-aligned softmax / log_softmax / logsumexp / argmin ops (CPU host reference)."""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402

torch = pytest.importorskip("torch")


def _rel(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    return float(np.abs(a - b).max()) / max(1e-9, float(np.abs(b).max()))


@pytest.mark.parametrize("shape,dim", [((4, 5), -1), ((4, 5), 0), ((2, 3, 4), 1), ((2, 3, 4), -1), ((3, 4), 0)])
def test_softmax_log_softmax_logsumexp_forward_backward(shape, dim):
    rng = np.random.default_rng(0)
    a = rng.normal(0, 2, shape).astype(np.float32)
    for name, our_fn, torch_fn in (
        ("softmax", T.softmax, torch.softmax),
        ("log_softmax", T.log_softmax, torch.log_softmax),
    ):
        x = T.tensor(a.copy(), requires_grad=True)
        o = our_fn(x, dim=dim)
        (o * o).sum().backward()
        xt = torch.from_numpy(a.copy()).requires_grad_(True)
        to = torch_fn(xt, dim=dim)
        (to * to).sum().backward()
        assert _rel(o.data, to.detach().numpy()) <= 2e-5, (name, shape, dim)
        assert _rel(x.grad.data, xt.grad.numpy()) <= 5e-5, (name, shape, dim, "grad")
    x = T.tensor(a.copy(), requires_grad=True)
    o = T.logsumexp(x, dim=dim)
    (o * o).sum().backward()
    xt = torch.from_numpy(a.copy()).requires_grad_(True)
    to = torch.logsumexp(xt, dim=dim)
    (to * to).sum().backward()
    assert _rel(o.data, to.detach().numpy()) <= 2e-5
    assert _rel(x.grad.data, xt.grad.numpy()) <= 5e-5


def test_logsumexp_keepdim_and_dim_none_and_extreme_values():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 50, (2, 3)).astype(np.float32)
    for keep in (False, True):
        x = T.tensor(a, requires_grad=True)
        o = T.logsumexp(x, dim=1, keepdim=keep)
        xt = torch.from_numpy(a.copy()).requires_grad_(True)
        to = torch.logsumexp(xt, dim=1, keepdim=keep)
        assert tuple(o.shape) == tuple(to.shape)
        assert _rel(o.data, to.detach().numpy()) <= 2e-5
    x = T.tensor(a.copy(), requires_grad=True)
    o = T.logsumexp(x)
    (o * o).backward()
    xt = torch.from_numpy(a.copy()).requires_grad_(True)
    to = torch.logsumexp(xt, dim=(0, 1))
    (to * to).backward()
    assert _rel(o.data, to.detach().numpy()) <= 2e-5
    assert _rel(x.grad.data, xt.grad.numpy()) <= 5e-5
    # -inf handling: logsumexp(all -inf) = -inf
    z = np.full((2, 3), -np.inf, np.float32)
    oz = T.logsumexp(T.tensor(z), dim=1).to_numpy()
    assert np.all(np.isneginf(oz))


def test_functional_softmax_and_argmin_parity():
    rng = np.random.default_rng(2)
    a = rng.normal(0, 1, (3, 4)).astype(np.float32)
    x = T.tensor(a)
    np.testing.assert_allclose(T.functional.softmax(x, dim=-1).to_numpy(),
                               torch.softmax(torch.from_numpy(a), dim=-1).numpy(), rtol=1e-5, atol=1e-5)
    xt = torch.from_numpy(a)
    for dim in (0, 1, -1):
        np.testing.assert_array_equal(T.argmin(x, dim=dim).to_numpy(),
                                      torch.argmin(xt, dim=dim).numpy())
    np.testing.assert_array_equal(T.argmin(x, dim=1, keepdim=True).to_numpy(),
                                  torch.argmin(xt, dim=1, keepdim=True).numpy())
    np.testing.assert_array_equal(T.argmin(x).to_numpy(), torch.argmin(xt).numpy())
    # ties return first index like torch
    t = np.array([[2., 1., 1.], [0., 3., 0.]], np.float32)
    np.testing.assert_array_equal(T.argmin(T.tensor(t), dim=1).to_numpy(),
                                  torch.argmin(torch.from_numpy(t), dim=1).numpy())
