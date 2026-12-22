# -*- coding: utf-8 -*-
"""R95 / M2 batch 4: PyTorch-aligned cumprod/triu/tril/diagonal/roll/linspace/logspace/eye (CPU host)."""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402

torch = pytest.importorskip("torch")


def _rel(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.abs(a - b).max()) / max(1e-9, float(np.abs(b).max()))


def test_cumprod_forward_backward_parity():
    rng = np.random.default_rng(0)
    for shape, dim in [((7,), 0), ((3, 4), 0), ((3, 4), 1), ((3, 4), -1),
                       ((2, 3, 4), 1), ((2, 3, 4), -2)]:
        a = rng.normal(0, 1, shape).astype(np.float32)
        xt = torch.from_numpy(a.copy()).requires_grad_(True)
        to = torch.cumprod(xt, dim)
        g = rng.normal(0, 1, shape).astype(np.float32)
        (to * torch.from_numpy(g)).sum().backward()
        x = T.tensor(a.copy(), requires_grad=True)
        o = T.cumprod(x, dim)
        (o * T.tensor(g)).sum().backward()
        np.testing.assert_allclose(o.to_numpy(), to.detach().numpy(), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(x.grad.data, xt.grad.numpy(), rtol=1e-5, atol=1e-6)


def test_cumprod_with_zeros_grad_parity():
    cases = [
        np.array([[1., 2., 0.], [3., 0., 5.]], np.float32),
        np.array([0., 2., 0., 4.], np.float32),
        np.array([0., 0., 1.], np.float32),
        np.array([1., 0., 0.], np.float32),
        np.array([2., 3., 4.], np.float32),
        np.array([[0., 1., 2.], [0., 0., 0.]], np.float32),
    ]
    rng = np.random.default_rng(5)
    for a in cases:
        for dim in (0, 1) if a.ndim == 2 else (0,):
            xt = torch.from_numpy(a.copy()).requires_grad_(True)
            to = torch.cumprod(xt, dim)
            gg = rng.normal(0, 1, to.shape).astype(np.float32)
            (to * torch.from_numpy(gg)).sum().backward()
            x = T.tensor(a.copy(), requires_grad=True)
            o = T.cumprod(x, dim)
            (o * T.tensor(gg)).sum().backward()
            np.testing.assert_allclose(o.to_numpy(), to.detach().numpy(), rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(x.grad.data, xt.grad.numpy(), rtol=1e-5, atol=1e-6)


def test_cumprod_boundaries():
    with pytest.raises(IndexError):
        T.cumprod(T.tensor(np.array(2.0, np.float32)), 0)
    with pytest.raises(IndexError):
        T.cumprod(T.tensor(np.ones(3, np.float32)), 2)
    with pytest.raises(NotImplementedError):
        T.cumprod(T.tensor(np.ones(3, np.float32)), 0, dtype="float16")
    # float32 dtype accepted (no-op)
    out = T.cumprod(T.tensor(np.array([2., 3.], np.float32)), 0, dtype="float32")
    np.testing.assert_allclose(out.to_numpy(), [2., 6.], rtol=1e-6)


def test_triu_tril_parity_and_grad():
    rng = np.random.default_rng(1)
    for shape in [(3, 4), (4, 3), (2, 3, 4)]:
        a = rng.normal(0, 1, shape).astype(np.float32)
        for diag in (-2, -1, 0, 1, 2, 3):
            for fn, tfn in ((T.triu, torch.triu), (T.tril, torch.tril)):
                xt = torch.from_numpy(a.copy()).requires_grad_(True)
                to = tfn(xt, diag)
                g = rng.normal(0, 1, shape).astype(np.float32)
                (to * torch.from_numpy(g)).sum().backward()
                x = T.tensor(a.copy(), requires_grad=True)
                o = fn(x, diag)
                (o * T.tensor(g)).sum().backward()
                np.testing.assert_allclose(o.to_numpy(), to.detach().numpy(), rtol=1e-6, atol=1e-6)
                np.testing.assert_allclose(x.grad.data, xt.grad.numpy(), rtol=1e-6, atol=1e-6)


def test_triu_tril_boundaries():
    a1 = T.tensor(np.ones(3, np.float32))
    with pytest.raises(RuntimeError):
        T.triu(a1)
    with pytest.raises(RuntimeError):
        T.tril(a1)
    # rectangular edge: diagonal beyond size -> all zeros / all kept
    a = np.arange(6., dtype=np.float32).reshape(2, 3)
    np.testing.assert_allclose(T.triu(T.tensor(a), 5).to_numpy(), np.zeros((2, 3)))
    np.testing.assert_allclose(T.tril(T.tensor(a), 5).to_numpy(), a)


def test_diagonal_parity_and_grad():
    rng = np.random.default_rng(2)
    a2 = rng.normal(0, 1, (3, 4)).astype(np.float32)
    for off in (-4, -3, -2, -1, 0, 1, 2, 3, 4):
        xt = torch.from_numpy(a2.copy()).requires_grad_(True)
        to = torch.diagonal(xt, off)
        x = T.tensor(a2.copy(), requires_grad=True)
        o = T.diagonal(x, off)
        assert tuple(o.shape) == tuple(to.shape)
        np.testing.assert_allclose(o.to_numpy(), to.detach().numpy(), rtol=1e-6, atol=1e-6)
        if o.numel():
            g = rng.normal(0, 1, o.shape).astype(np.float32)
            (to * torch.from_numpy(g)).sum().backward()
            (o * T.tensor(g)).sum().backward()
            np.testing.assert_allclose(x.grad.data, xt.grad.numpy(), rtol=1e-6, atol=1e-6)

    a3 = rng.normal(0, 1, (2, 3, 4)).astype(np.float32)
    for d1, d2 in ((0, 1), (1, 2), (2, 0), (-2, -1)):
        for off in (-1, 0, 1):
            xt = torch.from_numpy(a3.copy()).requires_grad_(True)
            to = torch.diagonal(xt, off, d1, d2)
            x = T.tensor(a3.copy(), requires_grad=True)
            o = T.diagonal(x, off, d1, d2)
            assert tuple(o.shape) == tuple(to.shape)
            g = rng.normal(0, 1, o.shape).astype(np.float32)
            (to * torch.from_numpy(g)).sum().backward()
            (o * T.tensor(g)).sum().backward()
            np.testing.assert_allclose(o.to_numpy(), to.detach().numpy(), rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(x.grad.data, xt.grad.numpy(), rtol=1e-6, atol=1e-6)


def test_diagonal_boundaries():
    with pytest.raises(RuntimeError):
        T.diagonal(T.tensor(np.ones(3, np.float32)))
    a = T.tensor(np.arange(4., dtype=np.float32).reshape(2, 2))
    with pytest.raises(RuntimeError):
        T.diagonal(a, 0, 0, 0)
    o = T.diagonal(a, 5)
    assert tuple(o.shape) == (0,)


def test_roll_parity_and_grad():
    rng = np.random.default_rng(3)
    a = rng.normal(0, 1, (2, 3, 4)).astype(np.float32)
    cases = [(1, None), (-1, None), (2, 1), ((1, 2), (0, 1)), ((1, 2), (0, 0)),
             ((-1, 3), (2, -1)), ((0,), (1,))]
    for shifts, dims in cases:
        xt = torch.from_numpy(a.copy()).requires_grad_(True)
        to = torch.roll(xt, shifts, dims)
        x = T.tensor(a.copy(), requires_grad=True)
        o = T.roll(x, shifts, dims)
        np.testing.assert_allclose(o.to_numpy(), to.detach().numpy(), rtol=1e-6, atol=1e-6)
        g = rng.normal(0, 1, a.shape).astype(np.float32)
        (to * torch.from_numpy(g)).sum().backward()
        (o * T.tensor(g)).sum().backward()
        np.testing.assert_allclose(x.grad.data, xt.grad.numpy(), rtol=1e-6, atol=1e-6)


def test_roll_boundaries():
    a = T.tensor(np.arange(6., dtype=np.float32).reshape(2, 3))
    with pytest.raises(RuntimeError):
        T.roll(a, (1, 2))                       # dims=None but tuple shifts
    with pytest.raises(RuntimeError):
        T.roll(a, (1, 2), (0,))                 # length mismatch
    with pytest.raises(IndexError):
        T.roll(a, 1, 3)


def test_linspace_logspace_eye_parity():
    for a, b in ((0.0, 1.0), (-2.5, 3.5), (2.0, 2.0)):
        for steps in (0, 1, 2, 5, 11):
            np.testing.assert_allclose(
                T.linspace(a, b, steps).to_numpy(),
                torch.linspace(a, b, steps).numpy(), rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(
                T.logspace(a, b, steps).to_numpy(),
                torch.logspace(a, b, steps).numpy(), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(T.logspace(0, 3, 4, base=2.0).to_numpy(),
                               torch.logspace(0, 3, 4, base=2.0).numpy(), rtol=1e-6)
    with pytest.raises(RuntimeError):
        T.linspace(0, 1, -1)
    with pytest.raises(RuntimeError):
        T.logspace(0, 1, -1)
    with pytest.raises(NotImplementedError):
        T.linspace(0, 1, 3, dtype="float16")

    for n, m in ((1, 1), (3, 3), (2, 4), (4, 2), (0, 3)):
        np.testing.assert_allclose(T.eye(n, m).to_numpy(), torch.eye(n, m).numpy())
        np.testing.assert_allclose(T.eye(n).to_numpy(), torch.eye(n).numpy())
    assert T.eye(2, 3).requires_grad is False
