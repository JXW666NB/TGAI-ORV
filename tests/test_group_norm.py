# -*- coding: utf-8 -*-
"""R52 / M2: GroupNorm (PyT `F.group_norm` / `nn.GroupNorm` semantics) parity tests (CPU)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

import tgai_go.train as T  # noqa: E402

torch = pytest.importorskip("torch")
import torch.nn.functional as TF  # noqa: E402


def _rel(a, b):
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    return float(np.abs(a - b).max()) / max(1e-9, float(np.abs(b).max()))


def _torch_composite(x, g, w, b, eps):
    """The same composite formula as ORV's group_norm (exact reference for ops parity).

    Torch's native group_norm CUDA/CPU kernel computes the gradient with a
    different reduction order; its max abs difference from this composite is
    ~1e-6..7e-6 (fp32), which we accept separately with an absolute tolerance.
    """
    N, C = x.shape[:2]
    xg = x.reshape(N * g, -1)
    mu = xg.mean(-1, keepdim=True)
    xc = xg - mu
    var = (xc * xc).mean(-1, keepdim=True)
    y = (xc / (var + eps).sqrt()).reshape(x.shape)
    if w is not None:
        wshape = (1, C) + (1,) * (x.dim() - 2)
        y = y * w.reshape(wshape)
    if b is not None:
        bshape = (1, C) + (1,) * (x.dim() - 2)
        y = y + b.reshape(bshape)
    return y


@pytest.mark.parametrize("shape,g,eps,affine", [
    ((2, 4, 3, 3), 2, 1e-5, True),
    ((6, 4), 2, 1e-5, True),
    ((3, 6, 5), 3, 1e-3, False),
    ((1, 8, 2, 2, 2), 4, 1e-5, True),
])
def test_group_norm_forward_and_grads_match_torch(shape, g, eps, affine):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, shape).astype(np.float32)
    C = shape[1]
    w = rng.normal(1, 0.1, (C,)).astype(np.float32) if affine else None
    b = rng.normal(0, 0.1, (C,)).astype(np.float32) if affine else None

    xt = T.tensor(x.copy(), requires_grad=True)
    wt = T.tensor(w.copy(), requires_grad=True) if w is not None else None
    bt = T.tensor(b.copy(), requires_grad=True) if b is not None else None
    y = T.group_norm(xt, g, wt, bt, eps)
    (y * y).sum().backward()

    xr = torch.from_numpy(x.copy()).requires_grad_(True)
    wr = torch.from_numpy(w.copy()).requires_grad_(True) if w is not None else None
    br = torch.from_numpy(b.copy()).requires_grad_(True) if b is not None else None
    yr = TF.group_norm(xr, g, wr, br, eps)
    (yr * yr).sum().backward()

    xc = torch.from_numpy(x.copy()).requires_grad_(True)
    wc = torch.from_numpy(w.copy()).requires_grad_(True) if w is not None else None
    bc = torch.from_numpy(b.copy()).requires_grad_(True) if b is not None else None
    yc = _torch_composite(xc, g, wc, bc, eps)
    (yc * yc).sum().backward()

    assert y.shape == tuple(yr.shape)
    assert _rel(y.data, yr.detach().numpy()) <= 1e-5
    # Composite autograd matches torch's same-formula composite within floating reduction
    # noise (worst observed: 2.3e-5 abs / 1.3e-4 rel on near-zero x-grads).
    assert float(np.abs(np.asarray(xt.grad.data, np.float32) - xc.grad.numpy()).max()) <= 5e-5
    assert _rel(xt.grad.data, xc.grad.numpy()) <= 2e-4
    # Native torch kernel: different reduction order; abs diff <= ~7e-6, rel <= ~2.1e-4.
    assert float(np.abs(np.asarray(xt.grad.data, np.float32) - xr.grad.numpy()).max()) <= 1e-5
    assert _rel(xt.grad.data, xr.grad.numpy()) <= 5e-4
    if affine:
        assert _rel(wt.grad.data, wc.grad.numpy()) <= 1e-5
        assert _rel(bt.grad.data, bc.grad.numpy()) <= 1e-5
        assert float(np.abs(np.asarray(wt.grad.data, np.float32) - wr.grad.numpy()).max()) <= 1e-5
        assert float(np.abs(np.asarray(bt.grad.data, np.float32) - br.grad.numpy()).max()) <= 1e-5
        assert _rel(wt.grad.data, wr.grad.numpy()) <= 5e-4
        assert _rel(bt.grad.data, br.grad.numpy()) <= 5e-4


def test_group_norm_module_matches_torch_module():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, (2, 6, 4)).astype(np.float32)
    ours = T.nn.GroupNorm(3, 6, eps=1e-5)
    ref = torch.nn.GroupNorm(3, 6, eps=1e-5)
    with torch.no_grad():
        ref.weight.copy_(torch.from_numpy(rng.normal(1, 0.1, 6).astype(np.float32)))
        ref.bias.copy_(torch.from_numpy(rng.normal(0, 0.1, 6).astype(np.float32)))
    np.copyto(np.asarray(ours.weight.data, np.float32), ref.weight.detach().numpy())
    np.copyto(np.asarray(ours.bias.data, np.float32), ref.bias.detach().numpy())
    xt = T.tensor(x, requires_grad=True)
    y = ours(xt)
    (y * y).sum().backward()
    xr = torch.from_numpy(x).requires_grad_(True)
    yr = ref(xr)
    (yr * yr).sum().backward()
    assert _rel(y.data, yr.detach().numpy()) <= 1e-5
    assert float(np.abs(np.asarray(xt.grad.data, np.float32) - xr.grad.numpy()).max()) <= 1e-5
    assert _rel(xt.grad.data, xr.grad.numpy()) <= 5e-4
    assert _rel(ours.weight.grad.data, ref.weight.grad.numpy()) <= 5e-4
    assert _rel(ours.bias.grad.data, ref.bias.grad.numpy()) <= 5e-4
    assert len(ours.parameters()) == 2


def test_group_norm_affine_false_and_nn_functional():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, (3, 4, 2, 2)).astype(np.float32)
    ours = T.nn.GroupNorm(2, 4, affine=False)
    assert ours.parameters() == []
    y = ours(T.tensor(x))
    ref = TF.group_norm(torch.from_numpy(x), 2, None, None, 1e-5)
    assert _rel(y.data, ref.detach().numpy()) <= 1e-5
    # T.nn.functional.group_norm and T.group_norm are the same implementation
    y2 = T.nn.functional.group_norm(T.tensor(x), 2)
    assert np.array_equal(np.asarray(y.data, np.float32), np.asarray(y2.data, np.float32))


def test_group_norm_rejects_bad_shapes():
    x = T.tensor(np.zeros((2, 4, 2), np.float32))
    with pytest.raises(ValueError, match="不能被 num_groups"):
        T.group_norm(x, 3)
    with pytest.raises(ValueError, match="至少 2 维"):
        T.group_norm(T.tensor(np.zeros((4,), np.float32)), 2)
    with pytest.raises(ValueError, match="weight"):
        T.group_norm(x, 2, T.tensor(np.ones((3,), np.float32)))
    with pytest.raises(ValueError, match="整除"):
        T.nn.GroupNorm(3, 4)
