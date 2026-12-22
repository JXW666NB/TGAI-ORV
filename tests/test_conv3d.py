# -*- coding: utf-8 -*-
"""R52 / M2: Conv3d (PyT `F.conv3d` / `nn.Conv3d` semantics) parity tests (CPU)."""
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


@pytest.mark.parametrize("xshape,wshape,stride,padding,dilation,groups,bias", [
    ((1, 2, 4, 3, 3), (2, 2, 2, 2, 2), 1, 0, 1, 1, False),
    ((2, 2, 3, 4, 4), (4, 2, 2, 2, 2), (1, 2, 1), (1, 0, 1), (2, 1, 1), 1, True),
    ((1, 4, 3, 3, 3), (4, 2, 2, 2, 2), 1, (0, 1, 1), 1, 2, True),
])
def test_conv3d_forward_and_grads_match_torch(xshape, wshape, stride, padding, dilation, groups, bias):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, xshape).astype(np.float32)
    w = rng.normal(0, 0.3, wshape).astype(np.float32)
    b = rng.normal(0, 0.1, (wshape[0],)).astype(np.float32) if bias else None

    xt = T.tensor(x.copy(), requires_grad=True)
    wt = T.tensor(w.copy(), requires_grad=True)
    bt = T.tensor(b.copy(), requires_grad=True) if bias else None
    y = T.conv3d(xt, wt, bt, stride, padding, dilation, groups)
    (y * y).sum().backward()

    xr = torch.from_numpy(x.copy()).requires_grad_(True)
    wr = torch.from_numpy(w.copy()).requires_grad_(True)
    br = torch.from_numpy(b.copy()).requires_grad_(True) if bias else None
    yr = TF.conv3d(xr, wr, br, stride=stride, padding=padding, dilation=dilation, groups=groups)
    (yr * yr).sum().backward()

    assert y.shape == tuple(yr.shape), (y.shape, yr.shape)
    assert _rel(y.data, yr.detach().numpy()) <= 1e-5
    assert _rel(xt.grad.data, xr.grad.numpy()) <= 1e-5
    assert _rel(wt.grad.data, wr.grad.numpy()) <= 1e-5
    if bias:
        assert _rel(bt.grad.data, br.grad.numpy()) <= 1e-5


def test_conv3d_module_matches_torch():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, (2, 2, 3, 3, 3)).astype(np.float32)
    ours = T.nn.Conv3d(2, 3, kernel_size=(2, 2, 2), padding=(0, 1, 1), bias=True)
    ref = torch.nn.Conv3d(2, 3, kernel_size=(2, 2, 2), padding=(0, 1, 1), bias=True)
    with torch.no_grad():
        ref.weight.copy_(torch.from_numpy(rng.normal(0, 0.2, tuple(ref.weight.shape)).astype(np.float32)))
        ref.bias.copy_(torch.from_numpy(rng.normal(0, 0.1, (3,)).astype(np.float32)))
    np.copyto(np.asarray(ours.weight.data, np.float32), ref.weight.detach().numpy())
    np.copyto(np.asarray(ours.bias.data, np.float32), ref.bias.detach().numpy())
    xt = T.tensor(x, requires_grad=True)
    y = ours(xt)
    (y * y).sum().backward()
    xr = torch.from_numpy(x).requires_grad_(True)
    yr = ref(xr)
    (yr * yr).sum().backward()
    assert _rel(y.data, yr.detach().numpy()) <= 1e-5
    assert _rel(xt.grad.data, xr.grad.numpy()) <= 1e-5
    assert _rel(ours.weight.grad.data, ref.weight.grad.numpy()) <= 1e-5
    assert _rel(ours.bias.grad.data, ref.bias.grad.numpy()) <= 1e-5
    assert len(ours.parameters()) == 2
    assert hasattr(T.nn.functional, "conv3d") and T.nn.functional.conv3d is T.conv3d


def test_conv3d_rejects_bad_shapes():
    x = T.tensor(np.zeros((1, 2, 3, 3, 3), np.float32))
    w = T.tensor(np.zeros((2, 2, 2, 2, 2), np.float32))
    with pytest.raises(ValueError, match="期望 x"):
        T.conv3d(T.tensor(np.zeros((1, 2, 3, 3), np.float32)), w)
    with pytest.raises(ValueError, match="输出尺寸非正"):
        T.conv3d(x, T.tensor(np.zeros((2, 2, 5, 2, 2), np.float32)))
    with pytest.raises(ValueError, match="3 元组"):
        T.conv3d(x, w, stride=(1, 2))
