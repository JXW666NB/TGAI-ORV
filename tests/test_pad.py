# -*- coding: utf-8 -*-
"""R52 / M2: F.pad parity with PyTorch (constant/reflect/replicate/circular) CPU."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

import tgai_go.train as T  # noqa: E402

torch = pytest.importorskip("torch")
import torch.nn.functional as TF  # noqa: E402


def _rel(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return float(np.abs(a - b).max()) / max(1e-9, float(np.abs(b).max()))


@pytest.mark.parametrize("shape,mode,pad,value", [
    ((1, 1, 2, 3), "constant", (1, 1, 1, 1), 0.0),
    ((1, 1, 2, 3), "constant", (2, 0, 0, 2), -1.5),
    ((1, 1, 2, 3), "constant", (0, 0, 1, 1), 0.0),
    ((2, 3), "constant", (1, 2), 3.0),
    ((2, 3, 4), "constant", (1, 1, 0, 2), 0.0),
    ((2, 3, 4), "constant", (-1, 1, 0, 0), 0.0),
    ((1, 2, 2, 2, 2), "constant", (1, 0, 1, 0, 1, 0), 2.0),
    ((1, 1, 2, 3), "reflect", (1, 1, 1, 1), None),
    ((2, 3, 4, 5), "reflect", (0, 2, 1, 0), None),
    ((1, 1, 2, 3), "replicate", (1, 1, 1, 1), None),
    ((2, 3, 4, 5), "replicate", (2, 0, 0, 2), None),
    ((1, 1, 2, 3), "circular", (1, 1, 1, 1), None),
    ((2, 3, 4, 5), "circular", (2, 0, 0, 2), None),
])
def test_pad_forward_and_grad_match_torch(shape, mode, pad, value):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, shape).astype(np.float32)
    xt = T.tensor(x.copy(), requires_grad=True)
    xr = torch.from_numpy(x.copy()).requires_grad_(True)
    if value is None:
        y = T.pad(xt, pad, mode=mode)
        yr = TF.pad(xr, pad, mode=mode)
    else:
        y = T.pad(xt, pad, mode=mode, value=value)
        yr = TF.pad(xr, pad, mode=mode, value=value)
    (y * y).sum().backward()
    (yr * yr).sum().backward()
    assert y.shape == tuple(yr.shape), (y.shape, yr.shape)
    assert _rel(y.data, yr.detach().numpy()) <= 1e-6
    assert _rel(xt.grad.data, xr.grad.numpy()) <= 1e-6


def test_pad_functional_alias_and_defaults():
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    y = T.pad(T.tensor(x), (1, 0))
    yr = TF.pad(torch.from_numpy(x), (1, 0))
    np.testing.assert_array_equal(y.data, yr.numpy())
    assert T.nn.functional.pad is T.pad


def test_pad_rejects_bad_args():
    x = T.tensor(np.zeros((2, 3), np.float32))
    with pytest.raises(ValueError, match="偶数"):
        T.pad(x, (1, 2, 3))
    with pytest.raises(ValueError, match="超过输入维度"):
        T.pad(x, (1, 1, 1, 1, 1, 1))
    with pytest.raises(NotImplementedError, match="constant/reflect"):
        T.pad(x, (1, 1), mode="bogus")
    with pytest.raises(NotImplementedError, match="负 padding"):
        T.pad(x, (-1, -1), mode="reflect")
    with pytest.raises(ValueError, match="reflect padding"):
        T.pad(T.tensor(np.zeros((2, 1, 2, 2), np.float32)), (0, 0, 2, 0), mode="reflect")
