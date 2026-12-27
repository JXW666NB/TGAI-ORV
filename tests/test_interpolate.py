# -*- coding: utf-8 -*-
"""R52 / M2: nearest / nearest-exact interpolate parity with PyTorch (CPU)."""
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


@pytest.mark.parametrize("shape,mode,kwargs", [
    ((2, 3, 5), "nearest", dict(size=(7,))),
    ((2, 3, 5), "nearest-exact", dict(size=(7,))),
    ((2, 3, 5), "nearest", dict(scale_factor=1.7)),
    ((2, 3, 4, 5), "nearest", dict(size=(6, 7))),
    ((2, 3, 4, 5), "nearest-exact", dict(size=(6, 7))),
    ((2, 3, 4, 5), "nearest", dict(scale_factor=(1.7, 2.3))),
    ((2, 3, 4, 5), "nearest-exact", dict(scale_factor=(1.7, 2.3))),
    ((2, 3, 4, 5), "nearest-exact", dict(scale_factor=(1.7, 2.3), recompute_scale_factor=True)),
    ((2, 3, 4, 5), "nearest", dict(scale_factor=2.0)),
    ((1, 2, 3, 4, 5), "nearest", dict(size=(4, 5, 6))),
    ((1, 2, 3, 4, 5), "nearest-exact", dict(scale_factor=(1.5, 1.5, 1.5))),
])
def test_interpolate_forward_and_grad_match_torch(shape, mode, kwargs):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, shape).astype(np.float32)
    xt = T.tensor(x.copy(), requires_grad=True)
    y = T.interpolate(xt, mode=mode, **kwargs)
    (y * y).sum().backward()
    xr = torch.from_numpy(x.copy()).requires_grad_(True)
    yr = TF.interpolate(xr, mode=mode, **kwargs)
    (yr * yr).sum().backward()
    assert y.shape == tuple(yr.shape)
    np.testing.assert_array_equal(y.data, yr.detach().numpy())
    np.testing.assert_array_equal(xt.grad.data, xr.grad.numpy())


def test_upsample_module_and_functional_alias():
    x = np.arange(1 * 2 * 3 * 4, dtype=np.float32).reshape(1, 2, 3, 4)
    m = T.nn.Upsample(scale_factor=2.0, mode="nearest")
    y = m(T.tensor(x))
    yr = torch.nn.Upsample(scale_factor=2.0, mode="nearest")(torch.from_numpy(x))
    np.testing.assert_array_equal(y.data, yr.numpy())
    y2 = T.nn.functional.interpolate(T.tensor(x), scale_factor=2.0, mode="nearest")
    assert np.array_equal(np.asarray(y.data, np.float32), np.asarray(y2.data, np.float32))


@pytest.mark.parametrize("shape,mode,kwargs,ac", [
    ((2, 3, 5), "linear", dict(size=(7,)), False),
    ((2, 3, 5), "linear", dict(size=(7,)), True),
    ((2, 3, 4, 5), "bilinear", dict(size=(6, 7)), False),
    ((2, 3, 4, 5), "bilinear", dict(size=(6, 7)), True),
    ((2, 3, 4, 5), "bilinear", dict(scale_factor=(1.7, 2.3)), False),
    ((2, 3, 4, 5), "bilinear", dict(scale_factor=(1.7, 2.3)), True),
    ((2, 3, 4, 5), "bilinear", dict(scale_factor=(1.7, 2.3), recompute_scale_factor=True), False),
    ((1, 2, 3, 4, 5), "trilinear", dict(size=(4, 5, 6)), False),
    ((1, 2, 3, 4, 5), "trilinear", dict(scale_factor=(1.5, 1.5, 1.5)), True),
])
def test_linear_modes_forward_and_grad_match_torch(shape, mode, kwargs, ac):
    rng = np.random.default_rng(4)
    x = rng.normal(0, 1, shape).astype(np.float32)
    xt = T.tensor(x.copy(), requires_grad=True)
    y = T.interpolate(xt, mode=mode, align_corners=ac, **kwargs)
    (y * y).sum().backward()
    xr = torch.from_numpy(x.copy()).requires_grad_(True)
    yr = TF.interpolate(xr, mode=mode, align_corners=ac, **kwargs)
    (yr * yr).sum().backward()
    assert y.shape == tuple(yr.shape)
    assert _rel(y.data, yr.detach().numpy()) <= 2e-5, _rel(y.data, yr.detach().numpy())
    assert _rel(xt.grad.data, xr.grad.numpy()) <= 2e-5, _rel(xt.grad.data, xr.grad.numpy())


def test_upsample_bilinear_module():
    x = np.arange(1 * 2 * 3 * 4, dtype=np.float32).reshape(1, 2, 3, 4)
    m = T.nn.Upsample(scale_factor=2.0, mode="bilinear", align_corners=False)
    y = m(T.tensor(x))
    yr = torch.nn.Upsample(scale_factor=2.0, mode="bilinear", align_corners=False)(torch.from_numpy(x))
    assert _rel(y.data, yr.numpy()) <= 2e-5


def test_interpolate_rejects_unsupported_and_bad_args():
    x = T.tensor(np.zeros((1, 1, 2, 2), np.float32))
    with pytest.raises(NotImplementedError, match="只支持 nearest|bicubic"):
        T.interpolate(x, size=(3, 3), mode="lanczos")   # area(4D) 已在 R226 支持；lanczos 仍未支持
    with pytest.raises(NotImplementedError, match="只支持 4D"):
        T.interpolate(T.tensor(np.zeros((1, 2, 4), np.float32)), size=(3,), mode="area")
    with pytest.raises(ValueError, match="需要 4D"):
        T.interpolate(T.tensor(np.zeros((1, 2, 3), np.float32)), size=(4,), mode="bilinear")
    with pytest.raises(ValueError, match="只能传 size 或 scale_factor"):
        T.interpolate(x, size=(3, 3), scale_factor=2.0)
    with pytest.raises(ValueError, match="只能传 size 或 scale_factor"):
        T.interpolate(x)
    with pytest.raises(ValueError, match="align_corners"):
        T.interpolate(x, size=(3, 3), align_corners=False)
    with pytest.raises(NotImplementedError, match="antialias"):
        T.interpolate(x, size=(3, 3), antialias=True)
    with pytest.raises(NotImplementedError, match="3D/4D/5D"):
        T.interpolate(T.tensor(np.zeros((2, 3), np.float32)), size=(4,))
