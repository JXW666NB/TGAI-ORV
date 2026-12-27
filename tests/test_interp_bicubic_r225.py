# -*- coding: utf-8 -*-
"""R225: F.interpolate(mode='bicubic') — PyTorch parity (4D, A=-0.75, 4-tap cubic conv).

Covers: size / scale_factor / tuple scale_factor, align_corners False/True,
down- and up-sampling, forward + input gradient, error paths, nn.Upsample.
"""
import numpy as np
import pytest

import tgai_go.train as T

torch = pytest.importorskip("torch")
import torch.nn.functional as TF  # noqa: E402


def _rel(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return float(np.abs(a - b).max()) / max(1e-9, float(np.abs(b).max()))


CASES = [
    ((1, 2, 4, 5), dict(size=(8, 10)), False),
    ((2, 3, 5, 7), dict(size=(3, 4)), False),
    ((1, 1, 4, 4), dict(scale_factor=2.0), False),
    ((1, 2, 8, 8), dict(scale_factor=0.5), False),
    ((1, 2, 4, 5), dict(size=(8, 10)), True),
    ((2, 3, 5, 7), dict(size=(3, 4)), True),
    ((1, 2, 6, 4), dict(scale_factor=(1.5, 2.0)), False),
]


@pytest.mark.parametrize("ac", [False, True])
def test_bicubic_matches_torch_fwd_and_grad(ac):
    rng = np.random.default_rng(0)
    for shape, kw, car in CASES:
        if car != ac:
            continue
        x = rng.normal(size=shape).astype(np.float32)
        xt = T.tensor(x.copy(), requires_grad=True)
        o = T.functional.interpolate(xt, mode="bicubic", align_corners=ac, **kw)
        (o * o).sum().backward()

        xr = torch.from_numpy(x.copy()).requires_grad_(True)
        orr = TF.interpolate(xr, mode="bicubic", align_corners=ac, **kw)
        (orr * orr).sum().backward()

        assert tuple(o.shape) == tuple(orr.shape)
        assert _rel(o.to_numpy(), orr.detach().numpy()) < 2e-6
        assert _rel(xt.grad, xr.grad.numpy()) < 2e-6


def test_bicubic_align_corners_none_is_false():
    x = np.random.default_rng(1).normal(size=(1, 1, 3, 3)).astype(np.float32)
    o_none = T.functional.interpolate(T.tensor(x), size=(5, 5), mode="bicubic")
    o_false = T.functional.interpolate(T.tensor(x), size=(5, 5), mode="bicubic",
                                       align_corners=False)
    np.testing.assert_array_equal(o_none.to_numpy(), o_false.to_numpy())


def test_bicubic_errors():
    x = T.tensor(np.zeros((2, 3, 4), np.float32))
    try:
        T.functional.interpolate(x, size=8, mode="bicubic")
        raise AssertionError("expected ValueError for 3D bicubic")
    except ValueError:
        pass
    y = T.tensor(np.zeros((1, 1, 4, 4), np.float32))
    try:
        T.functional.interpolate(y, size=8, mode="bicubic", antialias=True)
        raise AssertionError("expected NotImplementedError for antialias")
    except NotImplementedError:
        pass


def test_upsample_bicubic_module():
    x = np.random.default_rng(2).normal(size=(1, 2, 4, 4)).astype(np.float32)
    m = T.nn.Upsample(size=(7, 7), mode="bicubic", align_corners=False)
    o = m(T.tensor(x))
    ref = TF.interpolate(torch.from_numpy(x), size=(7, 7), mode="bicubic",
                         align_corners=False)
    assert _rel(o.to_numpy(), ref.numpy()) < 2e-6
