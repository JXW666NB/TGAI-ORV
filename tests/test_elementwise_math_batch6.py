# -*- coding: utf-8 -*-
"""R105 / M2 batch 6: elementwise math primitives vs torch 2.13 CPU oracle."""
import os
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402


def _pair(vals, requires_grad=True):
    x = np.asarray(vals, np.float32)
    return (T.tensor(x.copy(), requires_grad=requires_grad),
            torch.tensor(x.copy(), requires_grad=requires_grad))


def _check(name, orv_fn, torch_fn, vals, kws=(), rtol=1e-5, atol=1e-7, g=1.0):
    """forward + backward parity with random-ish weights."""
    a, b = _pair(vals)
    y = orv_fn(a, **dict(kws))
    t = torch_fn(b, **dict(kws))
    np.testing.assert_allclose(y.to_numpy(), t.detach().numpy(), rtol=rtol, atol=atol,
                               err_msg=name + " fwd")
    rng = np.random.default_rng(7)
    gg = rng.normal(0, 1, tuple(y.shape)).astype(np.float32)
    (y * T.tensor(gg)).sum().backward()
    (t * torch.tensor(gg)).sum().backward()
    np.testing.assert_allclose(a.grad, b.grad.numpy(), rtol=rtol * 5, atol=1e-5,
                               err_msg=name + " grad")


VALS = np.array([-1.5, -0.3, 0.0, 0.7, 2.0], np.float32)


def test_erf_erfc():
    _check("erf", T.erf, torch.erf, VALS)
    _check("erfc", T.erfc, torch.erfc, VALS)
    # tails where 1-erf cancels: erfc(4)=1.54e-8
    _check("erfc tail", T.erfc, torch.erfc, np.array([3.0, 4.0, 5.0], np.float32), rtol=1e-6, atol=1e-12)


def test_sigmoid():
    _check("sigmoid", T.sigmoid, torch.sigmoid, VALS)
    _check("sigmoid extreme", T.sigmoid, torch.sigmoid, np.array([-40., -10., 0., 10., 40.], np.float32))


def test_log_exp_family():
    pos = np.array([0.05, 0.5, 1.0, 2.0, 7.5], np.float32)
    _check("log1p small", T.log1p, torch.log1p, np.array([-0.9, -0.1, 0.0, 0.7, 7.5], np.float32), rtol=1e-5)
    _check("expm1", T.expm1, torch.expm1, np.array([-0.9, -0.1, 0.0, 0.7, 7.5], np.float32))
    _check("log2", T.log2, torch.log2, pos)
    _check("log10", T.log10, torch.log10, pos)
    _check("rsqrt", T.rsqrt, torch.rsqrt, pos)
    _check("square", T.square, torch.square, VALS)


def test_sign_trunc_round():
    for nm, tf in (("sign", torch.sign), ("trunc", torch.trunc), ("round", torch.round)):
        a, b = _pair(VALS)
        y = getattr(T, nm)(a)
        t = tf(b)
        np.testing.assert_allclose(y.to_numpy(), t.detach().numpy(), rtol=0, atol=0, err_msg=nm)
        (y * T.tensor(np.ones_like(y.to_numpy()) * 3)).sum().backward()
        (t * 3).sum().backward()
        # torch: sign/trunc/round gradients are zero
        np.testing.assert_array_equal(a.grad, np.zeros_like(VALS))
        np.testing.assert_array_equal(b.grad.numpy(), np.zeros_like(VALS))


def test_sinh_cosh():
    _check("sinh", T.sinh, torch.sinh, np.array([-1.5, 0., 0.7, 1.5], np.float32))
    _check("cosh", T.cosh, torch.cosh, np.array([-1.5, 0., 0.7, 1.5], np.float32))


def test_leaky_relu():
    _check("leaky_relu default", T.leaky_relu, torch.nn.functional.leaky_relu, VALS)
    _check("leaky_relu slope", T.leaky_relu, torch.nn.functional.leaky_relu, VALS,
           kws=(("negative_slope", 0.2),))


def test_isclose_allclose():
    a = np.array([1.0, 2.0, np.nan, np.inf], np.float32)
    b = np.array([1.0 + 1e-7, 2.1, np.nan, np.inf], np.float32)
    for equal_nan in (False, True):
        r = T.isclose(T.tensor(a), T.tensor(b), rtol=1e-5, atol=1e-8, equal_nan=equal_nan).to_numpy()
        tr = torch.isclose(torch.tensor(a), torch.tensor(b), rtol=1e-5, atol=1e-8,
                           equal_nan=equal_nan).numpy()
        assert r.dtype == bool
        np.testing.assert_array_equal(r, tr)
        assert T.allclose(T.tensor(a), T.tensor(b), rtol=1e-5, atol=1e-8,
                          equal_nan=equal_nan) == bool(np.all(tr))


@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_gelu_default_matches_torch(approximate):
    vals = np.array([-3.0, -1.5, -0.3, 0.0, 0.7, 2.0, 5.0], np.float32)
    a, b = _pair(vals)
    y = T.functional.gelu(a, approximate=approximate)
    t = torch.nn.functional.gelu(b, approximate=approximate)
    np.testing.assert_allclose(y.to_numpy(), t.detach().numpy(), rtol=1e-5, atol=1e-6)
    gg = np.linspace(-1, 1, vals.size, dtype=np.float32)
    (y * T.tensor(gg)).sum().backward()
    (t * torch.tensor(gg)).sum().backward()
    np.testing.assert_allclose(a.grad, b.grad.numpy(), rtol=2e-5, atol=1e-5)


def test_gelu_default_is_exact_not_tanh():
    x = np.array([1.0], np.float32)
    y = T.functional.gelu(T.tensor(x)).to_numpy()[0]
    exact = torch.nn.functional.gelu(torch.tensor(x)).item()
    tanh = torch.nn.functional.gelu(torch.tensor(x), approximate="tanh").item()
    assert abs(y - exact) < 1e-5, (y, exact)
    assert abs(y - tanh) > 1e-4, (y, tanh)  # tanh 近似在 x=1 差 1.5e-4


def test_elementwise_methods_exist():
    x = T.tensor(VALS.copy())
    for nm in ("erf", "erfc", "sigmoid", "log1p", "expm1", "log2", "log10", "rsqrt",
               "square", "sign", "trunc", "round", "sinh", "cosh", "leaky_relu"):
        assert callable(getattr(x, nm)), "Tensor.%s 方法缺失" % nm
        assert callable(getattr(T.functional, nm)), "functional.%s 缺失" % nm
