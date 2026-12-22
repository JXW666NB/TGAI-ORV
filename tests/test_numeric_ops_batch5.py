# -*- coding: utf-8 -*-
"""R102 / M2 batch 5: numeric & utility ops vs torch 2.13 CPU oracle.

Covers nan_to_num/isnan/isinf/isfinite, logcumsumexp, diff, bincount,
searchsorted, addmm, outer, tensordot (forward + autograd where applicable).
"""
import os
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402


# ---------------------------------------------------------------- nan_to_num
def test_nan_to_num_matches_torch():
    x = np.array([1., np.nan, np.inf, -np.inf, -2.], np.float32)
    t = T.tensor(x.copy(), requires_grad=True)
    y = T.nan_to_num(t)
    tx = torch.tensor(x.copy(), requires_grad=True)
    ty = torch.nan_to_num(tx)
    np.testing.assert_array_equal(y.to_numpy(), ty.detach().numpy())
    g = np.array([1., 2., 3., 4., 5.], np.float32) * 1e-3   # 避免 3.4e38*g 溢出噪声
    (y * T.tensor(g)).sum().backward()
    (ty * torch.tensor(g)).sum().backward()
    np.testing.assert_array_equal(t.grad, tx.grad.numpy())

    x2 = np.array([np.nan, np.inf, -np.inf], np.float32)
    y2 = T.nan_to_num(T.tensor(x2), nan=-1., posinf=10., neginf=-10.).to_numpy()
    ty2 = torch.nan_to_num(torch.tensor(x2), nan=-1., posinf=10., neginf=-10.).numpy()
    np.testing.assert_array_equal(y2, ty2)


def test_isnan_isinf_isfinite_match_torch():
    x = np.array([0., np.nan, np.inf, -np.inf], np.float32)
    tx = torch.tensor(x)
    for name, tf in (("isnan", torch.isnan), ("isinf", torch.isinf),
                     ("isfinite", torch.isfinite)):
        r = getattr(T, name)(T.tensor(x)).to_numpy()
        tr = tf(tx).numpy()
        assert r.dtype == bool
        np.testing.assert_array_equal(r, tr)


# ---------------------------------------------------------------- logcumsumexp
@pytest.mark.parametrize("shape,dim", [((5,), 0), ((2, 4), 1), ((2, 3, 4), 1),
                                       ((3, 4), -1)])
def test_logcumsumexp_matches_torch(shape, dim):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1.5, shape).astype(np.float32)
    t = T.tensor(x.copy(), requires_grad=True)
    y = T.logcumsumexp(t, dim)
    tx = torch.tensor(x.copy(), requires_grad=True)
    ty = torch.logcumsumexp(tx, dim)
    np.testing.assert_allclose(y.to_numpy(), ty.detach().numpy(), rtol=2e-6, atol=2e-6)
    g = rng.normal(0, 1, shape).astype(np.float32)
    (y * T.tensor(g)).sum().backward()
    (ty * torch.tensor(g)).sum().backward()
    np.testing.assert_allclose(t.grad, tx.grad.numpy(), rtol=2e-5, atol=2e-6)


def test_logcumsumexp_extreme_values_match_torch():
    x = np.array([[1000., -1000., 0.], [-500., 500., 500.]], np.float32)
    t = T.tensor(x.copy(), requires_grad=True)
    y = T.logcumsumexp(t, 1)
    tx = torch.tensor(x.copy(), requires_grad=True)
    ty = torch.logcumsumexp(tx, 1)
    assert np.all(np.isfinite(y.to_numpy()))
    np.testing.assert_allclose(y.to_numpy(), ty.detach().numpy(), rtol=1e-6, atol=1e-5)
    g = np.array([[1., 2., 3.], [4., 5., 6.]], np.float32)
    (y * T.tensor(g)).sum().backward()
    (ty * torch.tensor(g)).sum().backward()
    np.testing.assert_allclose(t.grad, tx.grad.numpy(), rtol=1e-4, atol=1e-6)


# ---------------------------------------------------------------- diff
@pytest.mark.parametrize("n,dim", [(1, 0), (1, 1), (2, 0), (2, 1)])
def test_diff_matches_torch(n, dim):
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, (5, 4)).astype(np.float32)
    t = T.tensor(x.copy(), requires_grad=True)
    y = T.diff(t, n=n, dim=dim)
    tx = torch.tensor(x.copy(), requires_grad=True)
    ty = torch.diff(tx, n=n, dim=dim)
    np.testing.assert_allclose(y.to_numpy(), ty.detach().numpy(), rtol=1e-6, atol=1e-6)
    g = rng.normal(0, 1, tuple(y.shape)).astype(np.float32)
    (y * T.tensor(g)).sum().backward()
    (ty * torch.tensor(g)).sum().backward()
    np.testing.assert_allclose(t.grad, tx.grad.numpy(), rtol=1e-6, atol=1e-6)


def test_diff_prepend_append_matches_torch():
    x = np.array([1., 2., 4.], np.float32)
    t = T.tensor(x.copy(), requires_grad=True)
    y = T.diff(t, prepend=T.tensor(np.array([0.], np.float32)),
               append=T.tensor(np.array([5.], np.float32)))
    tx = torch.tensor(x.copy(), requires_grad=True)
    ty = torch.diff(tx, prepend=torch.tensor([0.]), append=torch.tensor([5.]))
    np.testing.assert_allclose(y.to_numpy(), ty.detach().numpy(), rtol=1e-6, atol=1e-6)
    g = np.array([1., 2., 3., 4.], np.float32)
    (y * T.tensor(g)).sum().backward()
    (ty * torch.tensor(g)).sum().backward()
    np.testing.assert_allclose(t.grad, tx.grad.numpy(), rtol=1e-6, atol=1e-6)


def test_diff_rejects_too_large_order():
    with pytest.raises(RuntimeError):
        T.diff(T.tensor(np.array([1., 2.], np.float32)), n=3)


# ---------------------------------------------------------------- bincount
def test_bincount_matches_torch():
    x = np.array([1, 1, 2, 3], np.int64)
    r = T.bincount(T.tensor(x, dtype="int64"), minlength=5).to_numpy()
    tr = torch.bincount(torch.tensor(x), minlength=5).numpy()
    assert r.dtype == np.int64
    np.testing.assert_array_equal(r, tr)

    w = np.array([.5, .25, 1., 2.], np.float32)
    tw = torch.tensor(w.copy(), requires_grad=True)
    wt = T.tensor(w.copy(), requires_grad=True)
    r2 = T.bincount(T.tensor(x, dtype="int64"), weights=wt, minlength=5)
    tr2 = torch.bincount(torch.tensor(x), weights=tw, minlength=5)
    np.testing.assert_allclose(r2.to_numpy(), tr2.detach().numpy(), rtol=1e-6, atol=1e-6)
    g = np.array([1., 2., 3., 4., 5.], np.float32)
    (r2 * T.tensor(g)).sum().backward()
    # torch 没实现 bincount 的 autograd（derivative for aten::bincount is not
    # implemented）；ORV 版本支持 weights 梯度：dL/dw_i = g[input_i]
    np.testing.assert_allclose(wt.grad, g[x], rtol=1e-6, atol=1e-7)


def test_bincount_rejects_negative_and_float():
    with pytest.raises(RuntimeError):
        T.bincount(T.tensor(np.array([-1, 0], np.int64), dtype="int64"))
    with pytest.raises(RuntimeError):
        T.bincount(T.tensor(np.array([1., 2.], np.float32)))


# ---------------------------------------------------------------- searchsorted
def test_searchsorted_matches_torch():
    seq = np.array([1., 3., 5., 7.], np.float32)
    vals = np.array([0., 3., 4., 8.], np.float32)
    for kw in ({}, {"right": True}, {"side": "right"}, {"side": "left"}):
        r = T.searchsorted(T.tensor(seq), T.tensor(vals), **kw).to_numpy()
        tr = torch.searchsorted(torch.tensor(seq), torch.tensor(vals), **kw).numpy()
        assert r.dtype == np.int64
        np.testing.assert_array_equal(r, tr)


def test_searchsorted_batched_and_broadcast():
    rng = np.random.default_rng(2)
    seq2 = rng.normal(size=(2, 5)).astype(np.float32)
    seq2.sort(axis=-1)
    vals2 = rng.normal(size=(2, 3)).astype(np.float32)
    r = T.searchsorted(T.tensor(seq2), T.tensor(vals2)).to_numpy()
    tr = torch.searchsorted(torch.tensor(seq2), torch.tensor(vals2)).numpy()
    np.testing.assert_array_equal(r, tr)

    seq = np.sort(rng.normal(size=6).astype(np.float32))
    vals = rng.normal(size=(2, 3)).astype(np.float32)
    r2 = T.searchsorted(T.tensor(seq), T.tensor(vals)).to_numpy()
    tr2 = torch.searchsorted(torch.tensor(seq), torch.tensor(vals)).numpy()
    np.testing.assert_array_equal(r2, tr2)


# ---------------------------------------------------------------- addmm
def test_addmm_matches_torch_forward_backward():
    rng = np.random.default_rng(3)
    a = rng.normal(0, .4, (4, 5)).astype(np.float32)
    b = rng.normal(0, .4, (5, 3)).astype(np.float32)
    c = rng.normal(0, .4, (4, 3)).astype(np.float32)

    def run(torch_side):
        if torch_side:
            ta = torch.tensor(a.copy(), requires_grad=True)
            tb = torch.tensor(b.copy(), requires_grad=True)
            tc = torch.tensor(c.copy(), requires_grad=True)
            out = torch.addmm(tc, ta, tb, beta=0.5, alpha=1.5)
        else:
            ta = T.tensor(a.copy(), requires_grad=True)
            tb = T.tensor(b.copy(), requires_grad=True)
            tc = T.tensor(c.copy(), requires_grad=True)
            out = T.addmm(tc, ta, tb, beta=0.5, alpha=1.5)
        return out, (ta, tb, tc)

    out, (ta, tb, tc) = run(False)
    tout, (tta, ttb, ttc) = run(True)
    np.testing.assert_allclose(out.to_numpy(), tout.detach().numpy(), rtol=1e-6, atol=1e-6)
    g = rng.normal(0, 1, (4, 3)).astype(np.float32)
    (out * T.tensor(g)).sum().backward()
    (tout * torch.tensor(g)).sum().backward()
    for x, tx in ((ta, tta), (tb, ttb), (tc, ttc)):
        np.testing.assert_allclose(x.grad, tx.grad.numpy(), rtol=1e-5, atol=1e-6)

    # 1-D input broadcast
    c1 = rng.normal(0, .4, (3,)).astype(np.float32)
    o1 = T.addmm(T.tensor(c1), T.tensor(a.copy()), T.tensor(b.copy())).to_numpy()
    t1 = torch.addmm(torch.tensor(c1), torch.tensor(a), torch.tensor(b)).numpy()
    np.testing.assert_allclose(o1, t1, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------- outer
def test_outer_matches_torch():
    rng = np.random.default_rng(4)
    a = rng.normal(0, .5, (4,)).astype(np.float32)
    b = rng.normal(0, .5, (3,)).astype(np.float32)
    ta = T.tensor(a.copy(), requires_grad=True)
    tb = T.tensor(b.copy(), requires_grad=True)
    out = T.outer(ta, tb)
    tta = torch.tensor(a.copy(), requires_grad=True)
    ttb = torch.tensor(b.copy(), requires_grad=True)
    tout = torch.outer(tta, ttb)
    np.testing.assert_allclose(out.to_numpy(), tout.detach().numpy(), rtol=1e-6, atol=1e-6)
    g = rng.normal(0, 1, (4, 3)).astype(np.float32)
    (out * T.tensor(g)).sum().backward()
    (tout * torch.tensor(g)).sum().backward()
    np.testing.assert_allclose(ta.grad, tta.grad.numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(tb.grad, ttb.grad.numpy(), rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------- tensordot
@pytest.mark.parametrize("sa,sb,dims", [
    ((3, 4), (4, 5), 1),
    ((2, 3, 4), (3, 4, 6), 2),
    ((2, 3, 4), (4, 5, 3), ([2, 1], [0, 2])),
    ((4, 3), (5, 4), ([0], [1])),
    ((2, 3), (4, 5), 0),
])
def test_tensordot_matches_torch(sa, sb, dims):
    rng = np.random.default_rng(5)
    a = rng.normal(0, .4, sa).astype(np.float32)
    b = rng.normal(0, .4, sb).astype(np.float32)
    ta = T.tensor(a.copy(), requires_grad=True)
    tb = T.tensor(b.copy(), requires_grad=True)
    out = T.tensordot(ta, tb, dims=dims)
    tta = torch.tensor(a.copy(), requires_grad=True)
    ttb = torch.tensor(b.copy(), requires_grad=True)
    tout = torch.tensordot(tta, ttb, dims=dims)
    assert tuple(out.shape) == tuple(tout.shape)
    np.testing.assert_allclose(out.to_numpy(), tout.detach().numpy(), rtol=1e-6, atol=1e-6)
    g = rng.normal(0, 1, tuple(tout.shape)).astype(np.float32)
    (out * T.tensor(g)).sum().backward()
    (tout * torch.tensor(g)).sum().backward()
    np.testing.assert_allclose(ta.grad, tta.grad.numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(tb.grad, ttb.grad.numpy(), rtol=1e-5, atol=1e-6)
