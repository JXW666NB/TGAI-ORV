# -*- coding: utf-8 -*-
"""R107 / M2 batch 8: comparisons / logic / order stats / NaN-aware reductions / *_like
vs torch 2.13 CPU oracle."""
import os
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402


VALS = np.array([3.0, 1.0, 2.0, 1.0, -4.0, 0.5], np.float32)


def test_comparisons_match_torch():
    a = np.array([1.0, 2.0, 3.0, np.nan, -1.0], np.float32)
    b = np.array([2.0, 2.0, 1.0, 2.0, -1.0], np.float32)
    ta, tb = T.tensor(a), T.tensor(b)
    xa, xb = torch.tensor(a), torch.tensor(b)
    for nm in ("gt", "ge", "lt", "le", "eq", "ne"):
        r = getattr(T, nm)(ta, tb)
        tr = getattr(torch, nm)(xa, xb)
        assert r.to_numpy().dtype == bool
        np.testing.assert_array_equal(r.to_numpy(), tr.numpy(), err_msg=nm)
        # scalar other
        r2 = getattr(T, nm)(ta, 2.0)
        tr2 = getattr(torch, nm)(xa, 2.0)
        np.testing.assert_array_equal(r2.to_numpy(), tr2.numpy(), err_msg=nm + " scalar")


def test_logical_ops_match_torch():
    a = np.array([1.0, 0.0, 2.5, 0.0], np.float32)
    b = np.array([0.0, 0.0, 1.0, 3.0], np.float32)
    ta, tb = T.tensor(a), T.tensor(b)
    xa, xb = torch.tensor(a), torch.tensor(b)
    for nm in ("logical_and", "logical_or", "logical_xor"):
        r = getattr(T, nm)(ta, tb)
        tr = getattr(torch, nm)(xa, xb)
        assert r.to_numpy().dtype == bool
        np.testing.assert_array_equal(r.to_numpy(), tr.numpy(), err_msg=nm)
    r = T.logical_not(ta)
    np.testing.assert_array_equal(r.to_numpy(), torch.logical_not(xa).numpy())
    assert T.any(ta) == bool(torch.any(xa).item())
    assert T.all(ta) == bool(torch.all(xa).item())
    assert T.all(T.tensor(np.array([1.0, 2.0], np.float32))) is True
    # dim forms
    m = np.array([[1.0, 0.0], [1.0, 1.0]], np.float32)
    tm = T.tensor(m)
    np.testing.assert_array_equal(T.any(tm, dim=1).to_numpy(), torch.any(torch.tensor(m), dim=1).numpy())
    np.testing.assert_array_equal(T.all(tm, dim=1).to_numpy(), torch.all(torch.tensor(m), dim=1).numpy())
    np.testing.assert_array_equal(T.any(tm, dim=0, keepdim=True).to_numpy(),
                                  torch.any(torch.tensor(m), dim=0, keepdim=True).numpy())


def test_nansum_nanmean_forward_and_grad():
    x = np.array([1.0, np.nan, 3.0, -2.0], np.float32)
    t = T.tensor(x.copy(), requires_grad=True)
    y = T.nansum(t)
    np.testing.assert_allclose(y.to_numpy(), torch.nansum(torch.tensor(x)).numpy(), rtol=1e-6)
    y.backward()
    # gradient: 1 for non-NaN, 0 for NaN
    np.testing.assert_array_equal(t.grad, np.array([1., 0., 1., 1.], np.float32))

    t2 = T.tensor(x.copy(), requires_grad=True)
    m = T.nanmean(t2)
    np.testing.assert_allclose(m.to_numpy(), torch.nanmean(torch.tensor(x)).numpy(), rtol=1e-6)
    m.backward()
    np.testing.assert_allclose(t2.grad, np.array([1/3, 0., 1/3, 1/3], np.float32), rtol=1e-6)

    # dim forms
    x2 = np.array([[1.0, np.nan, 3.0], [np.nan, np.nan, np.nan]], np.float32)
    t3 = T.tensor(x2)
    np.testing.assert_allclose(T.nansum(t3, dim=1).to_numpy(),
                               torch.nansum(torch.tensor(x2), dim=1).numpy(), rtol=1e-6)
    nm = T.nanmean(t3, dim=1).to_numpy()
    tnm = torch.nanmean(torch.tensor(x2), dim=1).numpy()
    assert np.allclose(nm[0], tnm[0], rtol=1e-6) and np.isnan(nm[1])
    # all-nan nansum -> 0
    assert T.nansum(T.tensor(np.array([np.nan, np.nan], np.float32))).to_numpy() == 0.0


def test_nanmean_all_nan_slice_gradient_matches_torch():
    """torch: nanmean 全 NaN 切片梯度为 NaN（0/0），不是 0。"""
    x = np.array([[np.nan, np.nan], [1.0, np.nan]], np.float32)
    a = T.tensor(x.copy(), requires_grad=True)
    y = T.nanmean(a, dim=1)
    y.backward(np.array([1.0, 2.0], np.float32))
    b = torch.tensor(x.copy(), requires_grad=True)
    ty = torch.nanmean(b, dim=1)
    ty.backward(torch.tensor([1.0, 2.0]))
    np.testing.assert_allclose(a.grad, b.grad.numpy(), equal_nan=True)
    a2 = T.tensor(np.array([np.nan, np.nan], np.float32), requires_grad=True)
    T.nanmean(a2).backward()
    assert np.isnan(a2.grad).all()


def test_kthvalue_matches_torch():
    t = T.tensor(VALS)
    x = torch.tensor(VALS)
    for k in (1, 2, 3, 6):
        r = T.kthvalue(t, k)
        tr = torch.kthvalue(x, k)
        assert np.isclose(float(r.values.to_numpy()), float(tr.values.item()))
        assert int(r.indices.to_numpy()) == int(tr.indices.item())

    m = np.array([[3.0, 1.0, 2.0], [1.0, 5.0, 4.0]], np.float32)
    r = T.kthvalue(T.tensor(m), 2, dim=1)
    tr = torch.kthvalue(torch.tensor(m), 2, dim=1)
    np.testing.assert_allclose(r.values.to_numpy(), tr.values.numpy())
    np.testing.assert_array_equal(r.indices.to_numpy(), tr.indices.numpy())
    assert tuple(r.values.shape) == (2,)
    # keepdim
    rk = T.kthvalue(T.tensor(m), 2, dim=1, keepdim=True)
    trk = torch.kthvalue(torch.tensor(m), 2, dim=1, keepdim=True)
    assert tuple(rk.values.shape) == tuple(trk.values.shape) == (2, 1)

    # gradient flows to the k-th element
    tg = T.tensor(m.copy(), requires_grad=True)
    v = T.kthvalue(tg, 2, dim=1).values
    (v * T.tensor(np.array([2.0, 3.0], np.float32))).sum().backward()
    want = np.zeros_like(m)
    want[0, 2] = 2.0          # row0 [3,1,2]: 2nd smallest = 2 at idx 2
    want[1, 2] = 3.0          # row1 [1,5,4]: 2nd smallest = 4 at idx 2
    np.testing.assert_allclose(tg.grad, want)
    with pytest.raises(IndexError):
        T.kthvalue(t, 0)
    with pytest.raises(IndexError):
        T.kthvalue(t, 7)


def test_median_matches_torch():
    t = T.tensor(VALS)
    x = torch.tensor(VALS)
    np.testing.assert_allclose(T.median(t).to_numpy(), torch.median(x).numpy(), rtol=1e-6)
    # even count -> lower middle (torch semantics): sorted [ -4,0.5,1,1,2,3 ] -> 1
    ev = np.array([1.0, 2.0, 3.0, 4.0], np.float32)
    assert float(T.median(T.tensor(ev)).to_numpy()) == float(torch.median(torch.tensor(ev)))
    m = np.array([[3.0, 1.0, 2.0], [1.0, 5.0, 4.0]], np.float32)
    r = T.median(T.tensor(m), dim=1)
    tr = torch.median(torch.tensor(m), dim=1)
    np.testing.assert_allclose(r.values.to_numpy(), tr.values.numpy())
    np.testing.assert_array_equal(r.indices.to_numpy(), tr.indices.numpy())
    # gradient: goes to median position
    tg = T.tensor(VALS.copy(), requires_grad=True)
    T.median(tg).backward()
    assert np.count_nonzero(tg.grad) == 1 and tg.grad.sum() == 1.0


def test_nanmedian_nanquantile():
    x = np.array([1.0, np.nan, 3.0, 2.0], np.float32)
    t = T.tensor(x)
    tv = torch.tensor(x)
    np.testing.assert_allclose(T.nanmedian(t).to_numpy(), torch.nanmedian(tv).numpy(), rtol=1e-6)
    np.testing.assert_allclose(T.nanquantile(t, 0.5).to_numpy(),
                               torch.nanquantile(tv, 0.5).numpy(), rtol=1e-6)
    np.testing.assert_allclose(T.nanquantile(t, 0.25).to_numpy(),
                               torch.nanquantile(tv, 0.25).numpy(), rtol=1e-6)


def test_quantile_matches_torch():
    t = T.tensor(VALS)
    x = torch.tensor(VALS)
    for q in (0.0, 0.25, 0.5, 0.75, 1.0):
        np.testing.assert_allclose(T.quantile(t, q).to_numpy(),
                                   torch.quantile(x, q).numpy(), rtol=1e-6, atol=1e-7)
    qs = np.array([0.25, 0.75], np.float32)
    np.testing.assert_allclose(T.quantile(t, T.tensor(qs)).to_numpy(),
                               torch.quantile(x, torch.tensor(qs)).numpy(), rtol=1e-6)
    m = np.arange(6, dtype=np.float32).reshape(2, 3)
    np.testing.assert_allclose(T.quantile(T.tensor(m), 0.5, dim=1).to_numpy(),
                               torch.quantile(torch.tensor(m), 0.5, dim=1).numpy(), rtol=1e-6)
    with pytest.raises(RuntimeError):
        T.quantile(t, 1.5)


def test_masked_fill_equal_like_creators():
    a = np.array([-1.0, 2.0, 0.0, 3.0], np.float32)
    mask = np.array([True, False, True, False])
    ta = T.tensor(a.copy(), requires_grad=True)
    y = T.functional.masked_fill(ta, mask, 7.0)
    np.testing.assert_array_equal(y.to_numpy(), torch.masked_fill(torch.tensor(a), torch.tensor(mask), 7.0).numpy())
    g = np.array([1.0, 2.0, 3.0, 4.0], np.float32)
    (y * T.tensor(g)).sum().backward()
    np.testing.assert_array_equal(ta.grad, np.array([0.0, 2.0, 0.0, 4.0], np.float32))

    assert T.equal(T.tensor(a), T.tensor(a)) is True
    assert T.equal(T.tensor(a), T.tensor(a[:2])) is False
    assert T.equal(T.tensor(a[:1]), T.tensor(a[1:2])) is False

    t = T.tensor(np.arange(6, dtype=np.float32).reshape(2, 3))
    np.testing.assert_array_equal(T.zeros_like(t).to_numpy(), np.zeros((2, 3), np.float32))
    np.testing.assert_array_equal(T.ones_like(t).to_numpy(), np.ones((2, 3), np.float32))
    np.testing.assert_array_equal(T.full_like(t, 5).to_numpy(), np.full((2, 3), 5.0, np.float32))
    assert T.empty_like(t).shape == (2, 3)
    assert T.zeros_like(T.tensor(a), requires_grad=True).requires_grad is True


def test_tensor_methods_exposed():
    x = T.tensor(VALS.copy())
    for nm in ("gt", "ge", "lt", "le", "eq", "ne", "logical_and", "logical_or", "logical_xor",
               "logical_not", "nanmean", "nansum", "kthvalue", "median", "nanmedian",
               "nanquantile", "quantile", "zeros_like", "ones_like", "full_like", "empty_like"):
        assert callable(getattr(x, nm)), "Tensor.%s 缺失" % nm
        assert callable(getattr(T.functional, nm)), "functional.%s 缺失" % nm
    assert callable(T.any) and callable(T.all) and callable(T.equal)
