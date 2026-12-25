# -*- coding: utf-8 -*-
"""R131: misc ops vs torch — cummax/cummin, trace, argwhere, clip, signbit, triu/tril_indices, block_diag,
trapezoid, lgamma, digamma, erfinv, sinc, i0, histc, bucketize."""
import numpy as np
import pytest
import torch

import tgai_go.train as T

X = np.array([[1.0, 3.0, 2.0], [4.0, 0.0, 5.0]], np.float32)


def test_cummax_cummin():
    x = T.tensor(X.copy()); tx = torch.tensor(X)
    for dim in (0, 1, -1):
        r = T.cummax(x, dim); tr = torch.cummax(tx, dim)
        np.testing.assert_array_equal(r.values.to_numpy(), tr.values.numpy())
        np.testing.assert_array_equal(r.indices.to_numpy(), tr.indices.numpy())
        assert str(r.indices.dtype) == "torch.int64"
        r2 = T.cummin(x, dim); tr2 = torch.cummin(tx, dim)
        np.testing.assert_array_equal(r2.values.to_numpy(), tr2.values.numpy())
        np.testing.assert_array_equal(r2.indices.to_numpy(), tr2.indices.numpy())
    v, i = T.cummax(x, 1)             # unpackable like torch
    assert tuple(v.shape) == tuple(i.shape) == (2, 3)
    # ties → keep earliest index (torch: strict >)
    t = T.tensor(np.array([2.0, 2.0, 1.0], np.float32))
    r = T.cummax(t, 0)
    np.testing.assert_array_equal(r.indices.to_numpy(), torch.cummax(torch.tensor([2.0, 2.0, 1.0]), 0).indices.numpy())


def test_trace_argwhere_clip_signbit():
    a = T.tensor(np.array([[1.0, 2.0], [3.0, 4.0]], np.float32))
    assert abs(float(T.trace(a).to_numpy()) - 5.0) < 1e-6
    assert abs(torch.trace(torch.tensor([[1.0, 2.0], [3.0, 4.0]])).item() - 5.0) < 1e-6
    with pytest.raises(RuntimeError):
        T.trace(T.tensor(np.ones(3, np.float32)))
    aw = T.argwhere(T.tensor(np.array([[0.0, 1.0], [1.0, 0.0]], np.float32)))
    np.testing.assert_array_equal(aw.to_numpy(), torch.argwhere(torch.tensor([[0, 1], [1, 0]])).numpy())
    assert str(aw.dtype) == "torch.int64"
    assert tuple(T.argwhere(T.tensor(np.zeros((2, 2), np.float32))).shape) == (0, 2)
    arr = np.array([-1.0, 2.0, 5.0], np.float32)
    np.testing.assert_array_equal(T.clip(T.tensor(arr.copy()), 0.0, 3.0).to_numpy(), torch.clip(torch.tensor(arr), 0.0, 3.0).numpy())
    np.testing.assert_array_equal(T.clip(T.tensor(arr.copy()), min=0.0).to_numpy(), torch.clip(torch.tensor(arr), min=0.0).numpy())
    np.testing.assert_array_equal(T.tensor(arr.copy()).clip(0.0, 3.0).to_numpy(), torch.clip(torch.tensor(arr), 0.0, 3.0).numpy())
    sb = T.signbit(T.tensor(np.array([-1.0, 0.0, 2.0, -0.0], np.float32)))
    np.testing.assert_array_equal(sb.to_numpy(), torch.signbit(torch.tensor([-1.0, 0.0, 2.0, -0.0])).numpy())
    assert str(sb.dtype) == "torch.bool"


def test_tri_indices_block_diag_trapezoid():
    for off in (0, 1, -1):
        np.testing.assert_array_equal(T.triu_indices(3, 4, off).to_numpy(), torch.triu_indices(3, 4, off).numpy())
        np.testing.assert_array_equal(T.tril_indices(3, 4, off).to_numpy(), torch.tril_indices(3, 4, off).numpy())
    A = np.array([[1.0, 2.0], [3.0, 4.0]], np.float32); B = np.array([[5.0]], np.float32)
    np.testing.assert_allclose(T.block_diag(T.tensor(A.copy()), T.tensor(B.copy())).to_numpy(),
                               torch.block_diag(torch.tensor(A), torch.tensor(B)).numpy())
    y = np.array([1.0, 2.0, 3.0], np.float32)
    np.testing.assert_allclose(T.trapezoid(T.tensor(y.copy()), dx=0.5).to_numpy(), torch.trapezoid(torch.tensor(y), dx=0.5).item(), rtol=1e-6)
    xg = np.array([0.0, 1.0, 2.0], np.float32)
    np.testing.assert_allclose(T.trapezoid(T.tensor(y.copy()), x=T.tensor(xg.copy())).to_numpy(),
                               torch.trapezoid(torch.tensor(y), x=torch.tensor(xg)).item(), rtol=1e-6)
    # 2-D along dim=1
    Y = np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 4.0]], np.float32)
    np.testing.assert_allclose(T.trapezoid(T.tensor(Y.copy()), dim=1).to_numpy(),
                               torch.trapezoid(torch.tensor(Y), dim=1).numpy(), rtol=1e-6)


def test_special_functions():
    a = np.array([0.5, 1.0, 2.0, 3.0], np.float32)
    np.testing.assert_allclose(T.lgamma(T.tensor(np.array([1.0, 2.0, 3.5, 10.0], np.float32))).to_numpy(),
                               torch.lgamma(torch.tensor([1.0, 2.0, 3.5, 10.0])).numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(T.digamma(T.tensor(np.array([1.0, 2.0, 3.5, 10.0], np.float32))).to_numpy(),
                               torch.digamma(torch.tensor([1.0, 2.0, 3.5, 10.0])).numpy(), rtol=1e-5, atol=1e-6)
    e = np.array([0.0, 0.5, -0.5, 0.9], np.float32)
    np.testing.assert_allclose(T.erfinv(T.tensor(e.copy())).to_numpy(), torch.erfinv(torch.tensor(e)).numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(T.sinc(T.tensor(a.copy())).to_numpy(), torch.sinc(torch.tensor(a)).numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(T.i0(T.tensor(a.copy())).to_numpy(), torch.i0(torch.tensor(a)).numpy(), rtol=1e-5, atol=1e-6)
    # sinc(0)=1; erfinv domain edges
    assert abs(float(T.sinc(T.tensor(np.array([0.0], np.float32))).to_numpy()[0]) - 1.0) < 1e-7
    eg = T.erfinv(T.tensor(np.array([1.0, -1.0], np.float32))).to_numpy()
    assert np.isinf(eg).all()


def test_histc_and_bucketize():
    v = np.array([1.0, 2.0, 2.0, 5.0], np.float32)
    np.testing.assert_allclose(T.histc(T.tensor(v.copy()), bins=2, min=0.0, max=6.0).to_numpy(),
                               torch.histc(torch.tensor(v), bins=2, min=0.0, max=6.0).numpy())
    np.testing.assert_allclose(T.histc(T.tensor(v.copy()), bins=4).to_numpy(),
                               torch.histc(torch.tensor(v), bins=4).numpy())
    # max value goes into last bin (torch: [min, max] inclusive at max)
    np.testing.assert_allclose(T.histc(T.tensor(v.copy()), bins=5, min=1.0, max=5.0).to_numpy(),
                               torch.histc(torch.tensor(v), bins=5, min=1.0, max=5.0).numpy())
    b = np.array([2.0, 6.0, 8.0], np.float32); q = np.array([1.0, 5.0, 10.0, 2.0, 8.0], np.float32)
    for right in (False, True):
        np.testing.assert_array_equal(T.bucketize(T.tensor(q.copy()), T.tensor(b.copy()), right=right).to_numpy(),
                                      torch.bucketize(torch.tensor(q), torch.tensor(b), right=right).numpy())


def test_exports():
    for nm in ("cummax", "cummin", "trace", "argwhere", "clip", "signbit", "triu_indices", "tril_indices",
               "block_diag", "trapezoid", "lgamma", "digamma", "erfinv", "sinc", "i0", "histc", "bucketize"):
        assert callable(getattr(T, nm)), "T." + nm
        assert callable(getattr(T.functional, nm)), "functional." + nm
    x = T.tensor(X.copy())
    for nm in ("cummax", "cummin", "trace", "argwhere", "clip", "signbit", "trapezoid", "lgamma", "digamma",
               "erfinv", "sinc", "i0", "histc", "bucketize"):
        assert callable(getattr(x, nm)), "Tensor." + nm
