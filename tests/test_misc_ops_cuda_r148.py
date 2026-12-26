# -*- coding: utf-8 -*-
"""R148: remaining misc_ops get CUDA results via host-numpy fallback (same values as CPU, CUDA shell).

lgamma / digamma / erfinv / sinc / i0 / histc / cummax / cummin.
Semantics = CPU path (constants, no autograd); device is now CUDA (and dtype for cummax indices int64).
Skip when no CUDA device.
"""
import numpy as np
import pytest

import tgai_go.train as T


def _has_cuda():
    try:
        rt = T._cuda()
        return bool(rt is not None and rt.free_device_bytes() is not None)
    except Exception:
        return False


CUDA = pytest.mark.skipif(not _has_cuda(), reason="没有可用 CUDA 设备")

X = np.array([[0.5, 1.0, 2.0], [3.5, 0.25, 1.5]], np.float32)
U = np.array([[0.1, -0.3, 0.5], [0.7, -0.2, 0.9]], np.float32)   # erfinv 值域 (-1,1)


@CUDA
def test_cuda_special_functions_match_cpu():
    xc = T.tensor(X.copy())
    x = T.tensor(X.copy()).cuda()
    uc = T.tensor(U.copy())
    u = T.tensor(U.copy()).cuda()
    for nm, a, b in (
            ("lgamma", T.lgamma(x), T.lgamma(xc)),
            ("digamma", T.digamma(x), T.digamma(xc)),
            ("erfinv", T.erfinv(u), T.erfinv(uc)),
            ("sinc", T.sinc(x), T.sinc(xc)),
            ("i0", T.i0(x), T.i0(xc))):
        assert a.device == "cuda", nm
        np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), rtol=1e-6, atol=1e-6, err_msg=nm)


@CUDA
def test_cuda_histc_matches_cpu():
    xc = T.tensor(X.copy())
    x = T.tensor(X.copy()).cuda()
    h = T.histc(x, bins=5, min=0.0, max=4.0)
    hc = T.histc(xc, bins=5, min=0.0, max=4.0)
    assert h.device == "cuda"
    np.testing.assert_allclose(h.to_numpy(), hc.to_numpy())


@CUDA
def test_cuda_cummax_cummin_match_cpu():
    for nm in ("cummax", "cummin"):
        fn = getattr(T, nm)
        rc = fn(T.tensor(X.copy()), dim=1)
        r = fn(T.tensor(X.copy()).cuda(), dim=1)
        assert r.values.device == "cuda" and r.indices.device == "cuda", nm
        np.testing.assert_allclose(r.values.to_numpy(), rc.values.to_numpy())
        np.testing.assert_array_equal(r.indices.to_numpy(), rc.indices.to_numpy())
        assert r.indices.to_numpy().dtype == np.int64
