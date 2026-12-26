# -*- coding: utf-8 -*-
"""R154: CUDA host-fallback for stats order ops: kthvalue / median / quantile / nanquantile.

kthvalue/median values 可微 (grad scatter); quantile/nanquantile 无梯度. Skip when no CUDA device.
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

X = np.array([[3.0, 1.0, 2.0], [0.5, 4.0, -1.0]], np.float32)


@CUDA
def test_cuda_kthvalue_values_indices_and_grad():
    torch = pytest.importorskip("torch")
    for k in (1, 2, 3):
        for keepdim in (False, True):
            x = T.tensor(X.copy(), requires_grad=True).cuda()
            v, i = T.kthvalue(x, k, dim=1, keepdim=keepdim)
            assert v.device == "cuda" and i.device == "cuda"
            tx = torch.tensor(X, requires_grad=True, device="cuda")
            tv, ti = torch.kthvalue(tx, k, dim=1, keepdim=keepdim)
            np.testing.assert_allclose(v.to_numpy(), tv.detach().cpu().numpy())
            np.testing.assert_array_equal(i.to_numpy(), ti.cpu().numpy())
            w = np.random.default_rng(k).normal(size=tuple(tv.shape)).astype(np.float32)
            (v * T.tensor(w).cuda()).sum().backward()
            (tv * torch.from_numpy(w).cuda()).sum().backward()
            np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)


@CUDA
def test_cuda_median_global_and_dim():
    torch = pytest.importorskip("torch")
    x = T.tensor(X.copy(), requires_grad=True).cuda()
    m = T.median(x)
    assert m.device == "cuda" and tuple(m.shape) == ()
    tx = torch.tensor(X, requires_grad=True, device="cuda")
    tm = torch.median(tx)
    np.testing.assert_allclose(float(m.to_numpy()), float(tm.detach().cpu()))
    m.backward()
    tm.backward()
    np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)

    x2 = T.tensor(X.copy(), requires_grad=True).cuda()
    v, i = T.median(x2, dim=1)
    assert v.device == "cuda" and i.device == "cuda"
    tx2 = torch.tensor(X, requires_grad=True, device="cuda")
    tv, ti = torch.median(tx2, dim=1)
    np.testing.assert_allclose(v.to_numpy(), tv.detach().cpu().numpy())
    np.testing.assert_array_equal(i.to_numpy(), ti.cpu().numpy())
    w = np.array([0.7, -1.3], np.float32)
    (v * T.tensor(w).cuda()).sum().backward()
    (tv * torch.from_numpy(w).cuda()).sum().backward()
    np.testing.assert_allclose(x2.grad.to_numpy(), tx2.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)


@CUDA
def test_cuda_quantile_and_nanquantile():
    torch = pytest.importorskip("torch")
    x = T.tensor(X.copy()).cuda()
    tx = torch.tensor(X, device="cuda")
    q = T.quantile(x, 0.5)
    assert q.device == "cuda"
    np.testing.assert_allclose(float(q.to_numpy()), float(torch.quantile(tx, 0.5).cpu()), rtol=1e-5)
    qd = T.quantile(x, 0.25, dim=1)
    assert qd.device == "cuda"
    np.testing.assert_allclose(qd.to_numpy(), torch.quantile(tx, 0.25, dim=1).cpu().numpy(), rtol=1e-5)
    qa = T.quantile(x, T.tensor(np.array([0.25, 0.75], np.float32)).cuda())
    assert qa.device == "cuda"
    np.testing.assert_allclose(qa.to_numpy(), np.quantile(X, [0.25, 0.75]), rtol=1e-5)

    xn = np.array([[3.0, 1.0, np.nan], [0.5, 4.0, -1.0]], np.float32)
    nq = T.nanquantile(T.tensor(xn.copy()).cuda(), 0.5)
    assert nq.device == "cuda"
    np.testing.assert_allclose(float(nq.to_numpy()),
                               float(torch.nanquantile(torch.tensor(xn).cuda(), 0.5).cpu()), rtol=1e-5)
