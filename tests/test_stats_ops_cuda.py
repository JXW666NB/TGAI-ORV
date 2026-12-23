# -*- coding: utf-8 -*-
"""R110: R107 stats ops on CUDA — nansum / nanmean (dim/keepdim) + *_like + equal.

CUDA path: nan_to_zero / notnan kernels (cuda.py `_R110_NAN_KERNELS`) composed with ORV
CUDA sum / division; CPU numpy path is the fallback. Skips when no CUDA device.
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

X = np.array([[1.0, np.nan, 3.0], [4.0, 5.0, 6.0]], np.float32)
X_ALLNAN = np.array([[np.nan, np.nan, np.nan], [1.0, np.nan, 2.0]], np.float32)


@CUDA
def test_cuda_nansum_matches_torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch 没有 CUDA")
    for arr in (X, X_ALLNAN):
        for kw in ({}, {"dim": 1}, {"dim": 0}, {"dim": 1, "keepdim": True}, {"dim": 0, "keepdim": True}):
            a = T.tensor(arr.copy()).cuda(); a.requires_grad = True
            b = torch.tensor(arr.copy(), requires_grad=True, device="cuda")
            o = T.nansum(a, **kw); t = torch.nansum(b, **kw)
            assert tuple(o.shape) == tuple(t.shape), kw
            assert o.device == "cuda"
            np.testing.assert_allclose(o.to_numpy(), t.detach().cpu().numpy(), rtol=1e-6, atol=1e-7,
                                       equal_nan=True)
            g = np.random.default_rng(3).normal(size=tuple(t.shape)).astype(np.float32)
            o.backward(T.tensor(g.copy()).cuda())
            t.backward(torch.tensor(g.copy(), device="cuda"))
            np.testing.assert_allclose(a.grad.to_numpy(), b.grad.detach().cpu().numpy(),
                                       rtol=1e-5, atol=1e-6, equal_nan=True, err_msg=str(kw))


@CUDA
def test_cuda_nanmean_matches_torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch 没有 CUDA")
    for arr in (X, X_ALLNAN):
        for kw in ({}, {"dim": 1}, {"dim": 0}, {"dim": 1, "keepdim": True}):
            a = T.tensor(arr.copy()).cuda(); a.requires_grad = True
            b = torch.tensor(arr.copy(), requires_grad=True, device="cuda")
            o = T.nanmean(a, **kw); t = torch.nanmean(b, **kw)
            assert tuple(o.shape) == tuple(t.shape), kw
            np.testing.assert_allclose(o.to_numpy(), t.detach().cpu().numpy(), rtol=1e-6, atol=1e-7,
                                       equal_nan=True, err_msg=str(kw))
            g = np.random.default_rng(5).normal(size=tuple(t.shape)).astype(np.float32)
            o.backward(T.tensor(g.copy()).cuda())
            t.backward(torch.tensor(g.copy(), device="cuda"))
            np.testing.assert_allclose(a.grad.to_numpy(), b.grad.detach().cpu().numpy(),
                                       rtol=1e-5, atol=1e-6, equal_nan=True, err_msg=str(kw))


@CUDA
def test_cuda_all_nan_gradient_is_nan_like_torch():
    """torch: nanmean 全 NaN 切片梯度为 NaN（0/0），不是 0。"""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch 没有 CUDA")
    arr = np.array([[np.nan, np.nan, np.nan], [1.0, np.nan, 2.0]], np.float32)
    a = T.tensor(arr.copy()).cuda(); a.requires_grad = True
    b = torch.tensor(arr.copy(), requires_grad=True, device="cuda")
    o = T.nanmean(a, dim=1); t = torch.nanmean(b, dim=1)
    o.backward(T.tensor(np.array([1.0, 2.0], np.float32)).cuda())
    t.backward(torch.tensor([1.0, 2.0], device="cuda"))
    gv = a.grad.to_numpy()
    assert np.isnan(gv[0]).all(), gv
    np.testing.assert_allclose(gv[1], b.grad.detach().cpu().numpy()[1], rtol=1e-6, atol=1e-7, equal_nan=True)


@CUDA
def test_cuda_like_creators_and_equal():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch 没有 CUDA")
    x = T.tensor(np.arange(6, dtype=np.float32).reshape(2, 3)).cuda()
    z = T.zeros_like(x); o = T.ones_like(x); f = T.full_like(x, 5.0); e = T.empty_like(x)
    for y, ref in ((z, np.zeros((2, 3), np.float32)), (o, np.ones((2, 3), np.float32)),
                   (f, np.full((2, 3), 5.0, np.float32)), (e, np.zeros((2, 3), np.float32))):
        assert y.device == "cuda", y.device
        assert tuple(y.shape) == (2, 3)
        np.testing.assert_array_equal(y.to_numpy(), ref)
    zz = T.zeros_like(x, requires_grad=True)
    assert zz.requires_grad is True and zz.device == "cuda"

    assert T.equal(x, T.tensor(np.arange(6, dtype=np.float32).reshape(2, 3)).cuda()) is True
    assert T.equal(x, T.tensor(np.zeros((2, 3), np.float32)).cuda()) is False
    assert T.equal(x, T.tensor(np.zeros((3,), np.float32)).cuda()) is False

@CUDA
def test_cuda_comparisons_return_bool_cuda_tensors():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch 没有 CUDA")
    a_np = np.array([1., 2., 3., np.nan, -1., 2.], np.float32)
    b_np = np.array([2., 2., 1., 2., -1., np.nan], np.float32)
    a = T.tensor(a_np.copy()).cuda(); b = T.tensor(b_np.copy()).cuda()
    ta = torch.tensor(a_np, device="cuda"); tb = torch.tensor(b_np, device="cuda")
    for nm in ("gt", "ge", "lt", "le", "eq", "ne"):
        r = getattr(T, nm)(a, b)
        tr = getattr(torch, nm)(ta, tb)
        assert r.device == "cuda" and str(r.dtype) == "torch.bool", (nm, r.dtype)
        arr = r.to_numpy()
        assert arr.dtype == bool
        np.testing.assert_array_equal(arr, tr.cpu().numpy(), err_msg=nm)
        # scalar other
        rs = getattr(T, nm)(a, 2.0)
        np.testing.assert_array_equal(rs.to_numpy(), getattr(torch, nm)(ta, 2.0).cpu().numpy())
    # broadcast tensor-vs-tensor
    x = T.tensor(np.arange(6., dtype=np.float32).reshape(2, 3)).cuda()
    y = T.tensor(np.array([1., 2., 3.], np.float32)).cuda()
    r = T.gt(x, y)
    tr = torch.gt(torch.arange(6., device="cuda").reshape(2, 3),
                  torch.tensor([1., 2., 3.], device="cuda"))
    assert tuple(r.shape) == (2, 3)
    np.testing.assert_array_equal(r.to_numpy(), tr.cpu().numpy())


@CUDA
def test_cuda_logical_ops_return_bool():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch 没有 CUDA")
    la = T.tensor(np.array([1., 0., 2.5, 0.], np.float32)).cuda()
    lb = T.tensor(np.array([0., 0., 1., 3.], np.float32)).cuda()
    tla = torch.tensor([1., 0., 2.5, 0.], device="cuda")
    tlb = torch.tensor([0., 0., 1., 3.], device="cuda")
    for nm in ("logical_and", "logical_or", "logical_xor"):
        r = getattr(T, nm)(la, lb); tr = getattr(torch, nm)(tla, tlb)
        assert r.device == "cuda" and str(r.dtype) == "torch.bool"
        np.testing.assert_array_equal(r.to_numpy(), tr.cpu().numpy(), err_msg=nm)
    r = T.logical_not(la); tr = torch.logical_not(tla)
    assert str(r.dtype) == "torch.bool"
    np.testing.assert_array_equal(r.to_numpy(), tr.cpu().numpy())
    # scalar other
    r = T.logical_and(la, 1.0)
    np.testing.assert_array_equal(r.to_numpy(), torch.logical_and(tla, tla.bool()).cpu().numpy())


@CUDA
def test_cuda_any_all():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch 没有 CUDA")
    m = np.array([[1., 0.], [1., 1.]], np.float32)
    mm = T.tensor(m.copy()).cuda(); tm = torch.tensor(m, device="cuda")
    assert T.any(mm) is True and T.all(mm) is False
    assert T.any(mm) == bool(torch.any(tm).item())
    assert T.all(mm) == bool(torch.all(tm).item())
    for nm in ("any", "all"):
        r = getattr(T, nm)(mm, dim=1); tr = getattr(torch, nm)(tm, dim=1)
        assert r.device == "cuda" and str(r.dtype) == "torch.bool"
        np.testing.assert_array_equal(r.to_numpy(), tr.cpu().numpy(), err_msg=nm)
        rk = getattr(T, nm)(mm, dim=0, keepdim=True); trk = getattr(torch, nm)(tm, dim=0, keepdim=True)
        assert tuple(rk.shape) == tuple(trk.shape)
        np.testing.assert_array_equal(rk.to_numpy(), trk.cpu().numpy(), err_msg=nm + " keepdim")
    z = T.tensor(np.array([0., 0.], np.float32)).cuda()
    assert T.any(z) is False and T.all(z) is False
    n = T.tensor(np.array([np.nan, 1.], np.float32)).cuda()
    assert T.any(n) is True
    # all over a zero-length reduced dim is True (torch)
    e2 = T.tensor(np.zeros((2, 0), np.float32)).cuda()
    np.testing.assert_array_equal(T.all(e2, dim=1).to_numpy(), np.array([True, True]))


@CUDA
def test_cuda_masked_fill_bool_mask_and_grad():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch 没有 CUDA")
    a_np = np.array([-1.0, 2.0, 0.0, 3.0], np.float32)
    a = T.tensor(a_np.copy()).cuda(); a.requires_grad = True
    mask = T.gt(a, 0.0)                     # bool CUDA mask from comparison
    y = T.functional.masked_fill(a, mask, 7.0)
    b = torch.tensor(a_np.copy(), requires_grad=True, device="cuda")
    tb = torch.masked_fill(b, torch.gt(b, 0.0), 7.0)
    np.testing.assert_array_equal(y.to_numpy(), tb.detach().cpu().numpy())
    g = np.array([1.0, 2.0, 3.0, 4.0], np.float32)
    y.backward(T.tensor(g.copy()).cuda())
    tb.backward(torch.tensor(g.copy(), device="cuda"))
    np.testing.assert_allclose(a.grad.to_numpy(), b.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    # CPU numpy mask also accepted for CUDA input
    y2 = T.functional.masked_fill(a, np.array([True, False, True, False]), 5.0)
    np.testing.assert_array_equal(y2.to_numpy(), np.array([5.0, 2.0, 5.0, 3.0], np.float32))
