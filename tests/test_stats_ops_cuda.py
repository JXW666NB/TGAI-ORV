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
