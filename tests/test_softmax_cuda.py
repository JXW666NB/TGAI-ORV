# -*- coding: utf-8 -*-
"""R113: CUDA softmax / log_softmax / logsumexp / cumsum (composition) vs torch.cuda."""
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


def _chk(name, arr, ofn, tfn, tol=2e-5):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch 没有 CUDA")
    a = T.tensor(np.asarray(arr, np.float32).copy()).cuda(); a.requires_grad = True
    b = torch.tensor(np.asarray(arr, np.float32).copy(), requires_grad=True, device="cuda")
    o = ofn(a); t = tfn(b)
    assert tuple(o.shape) == tuple(t.shape), (name, tuple(o.shape), tuple(t.shape))
    np.testing.assert_allclose(o.to_numpy(), t.detach().cpu().numpy(), rtol=tol, atol=tol, err_msg=name)
    g = np.random.default_rng(4).normal(size=tuple(t.shape)).astype(np.float32)
    o.backward(T.tensor(g.copy()).cuda()); t.backward(torch.tensor(g.copy(), device="cuda"))
    np.testing.assert_allclose(a.grad.to_numpy(), b.grad.detach().cpu().numpy(), rtol=tol, atol=tol,
                               err_msg=name + " grad")


def _data():
    return np.random.default_rng(7).normal(0, 1.5, (2, 3, 4)).astype(np.float32)


@CUDA
def test_cuda_softmax():
    X = _data()
    for d in (0, 1, 2, -1):
        _chk("softmax dim=%s" % d, X, lambda t, d=d: T.softmax(t, d), lambda t, d=d: torch_softmax(t, d))


def torch_softmax(t, d):
    import torch
    return torch.softmax(t, d)


@CUDA
def test_cuda_log_softmax():
    X = _data()
    for d in (0, 1, 2, -1):
        _chk("log_softmax dim=%s" % d, X, lambda t, d=d: T.log_softmax(t, d),
             lambda t, d=d: torch_log_softmax(t, d))


def torch_log_softmax(t, d):
    import torch
    return torch.log_softmax(t, d)


@CUDA
def test_cuda_logsumexp():
    X = _data()
    for d in (0, 1, 2, -1):
        _chk("lse dim=%s" % d, X, lambda t, d=d: T.logsumexp(t, d),
             lambda t, d=d: torch_logsumexp(t, d))
        _chk("lse keepdim dim=%s" % d, X, lambda t, d=d: T.logsumexp(t, d, keepdim=True),
             lambda t, d=d: torch_logsumexp(t, d, keepdim=True))
    _chk("lse all", X, lambda t: T.logsumexp(t),
         lambda t: torch_logsumexp(t, dim=(0, 1, 2)))
    _chk("lse all keepdim", X, lambda t: T.logsumexp(t, keepdim=True),
         lambda t: torch_logsumexp(t, dim=(0, 1, 2), keepdim=True))


def torch_logsumexp(t, dim=None, keepdim=False):
    import torch
    if dim is None:
        return torch.logsumexp(t.reshape(-1), 0, keepdim=False)
    return torch.logsumexp(t, dim, keepdim=keepdim)


@CUDA
def test_cuda_cumsum():
    X = _data()
    for d in (0, 1, 2, -1):
        _chk("cumsum dim=%s" % d, X, lambda t, d=d: T.cumsum(t, d), lambda t, d=d: torch_cumsum(t, d))


def torch_cumsum(t, d):
    import torch
    return torch.cumsum(t, d)

@CUDA
def test_cuda_functional_softmax_any_dim():
    """R114: T.functional.softmax / log_softmax 在 CUDA 上支持任意 dim（非 lastdim 走组合回退，lastdim 走原生）。"""
    X = _data()
    for d in (0, 1, 2, -1):
        _chk("F.softmax dim=%s" % d, X, lambda t, d=d: T.functional.softmax(t, dim=d),
             lambda t, d=d: torch_softmax(t, d))
        _chk("F.log_softmax dim=%s" % d, X, lambda t, d=d: T.functional.log_softmax(t, dim=d),
             lambda t, d=d: torch_log_softmax(t, d))
        _chk("F.softmax axis=%s" % d, X, lambda t, d=d: T.functional.softmax(t, axis=d),
             lambda t, d=d: torch_softmax(t, d))
