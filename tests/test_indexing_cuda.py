# -*- coding: utf-8 -*-
"""R112: CUDA paths for T.flip / T.roll / T.triu / T.tril / T.diagonal / T.stack vs torch.cuda.

All implemented by composition on existing CUDA primitives (getitem slices/cat/permute/
mask multiply) — no new kernels. Skips when no CUDA device.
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


def _chk(name, arr, ofn, tfn):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch 没有 CUDA")
    a = T.tensor(np.asarray(arr, np.float32).copy()).cuda(); a.requires_grad = True
    b = torch.tensor(np.asarray(arr, np.float32).copy(), requires_grad=True, device="cuda")
    o = ofn(a); t = tfn(b)
    assert tuple(o.shape) == tuple(t.shape), (name, tuple(o.shape), tuple(t.shape))
    np.testing.assert_allclose(o.to_numpy(), t.detach().cpu().numpy(), rtol=1e-6, atol=1e-7, err_msg=name)
    g = np.random.default_rng(4).normal(size=tuple(t.shape)).astype(np.float32)
    o.backward(T.tensor(g.copy()).cuda()); t.backward(torch.tensor(g.copy(), device="cuda"))
    np.testing.assert_allclose(a.grad.to_numpy(), b.grad.detach().cpu().numpy(),
                               rtol=1e-5, atol=1e-6, err_msg=name + " grad")


X = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
X34 = np.arange(12, dtype=np.float32).reshape(3, 4)
X44 = np.arange(16, dtype=np.float32).reshape(4, 4)


@CUDA
def test_cuda_flip():
    _chk("flip 0", X, lambda t: T.flip(t, 0), lambda t: t.flip(0))
    _chk("flip 1", X, lambda t: T.flip(t, 1), lambda t: t.flip(1))
    _chk("flip dims", X, lambda t: T.flip(t, (0, 2)), lambda t: t.flip((0, 2)))
    _chk("flip neg", X, lambda t: T.flip(t, -1), lambda t: t.flip(-1))


@CUDA
def test_cuda_roll():
    _chk("roll dim1", X, lambda t: T.roll(t, 1, 1), lambda t: t.roll(1, 1))
    _chk("roll neg", X, lambda t: T.roll(t, -1, 1), lambda t: t.roll(-1, 1))
    _chk("roll gt n", X, lambda t: T.roll(t, 5, 1), lambda t: t.roll(5, 1))
    _chk("roll flat", X, lambda t: T.roll(t, 3), lambda t: t.roll(3))
    _chk("roll multi", X, lambda t: T.roll(t, (1, 2), (0, 2)), lambda t: t.roll((1, 2), (0, 2)))
    _chk("roll 2d", X34, lambda t: T.roll(t, (1, -1), (0, 1)), lambda t: t.roll((1, -1), (0, 1)))


@CUDA
def test_cuda_triu_tril():
    _chk("triu", X34, T.triu, lambda t: t.triu())
    _chk("triu k=1", X34, lambda t: T.triu(t, 1), lambda t: t.triu(1))
    _chk("triu k=-1", X34, lambda t: T.triu(t, -1), lambda t: t.triu(-1))
    _chk("tril", X34, T.tril, lambda t: t.tril())
    _chk("tril k=1", X34, lambda t: T.tril(t, 1), lambda t: t.tril(1))
    _chk("triu 3d", X, T.triu, lambda t: t.triu())
    _chk("tril 3d", X, T.tril, lambda t: t.tril())
    _chk("triu 4x4 k=2", X44, lambda t: T.triu(t, 2), lambda t: t.triu(2))


@CUDA
def test_cuda_diagonal():
    _chk("diag 2d", X34, T.diagonal, lambda t: t.diagonal())
    _chk("diag 2d k=1", X34, lambda t: T.diagonal(t, 1), lambda t: t.diagonal(1))
    _chk("diag 2d k=-1", X34, lambda t: T.diagonal(t, -1), lambda t: t.diagonal(-1))
    _chk("diag 4x4", X44, T.diagonal, lambda t: t.diagonal())
    _chk("diag 3d", X, T.diagonal, lambda t: t.diagonal())
    _chk("diag 3d 1,2", X, lambda t: T.diagonal(t, 0, 1, 2), lambda t: t.diagonal(0, 1, 2))
    _chk("diag 3d 0,2", X, lambda t: T.diagonal(t, 0, 0, 2), lambda t: t.diagonal(0, 0, 2))
    _chk("diag 3d off1", X, lambda t: T.diagonal(t, 1, 1, 2), lambda t: t.diagonal(1, 1, 2))


@CUDA
def test_cuda_stack():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch 没有 CUDA")
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    for dim in (0, 1, 2, -1):
        aa = [T.tensor(arr.copy()).cuda() for _ in range(3)]
        for x in aa:
            x.requires_grad = True
        bb = [torch.tensor(arr.copy(), requires_grad=True, device="cuda") for _ in range(3)]
        o = T.stack(aa, dim=dim); t = torch.stack(bb, dim=dim)
        assert tuple(o.shape) == tuple(t.shape), dim
        np.testing.assert_allclose(o.to_numpy(), t.detach().cpu().numpy(), rtol=1e-6, atol=1e-7)
        o.sum().backward(); t.sum().backward()
        for x, y in zip(aa, bb):
            np.testing.assert_allclose(x.grad.to_numpy(), y.grad.detach().cpu().numpy(),
                                       rtol=1e-5, atol=1e-6, err_msg="stack dim=%s" % dim)
