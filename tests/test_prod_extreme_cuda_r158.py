# -*- coding: utf-8 -*-
"""R158: CUDA host-fallback for prod / amax / amin / cumprod — values + grads vs torch.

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

X = np.array([[3.0, 1.0, 2.0], [0.5, 4.0, -1.0]], np.float32)


@CUDA
def test_cuda_prod_values_and_grad():
    torch = pytest.importorskip("torch")
    for dim, keepdim in ((None, False), (1, False), (1, True), (0, False)):
        x = T.tensor(X.copy(), requires_grad=True).cuda()
        o = T.prod(x, dim=dim, keepdim=keepdim) if dim is not None else T.prod(x)
        assert o.device == "cuda"
        tx = torch.tensor(X, requires_grad=True, device="cuda")
        to = torch.prod(tx, dim=dim, keepdim=keepdim) if dim is not None else torch.prod(tx)
        np.testing.assert_allclose(o.to_numpy(), to.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
        w = np.random.default_rng(0).normal(size=tuple(to.shape)).astype(np.float32)
        (o * T.tensor(w).cuda()).sum().backward()
        (to * torch.from_numpy(w).cuda()).sum().backward()
        np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-4, atol=1e-5)
    # zero-containing
    z = np.array([[0.0, 2.0, 3.0], [1.0, 0.0, 0.0]], np.float32)
    for dim in (None, 1):
        x = T.tensor(z.copy(), requires_grad=True).cuda()
        o = T.prod(x) if dim is None else T.prod(x, dim=dim)
        tx = torch.tensor(z, requires_grad=True, device="cuda")
        to = torch.prod(tx) if dim is None else torch.prod(tx, dim=dim)
        np.testing.assert_allclose(o.to_numpy(), to.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
        o.sum().backward(); to.sum().backward()
        np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-5, atol=1e-5)


@CUDA
def test_cuda_amax_amin_values_and_grad():
    torch = pytest.importorskip("torch")
    for fn_name in ("amax", "amin"):
        tf = getattr(torch, fn_name)
        for dim, keepdim in ((None, False), (1, False), (1, True), (0, False)):
            x = T.tensor(X.copy(), requires_grad=True).cuda()
            o = getattr(T, fn_name)(x) if dim is None else getattr(T, fn_name)(x, dim=dim, keepdim=keepdim)
            assert o.device == "cuda"
            tx = torch.tensor(X, requires_grad=True, device="cuda")
            to = tf(tx) if dim is None else tf(tx, dim=dim, keepdim=keepdim)
            np.testing.assert_allclose(o.to_numpy(), to.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
            w = np.random.default_rng(1).normal(size=tuple(to.shape)).astype(np.float32)
            (o * T.tensor(w).cuda()).sum().backward()
            (to * torch.from_numpy(w).cuda()).sum().backward()
            np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)


@CUDA
def test_cuda_cumprod_values_and_grad():
    torch = pytest.importorskip("torch")
    for a in (X, np.array([[0.0, 2.0, 3.0], [1.0, 0.0, 4.0]], np.float32)):
        for dim in (0, 1):
            x = T.tensor(a.copy(), requires_grad=True).cuda()
            o = T.cumprod(x, dim=dim)
            assert o.device == "cuda"
            tx = torch.tensor(a, requires_grad=True, device="cuda")
            to = torch.cumprod(tx, dim=dim)
            np.testing.assert_allclose(o.to_numpy(), to.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
            w = np.random.default_rng(2).normal(size=tuple(to.shape)).astype(np.float32)
            (o * T.tensor(w).cuda()).sum().backward()
            (to * torch.from_numpy(w).cuda()).sum().backward()
            np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-4, atol=1e-5)
