# -*- coding: utf-8 -*-
"""R145: CUDA paths for misc_ops trace / trapezoid / block_diag (tensor-op composition).

Before R145 these raised NotImplementedError (R144 guard) because they were host-numpy device-drop.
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


def _n(t):
    return np.asarray(t.to_numpy() if hasattr(t, "to_numpy") else t)


@CUDA
def test_cuda_trace_value_and_grad():
    torch = pytest.importorskip("torch")
    x_np = np.arange(16, dtype=np.float32).reshape(4, 4) * 0.5
    x = T.tensor(x_np.copy(), requires_grad=True).cuda()
    t = T.trace(x)
    assert t.device == "cuda" and tuple(t.shape) == ()
    np.testing.assert_allclose(float(t.to_numpy()), float(np.trace(x_np)), rtol=1e-6)
    t.backward()
    tx = torch.tensor(x_np, requires_grad=True, device="cuda")
    tt = torch.trace(tx)
    tt.backward()
    np.testing.assert_allclose(_n(x.grad), tx.grad.detach().cpu().numpy(), rtol=1e-6, atol=0)
    np.testing.assert_allclose(_n(x.grad), np.eye(4, dtype=np.float32), atol=0)


@CUDA
def test_cuda_trapezoid_values_and_grads():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    y1_np = rng.normal(0, 1, (5,)).astype(np.float32)
    y2_np = rng.normal(0, 1, (3, 5)).astype(np.float32)
    x_np = np.cumsum(rng.uniform(0.1, 1.0, (5,))).astype(np.float32)

    y = T.tensor(y1_np.copy(), requires_grad=True).cuda()
    t1 = T.trapezoid(y, dx=0.5)
    assert t1.device == "cuda" and tuple(t1.shape) == ()
    np.testing.assert_allclose(float(t1.to_numpy()), float(torch.trapezoid(torch.tensor(y1_np), dx=0.5)),
                               rtol=1e-5, atol=1e-6)
    t1.backward()
    ty = torch.tensor(y1_np, requires_grad=True)
    tl = torch.trapezoid(ty, dx=0.5)
    tl.backward()
    np.testing.assert_allclose(_n(y.grad), ty.grad.numpy(), rtol=1e-5, atol=1e-6)

    y2 = T.tensor(y2_np.copy(), requires_grad=True).cuda()
    t2 = T.trapezoid(y2, dim=1)
    assert t2.device == "cuda" and tuple(t2.shape) == (3,)
    ty2 = torch.tensor(y2_np, requires_grad=True)
    tl2 = torch.trapezoid(ty2, dim=1)
    np.testing.assert_allclose(_n(t2), tl2.detach().numpy(), rtol=1e-5, atol=1e-6)
    t2.sum().backward()
    tl2.sum().backward()
    np.testing.assert_allclose(_n(y2.grad), ty2.grad.numpy(), rtol=1e-5, atol=1e-6)

    # with x (1-D coordinate array)
    x = T.tensor(x_np.copy()).cuda()
    y = T.tensor(y1_np.copy(), requires_grad=True).cuda()
    t3 = T.trapezoid(y, x=x)
    ty = torch.tensor(y1_np, requires_grad=True)
    tl3 = torch.trapezoid(ty, x=torch.tensor(x_np))
    np.testing.assert_allclose(float(t3.to_numpy()), float(tl3), rtol=1e-5, atol=1e-6)
    t3.backward()
    tl3.backward()
    np.testing.assert_allclose(_n(y.grad), ty.grad.numpy(), rtol=1e-5, atol=1e-6)


@CUDA
def test_cuda_block_diag_values_and_grads():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    a_np = rng.normal(0, 1, (2, 3)).astype(np.float32)
    b_np = rng.normal(0, 1, (2,)).astype(np.float32)
    c_np = rng.normal(0, 1, (1, 1)).astype(np.float32)

    a = T.tensor(a_np.copy(), requires_grad=True).cuda()
    b = T.tensor(b_np.copy(), requires_grad=True).cuda()
    c = T.tensor(c_np.copy(), requires_grad=True).cuda()
    out = T.block_diag(a, b, c)
    assert out.device == "cuda"
    ta = torch.tensor(a_np, requires_grad=True, device="cuda")
    tb = torch.tensor(b_np, requires_grad=True, device="cuda")
    tc = torch.tensor(c_np, requires_grad=True, device="cuda")
    tout = torch.block_diag(ta, tb, tc)
    np.testing.assert_allclose(_n(out), tout.detach().cpu().numpy(), rtol=1e-6, atol=1e-7)
    (out * out).sum().backward()
    (tout * tout).sum().backward()
    np.testing.assert_allclose(_n(a.grad), ta.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(_n(b.grad), tb.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(_n(c.grad), tc.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)
