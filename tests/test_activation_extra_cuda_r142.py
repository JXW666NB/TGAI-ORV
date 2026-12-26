# -*- coding: utf-8 -*-
"""R142: CUDA paths for activation_extra (relu6/hardtanh/celu/hardshrink/softshrink/logsigmoid/
xlogy/xlog1py/logaddexp2/entr) — values + gradients vs torch.cuda.

V100 probe (before): these 8 silently returned CPU tensors on CUDA input; logsigmoid/logaddexp2 raised.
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

# 含边界值：0, 6 / lo=-1, hi=1 / ±lambd / 0 等
X = np.array([[-2.0, 0.0, 0.5, 6.0], [-0.5, 0.25, 1.5, 7.0]], np.float32)
Y = np.array([[2.0, 1.0, 0.5, 3.0], [1.0, 2.0, 4.0, 0.5]], np.float32)
XZ = np.array([[0.0, 1.0, 0.0, 2.0], [-1.0, 0.5, 0.0, 3.0]], np.float32)


def _n(t):
    return np.asarray(t.to_numpy() if hasattr(t, "to_numpy") else t)


@CUDA
def test_cuda_relu6_hardtanh_values_and_grads():
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    for name, orv_fn, torch_fn in (
            ("relu6", T.relu6, F.relu6),
            ("hardtanh", lambda x: T.hardtanh(x, -1.0, 1.0),
             lambda x: F.hardtanh(x, -1.0, 1.0))):
        x = T.tensor(X.copy(), requires_grad=True).cuda()
        y = orv_fn(x)
        assert y.device == "cuda"
        y.sum().backward()
        tx = torch.tensor(X, requires_grad=True, device="cuda")
        ty = torch_fn(tx)
        ty.sum().backward()
        np.testing.assert_allclose(_n(y), ty.detach().cpu().numpy(), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(_n(x.grad), tx.grad.detach().cpu().numpy(), rtol=1e-6, atol=1e-7)


@CUDA
def test_cuda_celu_hardshrink_softshrink_values_and_grads():
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    for alpha in (1.0, 0.5):
        x = T.tensor(X.copy(), requires_grad=True).cuda()
        y = T.celu(x, alpha=alpha)
        assert y.device == "cuda"
        y.sum().backward()
        tx = torch.tensor(X, requires_grad=True, device="cuda")
        ty = F.celu(tx, alpha=alpha)
        ty.sum().backward()
        np.testing.assert_allclose(_n(y), ty.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(_n(x.grad), tx.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)

    for orv_fn, torch_fn in ((T.hardshrink, F.hardshrink), (T.softshrink, F.softshrink)):
        x = T.tensor(X.copy(), requires_grad=True).cuda()
        y = orv_fn(x)
        assert y.device == "cuda"
        y.sum().backward()
        tx = torch.tensor(X, requires_grad=True, device="cuda")
        ty = torch_fn(tx)
        ty.sum().backward()
        np.testing.assert_allclose(_n(y), ty.detach().cpu().numpy(), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(_n(x.grad), tx.grad.detach().cpu().numpy(), rtol=1e-6, atol=1e-7)


@CUDA
def test_cuda_logsigmoid_values_and_grads():
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    x = T.tensor(X.copy(), requires_grad=True).cuda()
    y = T.logsigmoid(x)
    assert y.device == "cuda"
    (y * y).sum().backward()
    tx = torch.tensor(X, requires_grad=True, device="cuda")
    ty = F.logsigmoid(tx)
    (ty * ty).sum().backward()
    np.testing.assert_allclose(_n(y), ty.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(_n(x.grad), tx.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    assert T.log_sigmoid is T.logsigmoid


@CUDA
def test_cuda_xlogy_xlog1py_values_and_grads():
    torch = pytest.importorskip("torch")
    a = T.tensor(XZ.copy(), requires_grad=True).cuda()
    b = T.tensor(Y.copy(), requires_grad=True).cuda()
    o = T.xlogy(a, b)
    assert o.device == "cuda"
    o.sum().backward()
    ta = torch.tensor(XZ, requires_grad=True, device="cuda")
    tb = torch.tensor(Y, requires_grad=True, device="cuda")
    to = torch.xlogy(ta, tb)
    to.sum().backward()
    np.testing.assert_allclose(_n(o), to.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(_n(a.grad), ta.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(_n(b.grad), tb.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)

    a2 = T.tensor(XZ.copy(), requires_grad=True).cuda()
    b2 = T.tensor(Y.copy(), requires_grad=True).cuda()
    o2 = T.xlog1py(a2, b2)
    assert o2.device == "cuda"
    o2.sum().backward()
    ta2 = torch.tensor(XZ, requires_grad=True, device="cuda")
    tb2 = torch.tensor(Y, requires_grad=True, device="cuda")
    to2 = torch.special.xlog1py(ta2, tb2)
    to2.sum().backward()
    np.testing.assert_allclose(_n(o2), to2.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(_n(a2.grad), ta2.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(_n(b2.grad), tb2.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)


@CUDA
def test_cuda_logaddexp2_values_and_grads():
    torch = pytest.importorskip("torch")
    a = T.tensor(X.copy(), requires_grad=True).cuda()
    b = T.tensor(Y.copy(), requires_grad=True).cuda()
    o = T.logaddexp2(a, b)
    assert o.device == "cuda"
    o.sum().backward()
    ta = torch.tensor(X, requires_grad=True, device="cuda")
    tb = torch.tensor(Y, requires_grad=True, device="cuda")
    to = torch.logaddexp2(ta, tb)
    to.sum().backward()
    np.testing.assert_allclose(_n(o), to.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(_n(a.grad), ta.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(_n(b.grad), tb.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)


@CUDA
def test_cuda_entr_values_and_grads():
    torch = pytest.importorskip("torch")
    x = T.tensor(X.copy(), requires_grad=True).cuda()
    y = T.entr(x)
    assert y.device == "cuda"
    y.sum().backward()
    tx = torch.tensor(X, requires_grad=True, device="cuda")
    ty = torch.special.entr(tx)
    ty.sum().backward()
    yn = _n(y)
    tyn = ty.detach().cpu().numpy()
    np.testing.assert_allclose(yn, tyn, rtol=1e-5, atol=1e-6, equal_nan=True)
    gn = _n(x.grad)
    tgn = tx.grad.detach().cpu().numpy()
    # torch: x>0 → -(log x+1)；x==0 → +inf；x<0 → nan（与 CPU ORV 同）
    np.testing.assert_allclose(gn, tgn, rtol=1e-5, atol=1e-6, equal_nan=True)
