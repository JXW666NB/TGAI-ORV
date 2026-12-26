# -*- coding: utf-8 -*-
"""R136: CUDA T.where(condition, x, y) — mask-composition x*m + y*(1−m) (no CUDA where kernel).

V100 probe (R135): CUDA `where` raised NotImplementedError; CUDA arith/mean/sum/clamp works.
These tests verify value + gradient parity with torch.where on CUDA; skip when no CUDA device.
"""
import numpy as np
import pytest

import tgai_go.train as T

A = np.array([[1.0, -2.0, 3.5], [0.25, 4.0, -0.5]], np.float32)
B = np.array([[0.5, -2.5, 2.0], [0.0, 3.0, 0.75]], np.float32)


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
def test_cuda_where_values_and_grads():
    torch = pytest.importorskip("torch")
    cond_np = A > 0.3
    x = T.tensor(A.copy(), requires_grad=True).cuda()
    y = T.tensor(B.copy(), requires_grad=True).cuda()
    out = T.where(cond_np, x, y)
    assert out.device == "cuda" and tuple(out.shape) == (2, 3)
    tx = torch.tensor(A, requires_grad=True, device="cuda")
    ty = torch.tensor(B, requires_grad=True, device="cuda")
    tout = torch.where(torch.tensor(cond_np, device="cuda"), tx, ty)
    np.testing.assert_allclose(_n(out), tout.detach().cpu().numpy())
    out.sum().backward()
    tout.sum().backward()
    np.testing.assert_allclose(_n(x.grad), tx.grad.detach().cpu().numpy())
    np.testing.assert_allclose(_n(y.grad), ty.grad.detach().cpu().numpy())


@CUDA
def test_cuda_where_bool_tensor_condition_and_broadcast():
    torch = pytest.importorskip("torch")
    x = T.tensor(A.copy()).cuda()
    y = T.tensor(B.copy()).cuda()
    c = T.gt(x, 0.3)                       # CUDA bool Tensor (stats_ops)
    out = T.where(c, x, y)
    assert out.device == "cuda"
    tout = torch.where(torch.tensor(A > 0.3, device="cuda"), torch.tensor(A, device="cuda"),
                       torch.tensor(B, device="cuda"))
    np.testing.assert_allclose(_n(out), tout.detach().cpu().numpy())

    # broadcast: cond (2,1) | x (2,3) | scalar 0.0
    cond_b = np.array([[True], [False]])
    out2 = T.where(cond_b, x, 0.0)
    assert out2.device == "cuda" and tuple(out2.shape) == (2, 3)
    tout2 = torch.where(torch.tensor(cond_b, device="cuda"), torch.tensor(A, device="cuda"), 0.0)
    np.testing.assert_allclose(_n(out2), tout2.detach().cpu().numpy())


@CUDA
def test_cuda_where_scalar_operands_and_grad():
    torch = pytest.importorskip("torch")
    cond_np = A > 0.3
    x = T.tensor(A.copy(), requires_grad=True).cuda()
    out = T.where(cond_np, x, -1.0)
    assert out.device == "cuda"
    tx = torch.tensor(A, requires_grad=True, device="cuda")
    tout = torch.where(torch.tensor(cond_np, device="cuda"), tx, -1.0)
    np.testing.assert_allclose(_n(out), tout.detach().cpu().numpy())
    out.sum().backward()
    tout.sum().backward()
    np.testing.assert_allclose(_n(x.grad), tx.grad.detach().cpu().numpy())
