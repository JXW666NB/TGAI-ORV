# -*- coding: utf-8 -*-
"""R142c: CUDA autograd gradient aliasing bug (`_acc` in-place add_ on a shared grad buffer).

Before fix: `a + b + (a−b).abs()` gave grads constant (1,1) instead of (1+sign, 1−sign):
__add__.bw passes the same `g` buffer to `_acc(self)` and `_acc(other)` → grads[a] is grads[b]
(same GpuBuf) → a later in-place `rt.add_` mutated the other node's grad too.
Fix: accumulate out-of-place. Also covers tensor-tensor maximum/minimum (same (a+b±|a−b|)/2 identity).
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

A = np.array([[-2.0, 0.0, 0.5, 6.0], [-0.5, 0.25, 1.5, 7.0]], np.float32)
B = np.array([[2.0, 1.0, 0.5, 3.0], [1.0, 2.0, 4.0, 0.5]], np.float32)


def _n(t):
    return np.asarray(t.to_numpy() if hasattr(t, "to_numpy") else t)


@CUDA
def test_cuda_add_abs_gradient_aliasing():
    torch = pytest.importorskip("torch")
    a = T.tensor(A.copy(), requires_grad=True).cuda()
    b = T.tensor(B.copy(), requires_grad=True).cuda()
    v = (a + b + (a - b).abs()) * 0.5
    v.sum().backward()
    ta = torch.tensor(A, requires_grad=True, device="cuda")
    tb = torch.tensor(B, requires_grad=True, device="cuda")
    tv = (ta + tb + (ta - tb).abs()) * 0.5
    tv.sum().backward()
    np.testing.assert_allclose(_n(a.grad), ta.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(_n(b.grad), tb.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    # 该情形修前是常数 0.5 —— 确认不是退化结果
    assert np.abs(_n(a.grad) - 0.5).max() > 0.1


@CUDA
def test_cuda_maximum_minimum_gradient_tensor_aliasing():
    torch = pytest.importorskip("torch")
    for op in ("maximum", "minimum"):
        a = T.tensor(A.copy(), requires_grad=True).cuda()
        b = T.tensor(B.copy(), requires_grad=True).cuda()
        v = getattr(a, op)(b)
        v.sum().backward()
        ta = torch.tensor(A, requires_grad=True, device="cuda")
        tb = torch.tensor(B, requires_grad=True, device="cuda")
        tv = getattr(torch, op)(ta, tb)
        tv.sum().backward()
        np.testing.assert_allclose(_n(a.grad), ta.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(_n(b.grad), tb.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
