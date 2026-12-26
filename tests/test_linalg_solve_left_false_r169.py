# -*- coding: utf-8 -*-
"""R169: linalg.solve(left=False) (X A = B) — values + grads vs torch; CPU now, CUDA pending V100."""
import numpy as np
import pytest
import torch

import tgai_go.train as T

A = np.array([[2.0, 1.0], [0.5, 1.5]], np.float32)
B = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], np.float32)


def _has_cuda():
    try:
        rt = T._cuda()
        return bool(rt is not None and rt.free_device_bytes() is not None)
    except Exception:
        return False


CUDA = pytest.mark.skipif(not _has_cuda(), reason="没有可用 CUDA 设备")


def test_solve_left_false_cpu_values_and_grads():
    a = T.tensor(A.copy(), requires_grad=True)
    b = T.tensor(B.copy(), requires_grad=True)
    x = T.linalg.solve(a, b, left=False)
    ta = torch.tensor(A, requires_grad=True)
    tb = torch.tensor(B, requires_grad=True)
    tx = torch.linalg.solve(ta, tb, left=False)
    np.testing.assert_allclose(x.to_numpy(), tx.detach().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(x.to_numpy(), (B @ np.linalg.inv(A)), rtol=1e-5, atol=1e-6)
    g = np.arange(1.0, 7.0, dtype=np.float32).reshape(3, 2)
    (x * T.tensor(g.copy())).sum().backward()
    (tx * torch.from_numpy(g)).sum().backward()
    np.testing.assert_allclose(np.asarray(a.grad, np.float32), ta.grad.numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(b.grad, np.float32), tb.grad.numpy(), rtol=1e-5, atol=1e-6)


def test_solve_left_false_shape_errors():
    with pytest.raises(RuntimeError):
        T.linalg.solve(T.tensor(A.copy()), T.tensor(np.ones((2, 3), np.float32)), left=False)


@CUDA
def test_solve_left_false_cuda_values_and_grads():
    a = T.tensor(A.copy(), requires_grad=True).cuda()
    b = T.tensor(B.copy(), requires_grad=True).cuda()
    x = T.linalg.solve(a, b, left=False)
    assert x.device == "cuda"
    ta = torch.tensor(A, requires_grad=True, device="cuda")
    tb = torch.tensor(B, requires_grad=True, device="cuda")
    tx = torch.linalg.solve(ta, tb, left=False)
    np.testing.assert_allclose(x.to_numpy(), tx.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    g = np.arange(1.0, 7.0, dtype=np.float32).reshape(3, 2)
    (x * T.tensor(g.copy()).cuda()).sum().backward()
    (tx * torch.from_numpy(g).cuda()).sum().backward()
    np.testing.assert_allclose(a.grad.to_numpy(), ta.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(b.grad.to_numpy(), tb.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)
