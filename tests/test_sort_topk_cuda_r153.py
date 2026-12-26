# -*- coding: utf-8 -*-
"""R153: CUDA host-fallback for sort / argsort / topk — values/indices vs torch (values 可微).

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
def test_cuda_sort_values_indices_and_grad():
    torch = pytest.importorskip("torch")
    for dim, desc in ((1, False), (1, True), (0, False)):
        x = T.tensor(X.copy(), requires_grad=True).cuda()
        v, i = T.sort(x, dim=dim, descending=desc)
        assert v.device == "cuda" and i.device == "cuda"
        tx = torch.tensor(X, requires_grad=True, device="cuda")
        tv, ti = torch.sort(tx, dim=dim, descending=desc)
        np.testing.assert_allclose(v.to_numpy(), tv.detach().cpu().numpy())
        np.testing.assert_array_equal(i.to_numpy(), ti.cpu().numpy())
        w = np.array([[0.3, -0.7, 1.1], [2.0, 0.5, -1.5]], np.float32)
        (v * T.tensor(w).cuda()).sum().backward()
        (tv * torch.from_numpy(w).cuda()).sum().backward()
        np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)


@CUDA
def test_cuda_argsort():
    torch = pytest.importorskip("torch")
    x = T.tensor(X.copy()).cuda()
    for dim in (0, 1):
        for desc in (False, True):
            i = T.argsort(x, dim=dim, descending=desc)
            assert i.device == "cuda"
            ti = torch.argsort(torch.tensor(X).cuda(), dim=dim, descending=desc)
            np.testing.assert_array_equal(i.to_numpy(), ti.cpu().numpy())


@CUDA
def test_cuda_topk_values_indices_and_grad():
    torch = pytest.importorskip("torch")
    for largest in (True, False):
        x = T.tensor(X.copy(), requires_grad=True).cuda()
        v, i = T.topk(x, 2, dim=1, largest=largest)
        assert v.device == "cuda" and i.device == "cuda"
        tx = torch.tensor(X, requires_grad=True, device="cuda")
        tv, ti = torch.topk(tx, 2, dim=1, largest=largest)
        np.testing.assert_allclose(v.to_numpy(), tv.detach().cpu().numpy())
        np.testing.assert_array_equal(i.to_numpy(), ti.cpu().numpy())
        w = np.array([[0.4, -0.9], [1.3, 0.2]], np.float32)
        (v * T.tensor(w).cuda()).sum().backward()
        (tv * torch.from_numpy(w).cuda()).sum().backward()
        np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)
    # k=0 edge
    x0 = T.tensor(X.copy()).cuda()
    v0, i0 = T.topk(x0, 0, dim=1)
    assert tuple(v0.shape) == (2, 0) and tuple(i0.shape) == (2, 0)
    assert v0.device == "cuda" and i0.device == "cuda"
