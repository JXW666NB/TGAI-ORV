# -*- coding: utf-8 -*-
"""R156: CUDA host-fallback for scatter_add / scatter / index_put — values + grads vs torch.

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

X = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], np.float32)
IDX = np.array([[0, 2, 1], [1, 1, 0]], np.int64)
IDX_ND = np.array([[0, 2, 1], [2, 0, 1]], np.int64)   # no duplicate targets (reduce=None deterministic)
SRC = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], np.float32)
W = np.array([[0.3, -0.7, 1.1], [2.0, 0.5, -1.5]], np.float32)


@CUDA
def test_cuda_scatter_add_values_and_grads():
    torch = pytest.importorskip("torch")
    x = T.tensor(X.copy(), requires_grad=True).cuda()
    s = T.tensor(SRC.copy(), requires_grad=True).cuda()
    out = T.scatter_add(x, 1, IDX, s)
    assert out.device == "cuda"
    tx = torch.tensor(X, requires_grad=True, device="cuda")
    ts = torch.tensor(SRC, requires_grad=True, device="cuda")
    tout = torch.scatter_add(tx, 1, torch.tensor(IDX, device="cuda"), ts)
    np.testing.assert_allclose(out.to_numpy(), tout.detach().cpu().numpy())
    (out * T.tensor(W).cuda()).sum().backward()
    (tout * torch.from_numpy(W).cuda()).sum().backward()
    np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(s.grad.to_numpy(), ts.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)


@CUDA
def test_cuda_scatter_none_and_add():
    torch = pytest.importorskip("torch")
    # reduce=None (overwrite)
    x = T.tensor(X.copy(), requires_grad=True).cuda()
    s = T.tensor(SRC.copy(), requires_grad=True).cuda()
    out = T.scatter(x, 1, IDX_ND, s)
    tx = torch.tensor(X, requires_grad=True, device="cuda")
    ts = torch.tensor(SRC, requires_grad=True, device="cuda")
    tout = torch.scatter(tx, 1, torch.tensor(IDX_ND, device="cuda"), ts)
    np.testing.assert_allclose(out.to_numpy(), tout.detach().cpu().numpy())
    (out * T.tensor(W).cuda()).sum().backward()
    (tout * torch.from_numpy(W).cuda()).sum().backward()
    np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(s.grad.to_numpy(), ts.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)

    # reduce='add' == scatter_add
    x2 = T.tensor(X.copy(), requires_grad=True).cuda()
    s2 = T.tensor(SRC.copy(), requires_grad=True).cuda()
    out2 = T.scatter(x2, 1, IDX, s2, reduce="add")
    tadd = torch.scatter_add(torch.tensor(X), 1, torch.tensor(IDX), torch.tensor(SRC))
    np.testing.assert_allclose(out2.to_numpy(), tadd.numpy())
    (out2 * T.tensor(W).cuda()).sum().backward()
    assert x2.grad is not None and s2.grad is not None


@CUDA
def test_cuda_index_put_values_and_grad():
    torch = pytest.importorskip("torch")
    rows = np.array([0, 1], np.int64)
    cols = np.array([2, 0], np.int64)
    vals = np.array([7.0, 8.0], np.float32)
    for accumulate in (False, True):
        x = T.tensor(X.copy(), requires_grad=True).cuda()
        out = T.index_put(x, (rows, cols), T.tensor(vals.copy()).cuda(), accumulate=accumulate)
        assert out.device == "cuda"
        tx = torch.tensor(X, requires_grad=True, device="cuda")
        tout = torch.index_put(tx, (torch.from_numpy(rows).cuda(), torch.from_numpy(cols).cuda()),
                               torch.from_numpy(vals).cuda(), accumulate=accumulate)
        np.testing.assert_allclose(out.to_numpy(), tout.detach().cpu().numpy())
        (out * T.tensor(W).cuda()).sum().backward()
        (tout * torch.from_numpy(W).cuda()).sum().backward()
        np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)
