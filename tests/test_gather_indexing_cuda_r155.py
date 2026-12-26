# -*- coding: utf-8 -*-
"""R155: CUDA host-fallback for gather / masked_select; index_select CUDA outer>1 device-drop fix.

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
IDX = np.array([[2, 0, 1], [0, 1, 2]], np.int64)


@CUDA
def test_cuda_gather_values_and_grad():
    torch = pytest.importorskip("torch")
    for idx_in in (IDX, T.tensor(IDX.copy(), dtype="int64").cuda()):
        x = T.tensor(X.copy(), requires_grad=True).cuda()
        out = T.gather(x, 1, idx_in)
        assert out.device == "cuda"
        tx = torch.tensor(X, requires_grad=True, device="cuda")
        tout = torch.gather(tx, 1, torch.tensor(IDX, device="cuda"))
        np.testing.assert_allclose(out.to_numpy(), tout.detach().cpu().numpy())
        w = np.array([[0.3, -0.7, 1.1], [2.0, 0.5, -1.5]], np.float32)
        (out * T.tensor(w).cuda()).sum().backward()
        (tout * torch.from_numpy(w).cuda()).sum().backward()
        np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)
    # index 形状比 input 小（非 dim 维截取）
    idx2 = np.array([[1], [0]], np.int64)
    x = T.tensor(X.copy(), requires_grad=True).cuda()
    o2 = T.gather(x, 1, idx2)
    tx = torch.tensor(X, requires_grad=True, device="cuda")
    t2 = torch.gather(tx, 1, torch.tensor(idx2, device="cuda"))
    np.testing.assert_allclose(o2.to_numpy(), t2.detach().cpu().numpy())
    o2.sum().backward()
    t2.sum().backward()
    np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)


@CUDA
def test_cuda_masked_select_values_and_grad():
    torch = pytest.importorskip("torch")
    mask = X > 1.0
    x = T.tensor(X.copy(), requires_grad=True).cuda()
    out = T.masked_select(x, mask)
    assert out.device == "cuda" and tuple(out.shape) == (int(mask.sum()),)
    tx = torch.tensor(X, requires_grad=True, device="cuda")
    tout = torch.masked_select(tx, torch.from_numpy(mask).cuda())
    np.testing.assert_allclose(out.to_numpy(), tout.detach().cpu().numpy())
    w = np.arange(out.numel() if hasattr(out, "numel") else out.to_numpy().size, dtype=np.float32) + 0.5
    (out * T.tensor(w).cuda()).sum().backward()
    (tout * torch.from_numpy(w).cuda()).sum().backward()
    np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)
    # CUDA bool mask tensor
    x2 = T.tensor(X.copy(), requires_grad=True).cuda()
    out2 = T.masked_select(x2, T.tensor(mask).cuda())
    assert out2.device == "cuda"
    np.testing.assert_allclose(out2.to_numpy(), tout.detach().cpu().numpy())


@CUDA
def test_cuda_index_select_outer_gt1():
    torch = pytest.importorskip("torch")
    idx = np.array([0, 2], np.int64)
    x = T.tensor(X.copy(), requires_grad=True).cuda()
    out = T.index_select(x, 1, idx)
    assert out.device == "cuda" and tuple(out.shape) == (2, 2)
    tx = torch.tensor(X, requires_grad=True, device="cuda")
    tout = torch.index_select(tx, 1, torch.from_numpy(idx).cuda())
    np.testing.assert_allclose(out.to_numpy(), tout.detach().cpu().numpy())
    w = np.array([[0.4, -0.9], [1.3, 0.2]], np.float32)
    (out * T.tensor(w).cuda()).sum().backward()
    (tout * torch.from_numpy(w).cuda()).sum().backward()
    np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)
    # Tensor index (CUDA) also accepted now
    idx_t = T.tensor(idx.copy(), dtype="int64").cuda()
    x2 = T.tensor(X.copy()).cuda()
    out2 = T.index_select(x2, 1, idx_t)
    assert out2.device == "cuda"
    np.testing.assert_allclose(out2.to_numpy(), tout.detach().cpu().numpy())
