# -*- coding: utf-8 -*-
"""R138: CUDA paths for nll_loss (one-hot mask composition) and normalize (tensor-op norm + where zero-row).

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

LOGITS = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [0.5, -1.0, 0.2]], np.float32)
_lse = np.log(np.exp(LOGITS).sum(1, keepdims=True))
LSP = (LOGITS - _lse).astype(np.float32)
TGT = np.array([2, 0, 1], np.int64)

NA = np.array([[1.0, 2.0, -3.0], [0.5, 0.0, 2.0], [-1.0, 1.0, 0.25]], np.float32)


def _n(t):
    return np.asarray(t.to_numpy() if hasattr(t, "to_numpy") else t)


@CUDA
def test_cuda_nll_loss_reductions_and_grads():
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    for reduction in ("mean", "sum", "none"):
        x = T.tensor(LSP.copy(), requires_grad=True).cuda()
        t = T.tensor(TGT.copy(), dtype="int64")          # target 可为 CPU int64
        loss = T.nll_loss(x, t, reduction=reduction)
        assert loss.device == "cuda"
        tx = torch.tensor(LSP, requires_grad=True, device="cuda")
        tl = F.nll_loss(tx, torch.tensor(TGT, device="cuda"), reduction=reduction)
        np.testing.assert_allclose(_n(loss), tl.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
        if reduction != "none":
            loss.backward()
            tl.backward()
            np.testing.assert_allclose(_n(x.grad), tx.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)


@CUDA
def test_cuda_nll_loss_ignore_index_and_weight():
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    tgt2 = np.array([2, -100, 1], np.int64)
    w = np.array([1.0, 2.0, 0.5], np.float32)
    for kwargs in ({"ignore_index": -100}, {"ignore_index": -100, "weight": T.tensor(w.copy()).cuda()}):
        x = T.tensor(LSP.copy(), requires_grad=True).cuda()
        t = T.tensor(tgt2.copy(), dtype="int64")
        loss = T.nll_loss(x, t, reduction="mean", **kwargs)
        loss.backward()
        tx = torch.tensor(LSP, requires_grad=True, device="cuda")
        tkw = dict(kwargs)
        if "weight" in tkw:
            tkw["weight"] = torch.tensor(w, device="cuda")
        tl = F.nll_loss(tx, torch.tensor(tgt2, device="cuda"), reduction="mean", **tkw)
        tl.backward()
        np.testing.assert_allclose(_n(loss), tl.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(_n(x.grad), tx.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    # reduction none + ignore: ignored row → 0 (no nan)
    x = T.tensor(LSP.copy()).cuda()
    v = T.nll_loss(x, T.tensor(tgt2.copy(), dtype="int64"), reduction="none")
    tv = F.nll_loss(torch.tensor(LSP, device="cuda"), torch.tensor(tgt2, device="cuda"), reduction="none")
    np.testing.assert_allclose(_n(v), tv.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)


@CUDA
def test_cuda_normalize_p2_values_and_grads():
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    x = T.tensor(NA.copy(), requires_grad=True).cuda()
    y = T.normalize(x, p=2.0, dim=1)
    assert y.device == "cuda"
    tx = torch.tensor(NA, requires_grad=True, device="cuda")
    ty = F.normalize(tx, p=2.0, dim=1)
    np.testing.assert_allclose(_n(y), ty.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    (y * y).sum().backward()
    (ty * ty).sum().backward()
    np.testing.assert_allclose(_n(x.grad), tx.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-5)


@CUDA
def test_cuda_normalize_other_p_and_zero_row():
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    for p in (1.0, float("inf"), 3.0):
        x = T.tensor(NA.copy()).cuda()
        y = T.normalize(x, p=p, dim=1)
        ty = F.normalize(torch.tensor(NA, device="cuda"), p=p, dim=1)
        np.testing.assert_allclose(_n(y), ty.detach().cpu().numpy(), rtol=1e-5, atol=1e-5)

    # zero row: y=0 ; gradient for the zero row must be 0 (torch semantics), not 1/eps
    Z = np.array([[1.0, 2.0], [0.0, 0.0], [3.0, -1.0]], np.float32)
    x = T.tensor(Z.copy(), requires_grad=True).cuda()
    y = T.normalize(x, p=2.0, dim=1)
    np.testing.assert_allclose(_n(y)[1], np.zeros(2), atol=1e-7)
    (y * y).sum().backward()
    g = _n(x.grad)
    assert np.all(np.isfinite(g))
    np.testing.assert_allclose(g[1], np.zeros(2), atol=1e-7)
    tx = torch.tensor(Z, requires_grad=True, device="cuda")
    ty = F.normalize(tx, p=2.0, dim=1)
    (ty * ty).sum().backward()
    tg = tx.grad.detach().cpu().numpy()
    if np.all(np.isfinite(tg)):
        np.testing.assert_allclose(g, tg, rtol=1e-5, atol=1e-5)
