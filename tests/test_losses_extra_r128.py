# -*- coding: utf-8 -*-
"""R128: generic loss functions vs torch — mse/l1/smooth_l1/huber/nll/kl_div/bce/bce_with_logits/one_hot/normalize."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

import tgai_go.train as T


def test_mse_l1_reductions_and_grad():
    x_np = np.array([1.0, 2.0, 3.0], np.float32); y_np = np.array([1.5, 1.0, 2.5], np.float32)
    for red in ("mean", "sum", "none"):
        a = T.tensor(x_np.copy(), requires_grad=True); b = T.tensor(y_np.copy(), requires_grad=True)
        o = T.mse_loss(a, b, reduction=red)
        ta = torch.tensor(x_np, requires_grad=True); tb = torch.tensor(y_np, requires_grad=True)
        t = F.mse_loss(ta, tb, reduction=red)
        np.testing.assert_allclose(o.to_numpy(), t.detach().numpy(), rtol=1e-6, atol=1e-6)
        g = np.ones_like(o.to_numpy())
        o.backward(g); t.backward(torch.tensor(g))
        np.testing.assert_allclose(np.asarray(a.grad), ta.grad.numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(np.asarray(b.grad), tb.grad.numpy(), rtol=1e-5, atol=1e-6)
        # l1
        a2 = T.tensor(x_np.copy(), requires_grad=True); ta2 = torch.tensor(x_np, requires_grad=True)
        o2 = T.l1_loss(a2, T.tensor(y_np.copy()), reduction=red)
        t2 = F.l1_loss(ta2, torch.tensor(y_np), reduction=red)
        np.testing.assert_allclose(o2.to_numpy(), t2.detach().numpy(), rtol=1e-6, atol=1e-6)
        o2.backward(g); t2.backward(torch.tensor(g))
        np.testing.assert_allclose(np.asarray(a2.grad), ta2.grad.numpy(), rtol=1e-5, atol=1e-6)


def test_smooth_l1_and_huber():
    x_np = np.array([1.0, 2.0, 3.0, 0.0], np.float32); y_np = np.array([1.1, 1.0, 2.9, 0.5], np.float32)
    for beta in (1.0, 0.1, 0.05):
        a = T.tensor(x_np.copy(), requires_grad=True); ta = torch.tensor(x_np, requires_grad=True)
        o = T.smooth_l1_loss(a, T.tensor(y_np), beta=beta)
        t = F.smooth_l1_loss(ta, torch.tensor(y_np), beta=beta)
        np.testing.assert_allclose(o.to_numpy(), t.detach().numpy(), rtol=1e-5, atol=1e-6)
        o.backward(); t.backward()
        np.testing.assert_allclose(np.asarray(a.grad), ta.grad.numpy(), rtol=1e-5, atol=1e-6)
    for delta in (1.0, 0.5, 0.1):
        a = T.tensor(x_np.copy(), requires_grad=True); ta = torch.tensor(x_np, requires_grad=True)
        o = T.huber_loss(a, T.tensor(y_np), delta=delta)
        t = F.huber_loss(ta, torch.tensor(y_np), delta=delta)
        np.testing.assert_allclose(o.to_numpy(), t.detach().numpy(), rtol=1e-5, atol=1e-6)
        o.backward(); t.backward()
        np.testing.assert_allclose(np.asarray(a.grad), ta.grad.numpy(), rtol=1e-5, atol=1e-6)


def test_nll_loss_and_ignore_index():
    logits = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]], np.float32)
    lsp = np.log(np.exp(logits) / np.exp(logits).sum(1, keepdims=True)).astype(np.float32)
    tgt = np.array([2, 0], np.int64)
    a = T.tensor(lsp.copy(), requires_grad=True)
    o = T.nll_loss(a, T.tensor(tgt.copy(), dtype="int64"))
    ta = torch.tensor(lsp, requires_grad=True)
    t = F.nll_loss(ta, torch.tensor(tgt))
    np.testing.assert_allclose(o.to_numpy(), t.detach().numpy(), rtol=1e-5, atol=1e-6)
    o.backward(); t.backward()
    np.testing.assert_allclose(np.asarray(a.grad), ta.grad.numpy(), rtol=1e-5, atol=1e-6)
    # ignore_index: one label ignored → mean over 1 valid
    tgt2 = np.array([2, -100], np.int64)
    o2 = T.nll_loss(T.tensor(lsp.copy()), T.tensor(tgt2.copy(), dtype="int64"), ignore_index=-100)
    t2 = F.nll_loss(torch.tensor(lsp), torch.tensor(tgt2), ignore_index=-100)
    np.testing.assert_allclose(o2.to_numpy(), t2.numpy(), rtol=1e-5, atol=1e-6)
    # reduction none & sum
    o3 = T.nll_loss(T.tensor(lsp.copy()), T.tensor(tgt.copy(), dtype="int64"), reduction="none")
    np.testing.assert_allclose(o3.to_numpy(), F.nll_loss(torch.tensor(lsp), torch.tensor(tgt), reduction="none").numpy(), rtol=1e-5)
    # weight
    w = np.array([1.0, 2.0, 3.0], np.float32)
    ow = T.nll_loss(T.tensor(lsp.copy()), T.tensor(tgt.copy(), dtype="int64"), weight=T.tensor(w))
    tw = F.nll_loss(torch.tensor(lsp), torch.tensor(tgt), weight=torch.tensor(w))
    np.testing.assert_allclose(ow.to_numpy(), tw.numpy(), rtol=1e-5, atol=1e-6)


def test_kl_div():
    tgt_np = np.array([[0.3, 0.7], [0.5, 0.5]], np.float32)
    logp = np.log(tgt_np).astype(np.float32)
    for red in ("batchmean", "sum", "mean", "none"):
        a = T.tensor(logp.copy(), requires_grad=True)
        o = T.kl_div(a, T.tensor(tgt_np.copy()), reduction=red)
        ta = torch.tensor(logp, requires_grad=True)
        t = F.kl_div(ta, torch.tensor(tgt_np), reduction=red)
        np.testing.assert_allclose(o.to_numpy(), t.detach().numpy(), rtol=1e-5, atol=1e-6)
        g = np.ones_like(o.to_numpy())
        o.backward(g); t.backward(torch.tensor(g))
        np.testing.assert_allclose(np.asarray(a.grad), ta.grad.numpy(), rtol=1e-5, atol=1e-5)


def test_binary_cross_entropy_and_with_logits():
    x_np = np.array([0.8, 0.2, 0.6], np.float32); t_np = np.array([1.0, 0.0, 1.0], np.float32)
    a = T.tensor(x_np.copy(), requires_grad=True)
    o = T.binary_cross_entropy(a, T.tensor(t_np.copy()))
    ta = torch.tensor(x_np, requires_grad=True)
    t = F.binary_cross_entropy(ta, torch.tensor(t_np))
    np.testing.assert_allclose(o.to_numpy(), t.detach().numpy(), rtol=1e-5, atol=1e-6)
    o.backward(); t.backward()
    np.testing.assert_allclose(np.asarray(a.grad), ta.grad.numpy(), rtol=1e-5, atol=1e-5)
    # with logits
    z_np = np.array([1.0, -2.0], np.float32); tt_np = np.array([1.0, 0.0], np.float32)
    z = T.tensor(z_np.copy(), requires_grad=True)
    oz = T.binary_cross_entropy_with_logits(z, T.tensor(tt_np.copy()))
    tz = torch.tensor(z_np, requires_grad=True)
    tr = F.binary_cross_entropy_with_logits(tz, torch.tensor(tt_np))
    np.testing.assert_allclose(oz.to_numpy(), tr.detach().numpy(), rtol=1e-5, atol=1e-6)
    oz.backward(); tr.backward()
    np.testing.assert_allclose(np.asarray(z.grad), tz.grad.numpy(), rtol=1e-5, atol=1e-5)
    # pos_weight
    z2 = T.tensor(z_np.copy(), requires_grad=True)
    oz2 = T.binary_cross_entropy_with_logits(z2, T.tensor(tt_np.copy()), pos_weight=T.tensor(np.array([2.0], np.float32)))
    tz2 = torch.tensor(z_np, requires_grad=True)
    tr2 = F.binary_cross_entropy_with_logits(tz2, torch.tensor(tt_np), pos_weight=torch.tensor([2.0]))
    np.testing.assert_allclose(oz2.to_numpy(), tr2.detach().numpy(), rtol=1e-5, atol=1e-6)
    oz2.backward(); tr2.backward()
    np.testing.assert_allclose(np.asarray(z2.grad), tz2.grad.numpy(), rtol=1e-5, atol=1e-5)
    # weight + sum
    w = np.array([1.0, 3.0], np.float32)
    oz3 = T.binary_cross_entropy_with_logits(T.tensor(z_np.copy()), T.tensor(tt_np.copy()), weight=T.tensor(w), reduction="sum")
    tr3 = F.binary_cross_entropy_with_logits(torch.tensor(z_np), torch.tensor(tt_np), weight=torch.tensor(w), reduction="sum")
    np.testing.assert_allclose(oz3.to_numpy(), tr3.numpy(), rtol=1e-5, atol=1e-6)


def test_one_hot_and_normalize():
    t = T.tensor(np.array([2, 0, 1], np.int64), dtype="int64")
    oh = T.one_hot(t, 4)
    assert str(oh.dtype) == "torch.int64"
    np.testing.assert_array_equal(oh.to_numpy(), F.one_hot(torch.tensor([2, 0, 1]), 4).numpy())
    oh2 = T.one_hot(t)                                     # num_classes=-1 → max+1
    np.testing.assert_array_equal(oh2.to_numpy(), F.one_hot(torch.tensor([2, 0, 1])).numpy())
    with pytest.raises(RuntimeError):
        T.one_hot(T.tensor(np.array([0.0, 1.0], np.float32)), 3)   # float rejected
    # normalize
    x_np = np.array([[3.0, 4.0], [0.0, 0.0]], np.float32)
    a = T.tensor(x_np.copy(), requires_grad=True)
    o = T.normalize(a, dim=1)
    ta = torch.tensor(x_np, requires_grad=True)
    tr = F.normalize(ta, dim=1)
    np.testing.assert_allclose(o.to_numpy(), tr.detach().numpy(), rtol=1e-6, atol=1e-6)
    # p=1
    o1 = T.normalize(T.tensor(x_np.copy()), p=1, dim=1)
    np.testing.assert_allclose(o1.to_numpy(), F.normalize(torch.tensor(x_np), p=1, dim=1).numpy(), rtol=1e-6)
    g = np.array([[1.0, 0.0], [0.0, 0.0]], np.float32)
    o.backward(g); tr.backward(torch.tensor(g))
    np.testing.assert_allclose(np.asarray(a.grad), ta.grad.numpy(), rtol=1e-5, atol=1e-5)


def test_exported_names():
    for nm in ("mse_loss", "l1_loss", "smooth_l1_loss", "huber_loss", "nll_loss", "kl_div",
               "binary_cross_entropy", "binary_cross_entropy_with_logits", "one_hot", "normalize"):
        assert callable(getattr(T, nm)), "T." + nm
        assert callable(getattr(T.functional, nm)), "functional." + nm
        assert T.nn.functional is T.functional
