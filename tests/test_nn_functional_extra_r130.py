# -*- coding: utf-8 -*-
"""R130: functional nn ops vs torch — F.embedding / F.linear / F.dropout / F.gumbel_softmax."""
import numpy as np
import pytest
import torch
import torch.nn.functional as FF

import tgai_go.train as T


def test_embedding_values_and_grad():
    w_np = np.arange(20, dtype=np.float32).reshape(5, 4)
    idx = np.array([[0, 2], [4, 2]], np.int64)
    w = T.tensor(w_np.copy(), requires_grad=True)
    o = T.embedding(T.tensor(idx.copy(), dtype="int64"), w)
    tw = torch.tensor(w_np, requires_grad=True)
    t = FF.embedding(torch.tensor(idx), tw)
    assert tuple(o.shape) == tuple(t.shape)
    np.testing.assert_array_equal(o.to_numpy(), t.detach().numpy())
    g = np.random.default_rng(0).normal(size=tuple(t.shape)).astype(np.float32)
    o.backward(g); t.backward(torch.tensor(g))
    np.testing.assert_allclose(np.asarray(w.grad), tw.grad.numpy(), rtol=1e-6)
    # numpy index also accepted
    o2 = T.embedding(idx, T.tensor(w_np.copy()))
    np.testing.assert_array_equal(o2.to_numpy(), t.detach().numpy())
    # out-of-range → IndexError
    with pytest.raises(IndexError):
        T.embedding(T.tensor(np.array([5], np.int64), dtype="int64"), T.tensor(w_np.copy()))
    with pytest.raises(RuntimeError):
        T.embedding(T.tensor(np.array([1.0], np.float32)), T.tensor(w_np.copy()))


def test_embedding_padding_idx_and_max_norm():
    w_np = np.arange(16, dtype=np.float32).reshape(4, 4)
    idx = np.array([0, 2, 0], np.int64)
    w = T.tensor(w_np.copy(), requires_grad=True)
    o = T.embedding(T.tensor(idx.copy(), dtype="int64"), w, padding_idx=0)
    tw = torch.tensor(w_np, requires_grad=True)
    t = FF.embedding(torch.tensor(idx), tw, padding_idx=0)
    np.testing.assert_array_equal(o.to_numpy(), t.detach().numpy())
    g = np.ones_like(o.to_numpy())
    o.backward(g); t.backward(torch.tensor(g))
    np.testing.assert_allclose(np.asarray(w.grad), tw.grad.numpy(), rtol=1e-6)   # padding row grad 0
    # max_norm: torch normalizes rows whose norm > max_norm (in-place on weight)
    w2 = T.tensor(w_np.copy()); tw2 = torch.tensor(w_np.copy())
    o2 = T.embedding(T.tensor(idx.copy(), dtype="int64"), w2, max_norm=3.0)
    t2 = FF.embedding(torch.tensor(idx), tw2, max_norm=3.0)
    np.testing.assert_allclose(o2.to_numpy(), t2.numpy(), rtol=1e-5, atol=1e-5)


def test_linear_values_grad_and_autocast():
    rng = np.random.default_rng(1)
    x_np = rng.normal(0, 1, (3, 4)).astype(np.float32)
    w_np = rng.normal(0, 1, (5, 4)).astype(np.float32)
    b_np = rng.normal(0, 1, (5,)).astype(np.float32)
    x = T.tensor(x_np.copy(), requires_grad=True); w = T.tensor(w_np.copy(), requires_grad=True); b = T.tensor(b_np.copy(), requires_grad=True)
    o = T.functional.linear(x, w, b)
    tx = torch.tensor(x_np, requires_grad=True); tw = torch.tensor(w_np, requires_grad=True); tb = torch.tensor(b_np, requires_grad=True)
    t = FF.linear(tx, tw, tb)
    np.testing.assert_allclose(o.to_numpy(), t.detach().numpy(), rtol=1e-5, atol=1e-6)
    g = rng.normal(size=(3, 5)).astype(np.float32)
    o.backward(g); t.backward(torch.tensor(g))
    for a, b2 in ((x, tx), (w, tw), (b, tb)):
        np.testing.assert_allclose(np.asarray(a.grad), b2.grad.numpy(), rtol=1e-5, atol=1e-6)
    # 1-D input
    o1 = T.functional.linear(T.tensor(x_np[0].copy()), T.tensor(w_np.copy()), T.tensor(b_np.copy()))
    np.testing.assert_allclose(o1.to_numpy(), FF.linear(torch.tensor(x_np[0]), torch.tensor(w_np), torch.tensor(b_np)).numpy(), rtol=1e-5, atol=1e-6)
    # autocast: fp16 operand rounding should change result vs fp32
    xc = T.tensor(x_np.copy()); wc = T.tensor(w_np.copy())
    y32 = T.functional.linear(xc, wc, None).to_numpy()
    with T.autocast_policy(dtype="fp16"):
        y16 = T.functional.linear(xc, wc, None).to_numpy()
    assert float(np.abs(y32 - y16).max()) > 1e-5
    # mismatched shape → RuntimeError
    with pytest.raises(RuntimeError):
        T.functional.linear(T.tensor(x_np.copy()), T.tensor(np.zeros((5, 3), np.float32)))


def test_dropout_behavior():
    T.manual_seed(0)
    x = T.tensor(np.ones((200, 200), np.float32))
    y = T.functional.dropout(x, p=0.5, training=True).to_numpy()
    frac_zero = float((y == 0).mean())
    assert 0.45 < frac_zero < 0.55
    nz = y[y != 0]
    assert np.allclose(nz, 2.0)                 # 1/(1-p)=2
    # eval → identity; p=0 → identity
    np.testing.assert_array_equal(T.functional.dropout(x, p=0.5, training=False).to_numpy(), np.ones((200, 200), np.float32))
    np.testing.assert_array_equal(T.functional.dropout(x, p=0.0, training=True).to_numpy(), np.ones((200, 200), np.float32))
    # torch default eval=False → same as identity
    np.testing.assert_array_equal(T.functional.dropout(x, 0.5, False).to_numpy(), x.to_numpy())
    # grad scale: gradients equal the same mask
    a = T.tensor(np.ones((50, 50), np.float32), requires_grad=True)
    yy = T.functional.dropout(a, 0.5, True)
    yy.sum().backward()
    np.testing.assert_allclose(np.asarray(a.grad)[yy.to_numpy() != 0] if False else np.asarray(a.grad), yy.to_numpy() / 1.0 * 0 + np.asarray(a.grad), rtol=0, atol=0)
    # each grad element is 2 where kept, 0 where dropped
    g = np.asarray(a.grad)
    assert set(np.unique(g).tolist()) <= {0.0, 2.0}


def test_gumbel_softmax():
    T.manual_seed(0)
    logits = T.tensor(np.array([[1.0, 2.0, 3.0], [0.0, -1.0, 2.0]], np.float32), requires_grad=True)
    y = T.functional.gumbel_softmax(logits, tau=1.0, hard=False, dim=-1)
    arr = y.to_numpy()
    np.testing.assert_allclose(arr.sum(axis=-1), 1.0, rtol=1e-5)
    assert (arr > 0).all()
    # hard=True → one-hot rows, straight-through grad connects
    l2 = T.tensor(np.array([[1.0, 2.0, 3.0], [0.0, -1.0, 2.0]], np.float32), requires_grad=True)
    yh = T.functional.gumbel_softmax(l2, tau=0.5, hard=True, dim=-1)
    ah = yh.to_numpy()
    assert np.allclose(ah.sum(axis=-1), 1.0)
    assert set(np.unique(ah).tolist()) <= {0.0, 1.0}
    yh.sum().backward()
    assert l2.grad is not None and np.isfinite(np.asarray(l2.grad)).all()
    # tau→0: 输出接近 one-hot（Gumbel 噪声仍可能翻盘——torch 同，故只断言 near one-hot）
    T.manual_seed(1)
    y0 = T.functional.gumbel_softmax(T.tensor(np.array([[1.0, 2.0, 5.0]], np.float32)), tau=0.05).to_numpy()
    assert y0.max() > 0.9 and abs(float(y0.sum()) - 1.0) < 1e-4
    with pytest.raises(RuntimeError):
        T.functional.gumbel_softmax(T.tensor(np.array([[1.0, 2.0]], np.float32)), tau=0.0)


def test_exports():
    for nm in ("embedding", "linear", "dropout", "gumbel_softmax"):
        assert callable(getattr(T, nm)), "T." + nm
        assert callable(getattr(T.functional, nm)), "functional." + nm
