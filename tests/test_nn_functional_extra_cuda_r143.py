# -*- coding: utf-8 -*-
"""R143: CUDA device-mixing fixes for nn_functional_extra.dropout / gumbel_softmax + embedding CUDA.

V100 probe (before): T.dropout(cuda) → "mul 不能混用 CPU 和 CUDA 张量" (cpu mask);
T.gumbel_softmax(cuda) → "add 不能混用 CPU 和 CUDA 张量" (cpu G); hard path mixed cpu one-hot.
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


def _n(t):
    return np.asarray(t.to_numpy() if hasattr(t, "to_numpy") else t)


@CUDA
def test_cuda_dropout_values_scale_and_grad():
    x = T.tensor(np.ones((200, 200), np.float32)).cuda()
    y = T.dropout(x, p=0.5, training=True)
    assert y.device == "cuda"
    a = _n(y)
    frac_zero = float((a == 0).mean())
    assert 0.45 < frac_zero < 0.55
    assert np.allclose(a[a != 0], 2.0)              # 1/(1-p)
    # eval / p=0 → 原样返回（同设备）
    assert T.dropout(x, p=0.5, training=False).device == "cuda"
    np.testing.assert_array_equal(_n(T.dropout(x, p=0.0, training=True)), np.ones((200, 200), np.float32))

    g0 = T.tensor(np.ones((50, 50), np.float32), requires_grad=True).cuda()
    yy = T.dropout(g0, 0.5, True)
    yy.sum().backward()
    g = _n(g0.grad)
    assert set(np.unique(g).tolist()) <= {0.0, 2.0}
    assert np.allclose(g, _n(yy))                   # d(sum y)/dx = mask


@CUDA
def test_cuda_gumbel_softmax_soft_and_hard():
    logits = T.tensor(np.array([[1.0, 2.0, 3.0], [0.0, -1.0, 2.0]], np.float32), requires_grad=True).cuda()
    y = T.gumbel_softmax(logits, tau=1.0, hard=False, dim=-1)
    assert y.device == "cuda"
    arr = _n(y)
    np.testing.assert_allclose(arr.sum(axis=-1), 1.0, rtol=1e-5)
    assert (arr > 0).all()
    y.sum().backward()
    assert logits.grad is not None
    assert np.all(np.isfinite(_n(logits.grad)))

    l2 = T.tensor(np.array([[1.0, 2.0, 3.0], [0.0, -1.0, 2.0]], np.float32), requires_grad=True).cuda()
    yh = T.gumbel_softmax(l2, tau=0.5, hard=True, dim=-1)
    assert yh.device == "cuda"
    ah = _n(yh)
    assert np.allclose(ah.sum(axis=-1), 1.0)
    assert set(np.unique(ah).tolist()) <= {0.0, 1.0}
    yh.sum().backward()
    assert l2.grad is not None and np.all(np.isfinite(_n(l2.grad)))


@CUDA
def test_cuda_embedding_forward_and_grad():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    w_np = rng.normal(0, 1, (5, 3)).astype(np.float32)
    idx_np = np.array([0, 2, 1, 2], np.int64)
    w = T.tensor(w_np.copy(), requires_grad=True).cuda()
    idx = T.tensor(idx_np.copy(), dtype="int64")
    y = T.embedding(idx, w)
    assert y.device == "cuda" and tuple(y.shape) == (4, 3)
    np.testing.assert_allclose(_n(y), w_np[idx_np], rtol=1e-6)
    y.sum().backward()
    g = _n(w.grad)
    exp = np.zeros_like(w_np)
    np.add.at(exp, idx_np, np.ones((4, 3), np.float32))
    np.testing.assert_allclose(g, exp, rtol=1e-6)
