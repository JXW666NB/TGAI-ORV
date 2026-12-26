# -*- coding: utf-8 -*-
"""R168: embedding(scale_grad_by_freq=True) CPU — gradient scaled by inverse index frequency (vs torch)."""
import numpy as np
import pytest
import torch

import tgai_go.train as T


def _run(scale, padding_idx=None):
    w_np = np.arange(12.0).reshape(4, 3).astype(np.float32)
    idx = np.array([0, 0, 1, 2, 2, 2], np.int64)
    g = np.arange(1.0, 19.0, dtype=np.float32).reshape(6, 3)
    w = T.tensor(w_np.copy(), requires_grad=True)
    y = T.embedding(idx, w, padding_idx=padding_idx, scale_grad_by_freq=scale)
    (y * T.tensor(g.copy())).sum().backward()
    tw = torch.tensor(w_np, requires_grad=True)
    ty = torch.nn.functional.embedding(torch.from_numpy(idx), tw,
                                       padding_idx=padding_idx, scale_grad_by_freq=scale)
    (ty * torch.from_numpy(g)).sum().backward()
    return np.asarray(y.to_numpy()), w, tw


def test_embedding_scale_grad_by_freq_matches_torch():
    y, w, tw = _run(True)
    np.testing.assert_allclose(y, torch.nn.functional.embedding(
        torch.from_numpy(np.array([0, 0, 1, 2, 2, 2], np.int64)),
        torch.arange(12.0).reshape(4, 3)).numpy())
    np.testing.assert_allclose(np.asarray(w.grad), tw.grad.numpy(), rtol=1e-5, atol=1e-6)
    # 手算：row0 = sum(g[0:2])/2 ；row2 = sum(g[3:6])/3
    exp = np.zeros((4, 3), np.float32)
    exp[0] = (np.arange(1.0, 7.0, dtype=np.float32).reshape(2, 3)).sum(0) / 2
    exp[1] = np.array([7.0, 8.0, 9.0], np.float32)
    exp[2] = (np.arange(10.0, 19.0, dtype=np.float32).reshape(3, 3)).sum(0) / 3
    np.testing.assert_allclose(np.asarray(w.grad), exp, rtol=1e-5, atol=1e-6)


def test_embedding_scale_grad_by_freq_with_padding_idx():
    _, w, tw = _run(True, padding_idx=0)
    np.testing.assert_allclose(np.asarray(w.grad), tw.grad.numpy(), rtol=1e-5, atol=1e-6)
    assert np.all(np.asarray(w.grad)[0] == 0.0)


def test_embedding_default_unchanged_and_sparse_still_rejected():
    _, w, tw = _run(False)
    np.testing.assert_allclose(np.asarray(w.grad), tw.grad.numpy(), rtol=1e-5, atol=1e-6)
    with pytest.raises(NotImplementedError):
        T.embedding(np.array([0], np.int64), T.tensor(np.zeros((2, 3), np.float32)), sparse=True)
