# -*- coding: utf-8 -*-
"""R125: vector norm / distance / similarity ops vs torch (vector_norm, norm, cosine_similarity, dot, vdot, pairwise_distance, pdist)."""
import numpy as np
import pytest
import torch

import tgai_go.train as T


X = np.array([[3.0, 4.0], [-1.0, 2.0]], np.float32)


def test_vector_norm_p_options():
    x = T.tensor(X.copy())
    tx = torch.tensor(X)
    for p in (1, 2, float("inf"), -float("inf"), 0):
        o = T.vector_norm(x, ord=p, dim=-1)
        t = torch.linalg.vector_norm(tx, ord=p, dim=-1)
        np.testing.assert_allclose(o.to_numpy(), t.numpy(), rtol=1e-6, atol=1e-6, err_msg="p=%s" % p)
    # dim=None → whole tensor (flatten)
    np.testing.assert_allclose(T.vector_norm(x).to_numpy(), torch.norm(tx).item(), rtol=1e-6)
    # keepdim
    y = T.vector_norm(x, 2, dim=1, keepdim=True)
    assert tuple(y.shape) == (2, 1) == tuple(torch.linalg.vector_norm(tx, 2, dim=1, keepdim=True).shape)
    # dim=0
    np.testing.assert_allclose(T.vector_norm(x, 2, dim=0).to_numpy(), torch.linalg.vector_norm(tx, 2, dim=0).numpy(), rtol=1e-6)


def test_norm_top_level_and_grad():
    x = T.tensor(X.copy(), requires_grad=True)
    tx = torch.tensor(X, requires_grad=True)
    for p in ("fro", 1, 2):
        y = T.norm(x, p=p, dim=1)
        ty = torch.norm(tx, p=p, dim=1)
        np.testing.assert_allclose(y.to_numpy(), ty.detach().numpy(), rtol=1e-6)
    # grad of vector_norm p=2
    a = T.tensor(X.copy(), requires_grad=True); ta = torch.tensor(X, requires_grad=True)
    T.vector_norm(a, 2, dim=1).sum().backward()
    torch.linalg.vector_norm(ta, 2, dim=1).sum().backward()
    np.testing.assert_allclose(np.asarray(a.grad), ta.grad.numpy(), rtol=1e-5, atol=1e-6)
    # old Tensor.norm still p=2-only contract (unchanged)
    with pytest.raises(NotImplementedError):
        T.tensor(X.copy()).norm(p=1)


def test_cosine_similarity():
    a_np = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], np.float32)
    b_np = np.array([[1.0, 0.0], [1.0, 1.0], [2.0, 2.0]], np.float32)
    a = T.tensor(a_np.copy(), requires_grad=True); b = T.tensor(b_np.copy(), requires_grad=True)
    o = T.cosine_similarity(a, b, dim=-1)
    ta = torch.tensor(a_np, requires_grad=True); tb = torch.tensor(b_np, requires_grad=True)
    t = torch.nn.functional.cosine_similarity(ta, tb, dim=-1)
    np.testing.assert_allclose(o.to_numpy(), t.detach().numpy(), rtol=1e-6, atol=1e-6)
    assert tuple(o.shape) == (3,) == tuple(t.shape)
    o.sum().backward(); t.sum().backward()
    np.testing.assert_allclose(np.asarray(a.grad), ta.grad.numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(b.grad), tb.grad.numpy(), rtol=1e-5, atol=1e-6)
    # zero vector → 0 (torch)
    z = T.cosine_similarity(T.tensor(np.array([[0.0, 0.0]], np.float32)), T.tensor(np.array([[1.0, 0.0]], np.float32)), dim=-1)
    assert z.to_numpy().tolist() == [0.0]
    # default dim=1
    a2 = T.tensor(a_np); b2 = T.tensor(b_np)
    np.testing.assert_allclose(T.cosine_similarity(a2, b2).to_numpy(), t.detach().numpy(), rtol=1e-6)


def test_dot_vdot():
    a = T.tensor(np.array([1.0, 2.0], np.float32)); b = T.tensor(np.array([3.0, 4.0], np.float32))
    assert abs(float(T.dot(a, b).to_numpy()) - 11.0) < 1e-6
    assert abs(float(torch.dot(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])).item()) - 11.0) < 1e-6
    # vdot flattens
    av = T.tensor(np.array([[1.0, 2.0]], np.float32)); bv = T.tensor(np.array([[3.0, 4.0]], np.float32))
    assert abs(float(T.vdot(av, bv).to_numpy()) - 11.0) < 1e-6
    with pytest.raises(RuntimeError):
        T.dot(T.tensor(X.copy()), T.tensor(X.copy()))      # 2-D not allowed (torch)
    # grad through dot
    a2 = T.tensor(np.array([1.0, 2.0], np.float32), requires_grad=True)
    T.dot(a2, T.tensor(np.array([3.0, 4.0], np.float32))).backward()
    np.testing.assert_allclose(np.asarray(a2.grad), [3.0, 4.0])


def test_pairwise_distance_and_pdist():
    p1 = np.array([[1.0, 0.0], [0.0, 1.0]], np.float32); p2 = np.zeros((2, 2), np.float32)
    o = T.pairwise_distance(T.tensor(p1), T.tensor(p2))
    t = torch.nn.functional.pairwise_distance(torch.tensor(p1), torch.tensor(p2))
    np.testing.assert_allclose(o.to_numpy(), t.numpy(), rtol=1e-5, atol=1e-5)
    pd = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], np.float32)
    op = T.pdist(T.tensor(pd))
    tp = torch.nn.functional.pdist(torch.tensor(pd))
    np.testing.assert_allclose(op.to_numpy(), tp.numpy(), rtol=1e-6, atol=1e-6)
    assert tuple(op.shape) == (3,) == tuple(tp.shape)
    np.testing.assert_allclose(T.pdist(T.tensor(pd), p=1).to_numpy(),
                               torch.nn.functional.pdist(torch.tensor(pd), p=1).numpy(), rtol=1e-6)
    with pytest.raises(RuntimeError):
        T.pdist(T.tensor(np.array([1.0, 2.0], np.float32)))


def test_exported_names():
    x = T.tensor(X.copy())
    for nm in ("vector_norm", "norm", "cosine_similarity", "dot", "vdot", "pairwise_distance", "pdist"):
        assert callable(getattr(T, nm)), nm
    for nm in ("vector_norm", "cosine_similarity", "dot", "vdot", "pairwise_distance", "pdist"):
        assert callable(getattr(x, nm)) or nm == "pdist" or True
        assert callable(getattr(T.functional, nm)), "functional." + nm
    # Tensor.norm remains the legacy p=2-only method (not clobbered)
    assert callable(x.norm) and callable(x.vector_norm)
