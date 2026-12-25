# -*- coding: utf-8 -*-
"""R129: T.linalg namespace (numpy float64 kernels) vs torch.linalg — values; det/inv/solve/cholesky grads."""
import numpy as np
import pytest
import torch

import tgai_go.train as T

L = T.linalg
A2 = np.array([[4.0, 1.0], [1.0, 3.0]], np.float32)
A3 = np.array([[6.0, 2.0, 1.0], [2.0, 5.0, 1.0], [1.0, 1.0, 4.0]], np.float32)
RECT = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], np.float32)


def test_det_inv_solve_values():
    for A in (A2, A3):
        a = T.tensor(A.copy()); ta = torch.tensor(A)
        np.testing.assert_allclose(L.det(a).to_numpy(), torch.linalg.det(ta).item(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(L.inv(a).to_numpy(), torch.linalg.inv(ta).numpy(), rtol=1e-5, atol=1e-6)
    a = T.tensor(A2.copy())
    b = np.array([1.0, 2.0], np.float32)
    np.testing.assert_allclose(L.solve(a, T.tensor(b.copy())).to_numpy(),
                               torch.linalg.solve(torch.tensor(A2), torch.tensor(b)).numpy(), rtol=1e-5, atol=1e-6)
    B = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]], np.float32)[:2]
    B = np.array([[1.0, 0.5], [0.5, 2.0]], np.float32)
    np.testing.assert_allclose(L.solve(a, T.tensor(B.copy())).to_numpy(),
                               torch.linalg.solve(torch.tensor(A2), torch.tensor(B)).numpy(), rtol=1e-5, atol=1e-6)


def test_cholesky_qr_svd_values():
    a = T.tensor(A2.copy())
    np.testing.assert_allclose(L.cholesky(a).to_numpy(), torch.linalg.cholesky(torch.tensor(A2)).numpy(), rtol=1e-5, atol=1e-6)
    r = T.tensor(RECT.copy())
    q, rr = L.qr(r)
    tq, trr = torch.linalg.qr(torch.tensor(RECT))
    assert tuple(q.shape) == tuple(tq.shape) and tuple(rr.shape) == tuple(trr.shape)
    np.testing.assert_allclose(q.to_numpy() @ rr.to_numpy(), RECT, atol=1e-4)         # QR factors reconstruct
    np.testing.assert_allclose(q.to_numpy().T @ q.to_numpy(), np.eye(2), atol=1e-5)  # orthonormal columns
    u, s, vh = L.svd(r)
    tu, ts, tvh = torch.linalg.svd(torch.tensor(RECT))
    assert tuple(u.shape) == tuple(tu.shape) and tuple(vh.shape) == tuple(tvh.shape)
    np.testing.assert_allclose(s.to_numpy(), ts.numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose((u.to_numpy()[:, :2] * s.to_numpy()) @ vh.to_numpy(), RECT, atol=1e-4)  # reconstruction
    # full_matrices=False
    u2, s2, vh2 = L.svd(r, full_matrices=False)
    assert tuple(u2.shape) == (3, 2) and tuple(vh2.shape) == (2, 2)


def test_eigen_and_rank_pinv_lstsq():
    a = T.tensor(A2.copy())
    np.testing.assert_allclose(L.eigvalsh(a).to_numpy(), torch.linalg.eigvalsh(torch.tensor(A2)).numpy(), rtol=1e-5)
    w, v = L.eigh(a)
    tw, tv = torch.linalg.eigh(torch.tensor(A2))
    np.testing.assert_allclose(w.to_numpy(), tw.numpy(), rtol=1e-5)
    np.testing.assert_allclose(v.to_numpy() @ np.diag(w.to_numpy()) @ v.to_numpy().T, A2, atol=1e-4)
    er, ei = L.eigvals(a)
    te = torch.linalg.eigvals(torch.tensor(A2))
    np.testing.assert_allclose(er.to_numpy(), te.real.numpy(), rtol=1e-5)
    np.testing.assert_allclose(ei.to_numpy(), te.imag.numpy(), atol=1e-6)
    # rank on singular matrix
    S = np.array([[1.0, 2.0], [2.0, 4.0]], np.float32)
    assert int(L.matrix_rank(T.tensor(S.copy())).to_numpy()) == 1 == int(torch.linalg.matrix_rank(torch.tensor(S)).item())
    np.testing.assert_allclose(L.pinv(a).to_numpy(), torch.linalg.pinv(torch.tensor(A2)).numpy(), rtol=1e-4, atol=1e-5)
    ls = L.lstsq(T.tensor(np.array([[1.0], [2.0], [3.0]], np.float32)),
                 T.tensor(np.array([[1.0], [2.0], [3.0]], np.float32)))
    np.testing.assert_allclose(ls.solution.to_numpy(), [[1.0]], atol=1e-4)
    assert ls.rank == 1
    sgn, logdet = L.slogdet(a)
    tsgn, tlogdet = torch.linalg.slogdet(torch.tensor(A2))
    np.testing.assert_allclose(sgn.to_numpy(), tsgn.item(), atol=1e-6)
    np.testing.assert_allclose(logdet.to_numpy(), tlogdet.item(), rtol=1e-5)


def test_linalg_norm():
    a = T.tensor(A2.copy()); ta = torch.tensor(A2)
    np.testing.assert_allclose(L.norm(a).to_numpy(), torch.linalg.norm(ta).item(), rtol=1e-5)
    np.testing.assert_allclose(L.norm(a, dim=1).to_numpy(), torch.linalg.norm(ta, dim=1).numpy(), rtol=1e-5)
    np.testing.assert_allclose(L.norm(a, ord=1).to_numpy(), torch.linalg.norm(ta, 1).item(), rtol=1e-5)
    np.testing.assert_allclose(L.norm(a, ord="nuc").to_numpy(), torch.linalg.norm(ta, "nuc").item(), rtol=1e-4)
    np.testing.assert_allclose(L.vector_norm(a, 2, dim=0).to_numpy(), torch.linalg.vector_norm(ta, 2, dim=0).numpy(), rtol=1e-5)


def _grad_check(ofn, tfn, mat, b=None):
    a = T.tensor(mat.copy(), requires_grad=True)
    ta = torch.tensor(mat, requires_grad=True)
    if b is None:
        o = ofn(a); t = tfn(ta)
    else:
        o = ofn(a, T.tensor(b.copy())); t = tfn(ta, torch.tensor(b))
    g = np.random.default_rng(0).normal(size=tuple(t.shape)).astype(np.float32)
    o.backward(g); t.backward(torch.tensor(g))
    np.testing.assert_allclose(np.asarray(a.grad), ta.grad.numpy(), rtol=1e-4, atol=1e-5)


def test_det_inv_solve_cholesky_grads():
    _grad_check(L.det, torch.linalg.det, A2)
    _grad_check(L.det, torch.linalg.det, A3)
    _grad_check(L.inv, torch.linalg.inv, A2)
    _grad_check(L.inv, torch.linalg.inv, A3)
    _grad_check(lambda z, b: L.solve(z, b), lambda z, b: torch.linalg.solve(z, b), A2, np.array([1.0, 2.0], np.float32))
    _grad_check(lambda z, b: L.solve(z, b), lambda z, b: torch.linalg.solve(z, b), A3,
                np.arange(6, dtype=np.float32).reshape(3, 2))
    _grad_check(L.cholesky, torch.linalg.cholesky, A2)
    _grad_check(L.cholesky, torch.linalg.cholesky, A3)


def test_errors_and_nondiff():
    with pytest.raises(RuntimeError):
        L.inv(T.tensor(np.array([[1.0, 2.0], [2.0, 4.0]], np.float32)))     # singular
    with pytest.raises(RuntimeError):
        L.cholesky(T.tensor(np.array([[1.0, 2.0], [2.0, 1.0]], np.float32)))  # not PD
    with pytest.raises(RuntimeError):
        L.det(T.tensor(np.ones((2, 3), np.float32)))                         # not square
    # qr/svd/eigh/pinv not differentiable → requires_grad False
    r = T.tensor(RECT.copy(), requires_grad=True)
    q, rr = L.qr(r); u, s, vh = L.svd(r)
    assert q.requires_grad is False and rr.requires_grad is False and u.requires_grad is False
