# -*- coding: utf-8 -*-
"""R149: CUDA paths for linalg_ops (host numpy value + CUDA Tensor; differentiable det/inv/solve/cholesky
with GpuBuf-grad → numpy → h2d). Non-diff ops: host numpy → CUDA results (device correct).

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

A = np.array([[4.0, 1.0], [1.0, 3.0]], np.float32)                              # SPD
M3 = np.array([[2.0, 1.0, 0.0], [-1.0, 3.0, 1.0], [0.5, -0.5, 4.0]], np.float32)
B2 = np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)
V = np.array([1.0, -2.0], np.float32)
W = np.array([[0.3, -0.7], [1.1, 0.2]], np.float32)


@CUDA
def test_cuda_det_values_and_grads():
    torch = pytest.importorskip("torch")
    for M in (A, M3):
        x = T.tensor(M.copy(), requires_grad=True).cuda()
        d = T.linalg.det(x)
        assert d.device == "cuda" and tuple(d.shape) == ()
        tx = torch.tensor(M, requires_grad=True, device="cuda")
        td = torch.linalg.det(tx)
        np.testing.assert_allclose(float(d.to_numpy()), float(td.detach().cpu()), rtol=1e-5, atol=1e-6)
        d.backward()
        td.backward()
        np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-4, atol=1e-5)


@CUDA
def test_cuda_inv_values_and_grads():
    torch = pytest.importorskip("torch")
    x = T.tensor(A.copy(), requires_grad=True).cuda()
    y = T.linalg.inv(x)
    assert y.device == "cuda"
    tx = torch.tensor(A, requires_grad=True, device="cuda")
    ty = torch.linalg.inv(tx)
    np.testing.assert_allclose(y.to_numpy(), ty.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)

    w = T.tensor(W.copy()).cuda()
    (y * w).sum().backward()
    (ty * torch.tensor(W, device="cuda")).sum().backward()
    np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-4, atol=1e-5)


@CUDA
def test_cuda_solve_values_and_grads():
    torch = pytest.importorskip("torch")
    for bnp in (B2, V):
        a = T.tensor(A.copy(), requires_grad=True).cuda()
        b = T.tensor(bnp.copy(), requires_grad=True).cuda()
        x = T.linalg.solve(a, b)
        assert x.device == "cuda"
        ta = torch.tensor(A, requires_grad=True, device="cuda")
        tb = torch.tensor(bnp, requires_grad=True, device="cuda")
        tx = torch.linalg.solve(ta, tb)
        np.testing.assert_allclose(x.to_numpy(), tx.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
        w = T.tensor(np.ones(tuple(x.shape), np.float32)).cuda()
        (x * w).sum().backward()
        (tx * torch.ones_like(tx)).sum().backward()
        np.testing.assert_allclose(a.grad.to_numpy(), ta.grad.cpu().numpy(), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(b.grad.to_numpy(), tb.grad.cpu().numpy(), rtol=1e-4, atol=1e-5)


@CUDA
def test_cuda_cholesky_values_and_grads():
    torch = pytest.importorskip("torch")
    x = T.tensor(A.copy(), requires_grad=True).cuda()
    L = T.linalg.cholesky(x)
    assert L.device == "cuda"
    tx = torch.tensor(A, requires_grad=True, device="cuda")
    tL = torch.linalg.cholesky(tx)
    np.testing.assert_allclose(L.to_numpy(), tL.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    w = T.tensor(W.copy()).cuda()
    (L * w).sum().backward()
    (tL * torch.tensor(W, device="cuda")).sum().backward()
    np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-4, atol=1e-5)
    assert x.grad.device == "cuda"
    # upper=True: 同 CPU 语义（L.T，非可微）
    U = T.linalg.cholesky(T.tensor(A.copy()).cuda(), upper=True)
    assert U.device == "cuda"
    np.testing.assert_allclose(U.to_numpy(), L.to_numpy().T)


@CUDA
def test_cuda_linalg_non_diff_matches_cpu():
    xc = T.tensor(A.copy())
    x = T.tensor(A.copy()).cuda()
    q, r = T.linalg.qr(x)
    qc, rc = T.linalg.qr(xc)
    assert q.device == "cuda" and r.device == "cuda"
    np.testing.assert_allclose(q.to_numpy(), qc.to_numpy())
    np.testing.assert_allclose(r.to_numpy(), rc.to_numpy())

    u, s, vh = T.linalg.svd(x)
    uc, sc, vhc = T.linalg.svd(xc)
    assert u.device == "cuda" and s.device == "cuda" and vh.device == "cuda"
    np.testing.assert_allclose(s.to_numpy(), sc.to_numpy())
    np.testing.assert_allclose(u.to_numpy(), uc.to_numpy())

    w = T.linalg.eigvalsh(x)
    wc = T.linalg.eigvalsh(xc)
    assert w.device == "cuda"
    np.testing.assert_allclose(w.to_numpy(), wc.to_numpy())
    ew, ev = T.linalg.eigh(x)
    assert ew.device == "cuda" and ev.device == "cuda"
    np.testing.assert_allclose(ew.to_numpy(), wc.to_numpy())

    er, ei = T.linalg.eigvals(x)
    assert er.device == "cuda" and ei.device == "cuda"
    np.testing.assert_allclose(er.to_numpy(), np.linalg.eigvals(A).real.astype(np.float32), rtol=1e-5)

    p = T.linalg.pinv(x)
    assert p.device == "cuda"
    np.testing.assert_allclose(p.to_numpy(), T.linalg.pinv(xc).to_numpy(), rtol=1e-5, atol=1e-6)

    rk = T.linalg.matrix_rank(x)
    assert rk.device == "cuda" and int(rk.to_numpy()) == 2 and np.asarray(rk.to_numpy()).dtype == np.int64

    sg, ld = T.linalg.slogdet(x)
    assert sg.device == "cuda" and ld.device == "cuda"
    np.testing.assert_allclose(ld.to_numpy(), T.linalg.slogdet(xc)[1].to_numpy(), rtol=1e-5)

    res = T.linalg.lstsq(x, T.tensor(V.copy()).cuda())
    assert res.solution.device == "cuda" and res.singular_values.device == "cuda"
    res_cpu = T.linalg.lstsq(xc, T.tensor(V.copy()))
    np.testing.assert_allclose(res.solution.to_numpy(), res_cpu.solution.to_numpy(), rtol=1e-5, atol=1e-6)

    # 2-D matrix norm (host numpy branch) → CUDA scalar; 1-D/dim path via vector_ops CUDA
    for ord_ in (None, "fro", 1, -1, float("inf"), 2):
        n_cuda = T.linalg.norm(x, ord=ord_)
        n_cpu = T.linalg.norm(xc, ord=ord_)
        assert n_cuda.device == "cuda"
        np.testing.assert_allclose(n_cuda.to_numpy(), n_cpu.to_numpy(), rtol=1e-5, atol=1e-6)
