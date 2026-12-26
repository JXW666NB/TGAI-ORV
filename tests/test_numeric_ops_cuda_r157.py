# -*- coding: utf-8 -*-
"""R157: numeric_ops CUDA host-fallback (nan_to_num/isnan/isinf/isfinite/logcumsumexp/diff)
+ addmm/outer/tensordot CUDA via composition (guard lifted).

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

X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], np.float32)


@CUDA
def test_cuda_nan_to_num_and_predicates():
    torch = pytest.importorskip("torch")
    a = np.array([[1.0, np.nan], [np.inf, -np.inf]], np.float32)
    t = T.tensor(a.copy(), requires_grad=True).cuda()
    y = T.nan_to_num(t)
    assert y.device == "cuda"
    tx = torch.tensor(a, requires_grad=True, device="cuda")
    ty = torch.nan_to_num(tx)
    np.testing.assert_allclose(y.to_numpy(), ty.detach().cpu().numpy())
    (y * 2.0).sum().backward()
    (ty * 2.0).sum().backward()
    np.testing.assert_allclose(t.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(t.grad.to_numpy(),
                               np.where(np.isfinite(a), 2.0, 0.0).astype(np.float32), rtol=1e-5, atol=1e-6)
    x = T.tensor(np.array([[1.0, np.nan, np.inf, -np.inf]], np.float32)).cuda()
    for nm in ("isnan", "isinf", "isfinite"):
        b = getattr(T, nm)(x)
        assert b.device == "cuda"
        np.testing.assert_array_equal(b.to_numpy(),
                                      getattr(torch, nm)(torch.from_numpy(x.to_numpy())).numpy())


@CUDA
def test_cuda_logcumsumexp():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, (2, 4)).astype(np.float32)
    x = T.tensor(a.copy(), requires_grad=True).cuda()
    y = T.logcumsumexp(x, dim=1)
    assert y.device == "cuda"
    tx = torch.tensor(a, requires_grad=True, device="cuda")
    ty = torch.logcumsumexp(tx, dim=1)
    np.testing.assert_allclose(y.to_numpy(), ty.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    w = rng.normal(size=(2, 4)).astype(np.float32)
    (y * T.tensor(w).cuda()).sum().backward()
    (ty * torch.from_numpy(w).cuda()).sum().backward()
    np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-4, atol=1e-5)


@CUDA
def test_cuda_diff():
    torch = pytest.importorskip("torch")
    a = np.array([[3.0, 1.0, 4.0, 1.0], [5.0, 9.0, 2.0, 6.0]], np.float32)
    for n in (1, 2):
        x = T.tensor(a.copy(), requires_grad=True).cuda()
        y = T.diff(x, n=n, dim=1)
        tx = torch.tensor(a, requires_grad=True, device="cuda")
        ty = torch.diff(tx, n=n, dim=1)
        assert y.device == "cuda"
        np.testing.assert_allclose(y.to_numpy(), ty.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
        w = np.random.default_rng(n).normal(size=tuple(ty.shape)).astype(np.float32)
        (y * T.tensor(w).cuda()).sum().backward()
        (ty * torch.from_numpy(w).cuda()).sum().backward()
        np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)
    # prepend/append (constants)
    x = T.tensor(a.copy(), requires_grad=True).cuda()
    y = T.diff(x, dim=1, prepend=T.tensor(np.array([[0.0], [0.0]], np.float32)).cuda())
    tx = torch.tensor(a, requires_grad=True, device="cuda")
    ty = torch.diff(tx, dim=1, prepend=torch.tensor(np.array([[0.0], [0.0]], np.float32), device="cuda"))
    np.testing.assert_allclose(y.to_numpy(), ty.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)


@CUDA
def test_cuda_addmm_outer_tensordot():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    m1 = rng.normal(size=(2, 3)).astype(np.float32)
    m2 = rng.normal(size=(3, 4)).astype(np.float32)
    inp = rng.normal(size=(2, 4)).astype(np.float32)

    a = T.tensor(m1.copy(), requires_grad=True).cuda()
    b = T.tensor(m2.copy(), requires_grad=True).cuda()
    i = T.tensor(inp.copy(), requires_grad=True).cuda()
    o = T.addmm(i, a, b, beta=0.5, alpha=2.0)
    assert o.device == "cuda"
    ta = torch.tensor(m1, requires_grad=True, device="cuda")
    tb = torch.tensor(m2, requires_grad=True, device="cuda")
    ti = torch.tensor(inp, requires_grad=True, device="cuda")
    to = torch.addmm(ti, ta, tb, beta=0.5, alpha=2.0)
    np.testing.assert_allclose(o.to_numpy(), to.detach().cpu().numpy(), rtol=1e-4, atol=1e-5)
    o.sum().backward()
    to.sum().backward()
    for g, tg in ((a.grad, ta.grad), (b.grad, tb.grad), (i.grad, ti.grad)):
        np.testing.assert_allclose(g.to_numpy(), tg.cpu().numpy(), rtol=1e-4, atol=1e-5)

    u = rng.normal(size=(3,)).astype(np.float32)
    v = rng.normal(size=(4,)).astype(np.float32)
    uo = T.tensor(u.copy(), requires_grad=True).cuda()
    vo = T.tensor(v.copy(), requires_grad=True).cuda()
    oo = T.outer(uo, vo)
    assert oo.device == "cuda"
    tu = torch.tensor(u, requires_grad=True, device="cuda")
    tv = torch.tensor(v, requires_grad=True, device="cuda")
    too = torch.outer(tu, tv)
    np.testing.assert_allclose(oo.to_numpy(), too.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    oo.sum().backward(); too.sum().backward()
    np.testing.assert_allclose(uo.grad.to_numpy(), tu.grad.cpu().numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(vo.grad.to_numpy(), tv.grad.cpu().numpy(), rtol=1e-4, atol=1e-5)

    A = rng.normal(size=(2, 3, 4)).astype(np.float32)
    B = rng.normal(size=(4, 5)).astype(np.float32)
    At = T.tensor(A.copy(), requires_grad=True).cuda()
    Bt = T.tensor(B.copy(), requires_grad=True).cuda()
    ot = T.tensordot(At, Bt, dims=1)
    assert ot.device == "cuda"
    tA = torch.tensor(A, requires_grad=True, device="cuda")
    tB = torch.tensor(B, requires_grad=True, device="cuda")
    tot = torch.tensordot(tA, tB, dims=1)
    np.testing.assert_allclose(ot.to_numpy(), tot.detach().cpu().numpy(), rtol=1e-4, atol=1e-5)
    ot.sum().backward(); tot.sum().backward()
    np.testing.assert_allclose(At.grad.to_numpy(), tA.grad.cpu().numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(Bt.grad.to_numpy(), tB.grad.cpu().numpy(), rtol=1e-4, atol=1e-5)
