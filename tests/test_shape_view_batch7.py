# -*- coding: utf-8 -*-
"""R106 / M2 batch 7: shape / view / stack / diagonal / mesh ops vs torch 2.13 CPU."""
import os
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402


def _pair(arr):
    x = np.asarray(arr, np.float32).copy()
    return T.tensor(x, requires_grad=True), torch.tensor(x, requires_grad=True)


def _rel(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(1e-9, float(np.abs(b).max())))


def _chk(name, arr, ofn, tfn, rtol=1e-5):
    a, b = _pair(arr)
    o = ofn(a); t = tfn(b)
    assert tuple(o.shape) == tuple(t.shape), (name, tuple(o.shape), tuple(t.shape))
    np.testing.assert_allclose(o.to_numpy(), t.detach().numpy(), rtol=rtol, atol=1e-7, err_msg=name)
    g = np.random.default_rng(4).normal(size=tuple(t.shape)).astype(np.float32)
    (o * T.tensor(g)).sum().backward()
    (t * torch.tensor(g)).sum().backward()
    assert np.allclose(a.grad, b.grad.numpy(), rtol=rtol * 5, atol=1e-6), name + " grad"


X = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
X23 = np.arange(6, dtype=np.float32).reshape(2, 3)


def test_squeeze_unsqueeze_flatten_ravel():
    _chk("squeeze", np.arange(6, dtype=np.float32).reshape(1, 3, 1, 2),
         lambda t: T.squeeze(t), lambda t: torch.squeeze(t))
    _chk("squeeze dim", np.arange(6, dtype=np.float32).reshape(1, 3, 1, 2),
         lambda t: T.squeeze(t, 2), lambda t: torch.squeeze(t, 2))
    _chk("unsqueeze", X23, lambda t: T.unsqueeze(t, 1), lambda t: torch.unsqueeze(t, 1))
    _chk("unsqueeze neg", X23, lambda t: T.unsqueeze(t, -1), lambda t: torch.unsqueeze(t, -1))
    _chk("flatten", X, lambda t: T.flatten(t), lambda t: torch.flatten(t))
    _chk("flatten range", X, lambda t: T.flatten(t, 1, 2), lambda t: torch.flatten(t, 1, 2))
    _chk("ravel", X, lambda t: T.ravel(t), lambda t: torch.ravel(t))


def test_tile_repeat():
    _chk("tile", X23, lambda t: T.tile(t, (2, 3)), lambda t: torch.tile(t, (2, 3)))
    _chk("tile 1d dims", X23, lambda t: T.tile(t, (3,)), lambda t: torch.tile(t, (3,)))
    _chk("tile 3d", X, lambda t: T.tile(t, (2, 1, 2)), lambda t: torch.tile(t, (2, 1, 2)))
    _chk("repeat", X23, lambda t: T.repeat(t, 2, 3), lambda t: t.repeat(2, 3))
    _chk("repeat extra", X23, lambda t: T.repeat(t, 1, 2, 3), lambda t: t.repeat(1, 2, 3))
    with pytest.raises(RuntimeError):
        T.repeat(T.tensor(X23), 2)          # repeats < ndim → torch errors too


def test_movedim_expand():
    _chk("movedim", X, lambda t: T.movedim(t, 0, -1), lambda t: torch.movedim(t, 0, -1))
    _chk("movedim multi", X, lambda t: T.movedim(t, (0, 1), (2, 0)),
         lambda t: torch.movedim(t, (0, 1), (2, 0)))
    _chk("movedim neg", X, lambda t: T.movedim(t, -1, 0), lambda t: torch.movedim(t, -1, 0))
    _chk("expand", np.ones((1, 3), np.float32), lambda t: T.expand(t, 4, 3),
         lambda t: t.expand(4, 3))
    _chk("expand -1", np.ones((1, 3), np.float32), lambda t: T.expand(t, 4, -1),
         lambda t: t.expand(4, -1))
    _chk("expand lead", np.ones((3,), np.float32), lambda t: T.expand(t, 2, 3),
         lambda t: t.expand(2, 3))
    with pytest.raises(RuntimeError):
        T.expand(T.tensor(np.ones((2, 3), np.float32)), 3, 3)


def test_unbind():
    a, b = _pair(X)
    u = T.unbind(a, 1); tu = torch.unbind(b, 1)
    assert isinstance(u, tuple) and len(u) == len(tu)
    for x, y in zip(u, tu):
        assert tuple(x.shape) == tuple(y.shape)
        np.testing.assert_allclose(x.to_numpy(), y.detach().numpy(), rtol=1e-6, atol=1e-7)
    (u[0] * 1 + u[1] * 2 + u[2] * 3).sum().backward()
    (tu[0] * 1 + tu[1] * 2 + tu[2] * 3).sum().backward()
    np.testing.assert_allclose(a.grad, b.grad.numpy(), rtol=1e-6, atol=1e-6)


def test_diag_diag_embed_diagflat():
    _chk("diag 1d", np.array([1., 2., 3.], np.float32), T.diag, torch.diag)
    _chk("diag 1d k=-1", np.array([1., 2., 3.], np.float32), lambda t: T.diag(t, -1),
         lambda t: torch.diag(t, -1))
    _chk("diag 2d", np.arange(9., dtype=np.float32).reshape(3, 3), T.diag, torch.diag)
    _chk("diag 2d k=1", np.arange(9., dtype=np.float32).reshape(3, 3),
         lambda t: T.diag(t, 1), lambda t: torch.diag(t, 1))
    _chk("diag_embed", np.arange(6., dtype=np.float32).reshape(2, 3), T.diag_embed, torch.diag_embed)
    _chk("diag_embed neg", np.arange(6., dtype=np.float32).reshape(2, 3),
         lambda t: T.diag_embed(t, -1), lambda t: torch.diag_embed(t, -1))
    _chk("diagflat", np.arange(6., dtype=np.float32).reshape(2, 3), T.diagflat, torch.diagflat)


def test_meshgrid():
    a = np.arange(2., dtype=np.float32); b = np.arange(3., dtype=np.float32); c = np.arange(4., dtype=np.float32)
    for idx in ("ij", "xy"):
        oo = T.meshgrid(T.tensor(a), T.tensor(b), T.tensor(c), indexing=idx)
        tt = torch.meshgrid(torch.tensor(a), torch.tensor(b), torch.tensor(c), indexing=idx)
        assert len(oo) == len(tt)
        for x, y in zip(oo, tt):
            assert tuple(x.shape) == tuple(y.shape), idx
            np.testing.assert_allclose(x.to_numpy(), y.numpy(), rtol=1e-6, atol=0)
    # gradients
    a1 = T.tensor(a.copy(), requires_grad=True); a2 = T.tensor(b.copy(), requires_grad=True)
    o1, o2 = T.meshgrid(a1, a2)
    (o1 * 2 + o2 * 3).sum().backward()
    b1 = torch.tensor(a.copy(), requires_grad=True); b2 = torch.tensor(b.copy(), requires_grad=True)
    t1, t2 = torch.meshgrid(b1, b2)
    (t1 * 2 + t2 * 3).sum().backward()
    np.testing.assert_allclose(a1.grad, b1.grad.numpy(), rtol=1e-6, atol=0)
    np.testing.assert_allclose(a2.grad, b2.grad.numpy(), rtol=1e-6, atol=0)


def test_vstack_hstack_column_stack():
    for nm, ofn, tfn, arrs in [
        ("vstack", T.vstack, torch.vstack, [np.ones((2, 3), np.float32), np.ones((4, 3), np.float32) * 2]),
        ("vstack 1d", T.vstack, torch.vstack, [np.arange(3., dtype=np.float32), np.arange(3., dtype=np.float32) * 2]),
        ("hstack", T.hstack, torch.hstack, [np.ones((2, 3), np.float32), np.ones((2, 4), np.float32) * 2]),
        ("hstack 1d", T.hstack, torch.hstack, [np.arange(3., dtype=np.float32), np.arange(3., dtype=np.float32) * 2]),
        ("column_stack", T.column_stack, torch.column_stack,
         [np.arange(3., dtype=np.float32), np.arange(3., dtype=np.float32) * 2]),
        ("column_stack 2d", T.column_stack, torch.column_stack,
         [np.arange(6., dtype=np.float32).reshape(2, 3), np.arange(2., dtype=np.float32)]),
    ]:
        aa = [T.tensor(v.copy(), requires_grad=True) for v in arrs]
        bb = [torch.tensor(v.copy(), requires_grad=True) for v in arrs]
        o = ofn(aa); tt = tfn(bb)
        assert tuple(o.shape) == tuple(tt.shape), nm
        np.testing.assert_allclose(o.to_numpy(), tt.detach().numpy(), rtol=1e-6, atol=1e-7, err_msg=nm)
        g = np.random.default_rng(5).normal(size=tuple(tt.shape)).astype(np.float32)
        (o * T.tensor(g)).sum().backward()
        (tt * torch.tensor(g)).sum().backward()
        for x, y in zip(aa, bb):
            np.testing.assert_allclose(x.grad, y.grad.numpy(), rtol=1e-5, atol=1e-6, err_msg=nm)


@pytest.mark.parametrize("k", [0, 1, 2, 3, -1])
def test_rot90(k):
    _chk("rot90", X, lambda t: T.rot90(t, k), lambda t: torch.rot90(t, k))
    _chk("rot90 2d", X23, lambda t: T.rot90(t, k), lambda t: torch.rot90(t, k))


def test_fliplr_flipud():
    _chk("fliplr", X23, T.fliplr, torch.fliplr)
    _chk("flipud", X23, T.flipud, torch.flipud)
    _chk("fliplr 3d", X, T.fliplr, torch.fliplr)
    _chk("flipud 3d", X, T.flipud, torch.flipud)
    with pytest.raises(RuntimeError):
        T.flipud(T.tensor(np.arange(3., dtype=np.float32)))


def test_methods_and_functional_exposed():
    x = T.tensor(X23.copy())
    for nm in ("squeeze", "unsqueeze", "flatten", "tile", "repeat", "movedim",
               "expand", "unbind", "diag", "diag_embed", "diagflat", "ravel",
               "rot90", "fliplr", "flipud"):
        assert callable(getattr(x, nm)), "Tensor.%s 缺失" % nm
        assert callable(getattr(T.functional, nm)), "functional.%s 缺失" % nm
    assert callable(T.meshgrid) and callable(T.vstack) and callable(T.hstack) and callable(T.column_stack)
