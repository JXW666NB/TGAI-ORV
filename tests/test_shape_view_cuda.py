# -*- coding: utf-8 -*-
"""R109: R106 shape/view ops on CUDA tensors vs torch.cuda (fwd + grad).

R106 的 19 个 shape op 于 R109 接上 CUDA 路径：
- 大多数用 ORV 已有 CUDA 原语组合（reshape/permute/getitem/cat/broadcast add）
- flip 族（rot90/fliplr/flipud）用负步长切片；diag 族用 R109 的 6 个 CUDA 内核
无 CUDA 设备时全部 skip。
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


def _pair(arr):
    a = T.tensor(np.asarray(arr, np.float32).copy()).cuda()
    a.requires_grad = True
    b = torch_tensor(arr)
    return a, b


def torch_tensor(arr):
    import torch
    return torch.tensor(np.asarray(arr, np.float32).copy(), requires_grad=True, device="cuda")


def _chk(name, arr, ofn, tfn, rtol=1e-5):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch 没有 CUDA")
    a, b = _pair(arr)
    o = ofn(a); t = tfn(b)
    assert tuple(o.shape) == tuple(t.shape), (name, tuple(o.shape), tuple(t.shape))
    np.testing.assert_allclose(o.to_numpy(), t.detach().cpu().numpy(), rtol=rtol, atol=1e-6,
                               err_msg=name + " fwd")
    g = np.random.default_rng(4).normal(size=tuple(t.shape)).astype(np.float32)
    o.backward(T.tensor(g.copy()).cuda())
    t.backward(torch.tensor(g.copy(), device="cuda"))
    gn = a.grad.to_numpy()
    np.testing.assert_allclose(gn, b.grad.detach().cpu().numpy(), rtol=rtol * 5, atol=1e-5,
                               err_msg=name + " grad")


X = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
X23 = np.arange(6, dtype=np.float32).reshape(2, 3)


@CUDA
def test_cuda_shape_view_basic():
    _chk("squeeze", np.arange(6, dtype=np.float32).reshape(1, 3, 1, 2), T.squeeze, lambda t: t.squeeze())
    _chk("squeeze dim", np.arange(6, dtype=np.float32).reshape(1, 3, 1, 2),
         lambda t: T.squeeze(t, 2), lambda t: t.squeeze(2))
    _chk("unsqueeze", X23, lambda t: T.unsqueeze(t, 1), lambda t: t.unsqueeze(1))
    _chk("unsqueeze neg", X23, lambda t: T.unsqueeze(t, -1), lambda t: t.unsqueeze(-1))
    _chk("flatten", X, T.flatten, lambda t: t.flatten())
    _chk("flatten range", X, lambda t: T.flatten(t, 1, 2), lambda t: t.flatten(1, 2))
    _chk("ravel", X, T.ravel, lambda t: t.ravel())
    _chk("movedim", X, lambda t: T.movedim(t, 0, -1), lambda t: torch_movedim(t, 0, -1))
    _chk("movedim multi", X, lambda t: T.movedim(t, (0, 1), (2, 0)),
         lambda t: torch_movedim(t, (0, 1), (2, 0)))


def torch_movedim(t, s, d):
    import torch
    return torch.movedim(t, s, d)


@CUDA
def test_cuda_shape_view_repeat_expand():
    _chk("tile", X23, lambda t: T.tile(t, (2, 3)), lambda t: t.tile((2, 3)))
    _chk("tile 1d dims", X23, lambda t: T.tile(t, (3,)), lambda t: t.tile((3,)))
    _chk("tile 3d", X, lambda t: T.tile(t, (2, 1, 2)), lambda t: t.tile((2, 1, 2)))
    _chk("repeat", X23, lambda t: T.repeat(t, 2, 3), lambda t: t.repeat(2, 3))
    _chk("repeat extra", X23, lambda t: T.repeat(t, 1, 2, 3), lambda t: t.repeat(1, 2, 3))
    _chk("expand", np.ones((1, 3), np.float32), lambda t: T.expand(t, 4, 3), lambda t: t.expand(4, 3))
    _chk("expand -1", np.ones((1, 3), np.float32), lambda t: T.expand(t, 4, -1), lambda t: t.expand(4, -1))
    _chk("expand lead", np.ones((3,), np.float32), lambda t: T.expand(t, 2, 3), lambda t: t.expand(2, 3))


@CUDA
def test_cuda_shape_view_diag():
    _chk("diag 1d", np.array([1., 2., 3.], np.float32), T.diag, lambda t: t.diag())
    _chk("diag 1d k=1", np.array([1., 2., 3.], np.float32), lambda t: T.diag(t, 1),
         lambda t: t.diag(1))
    _chk("diag 1d k=-1", np.array([1., 2., 3.], np.float32), lambda t: T.diag(t, -1),
         lambda t: t.diag(-1))
    _chk("diag 2d", np.arange(9., dtype=np.float32).reshape(3, 3), T.diag, lambda t: t.diag())
    _chk("diag 2d k=1", np.arange(9., dtype=np.float32).reshape(3, 3), lambda t: T.diag(t, 1),
         lambda t: t.diag(1))
    _chk("diag 2d rect", np.arange(12., dtype=np.float32).reshape(3, 4), T.diag, lambda t: t.diag())
    _chk("diag 2d rect k=2", np.arange(12., dtype=np.float32).reshape(3, 4), lambda t: T.diag(t, 2),
         lambda t: t.diag(2))
    _chk("diag_embed", np.arange(6., dtype=np.float32).reshape(2, 3), T.diag_embed,
         lambda t: t.diag_embed())
    _chk("diag_embed k=1", np.arange(6., dtype=np.float32).reshape(2, 3),
         lambda t: T.diag_embed(t, 1), lambda t: t.diag_embed(1))
    _chk("diag_embed k=-1", np.arange(6., dtype=np.float32).reshape(2, 3),
         lambda t: T.diag_embed(t, -1), lambda t: t.diag_embed(-1))
    _chk("diag_embed 3d", np.arange(12., dtype=np.float32).reshape(2, 2, 3), T.diag_embed,
         lambda t: t.diag_embed())
    _chk("diagflat", np.arange(6., dtype=np.float32).reshape(2, 3), T.diagflat, lambda t: t.diagflat())
    _chk("diagflat k=1", np.arange(6., dtype=np.float32).reshape(2, 3),
         lambda t: T.diagflat(t, 1), lambda t: t.diagflat(1))


@CUDA
def test_cuda_shape_view_flip_rot():
    _chk("rot90 k=1", X, lambda t: T.rot90(t, 1), lambda t: t.rot90(1))
    _chk("rot90 k=2", X, lambda t: T.rot90(t, 2), lambda t: t.rot90(2))
    _chk("rot90 k=3", X, lambda t: T.rot90(t, 3), lambda t: t.rot90(3))
    _chk("fliplr", X23, T.fliplr, lambda t: t.fliplr())
    _chk("flipud", X23, T.flipud, lambda t: t.flipud())
    _chk("fliplr 3d", X, T.fliplr, lambda t: t.fliplr())
    _chk("flipud 3d", X, T.flipud, lambda t: t.flipud())


@CUDA
def test_cuda_shape_view_unbind_stacks_meshgrid():
    torch = pytest.importorskip("torch")
    a = T.tensor(X.copy()).cuda(); a.requires_grad = True
    b = torch.tensor(X.copy(), requires_grad=True, device="cuda")
    u = T.unbind(a, 1); tu = torch.unbind(b, 1)
    assert len(u) == len(tu) and all(tuple(x.shape) == tuple(t.shape) for x, t in zip(u, tu))
    (u[0] * 1 + u[1] * 2 + u[2] * 3).sum().backward()
    (tu[0] * 1 + tu[1] * 2 + tu[2] * 3).sum().backward()
    np.testing.assert_allclose(a.grad.to_numpy(), b.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)

    for nm, ofn, tfn, arrs in [
        ("vstack", T.vstack, torch.vstack, [np.ones((2, 3), np.float32), np.ones((4, 3), np.float32) * 2]),
        ("hstack", T.hstack, torch.hstack, [np.ones((2, 3), np.float32), np.ones((2, 4), np.float32) * 2]),
        ("column_stack", T.column_stack, torch.column_stack,
         [np.arange(3., dtype=np.float32), np.arange(3., dtype=np.float32) * 2]),
    ]:
        aa = [T.tensor(v.copy()).cuda() for v in arrs]
        for x in aa:
            x.requires_grad = True
        bb = [torch.tensor(v.copy(), requires_grad=True, device="cuda") for v in arrs]
        o = ofn(aa); t = tfn(bb)
        assert tuple(o.shape) == tuple(t.shape), nm
        o.sum().backward(); t.sum().backward()
        for x, y in zip(aa, bb):
            np.testing.assert_allclose(x.grad.to_numpy(), y.grad.detach().cpu().numpy(),
                                       rtol=1e-5, atol=1e-6, err_msg=nm)

    a1 = T.tensor(np.arange(2., dtype=np.float32)).cuda(); a1.requires_grad = True
    a2 = T.tensor(np.arange(3., dtype=np.float32)).cuda(); a2.requires_grad = True
    oo = T.meshgrid(a1, a2)
    (oo[0] * 2 + oo[1] * 3).sum().backward()
    b1 = torch.arange(2., requires_grad=True, device="cuda")
    b2 = torch.arange(3., requires_grad=True, device="cuda")
    tt = torch.meshgrid(b1, b2)
    (tt[0] * 2 + tt[1] * 3).sum().backward()
    for x, y in zip(oo, tt):
        np.testing.assert_allclose(x.to_numpy(), y.detach().cpu().numpy(), rtol=1e-6, atol=0)
    np.testing.assert_allclose(a1.grad.to_numpy(), b1.grad.detach().cpu().numpy(), rtol=1e-5, atol=0)
    np.testing.assert_allclose(a2.grad.to_numpy(), b2.grad.detach().cpu().numpy(), rtol=1e-5, atol=0)
