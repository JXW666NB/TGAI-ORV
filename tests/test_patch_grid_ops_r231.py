# -*- coding: utf-8 -*-
"""R231: F.unfold(im2col)/F.fold、adaptive_max_pool1d/2d/3d(+modules)、
grid_sample(2D bilinear/nearest × zeros/border/reflection × align_corners)、affine_grid
—— 与 torch 2.13 CPU 前向 + 梯度对拍。"""
import numpy as np
import pytest

import tgai_go.train as T

torch = pytest.importorskip("torch")
import torch.nn.functional as TF  # noqa: E402


def _rel(a, b):
    if hasattr(a, "to_numpy"):
        a = a.to_numpy()
    elif hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    if hasattr(b, "to_numpy"):
        b = b.to_numpy()
    elif hasattr(b, "detach"):
        b = b.detach().cpu().numpy()
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(1e-9, float(np.abs(b).max())))


def _np(t):
    return t.to_numpy() if hasattr(t, "to_numpy") else np.asarray(t)


@pytest.mark.parametrize("k,s,p,d", [
    ((3, 3), (1, 1), (1, 1), (1, 1)),
    ((3, 2), (2, 1), (1, 2), (1, 2)),
    ((2, 2), (2, 2), (0, 0), (2, 2)),
    ((4, 3), (2, 2), (1, 1), (1, 1)),
])
def test_unfold_fold_matches_torch_fwd_grad(k, s, p, d):
    rng = np.random.default_rng(31)
    x = rng.normal(size=(2, 3, 9, 10)).astype(np.float32)
    xo = T.tensor(x.copy(), requires_grad=True)
    xt = torch.from_numpy(x.copy()).requires_grad_(True)
    yo = T.functional.unfold(xo, k, dilation=d, padding=p, stride=s)
    yt = TF.unfold(xt, k, dilation=d, padding=p, stride=s)
    assert tuple(yo.shape) == tuple(yt.shape)
    assert _rel(yo, yt) < 2e-5
    gw = rng.normal(size=tuple(yt.shape)).astype(np.float32)
    (yo * T.tensor(gw.copy())).sum().backward()
    yt.backward(torch.from_numpy(gw.copy()))
    assert _rel(xo.grad, xt.grad) < 5e-4

    # fold（用 unfold 的列做输入；重叠累加）
    cols = rng.normal(size=tuple(yt.shape)).astype(np.float32)
    col_t = T.tensor(cols.copy(), requires_grad=True)
    fo = T.fold(col_t, (9, 10), k, dilation=d, padding=p, stride=s)
    ft_in = torch.from_numpy(cols.copy()).requires_grad_(True)
    ft = TF.fold(ft_in, (9, 10), k, dilation=d, padding=p, stride=s)
    assert tuple(fo.shape) == tuple(ft.shape)
    assert _rel(fo, ft) < 2e-5
    gwf = rng.normal(size=tuple(ft.shape)).astype(np.float32)
    (fo * T.tensor(gwf.copy())).sum().backward()
    ft.backward(torch.from_numpy(gwf.copy()))
    assert _rel(col_t.grad, ft_in.grad) < 5e-4


def test_fold_unfold_roundtrip_sum():
    """stride=1 时 fold(unfold(x)) = 每个像素被 kh*kw 个 patch 覆盖的加权和。"""
    rng = np.random.default_rng(32)
    x = rng.normal(size=(1, 2, 6, 6)).astype(np.float32)
    cols = T.functional.unfold(T.tensor(x.copy()), (3, 3), padding=1, stride=1)
    y = T.fold(cols, (6, 6), (3, 3), padding=1, stride=1)
    xt = torch.from_numpy(x.copy())
    yt = TF.fold(TF.unfold(xt, (3, 3), padding=1, stride=1), (6, 6), (3, 3), padding=1, stride=1)
    assert _rel(y, yt) < 2e-5


def test_unfold_errors():
    x = T.tensor(np.zeros((2, 3, 5, 5), np.float32))
    with pytest.raises(ValueError):
        T.functional.unfold(T.tensor(np.zeros((2, 3, 5), np.float32)), 3)
    with pytest.raises(ValueError):
        T.fold(T.tensor(np.zeros((1, 9, 4), np.float32)), (5, 5), 3, stride=1, padding=0)


def _chk(fn_orv, fn_torch, arrays, tol=2e-5, grad_tol=5e-4, seed=7):
    rng = np.random.default_rng(seed)
    ts = [T.tensor(a.copy(), requires_grad=True) for a in arrays]
    rs = [torch.from_numpy(a.copy()).requires_grad_(True) for a in arrays]
    y = fn_orv(*ts)
    r = fn_torch(*rs)
    assert tuple(y.shape) == tuple(r.shape)
    assert _rel(y, r) < tol
    gw = rng.normal(size=tuple(r.shape)).astype(np.float32)
    (y * T.tensor(gw.copy())).sum().backward()
    r.backward(torch.from_numpy(gw.copy()))
    for t, q in zip(ts, rs):
        if q.grad is None:
            continue
        assert _rel(t.grad, q.grad) < grad_tol


def test_adaptive_max_pool1d_matches_torch():
    rng = np.random.default_rng(33)
    x = rng.normal(size=(2, 3, 11)).astype(np.float32)
    for out in (5, 11, (7,)):
        yo = T.adaptive_max_pool1d(T.tensor(x.copy()), out)
        yt = TF.adaptive_max_pool1d(torch.from_numpy(x.copy()), out)
        assert _rel(yo, yt) < 2e-5
        yo2, io = T.adaptive_max_pool1d(T.tensor(x.copy()), out, return_indices=True)
        yt2, it = TF.adaptive_max_pool1d(torch.from_numpy(x.copy()), out, return_indices=True)
        assert _rel(yo2, yt2) < 2e-5
        assert np.array_equal(_np(io), it.numpy())
        _chk(lambda a: T.adaptive_max_pool1d(a, out),
             lambda a: TF.adaptive_max_pool1d(a, out), [x])


def test_adaptive_max_pool2d_3d_matches_torch():
    rng = np.random.default_rng(34)
    x2 = rng.normal(size=(2, 3, 9, 11)).astype(np.float32)
    for out in (3, (2, 3), (None, 4)):
        yo, io = T.adaptive_max_pool2d(T.tensor(x2.copy()), out, return_indices=True)
        yt, it = TF.adaptive_max_pool2d(torch.from_numpy(x2.copy()), out, return_indices=True)
        assert tuple(yo.shape) == tuple(yt.shape)
        assert _rel(yo, yt) < 2e-5
        assert np.array_equal(_np(io), it.numpy())
        _chk(lambda a, o=out: T.adaptive_max_pool2d(a, o),
             lambda a, o=out: TF.adaptive_max_pool2d(a, o), [x2])
    x3 = rng.normal(size=(1, 2, 5, 7, 6)).astype(np.float32)
    for out in ((2, 3, 2), (3, 4, 3)):
        yo, io = T.adaptive_max_pool3d(T.tensor(x3.copy()), out, return_indices=True)
        yt, it = TF.adaptive_max_pool3d(torch.from_numpy(x3.copy()), out, return_indices=True)
        assert _rel(yo, yt) < 2e-5
        assert np.array_equal(_np(io), it.numpy())
        _chk(lambda a, o=out: T.adaptive_max_pool3d(a, o),
             lambda a, o=out: TF.adaptive_max_pool3d(a, o), [x3])


def test_adaptive_pool_modules():
    rng = np.random.default_rng(35)
    x2 = rng.normal(size=(2, 3, 8, 8)).astype(np.float32)
    m = T.nn.AdaptiveAvgPool2d((2, 3))
    mt = torch.nn.AdaptiveAvgPool2d((2, 3))
    assert _rel(m(T.tensor(x2.copy())), mt(torch.from_numpy(x2.copy()))) < 2e-5
    m3 = T.nn.AdaptiveAvgPool3d(2)
    mt3 = torch.nn.AdaptiveAvgPool3d(2)
    x3 = rng.normal(size=(1, 2, 4, 6, 6)).astype(np.float32)
    assert _rel(m3(T.tensor(x3.copy())), mt3(torch.from_numpy(x3.copy()))) < 2e-5
    mm = T.nn.AdaptiveMaxPool2d(2)
    mmt = torch.nn.AdaptiveMaxPool2d(2)
    assert _rel(mm(T.tensor(x2.copy())), mmt(torch.from_numpy(x2.copy()))) < 2e-5


@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
@pytest.mark.parametrize("padding_mode", ["zeros", "border", "reflection"])
@pytest.mark.parametrize("align_corners", [False, True])
def test_grid_sample_matches_torch_fwd_grad(mode, padding_mode, align_corners):
    rng = np.random.default_rng(36)
    x = rng.normal(size=(2, 3, 5, 6)).astype(np.float32)
    g = rng.uniform(-1.6, 1.6, size=(2, 3, 4, 2)).astype(np.float32)
    xo = T.tensor(x.copy(), requires_grad=True)
    go = T.tensor(g.copy(), requires_grad=True)
    yo = T.grid_sample(xo, go, mode=mode, padding_mode=padding_mode,
                       align_corners=align_corners)
    xt = torch.from_numpy(x.copy()).requires_grad_(True)
    gt = torch.from_numpy(g.copy()).requires_grad_(True)
    yt = TF.grid_sample(xt, gt, mode=mode, padding_mode=padding_mode,
                        align_corners=align_corners)
    assert tuple(yo.shape) == tuple(yt.shape)
    assert _rel(yo, yt) < 2e-5
    gw = rng.normal(size=tuple(yt.shape)).astype(np.float32)
    (yo * T.tensor(gw.copy())).sum().backward()
    yt.backward(torch.from_numpy(gw.copy()))
    assert _rel(xo.grad, xt.grad) < 5e-4
    if mode == "bilinear":
        assert _rel(go.grad, gt.grad) < 5e-4
    else:
        ref_grad = gt.grad if gt.grad is not None else np.zeros_like(g)
        assert _rel(go.grad, ref_grad) < 1e-6


def test_grid_sample_boundary_and_errors():
    # 小尺寸逐点对拍（含越界/折返边界）
    x = np.arange(1, 13, dtype=np.float32).reshape(1, 1, 3, 4)
    gxs = [-2.0, -1.5, -1.3, -0.8, -0.5, 0.0, 0.5, 0.8, 1.0, 1.3, 1.6, 2.0]
    gys = [-1.5, -0.7, 0.0, 0.4, 1.2]
    for ac in (False, True):
        for pm in ("zeros", "border", "reflection"):
            for mode in ("bilinear", "nearest"):
                g = np.array([[[[gx, gy] for gx in gxs] for gy in gys]], np.float32)
                yo = T.grid_sample(T.tensor(x.copy()), T.tensor(g.copy()), mode=mode,
                                   padding_mode=pm, align_corners=ac)
                yt = TF.grid_sample(torch.from_numpy(x.copy()), torch.from_numpy(g.copy()),
                                    mode=mode, padding_mode=pm, align_corners=ac)
                assert _rel(yo, yt) < 2e-5, (mode, pm, ac)
    # 错误路径
    with pytest.raises(NotImplementedError):
        T.grid_sample(T.tensor(np.zeros((1, 1, 2, 2, 2), np.float32)),
                      T.tensor(np.zeros((1, 1, 1, 3), np.float32)))
    with pytest.raises(ValueError):
        T.grid_sample(T.tensor(np.zeros((1, 1, 2, 2), np.float32)),
                      T.tensor(np.zeros((1, 1, 1, 3), np.float32)))


@pytest.mark.parametrize("align_corners", [False, True])
def test_affine_grid_matches_torch(align_corners):
    rng = np.random.default_rng(37)
    theta = rng.normal(size=(2, 2, 3)).astype(np.float32)
    to = T.tensor(theta.copy(), requires_grad=True)
    go = T.affine_grid(to, (2, 3, 4, 5), align_corners=align_corners)
    tt = torch.from_numpy(theta.copy()).requires_grad_(True)
    gt = TF.affine_grid(tt, (2, 3, 4, 5), align_corners=align_corners)
    assert tuple(go.shape) == (2, 4, 5, 2)
    assert _rel(go, gt) < 2e-5
    gw = rng.normal(size=tuple(gt.shape)).astype(np.float32)
    (go * T.tensor(gw.copy())).sum().backward()
    gt.backward(torch.from_numpy(gw.copy()))
    assert _rel(to.grad, tt.grad) < 5e-4
    # identity 仿射 ≈ 直接采样（整数像素对齐时）
    th = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], np.float32)
    g = T.affine_grid(T.tensor(th), (1, 2, 4, 5), align_corners=False)
    assert _rel(g, TF.affine_grid(torch.from_numpy(th), (1, 2, 4, 5), align_corners=False)) < 2e-5


def test_affine_grid_errors():
    th = T.tensor(np.zeros((2, 2, 3), np.float32))
    with pytest.raises(ValueError):
        T.affine_grid(th, (3, 1, 4, 4))
    with pytest.raises(ValueError):
        T.affine_grid(T.tensor(np.zeros((2, 2, 2), np.float32)), (2, 1, 4, 4))
