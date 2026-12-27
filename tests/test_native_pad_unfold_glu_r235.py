# -*- coding: utf-8 -*-
"""R235: 原生 CUDA 内核 — pad（reflect/replicate 1D/2D）、Tensor.unfold、glu。

CUDA 原生路径 vs torch 2.6 CUDA 前向+梯度直接对拍；并断言对应原生内核确实发射。
仅 CUDA 机器运行；无 CUDA skip。
"""
import numpy as np
import pytest

import tgai_go.train as T
from tgai_go.train import native_kernels as NK


def _has_cuda():
    try:
        rt = T._cuda()
        return bool(rt is not None and rt.free_device_bytes() is not None)
    except Exception:
        return False


CUDA = pytest.mark.skipif(not _has_cuda(), reason="没有可用 CUDA 设备")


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


def _chk_torch(fn_orv, fn_torch, x_np, tol=2e-5, grad_tol=5e-4, seed=7):
    """ORV CUDA 前向+梯度 vs torch CUDA。fn_orv(x) / fn_torch(xt)。"""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(seed)
    xo = T.tensor(x_np.copy(), device="cuda", requires_grad=True)
    yo = fn_orv(xo)
    assert getattr(yo, "device", "cpu") == "cuda"
    xt = torch.from_numpy(x_np.copy()).cuda().requires_grad_(True)
    yt = fn_torch(xt)
    assert tuple(yo.shape) == tuple(yt.shape), (yo.shape, yt.shape)
    assert _rel(yo, yt) < tol
    gw = rng.normal(size=tuple(yt.shape)).astype(np.float32)
    (yo * T.tensor(gw.copy(), device="cuda")).sum().backward()
    yt.backward(torch.from_numpy(gw.copy()).cuda())
    assert _rel(xo.grad, xt.grad) < grad_tol
    return yo


@CUDA
def test_native_glu_parity():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as TFF
    rng = np.random.default_rng(21)
    for shape, dim in [((8, 16, 32), -1), ((8, 16, 32), 1), ((4, 10, 6, 7), 1),
                       ((6, 8), 0), ((3, 9, 12), 2)]:
        x = rng.normal(size=shape).astype(np.float32)
        _chk_torch(lambda a, d=dim: T.glu(a, dim=d),
                   lambda t, d=dim: TFF.glu(t, dim=d),
                   x)
    st = NK.native_status()
    assert "window" in st["modules"] and not st["failed"]
    assert "r233_glu_fwd" in st["launched"] and "r233_glu_bwd" in st["launched"]
    # 边界错误语义保持：奇数维报错
    with pytest.raises(ValueError):
        T.glu(T.tensor(rng.normal(size=(2, 3, 5)).astype(np.float32), device="cuda"), dim=-1)


@CUDA
def test_native_unfold_parity():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(22)
    for shape, dim, k, s in [((8, 16, 1024), 2, 4, 2), ((8, 16, 1024), 2, 4, 4),
                             ((3, 11), 1, 3, 2), ((2, 7, 9), 0, 2, 1),
                             ((6,), 0, 2, 2), ((2, 4, 5, 6), 3, 2, 1),
                             ((2, 4, 5, 6), 2, 3, 2), ((2, 4, 5, 6), -2, 3, 1)]:
        x = rng.normal(size=shape).astype(np.float32)
        _chk_torch(lambda a, d=dim, kk=k, ss=s: T.unfold(a, d, kk, ss),
                   lambda t, d=dim, kk=k, ss=s: t.unfold(d, kk, ss), x)
    st = NK.native_status()
    assert "r233_unfold_fwd" in st["launched"] and "r233_unfold_bwd" in st["launched"]
    # size > L 参数校验保持
    xbad = T.tensor(rng.normal(size=(2, 5)).astype(np.float32), device="cuda")
    with pytest.raises(ValueError):
        T.unfold(xbad, 1, 6, 1)


@CUDA
def test_native_pad_parity():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as TFF
    rng = np.random.default_rng(23)
    cases = [
        ("r1", (2, 3, 10), (2, 3)), ("r1", (2, 3, 10), (0, 4)), ("r1", (2, 3, 10), (0, 0)),
        ("p1", (2, 3, 10), (2, 3)), ("p1", (2, 3, 10), (5, 7)), ("p1", (3, 10), (1, 2)),
        ("r2", (2, 3, 8, 9), (1, 2, 2, 1)), ("r2", (2, 3, 8, 9), (0, 0, 3, 4)),
        ("r2", (1, 2, 5, 6), (4, 4, 0, 0)),
        ("p2", (2, 3, 8, 9), (1, 2, 2, 1)), ("p2", (2, 3, 8, 9), (5, 7, 6, 4)),
        ("p2", (1, 2, 2, 2), (3, 2, 2, 3)),
    ]
    for kind, shape, pad in cases:
        x = rng.normal(size=shape).astype(np.float32)
        if kind == "r1":
            _chk_torch(lambda a, p=pad: T.reflection_pad1d(a, p),
                       lambda t, p=pad: TFF.pad(t, p, mode="reflect"), x)
        elif kind == "p1":
            _chk_torch(lambda a, p=pad: T.replication_pad1d(a, p),
                       lambda t, p=pad: TFF.pad(t, p, mode="replicate"), x)
        elif kind == "r2":
            _chk_torch(lambda a, p=pad: T.reflection_pad2d(a, p),
                       lambda t, p=pad: TFF.pad(t, p, mode="reflect"), x)
        else:
            _chk_torch(lambda a, p=pad: T.replication_pad2d(a, p),
                       lambda t, p=pad: TFF.pad(t, p, mode="replicate"), x)
    # T.pad 通用入口（尾 1/2 维走原生；3D 回退旧 gather 实现）
    for mode, shape, pad in [("reflect", (2, 3, 10), (2, 1)),
                             ("replicate", (2, 3, 10), (2, 1)),
                             ("reflect", (2, 3, 8, 9), (1, 2, 2, 1)),
                             ("replicate", (2, 3, 8, 9), (1, 2, 2, 1)),
                             ("reflect", (2, 3, 4, 5, 6), (1, 1, 1, 1, 1, 1))]:
        x = rng.normal(size=shape).astype(np.float32)
        _chk_torch(lambda a, p=pad, m=mode: T.pad(a, p, mode=m),
                   lambda t, p=pad, m=mode: TFF.pad(t, p, mode=m), x)
    st = NK.native_status()
    assert "pad" in st["modules"] and not st["failed"]
    assert "r233_pad2d_fwd" in st["launched"] and "r233_pad2d_bwd" in st["launched"]
    # reflect 非法（pad >= dim）仍报 ValueError
    xbad = T.tensor(rng.normal(size=(2, 3, 4, 5)).astype(np.float32), device="cuda")
    with pytest.raises(ValueError):
        T.reflection_pad2d(xbad, (5, 1, 1, 1))
