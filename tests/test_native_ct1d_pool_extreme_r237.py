# -*- coding: utf-8 -*-
"""R237: 原生 CUDA 内核 — conv_transpose1d（fwd/dx/dw/db）、专用 1D 池化（avg/max）、
dim=None 两段式 amax/amin 归约。

CUDA 原生路径 vs torch 2.6 CUDA 前向+梯度直接对拍，并断言对应原生内核发射。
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


@CUDA
def test_native_conv_transpose1d_parity():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as TFF
    rng = np.random.default_rng(41)
    cases = [
        # (x_shape, w_shape, stride, padding, output_padding, groups, dilation)
        ((2, 4, 7), (4, 6, 3), 2, 1, 1, 1, 1),
        ((2, 4, 7), (4, 6, 3), 1, 0, 0, 1, 1),
        ((2, 4, 7), (4, 6, 3), 2, 0, 0, 1, 2),
        ((2, 6, 9), (6, 6, 4), 3, 1, 2, 1, 1),
        ((2, 6, 8), (6, 3, 3), 2, 1, 1, 2, 1),
        ((2, 9, 6), (9, 2, 4), 1, 0, 0, 3, 1),
        ((1, 3, 5), (3, 4, 5), 4, 2, 1, 1, 1),
        ((2, 4, 9), (4, 6, 1), 2, 1, 0, 1, 1),
        ((2, 8, 16), (8, 8, 4), 2, 1, 1, 1, 1),
    ]
    for xs, ws, s, p, op, g, d in cases:
        N, Cin, L = xs
        Cout = ws[1] * g
        x = rng.normal(size=xs).astype(np.float32)
        w = rng.normal(size=ws).astype(np.float32)
        b = rng.normal(size=(Cout,)).astype(np.float32)
        xo = T.tensor(x.copy(), device="cuda", requires_grad=True)
        wo = T.tensor(w.copy(), device="cuda", requires_grad=True)
        bo = T.tensor(b.copy(), device="cuda", requires_grad=True)
        yo = T.conv_transpose1d(xo, wo, bo, stride=s, padding=p, output_padding=op,
                                groups=g, dilation=d)
        xt = torch.from_numpy(x.copy()).cuda().requires_grad_(True)
        wt = torch.from_numpy(w.copy()).cuda().requires_grad_(True)
        bt = torch.from_numpy(b.copy()).cuda().requires_grad_(True)
        yt = TFF.conv_transpose1d(xt, wt, bt, stride=s, padding=p, output_padding=op,
                                  groups=g, dilation=d)
        assert tuple(yo.shape) == tuple(yt.shape), (xs, ws, yo.shape, yt.shape)
        assert _rel(yo, yt) < 2e-5
        gw = rng.normal(size=tuple(yt.shape)).astype(np.float32)
        (yo * T.tensor(gw.copy(), device="cuda")).sum().backward()
        yt.backward(torch.from_numpy(gw.copy()).cuda())
        assert _rel(xo.grad, xt.grad) < 5e-4
        assert _rel(wo.grad, wt.grad) < 5e-4
        assert _rel(bo.grad, bt.grad) < 5e-4
    # 无 bias 也支持
    x = rng.normal(size=(2, 4, 7)).astype(np.float32)
    w = rng.normal(size=(4, 6, 3)).astype(np.float32)
    yo = T.conv_transpose1d(T.tensor(x.copy(), device="cuda"), T.tensor(w.copy(), device="cuda"), None, stride=2, padding=1)
    yt = TFF.conv_transpose1d(torch.from_numpy(x.copy()).cuda(), torch.from_numpy(w.copy()).cuda(), None, stride=2, padding=1)
    assert _rel(yo, yt) < 2e-5
    st = NK.native_status()
    assert "conv" in st["modules"] and not st["failed"]
    for k in ("r233_ct1d_fwd", "r233_ct1d_dx", "r233_ct1d_dw", "r233_ct1d_db"):
        assert k in st["launched"], k


@CUDA
def test_native_pool1d_parity():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as TFF
    rng = np.random.default_rng(42)
    cases = [
        ("max", (4, 8, 37), dict(kernel_size=3, stride=2, padding=1)),
        ("max", (4, 8, 37), dict(kernel_size=3, stride=2, padding=1, ceil_mode=True)),
        ("max", (2, 3, 21), dict(kernel_size=5, stride=2, padding=2)),
        ("avg", (4, 8, 37), dict(kernel_size=3, stride=2, padding=1)),
        ("avg", (4, 8, 37), dict(kernel_size=3, stride=2, padding=1, count_include_pad=False)),
        ("avg", (4, 8, 37), dict(kernel_size=3, stride=2, padding=1, ceil_mode=True, count_include_pad=False)),
        ("avg", (2, 3, 17), dict(kernel_size=1, stride=2)),
        ("max", (8, 64, 4096), dict(kernel_size=5, stride=2, padding=2)),
        ("avg", (8, 64, 4096), dict(kernel_size=5, stride=2, padding=2)),
    ]
    for mode, shape, kw in cases:
        x = rng.normal(size=shape).astype(np.float32)
        xo = T.tensor(x.copy(), device="cuda", requires_grad=True)
        xt = torch.from_numpy(x.copy()).cuda().requires_grad_(True)
        fo = T.max_pool1d if mode == "max" else T.avg_pool1d
        ft = TFF.max_pool1d if mode == "max" else TFF.avg_pool1d
        yo = fo(xo, **kw)
        yt = ft(xt, **kw)
        assert tuple(yo.shape) == tuple(yt.shape)
        assert _rel(yo, yt) < 2e-5
        gw = rng.normal(size=tuple(yt.shape)).astype(np.float32)
        (yo * T.tensor(gw.copy(), device="cuda")).sum().backward()
        yt.backward(torch.from_numpy(gw.copy()).cuda())
        assert _rel(xo.grad, xt.grad) < 5e-4
    # divisor_override（torch 2.6 avg_pool1d 无此参数）：CUDA 原生 vs ORV CPU
    for kw in [dict(kernel_size=4, stride=3, padding=2, divisor_override=5),
               dict(kernel_size=3, stride=2, padding=1, divisor_override=2.5, ceil_mode=True)]:
        x = rng.normal(size=(2, 5, 29)).astype(np.float32)
        xo = T.tensor(x.copy(), device="cuda", requires_grad=True)
        yo = T.avg_pool1d(xo, **kw)
        xc = T.tensor(x.copy(), requires_grad=True)
        yc = T.avg_pool1d(xc, **kw)
        gw = rng.normal(size=tuple(yc.shape)).astype(np.float32)
        (yo * T.tensor(gw.copy(), device="cuda")).sum().backward()
        (yc * T.tensor(gw.copy())).sum().backward()
        assert _rel(yo, yc) < 2e-5 and _rel(xo.grad, xc.grad) < 5e-4
    # 并列最大值：与 ORV CPU 一致（取第一个）
    xi = rng.integers(-2, 3, size=(2, 3, 33)).astype(np.float32)
    xo = T.tensor(xi.copy(), device="cuda", requires_grad=True)
    xc = T.tensor(xi.copy(), requires_grad=True)
    yo = T.max_pool1d(xo, 3, 2, 1)
    yc = T.max_pool1d(xc, 3, 2, 1)
    gw = rng.normal(size=tuple(yc.shape)).astype(np.float32)
    (yo * T.tensor(gw.copy(), device="cuda")).sum().backward()
    (yc * T.tensor(gw.copy())).sum().backward()
    assert _rel(yo, yc) < 1e-6 and _rel(xo.grad, xc.grad) < 1e-6
    st = NK.native_status()
    assert "pool" in st["modules"] and not st["failed"]
    for k in ("r233_maxpool1d_fwd", "r233_maxpool1d_bwd",
              "r233_avgpool1d_fwd", "r233_avgpool1d_bwd"):
        assert k in st["launched"], k


@CUDA
def test_native_global_extreme_parity():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(43)
    for shape, keepd in [((1024, 1024), False), ((1024, 1024), True),
                         ((257, 1020), False), ((8, 32, 1024), False),
                         ((32, 64), False)]:
        x = rng.normal(size=shape).astype(np.float32)
        for nm in ("amax", "amin"):
            xo = T.tensor(x.copy(), device="cuda", requires_grad=True)
            xt = torch.from_numpy(x.copy()).cuda().requires_grad_(True)
            yo = getattr(T, nm)(xo, dim=None, keepdim=keepd)
            yt = getattr(torch, nm)(xt, dim=None, keepdim=keepd)
            assert tuple(yo.shape) == tuple(yt.shape)
            assert _rel(yo, yt) < 1e-6
            gw = rng.normal(size=tuple(yt.shape)).astype(np.float32)
            (yo * T.tensor(gw.copy(), device="cuda")).sum().backward()
            yt.backward(torch.from_numpy(gw.copy()).cuda())
            assert _rel(xo.grad, xt.grad) < 5e-4
    # 并列极值：取最小全局下标（同 ORV CPU）
    for nm, pick in (("amax", np.argmax), ("amin", np.argmin)):
        arr = rng.integers(-2, 3, size=(64, 1025)).astype(np.float32)
        xo = T.tensor(arr.copy(), device="cuda", requires_grad=True)
        xc = T.tensor(arr.copy(), requires_grad=True)
        yo = getattr(T, nm)(xo)
        yc = getattr(T, nm)(xc)
        (yo * 3.0).sum().backward()
        (yc * 3.0).sum().backward()
        assert float(yo.to_numpy()) == float(yc.to_numpy())
        assert int(np.argmax(np.abs(xo.grad.to_numpy()))) == int(pick(arr))
        assert _rel(xo.grad, xc.grad) < 1e-6
    # 末维/dim 路径仍走原有内核
    x = rng.normal(size=(16, 37)).astype(np.float32)
    xo = T.tensor(x.copy(), device="cuda")
    xt = torch.from_numpy(x.copy()).cuda()
    assert _rel(T.amax(xo, dim=-1), torch.amax(xt, dim=-1)) < 1e-6
    assert _rel(T.amin(xo, dim=1, keepdim=True), torch.amin(xt, dim=1, keepdim=True)) < 1e-6
    st = NK.native_status()
    assert "reduce" in st["modules"] and not st["failed"]
    for k in ("r233_global_extreme_part", "r233_global_extreme_final", "r233_global_extreme_bwd"):
        assert k in st["launched"], k
