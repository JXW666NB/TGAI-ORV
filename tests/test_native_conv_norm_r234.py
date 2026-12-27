# -*- coding: utf-8 -*-
"""R234: 原生 conv2d（im2col/col2im 内核 + cuBLAS）与原生 instance_norm 内核
—— CUDA 原生路径 vs CPU（CPU 已与 torch 对拍）前向+梯度；conv2d 直接对拍 torch CUDA。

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


def _chk_cuda(fn, arrays, tol=2e-5, grad_tol=5e-4, seed=7):
    xs = [T.tensor(a.copy(), requires_grad=True) for a in arrays]
    xg = [T.tensor(a.copy(), requires_grad=True, device="cuda") for a in arrays]
    yc = fn(*xs)
    yg = fn(*xg)
    assert getattr(yg, "device", "cpu") == "cuda"
    assert tuple(yg.shape) == tuple(yc.shape)
    assert _rel(yg, yc) < tol
    w = np.random.default_rng(seed).normal(size=tuple(yc.shape)).astype(np.float32)
    (T.tensor(w) * yc).sum().backward()
    (T.tensor(w, device="cuda") * yg).sum().backward()
    for x, g in zip(xs, xg):
        if g.grad is None:
            assert x.grad is None
            continue
        assert _rel(g.grad, x.grad) < grad_tol


@CUDA
def test_native_conv2d_matches_torch():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as TF
    rng = np.random.default_rng(21)
    cfgs = [
        dict(N=2, C=3, Cout=4, H=7, W=8, k=3, s=1, p=1, d=1, g=1),
        dict(N=2, C=4, Cout=4, H=9, W=10, k=3, s=2, p=1, d=1, g=1),
        dict(N=1, C=2, Cout=4, H=9, W=9, k=3, s=1, p=2, d=2, g=1),
        dict(N=2, C=4, Cout=4, H=8, W=8, k=3, s=1, p=1, d=1, g=2),
        dict(N=2, C=4, Cout=8, H=8, W=8, k=3, s=2, p=1, d=1, g=4),
        dict(N=2, C=3, Cout=5, H=10, W=6, k=(2, 3), s=(1, 2), p=(1, 2), d=(1, 1), g=1),
    ]
    for c in cfgs:
        x = rng.normal(size=(c["N"], c["C"], c["H"], c["W"])).astype(np.float32)
        w = rng.normal(size=(c["Cout"], c["C"] // c["g"], c["k"] if isinstance(c["k"], int) else c["k"][0],
                             c["k"] if isinstance(c["k"], int) else c["k"][1])).astype(np.float32)
        b = rng.normal(size=(c["Cout"],)).astype(np.float32)
        xo = T.tensor(x.copy(), device="cuda", requires_grad=True)
        wo = T.tensor(w.copy(), device="cuda", requires_grad=True)
        bo = T.tensor(b.copy(), device="cuda", requires_grad=True)
        yo = T.conv2d(xo, wo, bo, stride=c["s"], padding=c["p"], dilation=c["d"], groups=c["g"])
        xt = torch.from_numpy(x.copy()).cuda().requires_grad_(True)
        wt = torch.from_numpy(w.copy()).cuda().requires_grad_(True)
        bt = torch.from_numpy(b.copy()).cuda().requires_grad_(True)
        yt = TF.conv2d(xt, wt, bt, stride=c["s"], padding=c["p"], dilation=c["d"], groups=c["g"])
        assert tuple(yo.shape) == tuple(yt.shape)
        assert _rel(yo, yt) < 2e-5
        gw = rng.normal(size=tuple(yt.shape)).astype(np.float32)
        (yo * T.tensor(gw.copy(), device="cuda")).sum().backward()
        yt.backward(torch.from_numpy(gw.copy()).cuda())
        assert _rel(xo.grad, xt.grad) < 5e-4
        assert _rel(wo.grad, wt.grad) < 5e-4
        assert _rel(bo.grad, bt.grad) < 5e-4
    st = NK.native_status()
    assert "conv" in st["modules"] and not st["failed"]
    assert "r233_im2col2d_fwd" in st["launched"] and "r233_col2im2d_bwd" in st["launched"]


@CUDA
def test_native_conv1d_conv3d():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as TF
    rng = np.random.default_rng(22)
    # conv1d via conv2d (kh=1)
    x = rng.normal(size=(2, 3, 11)).astype(np.float32)
    w = rng.normal(size=(4, 3, 3)).astype(np.float32)
    b = rng.normal(size=(4,)).astype(np.float32)
    xo = T.tensor(x.copy(), device="cuda", requires_grad=True)
    wo = T.tensor(w.copy(), device="cuda", requires_grad=True)
    bo = T.tensor(b.copy(), device="cuda", requires_grad=True)
    yo = T.conv1d(xo, wo, bo, stride=2, padding=1)
    xt = torch.from_numpy(x.copy()).cuda().requires_grad_(True)
    wt = torch.from_numpy(w.copy()).cuda().requires_grad_(True)
    bt = torch.from_numpy(b.copy()).cuda().requires_grad_(True)
    yt = TF.conv1d(xt, wt, bt, stride=2, padding=1)
    assert _rel(yo, yt) < 2e-5
    gw = rng.normal(size=tuple(yt.shape)).astype(np.float32)
    (yo * T.tensor(gw.copy(), device="cuda")).sum().backward()
    yt.backward(torch.from_numpy(gw.copy()).cuda())
    assert _rel(xo.grad, xt.grad) < 5e-4 and _rel(wo.grad, wt.grad) < 5e-4
    # conv3d via depth slices -> conv2d
    x3 = rng.normal(size=(1, 2, 4, 5, 5)).astype(np.float32)
    w3 = rng.normal(size=(3, 2, 2, 2, 2)).astype(np.float32)
    b3 = rng.normal(size=(3,)).astype(np.float32)
    xo3 = T.tensor(x3.copy(), device="cuda", requires_grad=True)
    wo3 = T.tensor(w3.copy(), device="cuda", requires_grad=True)
    bo3 = T.tensor(b3.copy(), device="cuda", requires_grad=True)
    yo3 = T.conv3d(xo3, wo3, bo3, stride=1, padding=1)
    xt3 = torch.from_numpy(x3.copy()).cuda().requires_grad_(True)
    wt3 = torch.from_numpy(w3.copy()).cuda().requires_grad_(True)
    bt3 = torch.from_numpy(b3.copy()).cuda().requires_grad_(True)
    yt3 = TF.conv3d(xt3, wt3, bt3, stride=1, padding=1)
    assert _rel(yo3, yt3) < 2e-5
    gw3 = rng.normal(size=tuple(yt3.shape)).astype(np.float32)
    (yo3 * T.tensor(gw3.copy(), device="cuda")).sum().backward()
    yt3.backward(torch.from_numpy(gw3.copy()).cuda())
    assert _rel(xo3.grad, xt3.grad) < 5e-4
    assert _rel(wo3.grad, wt3.grad) < 5e-4


@CUDA
def test_native_instance_norm():
    rng = np.random.default_rng(23)
    for shape in [(2, 3, 17), (2, 4, 7, 9), (2, 3, 4, 5, 6), (4, 8, 56, 56)]:
        C = shape[1]
        x = rng.normal(size=shape).astype(np.float32)
        wt = rng.normal(size=(C,)).astype(np.float32) + 1.0
        bt = rng.normal(size=(C,)).astype(np.float32)
        for eps in (1e-5, 1e-3):
            _chk_cuda(lambda a, ww, bb, e=eps: T.instance_norm(a, weight=ww, bias=bb, eps=e),
                      [x, wt, bt])
        _chk_cuda(lambda a: T.instance_norm(a), [x])
        _chk_cuda(lambda a, ww: T.instance_norm(a, weight=ww), [x, wt])
    st = NK.native_status()
    assert "norm" in st["modules"] and not st["failed"]
    assert "r233_instancenorm_fwd" in st["launched"]
    assert "r233_instancenorm_bwd" in st["launched"]
    assert "r233_instancenorm_affine_bwd" in st["launched"]
    # 模块路径（参数搬到 CUDA 后应走原生内核）
    from tgai_go.train.multimodal_train import move_module
    mod = T.nn.InstanceNorm2d(3, affine=True, eps=1e-5)
    w0 = np.asarray(mod.weight.data, np.float32).copy()
    b0 = np.asarray(mod.bias.data, np.float32).copy()
    mod_cpu = T.nn.InstanceNorm2d(3, affine=True, eps=1e-5)
    mod_cpu.weight.data = w0
    mod_cpu.bias.data = b0
    move_module(mod, "cuda")
    x2 = rng.normal(size=(2, 3, 6, 7)).astype(np.float32)
    xo = T.tensor(x2.copy(), device="cuda", requires_grad=True)
    yo = mod(xo)
    yc = mod_cpu(T.tensor(x2.copy()))
    assert _rel(yo, yc) < 2e-5
