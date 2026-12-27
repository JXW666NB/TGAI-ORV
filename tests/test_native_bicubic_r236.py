# -*- coding: utf-8 -*-
"""R236: 原生 bicubic 2D 插值（可分离两趟 + 输入中心确定性反向）。

CUDA 原生路径 vs torch 2.6 CUDA 前向+梯度直接对拍（对齐 R225 CPU 用例 + 非整数缩放/下采样/边界）；
并验证 `TG_NO_NATIVE=1` 时回退旧组合实现仍与 torch 一致。仅 CUDA 机器运行；无 CUDA skip。
"""
import os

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

CASES = [
    ((1, 2, 4, 5), dict(size=(8, 10)), False),
    ((2, 3, 5, 7), dict(size=(3, 4)), False),
    ((1, 1, 4, 4), dict(scale_factor=2.0), False),
    ((1, 2, 8, 8), dict(scale_factor=0.5), False),
    ((1, 2, 4, 5), dict(size=(8, 10)), True),
    ((2, 3, 5, 7), dict(size=(3, 4)), True),
    ((1, 2, 6, 4), dict(scale_factor=(1.5, 2.0)), False),
    ((2, 3, 64, 64), dict(size=(128, 128)), False),
    ((2, 3, 64, 64), dict(size=(100, 37)), False),
    ((2, 3, 64, 64), dict(size=(100, 37)), True),
    ((2, 3, 17, 19), dict(scale_factor=0.5), False),
    ((1, 2, 5, 7), dict(size=(1, 7)), False),
    ((1, 2, 5, 7), dict(size=(1, 7)), True),
]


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
def test_native_bicubic_matches_torch_cuda_fwd_and_grad():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as TFF
    rng = np.random.default_rng(31)
    for shape, kw, ac in CASES:
        x = rng.normal(size=shape).astype(np.float32)
        xo = T.tensor(x.copy(), device="cuda", requires_grad=True)
        yo = T.functional.interpolate(xo, mode="bicubic", align_corners=ac, **kw)
        assert getattr(yo, "device", "cpu") == "cuda"
        xt = torch.from_numpy(x.copy()).cuda().requires_grad_(True)
        yt = TFF.interpolate(xt, mode="bicubic", align_corners=ac, **kw)
        assert tuple(yo.shape) == tuple(yt.shape)
        assert _rel(yo, yt) < 2e-6, (shape, kw, ac, _rel(yo, yt))
        gw = rng.normal(size=tuple(yt.shape)).astype(np.float32)
        (yo * T.tensor(gw.copy(), device="cuda")).sum().backward()
        yt.backward(torch.from_numpy(gw.copy()).cuda())
        assert _rel(xo.grad, xt.grad) < 2e-6, (shape, kw, ac, _rel(xo.grad, xt.grad))
    st = NK.native_status()
    assert "resample" in st["modules"] and not st["failed"]
    for k in ("r233_bicubic_axis", "r233_bicubic_h_fwd", "r233_bicubic_v_fwd",
              "r233_bicubic_h_bwd", "r233_bicubic_v_bwd"):
        assert k in st["launched"], k


@CUDA
def test_native_bicubic_upsample_module_and_errors():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as TFF
    rng = np.random.default_rng(32)
    x = rng.normal(size=(2, 3, 6, 8)).astype(np.float32)
    mod = T.nn.Upsample(size=(11, 13), mode="bicubic", align_corners=False)
    yo = mod(T.tensor(x.copy(), device="cuda"))
    yt = TFF.interpolate(torch.from_numpy(x.copy()).cuda(), size=(11, 13),
                         mode="bicubic", align_corners=False)
    assert _rel(yo, yt) < 2e-6
    # 错误语义保持
    with pytest.raises(ValueError):
        T.functional.interpolate(T.tensor(np.zeros((2, 3, 4), np.float32), device="cuda"),
                                 size=8, mode="bicubic")
    with pytest.raises(NotImplementedError):
        T.functional.interpolate(T.tensor(np.zeros((1, 1, 4, 4), np.float32), device="cuda"),
                                 size=8, mode="bicubic", antialias=True)


@CUDA
def test_native_bicubic_fallback_when_disabled(monkeypatch):
    torch = pytest.importorskip("torch")
    import torch.nn.functional as TFF
    rng = np.random.default_rng(33)
    x = rng.normal(size=(1, 2, 4, 5)).astype(np.float32)
    monkeypatch.setenv("TG_NO_NATIVE", "1")
    xo = T.tensor(x.copy(), device="cuda", requires_grad=True)
    yo = T.functional.interpolate(xo, size=(8, 10), mode="bicubic", align_corners=False)
    xt = torch.from_numpy(x.copy()).cuda().requires_grad_(True)
    yt = TFF.interpolate(xt, size=(8, 10), mode="bicubic", align_corners=False)
    assert _rel(yo, yt) < 2e-6
    gw = rng.normal(size=tuple(yt.shape)).astype(np.float32)
    (yo * T.tensor(gw.copy(), device="cuda")).sum().backward()
    yt.backward(torch.from_numpy(gw.copy()).cuda())
    assert _rel(xo.grad, xt.grad) < 2e-6
