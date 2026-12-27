# -*- coding: utf-8 -*-
"""R241: ① CUDA 单轴简单切片/整维索引原生快路径（slice 组）；
② 融合原生 iSTFT（帧级 Hermitian 扩展逆 FFT + overlap-add/NOLA 归一化；fwd 2 内核 + bwd 2 内核）。

CUDA 路径 vs ORV CPU 前向+梯度对拍；并验证回退（TG_NO_NATIVE / 非 2 的幂 n_fft）与 NOLA 错误语义。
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
    if a.size == 0:
        return 0.0
    return float(np.abs(a - b).max() / max(1e-9, float(np.abs(b).max())))


@CUDA
def test_native_slice_fast_path_parity():
    rng = np.random.default_rng(81)
    cases = [
        ((5, 4), (slice(1, 4),)), ((5, 4), (0,)), ((5, 4), (-1,)),
        ((5, 4), (slice(0, 0),)), ((5, 4), (slice(3, 1),)),
        ((5, 4), (slice(None, None, -1),)),                       # 回退通用路径
        ((2, 3, 4), (slice(None), slice(1, 3), slice(None))),
        ((2, 3, 4), (Ellipsis, 0)), ((2, 3, 4), (slice(None), 2)),
        ((2, 3, 4), (1,)),
        ((2, 3, 4), (slice(1, 3), slice(0, 2))),                  # 多轴回退通用路径
        ((2, 3, 4, 5), (Ellipsis, slice(1, 4))),
        ((2, 3, 4, 5), (Ellipsis, 2)),
        ((2, 3, 4, 5), (slice(None), 1, slice(None), slice(None))),
        ((16, 513, 2), (slice(None), slice(None), 0)),
        ((16, 513, 2), (slice(None), slice(None), slice(0, 1))),
        ((16, 513, 2), (slice(None), slice(None), slice(1, 2))),
        ((2, 64), (slice(8, 20),)), ((7,), (slice(2, 5),)), ((7,), (3,)),
    ]
    for shape, idx in cases:
        x = rng.normal(size=shape).astype(np.float32)
        xc = T.tensor(x.copy(), requires_grad=True)
        xg = T.tensor(x.copy(), device="cuda", requires_grad=True)
        yc = xc[idx]
        yg = xg[idx]
        assert tuple(yg.shape) == tuple(yc.shape), (shape, idx)
        gw = rng.normal(size=tuple(yc.shape)).astype(np.float32)
        (yc * T.tensor(gw.copy())).sum().backward()
        (yg * T.tensor(gw.copy(), device="cuda")).sum().backward()
        assert _rel(yg, yc) < 2e-5, (shape, idx)
        assert _rel(xg.grad, xc.grad) < 5e-4, (shape, idx)
    st = NK.native_status()
    assert "slice" in st["modules"] and not st["failed"]
    assert "r233_slice_axis_fwd" in st["launched"]
    assert "r233_slice_axis_bwd" in st["launched"]


@CUDA
def test_native_istft_fused_parity():
    rng = np.random.default_rng(82)
    cases = [
        # (nf, hop, T, B, center, normalized, onesided, length, wkind, as_tuple)
        (1024, 256, 63, 2, True, False, True, 16000, "hann", False),
        (1024, 256, 63, 2, True, False, True, None, "hann", False),
        (1024, 256, 63, 2, False, False, True, None, "rect", False),
        (1024, 256, 63, 2, True, True, True, 8000, "hann", False),
        (16, 8, 13, 2, True, False, True, 100, "hann", False),
        (16, 8, 13, 2, True, True, True, None, "hann", False),
        (32, 8, 9, 2, False, True, True, 40, "rect", False),
        (16, 4, 10, 2, True, False, False, None, "hann", False),
        (16, 4, 10, 2, True, False, False, 50, "hann", False),
        (16, 8, 13, 2, True, False, True, 100, "hann", True),
        (16, 8, 13, 2, True, False, True, 500, "hann", False),
        (16, 8, 13, 2, True, False, True, 0, "hann", False),
        (16, 8, 13, 2, True, False, True, 7, "custom", False),
    ]
    for nf, hop, Tn, B, center, norm, one, length, wkind, tup in cases:
        F = nf // 2 + 1 if one else nf
        spec = (rng.normal(size=(B, F, Tn, 2)).astype(np.float32) * 0.5)
        if wkind == "hann":
            w = T.hann_window(nf)
        elif wkind == "rect":
            w = None
        else:
            w = T.tensor((0.5 + 0.5 * np.cos(np.linspace(-np.pi / 2, np.pi / 2, nf))).astype(np.float32))
        kw = dict(n_fft=nf, hop_length=hop, window=w, center=center, normalized=norm,
                  onesided=one, length=length)
        if tup:
            ic = (T.tensor(spec[..., 0].copy(), requires_grad=True),
                  T.tensor(spec[..., 1].copy(), requires_grad=True))
            ig = (T.tensor(spec[..., 0].copy(), device="cuda", requires_grad=True),
                  T.tensor(spec[..., 1].copy(), device="cuda", requires_grad=True))
        else:
            ic = T.tensor(spec.copy(), requires_grad=True)
            ig = T.tensor(spec.copy(), device="cuda", requires_grad=True)
        yc = T.istft(ic, **kw)
        yg = T.istft(ig, **kw)
        assert getattr(yg, "device", "cpu") == "cuda"
        assert tuple(yg.shape) == tuple(yc.shape), (yg.shape, yc.shape)
        gw = rng.normal(size=tuple(yc.shape)).astype(np.float32)
        (yc * T.tensor(gw.copy())).sum().backward()
        (yg * T.tensor(gw.copy(), device="cuda")).sum().backward()
        if tup:
            gc = [ic[0].grad, ic[1].grad]
            gg = [ig[0].grad, ig[1].grad]
        else:
            gc, gg = [ic.grad], [ig.grad]
        assert _rel(yg, yc) < 2e-5, (nf, center, norm, one, length, wkind)
        for a, b in zip(gg, gc):
            assert _rel(a, b) < 5e-4
    # NOLA 错误语义保持
    spec = rng.normal(size=(2, 513, 10, 2)).astype(np.float32) * 0.5
    with pytest.raises(ValueError):
        T.istft(T.tensor(spec.copy(), device="cuda"), n_fft=1024, hop_length=256,
                window=T.hann_window(1024), center=False)
    st = NK.native_status()
    for k in ("r233_istft_frames", "r233_istft_ola", "r233_istft_bwd_ola", "r233_istft_bwd_spec"):
        assert k in st["launched"], k


@CUDA
def test_native_istft_fallback_non_pow2_and_disabled(monkeypatch):
    rng = np.random.default_rng(83)
    # 非 2 的幂 n_fft → 回退旧链路（仍与 CPU 一致）
    nf, hop, Tn, B = 12, 4, 8, 2
    F = nf // 2 + 1
    spec = (rng.normal(size=(B, F, Tn, 2)).astype(np.float32) * 0.5)
    w = T.hann_window(nf)
    kw = dict(n_fft=nf, hop_length=hop, window=w)
    xc = T.tensor(spec.copy(), requires_grad=True)
    xg = T.tensor(spec.copy(), device="cuda", requires_grad=True)
    yc = T.istft(xc, **kw)
    yg = T.istft(xg, **kw)
    gw = rng.normal(size=tuple(yc.shape)).astype(np.float32)
    (yc * T.tensor(gw.copy())).sum().backward()
    (yg * T.tensor(gw.copy(), device="cuda")).sum().backward()
    assert _rel(yg, yc) < 2e-5 and _rel(xg.grad, xc.grad) < 5e-4
    # TG_NO_NATIVE=1 → 走旧链路的 overlap-add/缓存分支，仍一致
    spec2 = (rng.normal(size=(2, 9, 13, 2)).astype(np.float32) * 0.5)
    w2 = T.hann_window(16)
    kw2 = dict(n_fft=16, hop_length=8, window=w2, length=100)
    ref = T.istft(T.tensor(spec2.copy(), device="cuda"), **kw2)
    monkeypatch.setenv("TG_NO_NATIVE", "1")
    fb = T.istft(T.tensor(spec2.copy(), device="cuda"), **kw2)
    monkeypatch.delenv("TG_NO_NATIVE")
    assert _rel(ref, fb) < 2e-5
