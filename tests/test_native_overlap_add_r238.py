# -*- coding: utf-8 -*-
"""R238: 原生 overlap-add 内核（istft 用）—— CUDA vs ORV CPU（旧 pad+add 实现）前向+梯度；
以及接入后的 istft 端到端对拍与 `TG_NO_NATIVE=1` 回退。仅 CUDA 机器运行；无 CUDA skip。
"""
import numpy as np
import pytest

import tgai_go.train as T
from tgai_go.train import native_kernels as NK
from tgai_go.train import audio_ops as AO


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
def test_native_overlap_add_parity():
    rng = np.random.default_rng(51)
    for B, Tn, K, hop in [(2, 7, 16, 8), (2, 5, 10, 4), (1, 4, 5, 8),
                          (2, 3, 4, 8), (2, 63, 1024, 256)]:
        x = rng.normal(size=(B, Tn, K)).astype(np.float32)
        xo = T.tensor(x.copy(), device="cuda", requires_grad=True)
        yo = AO._overlap_add(xo, hop)
        xc = T.tensor(x.copy(), requires_grad=True)
        yc = AO._overlap_add(xc, hop)
        assert tuple(yo.shape) == tuple(yc.shape)
        assert _rel(yo, yc) < 2e-5
        gw = rng.normal(size=tuple(yc.shape)).astype(np.float32)
        (yo * T.tensor(gw.copy(), device="cuda")).sum().backward()
        (yc * T.tensor(gw.copy())).sum().backward()
        assert _rel(xo.grad, xc.grad) < 5e-4
    st = NK.native_status()
    assert "window" in st["modules"] and not st["failed"]
    assert "r233_overlap_add_fwd" in st["launched"]
    assert "r233_overlap_add_bwd" in st["launched"]


@CUDA
def test_native_istft_parity_and_fallback(monkeypatch):
    rng = np.random.default_rng(52)
    cases = [
        (1024, 256, 63, 2, True, False, 16000),
        (1024, 256, 63, 2, True, False, None),
        (1024, 256, 63, 2, False, False, None),
        (16, 8, 13, 2, True, False, 100),
        (16, 8, 13, 2, True, True, None),
        (32, 8, 9, 2, False, True, 40),
    ]
    for nf, hop, Tn, B, center, norm, length in cases:
        F = nf // 2 + 1
        spec = rng.normal(size=(B, F, Tn, 2)).astype(np.float32) * 0.5
        w = T.hann_window(nf) if center else None
        kw = dict(n_fft=nf, hop_length=hop, window=w, center=center,
                  normalized=norm, length=length)
        so = T.tensor(spec.copy(), device="cuda", requires_grad=True)
        yo = T.istft(so, **kw)
        sc = T.tensor(spec.copy(), requires_grad=True)
        yc = T.istft(sc, **kw)
        assert tuple(yo.shape) == tuple(yc.shape)
        assert _rel(yo, yc) < 2e-5
        gw = rng.normal(size=tuple(yc.shape)).astype(np.float32)
        (yo * T.tensor(gw.copy(), device="cuda")).sum().backward()
        (yc * T.tensor(gw.copy())).sum().backward()
        assert _rel(so.grad, sc.grad) < 5e-4
    # 关闭原生内核后应回退旧 _overlap_add 编排，且结果一致
    spec = rng.normal(size=(2, 9, 13, 2)).astype(np.float32) * 0.5
    w = T.hann_window(16)
    kw = dict(n_fft=16, hop_length=8, window=w, center=True, length=100)
    monkeypatch.setenv("TG_NO_NATIVE", "1")
    so = T.tensor(spec.copy(), device="cuda", requires_grad=True)
    yo = T.istft(so, **kw)
    sc = T.tensor(spec.copy(), requires_grad=True)
    yc = T.istft(sc, **kw)
    assert _rel(yo, yc) < 2e-5
    gw = rng.normal(size=tuple(yc.shape)).astype(np.float32)
    (yo * T.tensor(gw.copy(), device="cuda")).sum().backward()
    (yc * T.tensor(gw.copy())).sum().backward()
    assert _rel(so.grad, sc.grad) < 5e-4
