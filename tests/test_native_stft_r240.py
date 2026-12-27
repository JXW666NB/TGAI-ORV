# -*- coding: utf-8 -*-
"""R240: 融合原生 STFT 内核（pad 映射 + 分帧 + 加窗 + FFT + [B,F,T,2] 输出布局；fwd 1 内核、
bwd 帧级伴随逆变换 + 输入中心 pad/分帧伴随 2 内核）。

CUDA 融合路径 vs ORV CPU 旧组合链路（pad → unfold → 乘窗 → rfft/fft → permute）前向+梯度对拍，
覆盖 4 种 pad_mode、center/onesided/normalized、hann/矩形窗、多维前导、L=1 边界；并验证
stft_mag/stft_power/mel 端到端与 `TG_NO_NATIVE=1` 回退。仅 CUDA 机器运行；无 CUDA skip。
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


def _chk(fn, x, tol=2e-5, gtol=5e-4, seed=7):
    rng = np.random.default_rng(seed)
    xc = T.tensor(x.copy(), requires_grad=True)
    xg = T.tensor(x.copy(), device="cuda", requires_grad=True)
    yc = fn(xc)
    yg = fn(xg)
    assert getattr(yg, "device", "cpu") == "cuda"
    assert tuple(yg.shape) == tuple(yc.shape), (yg.shape, yc.shape)
    vr = _rel(yg, yc)
    assert vr < tol, ("fwd", vr)
    gw = rng.normal(size=tuple(yc.shape)).astype(np.float32)
    (yc * T.tensor(gw.copy())).sum().backward()
    (yg * T.tensor(gw.copy(), device="cuda")).sum().backward()
    gr = _rel(xg.grad, xc.grad)
    assert gr < gtol, ("grad", gr)
    return vr, gr


@CUDA
def test_native_stft_fused_parity():
    rng = np.random.default_rng(71)
    cases = [
        ((2, 200), 64, 16, True, "reflect", True, False, None),
        ((2, 200), 64, 16, True, "reflect", True, False, "hann"),
        ((2, 200), 64, 16, True, "constant", True, False, None),
        ((2, 200), 64, 16, True, "replicate", True, False, None),
        ((2, 200), 64, 16, True, "circular", True, False, None),
        ((2, 200), 64, 16, False, "reflect", True, False, None),
        ((2, 200), 64, 16, True, "reflect", False, False, None),
        ((2, 200), 64, 16, True, "reflect", True, True, None),
        ((2, 200), 64, 16, True, "reflect", False, True, None),
        ((2, 16000), 1024, 256, True, "reflect", True, False, None),
        ((2, 3, 200), 64, 16, True, "reflect", True, False, None),
        ((1, 5), 8, 4, True, "reflect", True, False, None),
        ((1, 1), 8, 2, True, "reflect", True, False, None),
        ((1, 1), 8, 2, True, "replicate", True, False, None),
        ((1, 1), 8, 2, True, "circular", True, False, None),
        ((2, 37), 16, 7, True, "reflect", True, False, "hann"),
        ((2, 37), 16, 7, False, "constant", True, False, "hann"),
    ]
    for shape, nf, hl, center, pmode, onesided, norm, wkind in cases:
        x = rng.normal(size=shape).astype(np.float32)
        w = T.hann_window(nf) if wkind == "hann" else None
        kw = dict(n_fft=nf, hop_length=hl, window=w, center=center, pad_mode=pmode,
                  onesided=onesided, normalized=norm)
        _chk(lambda a, k=kw: T.stft(a, **k), x)
    st = NK.native_status()
    assert "fft" in st["modules"] and not st["failed"]
    for k in ("r233_stft_fwd", "r233_stft_bwd_frames", "r233_stft_bwd_dx"):
        assert k in st["launched"], k


@CUDA
def test_native_stft_end_to_end_chains():
    rng = np.random.default_rng(72)
    x = rng.normal(size=(2, 1000)).astype(np.float32)
    configs = [
        ("stft_mag", 256, 64, True, "reflect", True),
        ("stft_power", 256, 64, True, "reflect", True),
        ("stft_power", 256, 64, True, "constant", False),
        ("stft_mag", 64, 16, False, "replicate", True),
    ]
    for fn_name, nf, hl, center, pmode, onesided in configs:
        w = T.hann_window(nf)
        kw = dict(n_fft=nf, hop_length=hl, window=w, center=center,
                  pad_mode=pmode, onesided=onesided)
        fo = getattr(T, fn_name)
        _chk(lambda a, f=fo, k=kw: f(a, **k), x)
    # Mel（融合 STFT + 原生功率 + 原生 Mel 投影 + 缓存）fwd+grad
    _chk(lambda a: AO.mel_spectrogram(a, sample_rate=16000, n_fft=512,
                                      hop_length=128, n_mels=40), x, gtol=1e-3)
    # 非法 reflect 填充（pad >= L）仍抛 ValueError
    y = T.tensor(np.zeros((2, 8), np.float32), device="cuda")
    with pytest.raises(ValueError):
        T.stft(y, n_fft=16, hop_length=4, center=True, pad_mode="reflect")


@CUDA
def test_native_stft_fallback_when_disabled(monkeypatch):
    rng = np.random.default_rng(73)
    x = rng.normal(size=(2, 300)).astype(np.float32)
    w = T.hann_window(64)
    xt = T.tensor(x.copy(), device="cuda")
    y_ref = T.stft(xt, n_fft=64, hop_length=16, window=w)              # 融合原生路径
    monkeypatch.setenv("TG_NO_NATIVE", "1")
    y_fb = T.stft(xt, n_fft=64, hop_length=16, window=w)               # 旧组合链路
    monkeypatch.delenv("TG_NO_NATIVE")
    assert _rel(y_ref, y_fb) < 2e-5
    # 梯度在回退路径也一致
    xg = T.tensor(x.copy(), device="cuda", requires_grad=True)
    gw = rng.normal(size=tuple(y_ref.shape)).astype(np.float32)
    (T.stft(xg, n_fft=64, hop_length=16, window=w) * T.tensor(gw.copy(), device="cuda")).sum().backward()
    g_native = np.asarray(xg.grad.to_numpy())
    monkeypatch.setenv("TG_NO_NATIVE", "1")
    xg2 = T.tensor(x.copy(), device="cuda", requires_grad=True)
    (T.stft(xg2, n_fft=64, hop_length=16, window=w) * T.tensor(gw.copy(), device="cuda")).sum().backward()
    monkeypatch.delenv("TG_NO_NATIVE")
    assert _rel(g_native, xg2.grad) < 5e-4
