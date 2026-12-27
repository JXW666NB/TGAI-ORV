# -*- coding: utf-8 -*-
"""R228 CUDA parity for audio/signal ops (unfold / windows / FFT / STFT / iSTFT / Mel).

Compares ORV CUDA against ORV CPU (CPU values are verified against torch/torchaudio in
test_audio_ops_r228.py).  Skips cleanly when no CUDA device is present.
V100 note: driver 580.88 async-exec bug — run with CUDA_LAUNCH_BLOCKING=1.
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


def _rel(a, b):
    if hasattr(a, "to_numpy"):
        a = a.to_numpy()
    if hasattr(b, "to_numpy"):
        b = b.to_numpy()
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return float(np.abs(a - b).max()) / max(1e-9, float(np.abs(b).max()))


def _n(x):
    return np.asarray(x.to_numpy() if hasattr(x, "to_numpy") else x, np.float32)


@CUDA
def test_cuda_unfold_and_windows():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 3, 10)).astype(np.float32)
    xc = T.tensor(x.copy(), requires_grad=True)
    xg = T.tensor(x.copy(), requires_grad=True).cuda()
    yc = T.unfold(xc, 2, 4, 3)
    yg = T.unfold(xg, 2, 4, 3)
    assert getattr(yg, "device", "cpu") == "cuda"
    assert _rel(_n(yg), _n(yc)) < 2e-6
    w = rng.normal(size=tuple(yc.shape)).astype(np.float32)
    (T.tensor(w) * yc).sum().backward()
    (T.tensor(w, device="cuda") * yg).sum().backward()
    assert _rel(xg.grad, xc.grad) < 2e-5
    for fn in ["hann_window", "hamming_window", "blackman_window", "bartlett_window",
               "kaiser_window"]:
        for n in (1, 8, 17):
            a = getattr(T, fn)(n, periodic=True, device="cpu").to_numpy()
            b = getattr(T, fn)(n, periodic=True, device="cuda")
            assert getattr(b, "device", "cpu") == "cuda"
            assert _rel(b.to_numpy(), a) < 2e-6


@CUDA
def test_cuda_fft_family_fwd_grad():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, 3, 16)).astype(np.float32)
    w = rng.normal(size=(2, 3, 9, 2)).astype(np.float32)
    xc = T.tensor(x.copy(), requires_grad=True)
    xg = T.tensor(x.copy(), requires_grad=True).cuda()
    rc = T.rfft(xc, dim=-1)
    rg = T.rfft(xg, dim=-1)
    assert getattr(rg, "device", "cpu") == "cuda"
    assert _rel(_n(rg), _n(rc)) < 2e-5
    (T.tensor(w) * rc).sum().backward()
    (T.tensor(w, device="cuda") * rg).sum().backward()
    assert _rel(xg.grad, xc.grad) < 5e-5
    # irfft + grad
    spec = rng.normal(size=(2, 9, 2)).astype(np.float32)
    sc = T.tensor(spec.copy(), requires_grad=True)
    sg = T.tensor(spec.copy(), requires_grad=True).cuda()
    yc = T.irfft(sc, n=16, dim=-1)
    yg = T.irfft(sg, n=16, dim=-1)
    assert getattr(yg, "device", "cpu") == "cuda"
    assert _rel(_n(yg), _n(yc)) < 2e-5
    w2 = rng.normal(size=(2, 16)).astype(np.float32)
    (T.tensor(w2) * yc).sum().backward()
    (T.tensor(w2, device="cuda") * yg).sum().backward()
    assert _rel(sg.grad, sc.grad) < 5e-5
    # fft / ifft roundtrip on CUDA
    f = T.fft(T.tensor(x.copy(), device="cuda"), dim=-1)
    assert getattr(f, "device", "cpu") == "cuda"
    rec = T.ifft(f, dim=-1)
    assert _rel(rec.to_numpy(), x) < 2e-5


@CUDA
def test_cuda_stft_istft_fwd_grad():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(2, 100)).astype(np.float32)
    w = T.hann_window(16)
    kw = dict(n_fft=16, hop_length=8, window=w)
    # STFT packed fwd
    sc = T.stft(T.tensor(x.copy()), **kw)
    sg = T.stft(T.tensor(x.copy(), device="cuda"), **kw)
    assert getattr(sg, "device", "cpu") == "cuda"
    assert _rel(_n(sg), _n(sc)) < 2e-5
    # power spectrogram grad wrt waveform
    xc = T.tensor(x.copy(), requires_grad=True)
    xg = T.tensor(x.copy(), requires_grad=True).cuda()
    lc = T.stft_power(xc, **kw).sum()
    lg = T.stft_power(xg, **kw).sum()
    lc.backward(); lg.backward()
    assert _rel(_n(lg), _n(lc)) < 2e-5
    assert _rel(xg.grad, xc.grad) < 5e-5
    # ISTFT roundtrip: stft → istft → sum(y²) grad wrt waveform
    x2 = rng.normal(size=(2, 64)).astype(np.float32)
    xc2 = T.tensor(x2.copy(), requires_grad=True)
    xg2 = T.tensor(x2.copy(), requires_grad=True).cuda()
    yc = T.istft(T.stft(xc2, **kw), window=w, n_fft=16, hop_length=8)
    yg = T.istft(T.stft(xg2, **kw), window=w, n_fft=16, hop_length=8)
    assert getattr(yg, "device", "cpu") == "cuda"
    assert _rel(_n(yg), _n(yc)) < 2e-5
    (yc * yc).sum().backward()
    (yg * yg).sum().backward()
    assert _rel(xg2.grad, xc2.grad) < 5e-5
    # length path on CUDA
    spg = T.stft(T.tensor(x.copy(), device="cuda"), **kw)
    ylen = T.istft(spg, window=w, n_fft=16, hop_length=8, length=100)
    ylen_c = T.istft(sc, window=w, n_fft=16, hop_length=8, length=100)
    assert _rel(_n(ylen), _n(ylen_c)) < 2e-5


@CUDA
def test_cuda_mel_fwd_grad():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(2, 400)).astype(np.float32)
    kw = dict(sample_rate=16000, n_fft=64, hop_length=16, n_mels=16)
    mc = T.mel_spectrogram(T.tensor(x.copy()), **kw)
    mg = T.mel_spectrogram(T.tensor(x.copy(), device="cuda"), **kw)
    assert getattr(mg, "device", "cpu") == "cuda"
    assert _rel(_n(mg), _n(mc)) < 5e-5
    xc = T.tensor(x.copy(), requires_grad=True)
    xg = T.tensor(x.copy(), requires_grad=True).cuda()
    lc = (T.mel_spectrogram(xc, **kw) ** 2).sum()
    lg = (T.mel_spectrogram(xg, **kw) ** 2).sum()
    lc.backward(); lg.backward()
    assert _rel(xg.grad, xc.grad) < 5e-5
    # fb 常量在 CUDA 上与 CPU 一致（经 mel_spectrogram 已间接覆盖）
