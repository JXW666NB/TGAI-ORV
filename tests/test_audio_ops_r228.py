# -*- coding: utf-8 -*-
"""R228: audio/signal front-end ops — unfold / windows / FFT(packed real) / STFT / iSTFT / Mel.

Parity vs torch 2.13 (fft/stft/istft/windows/unfold) and torchaudio 2.11 (mel), CPU.
CUDA parity lives in test_audio_ops_cuda_r228.py.
"""
import warnings

import numpy as np
import pytest

import tgai_go.train as T

torch = pytest.importorskip("torch")
torchaudio = pytest.importorskip("torchaudio")


def _rel(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return float(np.abs(a - b).max()) / max(1e-9, float(np.abs(b).max()))


def _n(x):
    return np.asarray(x.to_numpy() if hasattr(x, "to_numpy") else x, np.float32)


# ─────────────────────────── unfold ───────────────────────────


def test_unfold_matches_torch_fwd_and_grad():
    rng = np.random.default_rng(0)
    for shape, dim, size, step in [((2, 3, 10), 2, 4, 3), ((2, 5), -1, 2, 1),
                                   ((2, 3, 4, 5), 2, 2, 2), ((7,), 0, 3, 2)]:
        x = rng.normal(size=shape).astype(np.float32)
        xt = T.tensor(x.copy(), requires_grad=True)
        y = T.unfold(xt, dim, size, step)
        yt = torch.from_numpy(x.copy()).requires_grad_(True)
        yr = yt.unfold(dim, size, step)
        assert tuple(y.shape) == tuple(yr.shape)
        np.testing.assert_allclose(_n(y), yr.detach().numpy(), rtol=1e-6, atol=1e-6)
        w = rng.normal(size=tuple(y.shape)).astype(np.float32)
        (T.tensor(w) * y).sum().backward()
        (torch.from_numpy(w) * yr).sum().backward()
        np.testing.assert_allclose(np.asarray(xt.grad, np.float32), yt.grad.numpy(),
                                   rtol=1e-5, atol=1e-6)
    # Tensor 方法形式
    x = T.tensor(np.arange(12, dtype=np.float32).reshape(3, 4))
    assert tuple(x.unfold(1, 2, 2).shape) == (3, 2, 2)
    with pytest.raises(ValueError):
        T.unfold(T.tensor(np.zeros((2, 3), np.float32)), 1, 5, 1)


# ─────────────────────────── windows ───────────────────────────


def test_windows_match_torch():
    for fn in ["hann_window", "hamming_window", "blackman_window",
               "bartlett_window", "kaiser_window"]:
        for n in [1, 2, 3, 8, 17]:
            for periodic in [True, False]:
                a = _n(getattr(T, fn)(n, periodic=periodic))
                b = getattr(torch, fn)(n, periodic=periodic).numpy()
                assert float(np.abs(a - b).max()) < 2e-6, (fn, n, periodic)


# ─────────────────────────── FFT family ───────────────────────────


def test_fft_family_matches_torch_fwd_grad_and_roundtrip():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, 3, 16)).astype(np.float32)
    # rfft: real/imag + weighted grad
    xt = T.tensor(x.copy(), requires_grad=True)
    r = T.rfft(xt, dim=-1)
    xt2 = torch.from_numpy(x.copy()).requires_grad_(True)
    rt = torch.fft.rfft(xt2, dim=-1)
    assert tuple(r.shape) == (2, 3, 9, 2)
    assert _rel(r.to_numpy()[..., 0], rt.real.detach().numpy()) < 2e-6
    assert _rel(r.to_numpy()[..., 1], rt.imag.detach().numpy()) < 2e-6
    w = rng.normal(size=(2, 3, 9, 2)).astype(np.float32)
    (T.tensor(w) * r).sum().backward()
    (torch.from_numpy(w[..., 0]) * rt.real + torch.from_numpy(w[..., 1]) * rt.imag).sum().backward()
    assert _rel(xt.grad, xt2.grad.numpy()) < 2e-5

    # irfft (even & odd n) + grad
    for n in (16, 15):
        F = n // 2 + 1
        spec = rng.normal(size=(2, F, 2)).astype(np.float32)
        st = T.tensor(spec.copy(), requires_grad=True)
        y = T.irfft(st, n=n, dim=-1)
        st2 = torch.from_numpy(spec.copy()).requires_grad_(True)
        y2 = torch.fft.irfft(torch.complex(st2[..., 0], st2[..., 1]), n=n, dim=-1)
        assert tuple(y.shape) == tuple(y2.shape) == (2, n)
        assert _rel(y.to_numpy(), y2.detach().numpy()) < 2e-6
        w2 = rng.normal(size=(2, n)).astype(np.float32)
        (T.tensor(w2) * y).sum().backward()
        (torch.from_numpy(w2) * y2).sum().backward()
        assert _rel(st.grad, st2.grad.numpy()) < 2e-5

    # fft / ifft + dim=1 + norm
    for dim in (-1, 1):
        x3 = rng.normal(size=(2, 6, 3)).astype(np.float32)
        f = T.fft(T.tensor(x3), dim=dim)
        ft = torch.fft.fft(torch.from_numpy(x3), dim=dim)
        assert tuple(f.shape) == tuple(ft.shape) + (2,)
        assert _rel(f.to_numpy()[..., 0], ft.real.numpy()) < 2e-6
        assert _rel(f.to_numpy()[..., 1], ft.imag.numpy()) < 2e-6
        rec = T.ifft(f, dim=dim)
        np.testing.assert_allclose(_n(rec), x3, rtol=1e-5, atol=1e-5)
        ro = T.rfft(T.tensor(x3), dim=dim, norm="ortho")
        rto = torch.fft.rfft(torch.from_numpy(x3), dim=dim, norm="ortho")
        assert _rel(ro.to_numpy()[..., 0], rto.real.numpy()) < 2e-6
    # n 截断 / 零填充
    for n in (8, 24):
        r = T.rfft(T.tensor(x), dim=-1, n=n)
        rt = torch.fft.rfft(torch.from_numpy(x), dim=-1, n=n)
        assert tuple(r.shape) == (2, 3, n // 2 + 1, 2)
        assert _rel(r.to_numpy()[..., 0], rt.real.numpy()) < 2e-6
    # 错误路径
    with pytest.raises(ValueError):
        T.irfft(T.tensor(np.zeros((5, 2), np.float32)), n=16)
    with pytest.raises(ValueError):
        T.rfft(T.tensor(x), norm="bad")


# ─────────────────────────── STFT / iSTFT ───────────────────────────


STFT_CASES = [
    dict(n_fft=16, hop_length=8),
    dict(n_fft=16, hop_length=8, center=False),
    dict(n_fft=16, hop_length=8, normalized=True),
    dict(n_fft=16, hop_length=8, win_length=8),
    dict(n_fft=15, hop_length=4, win_length=8),
    dict(n_fft=16, hop_length=8, pad_mode="constant"),
    dict(n_fft=16, hop_length=8, pad_mode="replicate"),
    dict(n_fft=16, hop_length=8, pad_mode="circular"),
    dict(n_fft=16, hop_length=8, onesided=False),
]


def test_stft_matches_torch_fwd_and_grad():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(2, 100)).astype(np.float32)
    for kw in STFT_CASES:
        nf = kw["n_fft"]
        wl = kw.get("win_length", nf)
        if "window" not in kw:
            w = T.hann_window(wl, periodic=True)
            wt = torch.hann_window(wl)
        sp = T.stft(T.tensor(x.copy()), window=w, **kw)
        spt = torch.stft(torch.from_numpy(x.copy()), window=wt, return_complex=True, **kw)
        assert tuple(sp.shape) == tuple(spt.shape) + (2,), (kw, tuple(sp.shape))
        assert _rel(sp.to_numpy()[..., 0], spt.real.numpy()) < 2e-6, kw
        assert _rel(sp.to_numpy()[..., 1], spt.imag.numpy()) < 2e-6, kw
    # mag / power
    kw = dict(n_fft=16, hop_length=4)
    w = T.hann_window(16); wt = torch.hann_window(16)
    mag = T.stft_mag(T.tensor(x.copy()), window=w, **kw)
    pw = T.stft_power(T.tensor(x.copy()), window=w, **kw)
    ref = torch.stft(torch.from_numpy(x.copy()), window=wt, return_complex=True, **kw)
    assert _rel(mag.to_numpy(), ref.abs().numpy()) < 2e-6
    assert _rel(pw.to_numpy(), ref.abs().pow(2).numpy()) < 2e-6
    # 梯度：power 谱和
    xt = T.tensor(x.copy(), requires_grad=True)
    loss = T.stft_power(xt, window=w, **kw).sum()
    loss.backward()
    xt2 = torch.from_numpy(x.copy()).requires_grad_(True)
    loss2 = torch.stft(xt2, window=wt, return_complex=True, **kw).abs().pow(2).sum()
    loss2.backward()
    assert _rel(xt.grad, xt2.grad.numpy()) < 2e-5
    # window=None → 矩形窗（torch 同样）
    sp_none = T.stft(T.tensor(x.copy()), n_fft=16, hop_length=8)
    sp_ones = T.stft(T.tensor(x.copy()), n_fft=16, hop_length=8,
                     window=T.tensor(np.ones(16, np.float32)))
    np.testing.assert_allclose(_n(sp_none), _n(sp_ones), rtol=0, atol=1e-6)
    with pytest.raises(NotImplementedError):
        T.stft(T.tensor(x.copy()), n_fft=16, return_complex=True)


def test_istft_matches_torch_and_grad():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(2, 100)).astype(np.float32)
    w = T.hann_window(16); wt = torch.hann_window(16)
    cases = [
        dict(n_fft=16, hop_length=8, length=100),
        dict(n_fft=16, hop_length=8),
        dict(n_fft=16, hop_length=8, normalized=True),
        dict(n_fft=16, hop_length=8, length=120),
        dict(n_fft=16, hop_length=8, length=80),
        dict(n_fft=16, hop_length=8, length=105),
        dict(n_fft=15, hop_length=4, win_length=8, length=100),
        dict(n_fft=16, hop_length=4, center=False),
    ]
    for kw in cases:
        nf = kw["n_fft"]
        wl = kw.get("win_length", nf)
        use_w = wt if wl == nf else torch.hann_window(wl)
        w_t = use_w
        w_o = T.hann_window(wl)
        if kw.get("center", True) is False:
            w_t = torch.ones(nf); w_o = T.tensor(np.ones(nf, np.float32))
        skw = dict(n_fft=nf, hop_length=kw.get("hop_length"), win_length=kw.get("win_length"),
                   window=w_t, center=kw.get("center", True),
                   normalized=kw.get("normalized", False))
        sp_t = torch.stft(torch.from_numpy(x.copy()), return_complex=True, **skw)
        okw = dict(n_fft=nf, hop_length=kw.get("hop_length"), win_length=kw.get("win_length"),
                   window=w_o, center=kw.get("center", True),
                   normalized=kw.get("normalized", False), length=kw.get("length"))
        sp_o = T.stft(T.tensor(x.copy()),
                      n_fft=nf, hop_length=kw.get("hop_length"),
                      win_length=kw.get("win_length"), window=w_o,
                      center=kw.get("center", True), normalized=kw.get("normalized", False))
        y = T.istft(sp_o, **okw)
        yr = torch.istft(sp_t, **skw, length=kw.get("length"))
        assert tuple(y.shape) == tuple(yr.shape), kw
        assert _rel(y.to_numpy(), yr.numpy()) < 2e-5, kw
    # 梯度：stft → istft → sum(y²) 对输入波形求导
    kw = dict(n_fft=16, hop_length=8)
    x2 = rng.normal(size=(2, 64)).astype(np.float32)
    x2t = T.tensor(x2.copy(), requires_grad=True)
    y = T.istft(T.stft(x2t, window=T.hann_window(16), **kw), window=T.hann_window(16), **kw)
    (y * y).sum().backward()
    x2r = torch.from_numpy(x2.copy()).requires_grad_(True)
    yr = torch.istft(torch.stft(x2r, window=torch.hann_window(16), return_complex=True, **kw),
                     window=torch.hann_window(16), **kw)
    (yr * yr).sum().backward()
    assert _rel(x2t.grad, x2r.grad.numpy()) < 2e-5
    # (real, imag) 二元组输入与 packed 等价
    sp = T.stft(T.tensor(x2.copy()), window=T.hann_window(16), **kw)
    re = T.narrow(sp, sp.ndim - 1, 0, 1).reshape(*tuple(int(s) for s in sp.shape[:-1]))
    im = T.narrow(sp, sp.ndim - 1, 1, 1).reshape(*tuple(int(s) for s in sp.shape[:-1]))
    y_a = T.istft(sp, window=T.hann_window(16), **kw)
    y_b = T.istft((re, im), window=T.hann_window(16), **kw)
    np.testing.assert_allclose(_n(y_a), _n(y_b), rtol=1e-6, atol=1e-6)
    # NOLA 不满足（center=False + hann 端点 0）→ ValueError
    sp_bad = T.stft(T.tensor(x2.copy()), window=T.hann_window(16), n_fft=16,
                    hop_length=8, center=False)
    with pytest.raises(ValueError):
        T.istft(sp_bad, n_fft=16, hop_length=8, window=T.hann_window(16), center=False)


# ─────────────────────────── Mel ───────────────────────────


def test_mel_spectrogram_matches_torchaudio_fwd_and_grad():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(2, 400)).astype(np.float32)
    cases = [
        dict(sample_rate=16000, n_fft=64, hop_length=16, n_mels=16),
        dict(sample_rate=16000, n_fft=64, hop_length=16, n_mels=16, norm="slaney"),
        dict(sample_rate=16000, n_fft=64, hop_length=16, n_mels=16, mel_scale="slaney"),
        dict(sample_rate=16000, n_fft=64, hop_length=16, n_mels=16, power=1.0),
        dict(sample_rate=16000, n_fft=64, hop_length=16, n_mels=16, normalized=True),
        dict(sample_rate=16000, n_fft=64, hop_length=16, n_mels=16, normalized="frame_length"),
        dict(sample_rate=16000, n_fft=64, hop_length=16, n_mels=16, center=False,
             pad_mode="constant"),
        dict(sample_rate=16000, n_fft=64, hop_length=16, n_mels=16, win_length=32),
        dict(sample_rate=16000, n_fft=64, hop_length=16, n_mels=16, f_min=40.0, f_max=7000.0),
        dict(sample_rate=16000, n_fft=64, n_mels=16),   # 默认 hop = win_length//2 = 32
    ]
    for kw in cases:
        m = T.mel_spectrogram(T.tensor(x.copy()), **kw)
        ref = torchaudio.transforms.MelSpectrogram(**kw)(torch.from_numpy(x.copy()))
        assert tuple(m.shape) == tuple(ref.shape), kw
        assert _rel(m.to_numpy(), ref.numpy()) < 1e-5, kw
    # onesided=False：torchaudio 已弃用并忽略该参数；ORV 的实现同样支持全谱 mel（自洽检查）
    m_full = T.mel_spectrogram(T.tensor(x.copy()), sample_rate=16000, n_fft=64,
                               hop_length=16, n_mels=16, onesided=False)
    fb_full = T.melscale_fbanks(64, 0.0, 8000.0, 16, 16000)
    pw_full = T.stft_power(T.tensor(x.copy()), n_fft=64, hop_length=16,
                           window=T.hann_window(64), onesided=False)
    ref_full = (pw_full.permute(0, 2, 1).reshape(2 * 26, 64) @ fb_full
                ).reshape(2, 26, 16).permute(0, 2, 1)
    assert _rel(m_full.to_numpy(), ref_full.to_numpy()) < 1e-5
    # filterbank 对拍
    fb = T.melscale_fbanks(33, 0.0, 8000.0, 16, 16000)
    fb_ref = torchaudio.functional.melscale_fbanks(33, 0.0, 8000.0, 16, 16000, norm="slaney")
    assert _rel(fb.to_numpy(), torchaudio.functional.melscale_fbanks(
        33, 0.0, 8000.0, 16, 16000).numpy()) < 2e-5
    assert _rel(T.melscale_fbanks(33, 0.0, 8000.0, 16, 16000, norm="slaney").to_numpy(),
                fb_ref.numpy()) < 2e-5
    # hz_to_mel / mel_to_hz 互逆
    assert abs(T.hz_to_mel(1000.0) - 999.98554) < 1e-3
    assert abs(T.mel_to_hz(T.hz_to_mel(440.0)) - 440.0) < 1e-6
    # 梯度
    xt = T.tensor(x.copy(), requires_grad=True)
    m = T.mel_spectrogram(xt, sample_rate=16000, n_fft=64, hop_length=16, n_mels=16)
    (m * m).sum().backward()
    xt2 = torch.from_numpy(x.copy()).requires_grad_(True)
    m2 = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_fft=64, hop_length=16,
                                              n_mels=16)(xt2)
    (m2 * m2).sum().backward()
    assert _rel(xt.grad, xt2.grad.numpy()) < 2e-5
    # 错误路径
    with pytest.raises(ValueError):
        T.melscale_fbanks(33, 8000.0, 100.0, 16, 16000)
    with pytest.raises(ValueError):
        T.mel_spectrogram(T.tensor(x), normalized="bad")
