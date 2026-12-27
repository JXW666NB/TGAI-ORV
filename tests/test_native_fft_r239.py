# -*- coding: utf-8 -*-
"""R239: 原生 radix-2 FFT（rfft/fft/irfft/ifft）+ 原生 STFT 功率/幅值后处理 + 原生 Mel 投影
+ Mel/istft 常量窗与分母缓存。

CUDA 原生路径 vs ORV CPU（CPU 为 torch 2.13 对拍基准）前向+梯度；部分直接对拍 torch CUDA。
仅 CUDA 机器运行；无 CUDA skip。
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


def _chk_cuda_cpu(fn, x, tol=2e-5, gtol=5e-4, seed=7):
    """fn(Tensor) 在 ORV CPU 与 CUDA 上做前向+反传对拍；x 可为 ndarray 或 list[ndarray]。"""
    rng = np.random.default_rng(seed)
    xs = x if isinstance(x, (list, tuple)) else [x]
    xc = [T.tensor(np.array(a, np.float32), requires_grad=True) for a in xs]
    xg = [T.tensor(np.array(a, np.float32), device="cuda", requires_grad=True) for a in xs]
    yc = fn(*xc)
    yg = fn(*xg)
    assert getattr(yg, "device", "cpu") == "cuda"
    assert tuple(yg.shape) == tuple(yc.shape)
    vr = _rel(yg, yc)
    assert vr < tol, ("fwd", vr)
    gw = rng.normal(size=tuple(yc.shape)).astype(np.float32)
    (yc * T.tensor(gw.copy())).sum().backward()
    (yg * T.tensor(gw.copy(), device="cuda")).sum().backward()
    for a, b in zip(xc, xg):
        if a.grad is not None:
            gr = _rel(b.grad, a.grad)
            assert gr < gtol, ("grad", gr)
    return yg


@CUDA
def test_native_fft_family_parity():
    rng = np.random.default_rng(61)
    for N in (2, 4, 16, 64, 256, 1024, 2048, 4096):
        M = max(1, 2048 // N)
        x = rng.normal(size=(M, N)).astype(np.float32)
        for norm in ("backward", "ortho", "forward"):
            _chk_cuda_cpu(lambda a, nm=norm: T.rfft(a, dim=-1, norm=nm), x)
        _chk_cuda_cpu(lambda a: T.fft(a, dim=-1), x)
        F = N // 2 + 1
        spec = (rng.normal(size=(M, F, 2)).astype(np.float32) * 0.5)
        for norm in ("backward", "ortho"):
            _chk_cuda_cpu(lambda a, nm=norm: T.irfft(a, n=N, dim=-1, norm=nm), spec)
        spec_full = (rng.normal(size=(M, N, 2)).astype(np.float32) * 0.5)
        _chk_cuda_cpu(lambda a: T.ifft(a, dim=-1), spec_full)
    # 多维 + 非末维 + n 填充/截断
    x3 = rng.normal(size=(2, 17, 3)).astype(np.float32)
    for dim, nn in ((1, None), (1, 16), (1, 32), (-1, None), (0, 4)):
        _chk_cuda_cpu(lambda a, d=dim, n=nn: T.rfft(a, n=n, dim=d), x3)
    # 非 2 的幂长度走回退 matmul 路径，仍应与 CPU 一致
    x12 = rng.normal(size=(4, 12)).astype(np.float32)
    _chk_cuda_cpu(lambda a: T.rfft(a, dim=-1), x12)
    _chk_cuda_cpu(lambda a: T.fft(a, dim=-1), x12)
    st = NK.native_status()
    assert "fft" in st["modules"] and not st["failed"]
    for k in ("r233_fft_fwd", "r233_fft_adjoint", "r233_ifft_fwd", "r233_ifft_adjoint"):
        assert k in st["launched"], k


@CUDA
def test_native_fft_matches_torch_cuda():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(62)
    for shape in [(16, 1024), (8, 256), (4, 16, 64)]:
        x = rng.normal(size=shape).astype(np.float32)
        # rfft
        xo = T.tensor(x.copy(), device="cuda", requires_grad=True)
        yo = T.rfft(xo, dim=-1)
        xt = torch.from_numpy(x.copy()).cuda().requires_grad_(True)
        yt = torch.fft.rfft(xt, dim=-1)
        assert _rel(yo, torch.view_as_real(yt).detach().cpu().numpy()) < 2e-5
        gw = rng.normal(size=tuple(yo.shape)).astype(np.float32)
        (yo * T.tensor(gw.copy(), device="cuda")).sum().backward()
        (yt.real * torch.from_numpy(gw[..., 0]).cuda()
         + yt.imag * torch.from_numpy(gw[..., 1]).cuda()).sum().backward()
        assert _rel(xo.grad, xt.grad) < 5e-4
        # fft (real input -> full complex)
        xo = T.tensor(x.copy(), device="cuda", requires_grad=True)
        yo = T.fft(xo, dim=-1)
        xt = torch.from_numpy(x.copy()).cuda().requires_grad_(True)
        yt = torch.fft.fft(xt, dim=-1)
        assert _rel(yo, torch.view_as_real(yt).detach().cpu().numpy()) < 2e-5
        gw = rng.normal(size=tuple(yo.shape)).astype(np.float32)
        (yo * T.tensor(gw.copy(), device="cuda")).sum().backward()
        (yt.real * torch.from_numpy(gw[..., 0]).cuda()
         + yt.imag * torch.from_numpy(gw[..., 1]).cuda()).sum().backward()
        assert _rel(xo.grad, xt.grad) < 5e-4


@CUDA
def test_native_spectrum_power_and_mel():
    rng = np.random.default_rng(63)
    x = rng.normal(size=(2, 4000)).astype(np.float32)
    w = T.hann_window(256)
    for fn in ("stft_mag", "stft_power"):
        fo = getattr(T, fn)
        _chk_cuda_cpu(lambda a, f=fo: f(a, n_fft=256, hop_length=64, window=w), x, gtol=1e-3)
    # 零幅值安全：幅值前向有限，梯度不会产生 NaN（原生路径 mag=0 处置 0）
    z = T.tensor(np.zeros((2, 512), np.float32), device="cuda", requires_grad=True)
    m = T.stft_mag(z, n_fft=64, hop_length=16, window=T.hann_window(64))
    assert np.isfinite(m.to_numpy()).all()
    # Mel 投影（缓存 fb/窗 + 原生 mel_project）fwd+grad 对 CPU
    xm = rng.normal(size=(2, 4000)).astype(np.float32)
    _chk_cuda_cpu(lambda a: AO.mel_spectrogram(a, sample_rate=16000, n_fft=512,
                                               hop_length=128, n_mels=40), xm, gtol=1e-3)
    # 再跑一次走缓存路径，结果一致
    y1 = AO.mel_spectrogram(T.tensor(xm.copy(), device="cuda"), sample_rate=16000,
                            n_fft=512, hop_length=128, n_mels=40)
    y2 = AO.mel_spectrogram(T.tensor(xm.copy(), device="cuda"), sample_rate=16000,
                            n_fft=512, hop_length=128, n_mels=40)
    assert _rel(y1, y2) < 1e-6
    st = NK.native_status()
    for k in ("r233_spec_power_fwd", "r233_spec_power_bwd", "r233_mel_fwd", "r233_mel_bwd"):
        assert k in st["launched"], k


@CUDA
def test_native_fft_fallback_and_istft_cache(monkeypatch):
    rng = np.random.default_rng(64)
    x = rng.normal(size=(4, 64)).astype(np.float32)
    xt = T.tensor(x.copy(), device="cuda")
    y_ref = T.rfft(xt, dim=-1)
    monkeypatch.setenv("TG_NO_NATIVE", "1")
    y_fb = T.rfft(xt, dim=-1)
    monkeypatch.delenv("TG_NO_NATIVE")
    assert _rel(y_ref, y_fb) < 1e-5
    # istft 常量窗缓存路径：连续两次结果一致且与 CPU 一致
    spec = (rng.normal(size=(2, 257, 20, 2)).astype(np.float32) * 0.5)
    w = T.hann_window(512)
    kw = dict(n_fft=512, hop_length=128, window=w)
    y1 = T.istft(T.tensor(spec.copy(), device="cuda"), **kw)
    y2 = T.istft(T.tensor(spec.copy(), device="cuda"), **kw)
    yc = T.istft(T.tensor(spec.copy()), **kw)
    assert _rel(y1, yc) < 2e-5 and _rel(y2, yc) < 2e-5
    # 缓存命中后再做一次带梯度的调用仍正确
    so = T.tensor(spec.copy(), device="cuda", requires_grad=True)
    yo = T.istft(so, **kw)
    gw = rng.normal(size=tuple(yo.shape)).astype(np.float32)
    (yo * T.tensor(gw.copy(), device="cuda")).sum().backward()
    sc = T.tensor(spec.copy(), requires_grad=True)
    yc2 = T.istft(sc, **kw)
    (yc2 * T.tensor(gw.copy())).sum().backward()
    assert _rel(yo, yc2) < 2e-5 and _rel(so.grad, sc.grad) < 5e-4
