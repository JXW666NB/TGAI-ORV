#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""R230 — 新算子体检：数学对齐（ORV CUDA vs PyTorch CUDA / golden）+ 速度对齐（ORV vs PyTorch）。

覆盖 R225/R226（bicubic/area/16 常用算子）、R228（unfold/窗/FFT/STFT/iSTFT/Mel）、
R229（pooling 1d/2d/3d、adaptive_avg_pool1d/3d、instance_norm、conv_transpose1d）。
Mel 在 V100 无 torchaudio → 对比 tools/goldens/mel_r230.npz（本地 torchaudio 2.11 生成）。

Usage:
    python tools/op_healthcheck_r230.py --math
    python tools/op_healthcheck_r230.py --speed
    python tools/op_healthcheck_r230.py --all --json out.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import tgai_go.train as T

try:
    import torch
    import torch.nn.functional as TF
except Exception:                                      # noqa: BLE001
    torch = None
    TF = None

HERE = os.path.dirname(os.path.abspath(__file__))
GOLDEN_MEL = os.path.join(HERE, "goldens", "mel_r230.npz")


def _np(x):
    if hasattr(x, "to_numpy"):
        x = x.to_numpy()
    elif hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, np.float32)


def _rel(a, b):
    a = np.asarray(_np(a), np.float64)
    b = np.asarray(_np(b), np.float64)
    denom = max(1e-12, float(np.abs(b).max()))
    return float(np.abs(a - b).max() / denom)


def _split_pair(t):
    """[..., F, 2] → (re, im) each [...]"""
    nd = len(tuple(t.shape))
    re = T.narrow(t, nd - 1, 0, 1).reshape(*tuple(int(s) for s in t.shape[:-1]))
    im = T.narrow(t, nd - 1, 1, 1).reshape(*tuple(int(s) for s in t.shape[:-1]))
    return re, im


# ─────────────────────────── math checks ───────────────────────────


def check_math(name, fn_orv, fn_torch, arrays, tol=3e-5, grad=True, grad_tol=3e-4,
               grad_atol=2e-4):
    try:
        xs = [T.tensor(a.copy(), device="cuda", requires_grad=grad) for a in arrays]
        ts = [torch.tensor(a.copy(), device="cuda", requires_grad=grad) for a in arrays]
        y = fn_orv(*xs)
        yr = fn_torch(*ts)
        if tuple(y.shape) != tuple(yr.shape):
            return {"name": name, "ok": False, "fwd_rel": None, "grad_ok": None,
                    "note": "shape %s vs %s" % (tuple(y.shape), tuple(yr.shape))}
        fwd = _rel(y, yr)
        res = {"name": name, "fwd_rel": fwd, "grad_ok": None, "grad_rel": None}
        ok = fwd < tol
        if grad:
            w = np.random.default_rng(123).normal(size=tuple(y.shape)).astype(np.float32)
            (y * T.tensor(w, device="cuda")).sum().backward()
            (yr * torch.from_numpy(w).cuda()).sum().backward()
            worst = 0.0
            gok = True
            for x, t in zip(xs, ts):
                if x.grad is None or t.grad is None:
                    continue
                a = np.asarray(x.grad if not hasattr(x.grad, "to_numpy") else x.grad.to_numpy(),
                               np.float32)
                b = t.grad.detach().cpu().numpy()
                if not np.allclose(a, b, rtol=grad_tol, atol=grad_atol):
                    gok = False
                worst = max(worst, _rel(a, b))
            res["grad_rel"] = worst
            res["grad_ok"] = gok
            ok = ok and gok
        res["ok"] = bool(ok)
        return res
    except Exception as exc:                            # noqa: BLE001
        return {"name": name, "ok": False, "error": "%s: %s" % (type(exc).__name__, str(exc)[:200])}


def check_complex(name, fn_orv, fn_torch, x_np, tol=3e-5, grad=True, grad_tol=3e-4,
                  grad_atol=2e-4):
    """ORV packed real [...,F,2] vs torch complex; fwd real/imag + grad wrt x."""
    try:
        x = T.tensor(x_np.copy(), device="cuda", requires_grad=grad)
        xt = torch.tensor(x_np.copy(), device="cuda", requires_grad=grad)
        y = fn_orv(x)
        yt = fn_torch(xt)
        if tuple(y.shape) != tuple(yt.shape) + (2,):
            return {"name": name, "ok": False, "note": "shape %s vs %s" % (tuple(y.shape), tuple(yt.shape))}
        re, im = _split_pair(y)
        fwd_re = _rel(re, yt.real)
        fwd_im = _rel(im, yt.imag)
        res = {"name": name, "fwd_rel": max(fwd_re, fwd_im), "grad_ok": None, "grad_rel": None}
        ok = res["fwd_rel"] < tol
        if grad:
            wr = np.random.default_rng(124).normal(size=tuple(yt.shape)).astype(np.float32)
            wi = np.random.default_rng(125).normal(size=tuple(yt.shape)).astype(np.float32)
            wr_t = torch.from_numpy(wr).cuda(); wi_t = torch.from_numpy(wi).cuda()
            (re * T.tensor(wr, device="cuda") + im * T.tensor(wi, device="cuda")).sum().backward()
            (yt.real * wr_t + yt.imag * wi_t).sum().backward()
            a = np.asarray(x.grad.to_numpy() if hasattr(x.grad, "to_numpy") else x.grad, np.float32)
            b = xt.grad.detach().cpu().numpy()
            gok = bool(np.allclose(a, b, rtol=grad_tol, atol=grad_atol))
            res["grad_rel"] = _rel(a, b)
            res["grad_ok"] = gok
            ok = ok and gok
        res["ok"] = bool(ok)
        return res
    except Exception as exc:                            # noqa: BLE001
        return {"name": name, "ok": False, "error": "%s: %s" % (type(exc).__name__, str(exc)[:200])}


def run_math_checks():
    out = []

    def add(r):
        out.append(r)
        tag = "OK " if r.get("ok") else "FAIL"
        if "error" in r:
            print("[%s] %-42s ERROR %s" % (tag, r["name"], r["error"]), flush=True)
        else:
            print("[%s] %-42s fwd_rel=%-10.3g grad_ok=%-5s grad_rel=%s"
                  % (tag, r["name"], r["fwd_rel"], r["grad_ok"],
                     "%.3g" % r["grad_rel"] if r.get("grad_rel") is not None else "-"),
                  flush=True)

    rng = np.random.default_rng(0)

    # ---------- R228: windows / unfold / FFT / STFT / iSTFT ----------
    def windows_torch_check():
        worst = 0.0
        for fn in ["hann_window", "hamming_window", "blackman_window",
                   "bartlett_window", "kaiser_window"]:
            for n in (1, 2, 8, 17, 1024):
                for per in (True, False):
                    a = _np(getattr(T, fn)(n, periodic=per, device="cuda"))
                    b = getattr(torch, fn)(n, periodic=per).cpu().numpy()
                    if getattr(T, fn)(n, periodic=per, device="cuda").device != "cuda":
                        raise RuntimeError("window not on cuda")
                    worst = max(worst, float(np.abs(a - b).max()))
        return worst
    try:
        w = windows_torch_check()
        add({"name": "windows(5种×5长度×periodic)", "fwd_rel": w, "grad_ok": None,
             "ok": w < 2e-6})
    except Exception as exc:                            # noqa: BLE001
        add({"name": "windows(5种×5长度×periodic)", "ok": False, "error": str(exc)[:200]})

    x = rng.normal(size=(4, 3, 10)).astype(np.float32)
    add(check_math("unfold [4,3,10] dim=2 k=4 s=3", lambda a: T.unfold(a, 2, 4, 3),
                   lambda a: a.unfold(2, 4, 3), [x]))

    xf = rng.normal(size=(4, 3, 16)).astype(np.float32)
    add(check_complex("rfft [4,3,16] dim=-1", lambda a: T.rfft(a, dim=-1),
                      lambda a: torch.fft.rfft(a, dim=-1), xf))
    spec = rng.normal(size=(4, 9, 2)).astype(np.float32)
    # irfft: complex input → use real/imag packed; compare via custom wrapper
    try:
        sre = spec[..., 0].copy(); sim = spec[..., 1].copy()
        s_o = T.tensor(spec.copy(), device="cuda", requires_grad=True)
        s_t = torch.tensor(spec.copy(), device="cuda", requires_grad=True)
        y_o = T.irfft(s_o, n=16, dim=-1)
        y_t = torch.fft.irfft(torch.complex(s_t[..., 0], s_t[..., 1]), n=16, dim=-1)
        fwd = _rel(y_o, y_t)
        wy = rng.normal(size=(4, 16)).astype(np.float32)
        (y_o * T.tensor(wy, device="cuda")).sum().backward()
        (y_t * torch.from_numpy(wy).cuda()).sum().backward()
        gok = bool(np.allclose(_np(s_o.grad), s_t.grad.detach().cpu().numpy(),
                               rtol=3e-4, atol=2e-4))
        add({"name": "irfft [4,9,2] n=16", "fwd_rel": fwd, "grad_ok": gok,
             "grad_rel": _rel(s_o.grad, s_t.grad), "ok": fwd < 3e-5 and gok})
    except Exception as exc:                            # noqa: BLE001
        add({"name": "irfft [4,9,2] n=16", "ok": False, "error": str(exc)[:200]})

    add(check_complex("fft [4,3,16] dim=-1", lambda a: T.fft(a, dim=-1),
                      lambda a: torch.fft.fft(a, dim=-1), xf))

    w = T.hann_window(16)
    w_t = torch.hann_window(16)
    xs = rng.normal(size=(2, 100)).astype(np.float32)
    for tag, kw in [("center", dict(n_fft=16, hop_length=8)),
                    ("centerF", dict(n_fft=16, hop_length=8, center=False)),
                    ("norm", dict(n_fft=16, hop_length=8, normalized=True)),
                    ("win8", dict(n_fft=15, hop_length=4, win_length=8, window=T.hann_window(8))),
                    ("full", dict(n_fft=16, hop_length=8, onesided=False))]:
        kw_t = dict(kw)
        if tag == "win8":
            kw_t["window"] = torch.hann_window(8).cuda()
        kw_o = dict(kw)
        add(check_complex("stft %s [2,100]" % tag,
                          lambda a, k=kw_o: T.stft(a, **k),
                          lambda a, k=kw_t: torch.stft(a, return_complex=True, **k), xs,
                          tol=3e-5, grad=False))
    # stft_power grad + fwd vs torch
    try:
        x_o = T.tensor(xs.copy(), device="cuda", requires_grad=True)
        x_t = torch.tensor(xs.copy(), device="cuda", requires_grad=True)
        kw = dict(n_fft=16, hop_length=4, window=T.hann_window(16))
        kw_t = dict(n_fft=16, hop_length=4, window=torch.hann_window(16).cuda())
        p_o = T.stft_power(x_o, **kw)
        p_t = torch.stft(x_t, return_complex=True, **kw_t).abs().pow(2)
        fwd = _rel(p_o, p_t)
        ww = rng.normal(size=tuple(p_t.shape)).astype(np.float32)
        (p_o * T.tensor(ww, device="cuda")).sum().backward()
        (p_t * torch.from_numpy(ww).cuda()).sum().backward()
        gok = bool(np.allclose(_np(x_o.grad), x_t.grad.detach().cpu().numpy(),
                               rtol=3e-4, atol=2e-4))
        add({"name": "stft_power [2,100] n16 hop4", "fwd_rel": fwd, "grad_ok": gok,
             "grad_rel": _rel(x_o.grad, x_t.grad), "ok": fwd < 3e-5 and gok})
    except Exception as exc:                            # noqa: BLE001
        add({"name": "stft_power [2,100] n16 hop4", "ok": False, "error": str(exc)[:200]})

    # istft (packed) vs torch.istft
    try:
        st_o = T.stft(T.tensor(xs.copy()), n_fft=16, hop_length=8, window=w)
        st_t = torch.stft(torch.from_numpy(xs.copy()), n_fft=16, hop_length=8, window=w_t,
                          return_complex=True)
        yo = T.istft(st_o, n_fft=16, hop_length=8, window=w, length=100)
        yt = torch.istft(st_t, n_fft=16, hop_length=8, window=w_t, length=100)
        add({"name": "istft [2,100] n16 hop8 len100", "fwd_rel": _rel(yo, yt),
             "grad_ok": None, "ok": _rel(yo, yt) < 3e-5})
    except Exception as exc:                            # noqa: BLE001
        add({"name": "istft [2,100] n16 hop8 len100", "ok": False, "error": str(exc)[:200]})

    # mel golden (torchaudio 2.11 generated on dev box)
    try:
        z = np.load(GOLDEN_MEL)
        cfgs = [
            dict(sample_rate=16000, n_fft=64, hop_length=16, n_mels=16),
            dict(sample_rate=16000, n_fft=64, hop_length=16, n_mels=16, norm="slaney",
                 mel_scale="slaney"),
            dict(sample_rate=16000, n_fft=400, hop_length=160, n_mels=80, f_min=20.0,
                 f_max=7600.0, normalized=True),
            dict(sample_rate=16000, n_fft=400, win_length=320, hop_length=160, n_mels=64,
                 power=1.0, normalized="frame_length"),
        ]
        worst_cpu = 0.0; worst_cuda = 0.0; worst_grad = 0.0
        for i, kw in enumerate(cfgs):
            xin = np.asarray(z["x%d" % i], np.float32)
            ref = np.asarray(z["ref%d" % i], np.float32)
            mo = T.mel_spectrogram(T.tensor(xin.copy()), **kw)
            mg = T.mel_spectrogram(T.tensor(xin.copy(), device="cuda"), **kw)
            worst_cpu = max(worst_cpu, _rel(mo, ref))
            worst_cuda = max(worst_cuda, _rel(mg, ref))
            # grad CUDA vs CPU
            xc = T.tensor(xin.copy(), requires_grad=True)
            xg = T.tensor(xin.copy(), device="cuda", requires_grad=True)
            ww = np.random.default_rng(126 + i).normal(size=tuple(ref.shape)).astype(np.float32)
            (T.mel_spectrogram(xc, **kw) * T.tensor(ww)).sum().backward()
            (T.mel_spectrogram(xg, **kw) * T.tensor(ww, device="cuda")).sum().backward()
            worst_grad = max(worst_grad, _rel(xc.grad, xg.grad))
        add({"name": "mel_spectrogram 4 cfg vs torchaudio golden",
             "fwd_rel": max(worst_cpu, worst_cuda), "grad_ok": worst_grad < 2e-4,
             "grad_rel": worst_grad,
             "note": "cpu_vs_golden=%.3g cuda_vs_golden=%.3g" % (worst_cpu, worst_cuda),
             "ok": worst_cpu < 2e-5 and worst_cuda < 5e-5 and worst_grad < 2e-4})
    except Exception as exc:                            # noqa: BLE001
        add({"name": "mel_spectrogram 4 cfg vs torchaudio golden", "ok": False,
             "error": "%s: %s" % (type(exc).__name__, str(exc)[:200])})

    # ---------- R226 ops ----------
    xa = np.array([-8., -6., -2.5, -0.5, 0., 0.5, 2.5, 6., 8.], np.float32)
    add(check_math("hardsigmoid", lambda a: T.hardsigmoid(a), TF.hardsigmoid, [xa]))
    add(check_math("hardswish", lambda a: T.hardswish(a), TF.hardswish, [xa]))
    add(check_math("softsign", lambda a: T.softsign(a), TF.softsign, [xa]))
    add(check_math("reciprocal", lambda a: T.reciprocal(a), torch.reciprocal,
                   [np.array([1., 2., -4., 0.5], np.float32)]))
    add(check_math("threshold", lambda a: T.threshold(a, 0.5, -1.0),
                   lambda a: TF.threshold(a, 0.5, -1.0), [xa]))
    g = rng.normal(size=(2, 4, 8)).astype(np.float32)
    add(check_math("glu dim=-1", lambda a: T.glu(a, dim=-1),
                   lambda a: TF.glu(a, dim=-1), [g]))
    a = rng.normal(size=(3, 4)).astype(np.float32); b = rng.normal(size=(3, 4)).astype(np.float32)
    add(check_math("lerp(0.3)", lambda x, y: T.lerp(x, y, 0.3),
                   lambda x, y: torch.lerp(x, y, 0.3), [a, b]))
    add(check_math("hypot", lambda x, y: T.hypot(x, y), torch.hypot, [a, b]))
    px = rng.normal(size=(2, 12, 3, 5)).astype(np.float32)
    add(check_math("pixel_shuffle r=2", lambda a: T.pixel_shuffle(a, 2),
                   lambda a: TF.pixel_shuffle(a, 2), [px]))
    add(check_math("pixel_unshuffle r=2", lambda a: T.pixel_unshuffle(a, 2),
                   lambda a: TF.pixel_unshuffle(a, 2), [rng.normal(size=(2, 3, 6, 10)).astype(np.float32)]))
    add(check_math("channel_shuffle g=4", lambda a: T.channel_shuffle(a, 4),
                   lambda a: TF.channel_shuffle(a, 4), [rng.normal(size=(2, 8, 3, 3)).astype(np.float32)]))
    x1 = rng.normal(size=(2, 3, 6)).astype(np.float32)
    add(check_math("reflection_pad1d", lambda a: T.reflection_pad1d(a, (2, 1)),
                   lambda a: TF.pad(a, (2, 1), mode="reflect"), [x1]))
    add(check_math("replication_pad1d", lambda a: T.replication_pad1d(a, (2, 1)),
                   lambda a: TF.pad(a, (2, 1), mode="replicate"), [x1]))
    x2 = rng.normal(size=(2, 3, 4, 5)).astype(np.float32)
    add(check_math("reflection_pad2d", lambda a: T.reflection_pad2d(a, (1, 2, 2, 1)),
                   lambda a: TF.pad(a, (1, 2, 2, 1), mode="reflect"), [x2]))
    add(check_math("replication_pad2d", lambda a: T.replication_pad2d(a, (1, 2, 2, 1)),
                   lambda a: TF.pad(a, (1, 2, 2, 1), mode="replicate"), [x2]))
    xp = rng.normal(size=(2, 3, 7, 5)).astype(np.float32)
    add(check_math("adaptive_avg_pool2d (2,3)", lambda a: T.adaptive_avg_pool2d(a, (2, 3)),
                   lambda a: TF.adaptive_avg_pool2d(a, (2, 3)), [xp]))
    add(check_math("interpolate area 4D", lambda a: T.functional.interpolate(a, size=(3, 3), mode="area"),
                   lambda a: TF.interpolate(a, size=(3, 3), mode="area"), [xp]))
    xb = rng.normal(size=(2, 2, 4, 5)).astype(np.float32)
    add(check_math("interpolate bicubic ac=False",
                   lambda a: T.functional.interpolate(a, size=(8, 10), mode="bicubic", align_corners=False),
                   lambda a: TF.interpolate(a, size=(8, 10), mode="bicubic", align_corners=False),
                   [xb]))

    # ---------- R229 ops ----------
    x1d = rng.normal(size=(2, 3, 17)).astype(np.float32)
    add(check_math("max_pool1d k3 s2 p1", lambda a: T.max_pool1d(a, 3, stride=2, padding=1),
                   lambda a: TF.max_pool1d(a, 3, stride=2, padding=1), [x1d]))
    add(check_math("avg_pool1d k3 s2 p1 ceil", lambda a: T.avg_pool1d(a, 3, stride=2, padding=1, ceil_mode=True),
                   lambda a: TF.avg_pool1d(a, 3, stride=2, padding=1, ceil_mode=True), [x1d]))
    x2d = rng.normal(size=(2, 3, 8, 9)).astype(np.float32)
    add(check_math("max_pool2d k3 s2 p1", lambda a: T.max_pool2d(a, 3, stride=2, padding=1),
                   lambda a: TF.max_pool2d(a, 3, stride=2, padding=1), [x2d]))
    add(check_math("avg_pool2d k3 s2 p1 cip=False", lambda a: T.avg_pool2d(a, 3, stride=2, padding=1, count_include_pad=False),
                   lambda a: TF.avg_pool2d(a, 3, stride=2, padding=1, count_include_pad=False), [x2d]))
    x3d = rng.normal(size=(2, 3, 5, 6, 7)).astype(np.float32)
    add(check_math("max_pool3d k(2,3,2) s(1,2,2) p(1,1,0)",
                   lambda a: T.max_pool3d(a, (2, 3, 2), stride=(1, 2, 2), padding=(1, 1, 0)),
                   lambda a: TF.max_pool3d(a, (2, 3, 2), stride=(1, 2, 2), padding=(1, 1, 0)), [x3d]))
    add(check_math("avg_pool3d k3 s2 p1 ceil", lambda a: T.avg_pool3d(a, 3, stride=2, padding=1, ceil_mode=True),
                   lambda a: TF.avg_pool3d(a, 3, stride=2, padding=1, ceil_mode=True), [x3d]))
    add(check_math("adaptive_avg_pool1d out=5", lambda a: T.adaptive_avg_pool1d(a, 5),
                   lambda a: TF.adaptive_avg_pool1d(a, 5), [x1d]))
    add(check_math("adaptive_avg_pool3d (2,3,4)", lambda a: T.adaptive_avg_pool3d(a, (2, 3, 4)),
                   lambda a: TF.adaptive_avg_pool3d(a, (2, 3, 4)), [x3d]))
    xi = rng.normal(size=(2, 4, 5, 6)).astype(np.float32)
    wi = rng.uniform(0.5, 1.5, size=(4,)).astype(np.float32)
    bi = rng.normal(size=(4,)).astype(np.float32)
    add(check_math("instance_norm affine eps1e-5",
                   lambda a, ww, bb: T.instance_norm(a, weight=ww, bias=bb, eps=1e-5),
                   lambda a, ww, bb: TF.instance_norm(a, weight=ww, bias=bb, eps=1e-5),
                   [xi, wi, bi]))
    xc1 = rng.normal(size=(2, 3, 7)).astype(np.float32)
    wc1 = rng.normal(size=(3, 4, 3)).astype(np.float32)
    bc1 = rng.normal(size=(4,)).astype(np.float32)
    add(check_math("conv_transpose1d s2 p1 op1",
                   lambda a, ww, bb: T.conv_transpose1d(a, ww, bb, stride=2, padding=1, output_padding=1),
                   lambda a, ww, bb: TF.conv_transpose1d(a, ww, bb, stride=2, padding=1, output_padding=1),
                   [xc1, wc1, bc1]))
    return out


# ─────────────────────────── speed benchmarks ───────────────────────────


def _bench_orv(run_fn, warmup=3, iters=10):
    for _ in range(warmup):
        run_fn()
    rt = T._cuda()
    rt.sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        run_fn()
    rt.sync()
    return (time.perf_counter() - t0) / iters


def _bench_torch(run_fn, warmup=3, iters=10):
    for _ in range(warmup):
        run_fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        run_fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def _pair(name, fn_orv, fn_torch, arrays, backward=True, warmup=3, iters=10):
    """Benchmark fwd (and fwd+bwd) ORV CUDA vs torch CUDA; returns dict(s)."""
    try:
        xs = [T.tensor(a.copy(), device="cuda", requires_grad=backward) for a in arrays]
        ts = [torch.tensor(a.copy(), device="cuda", requires_grad=backward) for a in arrays]
        y0 = fn_orv(*xs)
        yr0 = fn_torch(*ts)
        if tuple(y0.shape) != tuple(yr0.shape):
            raise RuntimeError("shape mismatch %s vs %s" % (tuple(y0.shape), tuple(yr0.shape)))
        w = np.random.default_rng(7).normal(size=tuple(y0.shape)).astype(np.float32)
        wo = T.tensor(w, device="cuda"); wt = torch.from_numpy(w).cuda()
        if not backward:
            def ro():
                fn_orv(*xs)
            def rt():
                fn_torch(*ts)
        else:
            def ro():
                for x in xs:
                    x.grad = None
                y = fn_orv(*xs)
                (y * wo).sum().backward()
            def rt():
                for t in ts:
                    t.grad = None
                y = fn_torch(*ts)
                (y * wt).sum().backward()
        to = _bench_orv(ro, warmup, iters)
        tt = _bench_torch(rt, warmup, iters)
        return {"name": name, "orv_ms": to * 1e3, "torch_ms": tt * 1e3,
                "ratio": (to / tt) if tt > 0 else float("inf"), "mode": "fwd+bwd" if backward else "fwd"}
    except Exception as exc:                            # noqa: BLE001
        return {"name": name, "error": "%s: %s" % (type(exc).__name__, str(exc)[:200])}


def _pair_complex(name, fn_orv, fn_torch, x_np, backward=True, warmup=3, iters=10):
    """rfft/fft: ORV packed vs torch complex (loss = sum real*wr + imag*wi)."""
    try:
        x = T.tensor(x_np.copy(), device="cuda", requires_grad=backward)
        xt = torch.tensor(x_np.copy(), device="cuda", requires_grad=backward)
        y0 = fn_orv(x); yt0 = fn_torch(xt)
        shape = tuple(yt0.shape)
        wr = np.random.default_rng(8).normal(size=shape).astype(np.float32)
        wi = np.random.default_rng(9).normal(size=shape).astype(np.float32)
        wro = T.tensor(wr, device="cuda"); wio = T.tensor(wi, device="cuda")
        wrt = torch.from_numpy(wr).cuda(); wit = torch.from_numpy(wi).cuda()
        if not backward:
            def ro():
                fn_orv(x)
            def rt():
                fn_torch(xt)
        else:
            def ro():
                x.grad = None
                re, im = _split_pair(fn_orv(x))
                (re * wro + im * wio).sum().backward()
            def rt():
                xt.grad = None
                y = fn_torch(xt)
                (y.real * wrt + y.imag * wit).sum().backward()
        to = _bench_orv(ro, warmup, iters)
        tt = _bench_torch(rt, warmup, iters)
        return {"name": name, "orv_ms": to * 1e3, "torch_ms": tt * 1e3,
                "ratio": to / tt if tt > 0 else float("inf"),
                "mode": "fwd+bwd" if backward else "fwd"}
    except Exception as exc:                            # noqa: BLE001
        return {"name": name, "error": "%s: %s" % (type(exc).__name__, str(exc)[:200])}


def run_speed_checks():
    res = []
    rng = np.random.default_rng(10)

    def add(r):
        res.append(r)
        if "error" in r:
            print("[BENCH-ERR] %-44s %s" % (r["name"], r["error"]), flush=True)
        else:
            print("[BENCH] %-44s orv=%9.3f ms  torch=%9.3f ms  ratio=%6.1fx  (%s)"
                  % (r["name"], r["orv_ms"], r["torch_ms"], r["ratio"], r["mode"]), flush=True)

    # ---------- R226 ----------
    x = rng.normal(size=(1024, 1024)).astype(np.float32)
    add(_pair("R226 hardsigmoid [1024,1024]", T.hardsigmoid, TF.hardsigmoid, [x]))
    add(_pair("R226 hardswish [1024,1024]", T.hardswish, TF.hardswish, [x]))
    add(_pair("R226 softsign [1024,1024]", T.softsign, TF.softsign, [x]))
    add(_pair("R226 reciprocal [1024,1024]", lambda a: T.reciprocal(a), torch.reciprocal, [x]))
    add(_pair("R226 threshold [1024,1024]", lambda a: T.threshold(a, 0.5, -1.0),
              lambda a: TF.threshold(a, 0.5, -1.0), [x]))
    g = rng.normal(size=(8, 1024, 512)).astype(np.float32)
    add(_pair("R226 glu [8,1024,512] dim=-1", lambda a: T.glu(a, -1),
              lambda a: TF.glu(a, -1), [g], iters=5))
    a2 = rng.normal(size=(4, 1024)).astype(np.float32); b2 = rng.normal(size=(4, 1024)).astype(np.float32)
    add(_pair("R226 lerp [4,1024]", lambda a, b: T.lerp(a, b, 0.3),
              lambda a, b: torch.lerp(a, b, 0.3), [a2, b2]))
    add(_pair("R226 hypot [4,1024]", lambda a, b: T.hypot(a, b), torch.hypot, [a2, b2]))
    px = rng.normal(size=(4, 64, 64, 64)).astype(np.float32)
    add(_pair("R226 pixel_shuffle [4,64,64,64] r2", lambda a: T.pixel_shuffle(a, 2),
              lambda a: TF.pixel_shuffle(a, 2), [px], iters=5))
    y = rng.normal(size=(4, 16, 128, 128)).astype(np.float32)
    add(_pair("R226 pixel_unshuffle [4,16,128,128] r2", lambda a: T.pixel_unshuffle(a, 2),
              lambda a: TF.pixel_unshuffle(a, 2), [y], iters=5))
    z = rng.normal(size=(8, 32, 32, 32)).astype(np.float32)
    add(_pair("R226 channel_shuffle [8,32,32,32] g4", lambda a: T.channel_shuffle(a, 4),
              lambda a: TF.channel_shuffle(a, 4), [z], iters=5))
    xp = rng.normal(size=(4, 32, 64, 64)).astype(np.float32)
    add(_pair("R226 reflection_pad2d [4,32,64,64] p2", lambda a: T.reflection_pad2d(a, (2, 2, 2, 2)),
              lambda a: TF.pad(a, (2, 2, 2, 2), mode="reflect"), [xp], iters=5))
    add(_pair("R226 replication_pad2d [4,32,64,64] p2", lambda a: T.replication_pad2d(a, (2, 2, 2, 2)),
              lambda a: TF.pad(a, (2, 2, 2, 2), mode="replicate"), [xp], iters=5))
    xa = rng.normal(size=(8, 64, 56, 56)).astype(np.float32)
    add(_pair("R226 adaptive_avg_pool2d [8,64,56,56]->7x7",
              lambda a: T.adaptive_avg_pool2d(a, (7, 7)),
              lambda a: TF.adaptive_avg_pool2d(a, (7, 7)), [xa], iters=5))
    add(_pair("R226 interpolate area [8,8,112,112]->28x28",
              lambda a: T.functional.interpolate(a, size=(28, 28), mode="area"),
              lambda a: TF.interpolate(a, size=(28, 28), mode="area"), [xa[:, :8]], iters=5))
    xb = rng.normal(size=(2, 3, 64, 64)).astype(np.float32)
    add(_pair("R226 interpolate bicubic [2,3,64,64]->128",
              lambda a: T.functional.interpolate(a, size=(128, 128), mode="bicubic", align_corners=False),
              lambda a: TF.interpolate(a, size=(128, 128), mode="bicubic", align_corners=False),
              [xb], iters=5))

    # ---------- R228 ----------
    xu = rng.normal(size=(8, 16, 1024)).astype(np.float32)
    add(_pair("R228 unfold [8,16,1024] dim2 k4 s2", lambda a: T.unfold(a, 2, 4, 2),
              lambda a: a.unfold(2, 4, 2), [xu], iters=5))
    xf = rng.normal(size=(16, 1024)).astype(np.float32)
    add(_pair_complex("R228 rfft [16,1024] dim=-1", lambda a: T.rfft(a, dim=-1),
                      lambda a: torch.fft.rfft(a, dim=-1), xf, iters=5))
    add(_pair_complex("R228 fft [16,1024] dim=-1", lambda a: T.fft(a, dim=-1),
                      lambda a: torch.fft.fft(a, dim=-1), xf, iters=5))
    # STFT / power / iSTFT on 1s 16k audio, n_fft=1024 hop=256
    xw = rng.normal(size=(2, 16000)).astype(np.float32)
    w = T.hann_window(1024); wt = torch.hann_window(1024).cuda()
    kw = dict(n_fft=1024, hop_length=256, window=w)
    add(_pair("R228 stft_mag [2,16000] n1024 hop256",
              lambda a: T.stft_mag(a, **kw),
              lambda a: torch.stft(a, return_complex=True, n_fft=1024, hop_length=256,
                                   window=wt).abs(), [xw], iters=3))
    add(_pair("R228 stft_power [2,16000] n1024 hop256",
              lambda a: T.stft_power(a, **kw),
              lambda a: torch.stft(a, return_complex=True, n_fft=1024, hop_length=256,
                                   window=wt).abs().pow(2), [xw], iters=3))
    # istft benchmark (fwd+bwd wrt spec is heavy; benchmark fwd wrt spec leaves)
    try:
        spec_np = rng.normal(size=(2, 513, 63, 2)).astype(np.float32)
        so = T.tensor(spec_np.copy(), device="cuda", requires_grad=True)
        sr = torch.tensor(spec_np.copy(), device="cuda", requires_grad=True)
        st = torch.complex(sr[..., 0], sr[..., 1])
        wo_ = T.tensor(np.ones((2, 16000), np.float32), device="cuda")
        wt_ = torch.ones((2, 16000), device="cuda")

        def ro():
            so.grad = None
            yy = T.istft(so, n_fft=1024, hop_length=256, window=w, length=16000)
            (yy * wo_).sum().backward()

        def rt():
            sr.grad = None
            yy = torch.istft(torch.complex(sr[..., 0], sr[..., 1]), n_fft=1024, hop_length=256,
                             window=wt, length=16000)
            (yy * wt_).sum().backward()
        to = _bench_orv(ro, 2, 3); tt = _bench_torch(rt, 2, 3)
        add({"name": "R228 istft [2,513,63,2] n1024 hop256", "orv_ms": to * 1e3,
             "torch_ms": tt * 1e3, "ratio": to / tt, "mode": "fwd+bwd"})
    except Exception as exc:                            # noqa: BLE001
        add({"name": "R228 istft [2,513,63,2]", "error": "%s: %s" % (type(exc).__name__, str(exc)[:200])})
    # mel: torch side = torch.stft power @ fb (equivalent to torchaudio pipeline)
    try:
        fb_np = _np(T.melscale_fbanks(513, 0.0, 8000.0, 80, 16000))
        fb_t = torch.from_numpy(fb_np).cuda()
        fb_o = T.tensor(fb_np, device="cuda")

        def ro_mel():
            T.mel_spectrogram(T.tensor(xw.copy(), device="cuda"), sample_rate=16000, n_fft=1024,
                              hop_length=256, n_mels=80)

        def rt_mel():
            s = torch.stft(torch.from_numpy(xw.copy()).cuda(), return_complex=True,
                           n_fft=1024, hop_length=256, window=wt).abs().pow(2)   # [B,F,T]
            return torch.matmul(s.transpose(-1, -2), fb_t).transpose(-1, -2)
        to = _bench_orv(ro_mel, 2, 3); tt = _bench_torch(rt_mel, 2, 3)
        add({"name": "R228 mel [2,16000] n1024 hop256 m80", "orv_ms": to * 1e3,
             "torch_ms": tt * 1e3, "ratio": to / tt, "mode": "fwd"})
    except Exception as exc:                            # noqa: BLE001
        add({"name": "R228 mel [2,16000]", "error": "%s: %s" % (type(exc).__name__, str(exc)[:200])})

    # ---------- R229 ----------
    xp2 = rng.normal(size=(8, 64, 56, 56)).astype(np.float32)
    add(_pair("R229 max_pool2d [8,64,56,56] k3 s2 p1",
              lambda a: T.max_pool2d(a, 3, stride=2, padding=1),
              lambda a: TF.max_pool2d(a, 3, stride=2, padding=1), [xp2], iters=5))
    add(_pair("R229 avg_pool2d [8,64,56,56] k3 s2 p1",
              lambda a: T.avg_pool2d(a, 3, stride=2, padding=1),
              lambda a: TF.avg_pool2d(a, 3, stride=2, padding=1), [xp2], iters=5))
    x3 = rng.normal(size=(2, 8, 16, 32, 32)).astype(np.float32)
    add(_pair("R229 max_pool3d [2,8,16,32,32] k3 s2 p1",
              lambda a: T.max_pool3d(a, 3, stride=2, padding=1),
              lambda a: TF.max_pool3d(a, 3, stride=2, padding=1), [x3], iters=5))
    add(_pair("R229 avg_pool3d [2,8,16,32,32] k3 s2 p1",
              lambda a: T.avg_pool3d(a, 3, stride=2, padding=1),
              lambda a: TF.avg_pool3d(a, 3, stride=2, padding=1), [x3], iters=5))
    add(_pair("R229 adaptive_avg_pool3d ->(4,8,8)",
              lambda a: T.adaptive_avg_pool3d(a, (4, 8, 8)),
              lambda a: TF.adaptive_avg_pool3d(a, (4, 8, 8)), [x3], iters=5))
    xin = rng.normal(size=(8, 32, 56, 56)).astype(np.float32)
    win_ = rng.uniform(0.5, 1.5, size=(32,)).astype(np.float32)
    bin_ = rng.normal(size=(32,)).astype(np.float32)
    add(_pair("R229 instance_norm [8,32,56,56] affine",
              lambda a, ww, bb: T.instance_norm(a, weight=ww, bias=bb),
              lambda a, ww, bb: TF.instance_norm(a, weight=ww, bias=bb), [xin, win_, bin_], iters=5))
    xc = rng.normal(size=(2, 64, 1600)).astype(np.float32)
    wc = rng.normal(size=(64, 32, 4)).astype(np.float32)
    bc = rng.normal(size=(32,)).astype(np.float32)
    add(_pair("R229 conv_transpose1d [2,64,1600] k4 s2 p1",
              lambda a, ww, bb: T.conv_transpose1d(a, ww, bb, stride=2, padding=1),
              lambda a, ww, bb: TF.conv_transpose1d(a, ww, bb, stride=2, padding=1),
              [xc, wc, bc], iters=3))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--math", action="store_true")
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    do_math = args.math or args.all or (not args.math and not args.speed)
    do_speed = args.speed or args.all
    if torch is None:
        raise SystemExit("torch not available")
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
          "blocking", os.environ.get("CUDA_LAUNCH_BLOCKING", "<unset>"), flush=True)
    payload = {}
    if do_math:
        print("\n===== MATH (ORV CUDA vs PyTorch CUDA / golden) =====", flush=True)
        payload["math"] = run_math_checks()
        n_ok = sum(1 for r in payload["math"] if r.get("ok"))
        print("MATH SUMMARY: %d/%d OK" % (n_ok, len(payload["math"])), flush=True)
    if do_speed:
        print("\n===== SPEED (ORV CUDA vs PyTorch CUDA, async) =====", flush=True)
        payload["speed"] = run_speed_checks()
        print("SPEED BENCHED: %d" % len(payload["speed"]), flush=True)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        print("wrote", args.json)


if __name__ == "__main__":
    main()
