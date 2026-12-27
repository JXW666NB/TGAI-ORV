# -*- coding: utf-8 -*-
"""R231 CUDA parity: F.unfold/F.fold, adaptive_max_pool1d/2d/3d, grid_sample/affine_grid,
audio dB transforms — ORV CUDA vs ORV CPU (CPU torch/torchaudio-verified).

Skips cleanly when no CUDA device is present. V100: run with CUDA_LAUNCH_BLOCKING=1.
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


def _chk_cuda(fn, arrays, tol=2e-5, grad_tol=5e-4, seed=7):
    xs = [T.tensor(a.copy(), requires_grad=True) for a in arrays]
    xg = [T.tensor(a.copy(), requires_grad=True).cuda() for a in arrays]
    yc = fn(*xs)
    yg = fn(*xg)
    assert getattr(yg, "device", "cpu") == "cuda"
    assert tuple(yg.shape) == tuple(yc.shape)
    assert _rel(yg, yc) < tol
    w = np.random.default_rng(seed).normal(size=tuple(yc.shape)).astype(np.float32)
    (T.tensor(w) * yc).sum().backward()
    (T.tensor(w, device="cuda") * yg).sum().backward()
    for x, g in zip(xs, xg):
        assert x.grad is not None and g.grad is not None
        assert np.allclose(g.grad.to_numpy() if hasattr(g.grad, "to_numpy") else g.grad,
                           np.asarray(x.grad, np.float32), rtol=grad_tol, atol=1e-4)


@CUDA
def test_cuda_unfold_fold():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, 3, 9, 10)).astype(np.float32)
    _chk_cuda(lambda a: T.functional.unfold(a, (3, 2), dilation=(1, 2), padding=(1, 2),
                                            stride=(2, 1)), [x])
    cols = rng.normal(size=(2, 18, 60)).astype(np.float32)
    _chk_cuda(lambda a: T.fold(a, (9, 10), (3, 2), dilation=(1, 2), padding=(1, 2),
                               stride=(2, 1)), [cols])


@CUDA
def test_cuda_adaptive_max_pool():
    rng = np.random.default_rng(2)
    x1 = rng.normal(size=(2, 3, 11)).astype(np.float32)
    _chk_cuda(lambda a: T.adaptive_max_pool1d(a, 5), [x1])
    yc, ic = T.adaptive_max_pool1d(T.tensor(x1.copy()), 5, return_indices=True)
    yg, ig = T.adaptive_max_pool1d(T.tensor(x1.copy(), device="cuda", requires_grad=True), 5,
                                   return_indices=True)
    assert _rel(yg, yc) < 2e-5
    assert np.array_equal(ig.to_numpy(), ic.to_numpy())

    x2 = rng.normal(size=(2, 3, 9, 11)).astype(np.float32)
    _chk_cuda(lambda a: T.adaptive_max_pool2d(a, (2, 3)), [x2])
    yc, ic = T.adaptive_max_pool2d(T.tensor(x2.copy()), (2, 3), return_indices=True)
    yg, ig = T.adaptive_max_pool2d(T.tensor(x2.copy(), device="cuda", requires_grad=True),
                                   (2, 3), return_indices=True)
    assert _rel(yg, yc) < 2e-5
    assert np.array_equal(ig.to_numpy(), ic.to_numpy())

    x3 = rng.normal(size=(1, 2, 5, 7, 6)).astype(np.float32)
    _chk_cuda(lambda a: T.adaptive_max_pool3d(a, (2, 3, 2)), [x3])


@CUDA
def test_cuda_grid_sample_and_affine_grid():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(2, 3, 5, 6)).astype(np.float32)
    g = rng.uniform(-1.6, 1.6, size=(2, 3, 4, 2)).astype(np.float32)
    for pm in ("zeros", "border", "reflection"):
        for ac in (False, True):
            _chk_cuda(lambda a, b, p=pm, c=ac: T.grid_sample(a, b, mode="bilinear",
                                                             padding_mode=p, align_corners=c),
                      [x, g], seed=11)
    # nearest（对 grid 不可导，只比前向 + 对 x 的梯度）
    xc = T.tensor(x.copy(), requires_grad=True)
    xg2 = T.tensor(x.copy(), device="cuda", requires_grad=True)
    gc = T.tensor(g.copy())
    gg = T.tensor(g.copy(), device="cuda")
    yc = T.grid_sample(xc, gc, mode="nearest", padding_mode="zeros", align_corners=False)
    yg = T.grid_sample(xg2, gg, mode="nearest", padding_mode="zeros", align_corners=False)
    assert _rel(yg, yc) < 2e-5
    w = rng.normal(size=tuple(yc.shape)).astype(np.float32)
    (T.tensor(w) * yc).sum().backward()
    (T.tensor(w, device="cuda") * yg).sum().backward()
    assert np.allclose(xg2.grad.to_numpy(), np.asarray(xc.grad), rtol=5e-4, atol=1e-4)
    # affine_grid
    th = rng.normal(size=(2, 2, 3)).astype(np.float32)
    for ac in (False, True):
        _chk_cuda(lambda a, c=ac: T.affine_grid(a, (2, 3, 4, 5), align_corners=c),
                  [th], seed=12)


@CUDA
def test_cuda_audio_db():
    rng = np.random.default_rng(4)
    x = rng.uniform(1e-6, 5.0, size=(2, 3, 5)).astype(np.float32)
    for top in (None, 80.0):
        _chk_cuda(lambda a, t=top: T.amplitude_to_db(a, top_db=t), [x], seed=13)
        _chk_cuda(lambda a, t=top: T.power_to_db(a, top_db=t), [x], seed=14)
    xd = rng.uniform(-40.0, 0.0, size=(2, 3, 4)).astype(np.float32)
    _chk_cuda(lambda a: T.db_to_amplitude(a, ref=2.0, power=0.5), [xd], seed=15)
