# -*- coding: utf-8 -*-
"""R226 CUDA parity for the 16-op batch + interpolate area — ORV CUDA vs torch CPU.

Skips cleanly when no CUDA device is present.  The ops are composites of existing
Tensor primitives, so this checks both numerics (fwd + input grad) and that the
result really stays on CUDA (no silent CPU fallback).
V100 note: driver 580.88 async-exec bug — run with CUDA_LAUNCH_BLOCKING=1.
"""
import numpy as np
import pytest

import tgai_go.train as T

torch = pytest.importorskip("torch")
import torch.nn.functional as TF  # noqa: E402


def _has_cuda():
    try:
        rt = T._cuda()
        return bool(rt is not None and rt.free_device_bytes() is not None)
    except Exception:
        return False


CUDA = pytest.mark.skipif(not _has_cuda(), reason="没有可用 CUDA 设备")


def _rel(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return float(np.abs(a - b).max()) / max(1e-9, float(np.abs(b).max()))


def _chk(fn_orv, fn_torch, arrays, tol=2e-5):
    ts = [T.tensor(a.copy(), requires_grad=True).cuda() for a in arrays]
    o = fn_orv(*ts)
    assert getattr(o, "device", "cpu") == "cuda", "输出掉回 CPU 了"
    (o * o).sum().backward()
    rs = [torch.from_numpy(a.copy()).requires_grad_(True) for a in arrays]
    r = fn_torch(*rs)
    (r * r).sum().backward()
    assert tuple(o.shape) == tuple(r.shape), (tuple(o.shape), tuple(r.shape))
    assert _rel(o.to_numpy(), r.detach().numpy()) < tol
    for i, (t, rr) in enumerate(zip(ts, rs)):
        if t.grad is not None and rr.grad is not None:
            # CUDA 下 Tensor.grad 是 Tensor（CPU 下常是 ndarray）→ 统一取 numpy
            g = t.grad.to_numpy() if hasattr(t.grad, "to_numpy") else t.grad
            assert _rel(g, rr.grad.numpy()) < tol, "grad%d" % i


@CUDA
def test_cuda_unary_activations_and_threshold():
    # ±3 边界单独断言（torch 2.13 基准；V100 的 torch 2.6 hardswish 边界不同 → 不放进通用对拍）
    x = np.array([-8., -6., -2.5, -0.5, 0., 0.5, 2.5, 6., 8.], np.float32)
    _chk(lambda a: T.hardsigmoid(a), TF.hardsigmoid, [x])
    _chk(lambda a: T.hardswish(a), TF.hardswish, [x])
    _chk(lambda a: T.softsign(a), TF.softsign, [x])
    _chk(lambda a: T.reciprocal(a), torch.reciprocal,
         [np.array([1., 2., -4., 0.5], np.float32)])
    _chk(lambda a: T.threshold(a, 0.5, -1.0), lambda a: TF.threshold(a, 0.5, -1.0), [x])

    xb = T.tensor(np.array([-3., 3.], np.float32), requires_grad=True).cuda()
    T.hardswish(xb).sum().backward()
    g = xb.grad.to_numpy() if hasattr(xb.grad, "to_numpy") else xb.grad
    np.testing.assert_array_equal(np.asarray(g, np.float32), np.array([0., 1.], np.float32))
    xb2 = T.tensor(np.array([-3., 3.], np.float32), requires_grad=True).cuda()
    T.hardsigmoid(xb2).sum().backward()
    g2 = xb2.grad.to_numpy() if hasattr(xb2.grad, "to_numpy") else xb2.grad
    np.testing.assert_array_equal(np.asarray(g2, np.float32), np.array([0., 0.], np.float32))


@CUDA
def test_cuda_glu_lerp_hypot():
    rng = np.random.default_rng(0)
    for shape, dim in [((2, 6), -1), ((2, 4, 8), 1), ((4, 8, 2), 0)]:
        x = rng.normal(size=shape).astype(np.float32)
        _chk(lambda a, d=dim: T.glu(a, dim=d), lambda a, d=dim: TF.glu(a, dim=d), [x])
    a = rng.normal(size=(3, 4)).astype(np.float32)
    b = rng.normal(size=(3, 4)).astype(np.float32)
    _chk(lambda x, y: T.lerp(x, y, 0.3), lambda x, y: torch.lerp(x, y, 0.3), [a, b])
    w = rng.uniform(0, 1, size=(3, 4)).astype(np.float32)
    _chk(lambda x, y, z: T.lerp(x, y, z), lambda x, y, z: torch.lerp(x, y, z), [a, b, w])
    _chk(lambda x, y: T.hypot(x, y), torch.hypot, [a, b])


@CUDA
def test_cuda_pixel_and_channel_shuffle():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(2, 12, 3, 5)).astype(np.float32)
    _chk(lambda a: T.pixel_shuffle(a, 2), lambda a: TF.pixel_shuffle(a, 2), [x])
    y = rng.normal(size=(2, 3, 6, 10)).astype(np.float32)
    _chk(lambda a: T.pixel_unshuffle(a, 2), lambda a: TF.pixel_unshuffle(a, 2), [y])
    z = rng.normal(size=(2, 8, 3, 3)).astype(np.float32)
    _chk(lambda a: T.channel_shuffle(a, 4), lambda a: TF.channel_shuffle(a, 4), [z])


@CUDA
def test_cuda_pads_and_adaptive_avg_pool():
    rng = np.random.default_rng(3)
    x1 = rng.normal(size=(2, 3, 6)).astype(np.float32)
    _chk(lambda a: T.reflection_pad1d(a, (2, 1)),
         lambda a: TF.pad(a, (2, 1), mode="reflect"), [x1])
    _chk(lambda a: T.replication_pad1d(a, (2, 1)),
         lambda a: TF.pad(a, (2, 1), mode="replicate"), [x1])
    x2 = rng.normal(size=(2, 3, 4, 5)).astype(np.float32)
    _chk(lambda a: T.reflection_pad2d(a, (1, 2, 2, 1)),
         lambda a: TF.pad(a, (1, 2, 2, 1), mode="reflect"), [x2])
    _chk(lambda a: T.replication_pad2d(a, (1, 2, 2, 1)),
         lambda a: TF.pad(a, (1, 2, 2, 1), mode="replicate"), [x2])
    xp = rng.normal(size=(2, 3, 7, 5)).astype(np.float32)
    for osz in [(2, 3), (1, 1), (4, 4), (7, 5), (None, 3), 2]:
        _chk(lambda a, o=osz: T.adaptive_avg_pool2d(a, o),
             lambda a, o=osz: TF.adaptive_avg_pool2d(a, o), [xp])


@CUDA
def test_cuda_interpolate_area():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(2, 3, 7, 5)).astype(np.float32)
    for osz in [(3, 3), (2, 4), (7, 5)]:
        _chk(lambda a, o=osz: T.functional.interpolate(a, size=o, mode="area"),
             lambda a, o=osz: TF.interpolate(a, size=o, mode="area"), [x])
    _chk(lambda a: T.functional.interpolate(a, scale_factor=0.5, mode="area"),
         lambda a: TF.interpolate(a, scale_factor=0.5, mode="area"), [x])
