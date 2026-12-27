# -*- coding: utf-8 -*-
"""R233: 原生 CUDA 内核（native_kernels.py）—— 一元 elementwise / 固定池化 / adaptive 池化 /
amax-amin 归约，CUDA 原生路径 vs ORV CPU（CPU 已与 torch 2.13/torchaudio 对拍）前向+梯度。

只在 V100 等 CUDA 机器上运行；无 CUDA 时 skip。`CUDA_LAUNCH_BLOCKING=1` 下运行。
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
    if hasattr(b, "to_numpy"):
        b = b.to_numpy()
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return float(np.abs(a - b).max()) / max(1e-9, float(np.abs(b).max()))


def _chk_cuda(fn, arrays, tol=2e-5, grad_tol=5e-4, seed=7):
    xs = [T.tensor(a.copy(), requires_grad=True) for a in arrays]
    xg = [T.tensor(a.copy(), requires_grad=True, device="cuda") for a in arrays]
    yc = fn(*xs)
    yg = fn(*xg)
    assert getattr(yg, "device", "cpu") == "cuda"
    assert tuple(yg.shape) == tuple(yc.shape)
    vr = _rel(yg, yc)
    assert vr < tol, ("fwd", vr)
    w = np.random.default_rng(seed).normal(size=tuple(yc.shape)).astype(np.float32)
    (T.tensor(w) * yc).sum().backward()
    (T.tensor(w, device="cuda") * yg).sum().backward()
    for x, g in zip(xs, xg):
        if g.grad is None:
            assert x.grad is None
            continue
        gr = _rel(g.grad, x.grad)
        assert gr < grad_tol, ("grad", gr)
    return yg, vr


@CUDA
def test_native_unary_ops_values_and_grads():
    x = np.array([-10., -6., -3.5, -3.0, -2.5, -1.0, -0.5, 0.0, 0.25, 0.5,
                  1.0, 2.5, 3.0, 3.5, 6.0, 10.0], np.float32)
    cases = [
        (lambda a: T.relu6(a), x),
        (lambda a: T.hardsigmoid(a), x),
        (lambda a: T.hardswish(a), x),
        (lambda a: T.softsign(a), x),
        (lambda a: T.hardtanh(a, -1.5, 2.0), x),
        (lambda a: T.hardshrink(a, 0.5), x),
        (lambda a: T.softshrink(a, 0.5), x),
        (lambda a: T.celu(a, 1.0), x),
        (lambda a: T.logsigmoid(a), x),
        (lambda a: T.tanhshrink(a), x),
        (lambda a: T.reciprocal(a), np.array([-2.5, -1.0, -0.5, 0.5, 1.0, 2.0, 4.0], np.float32)),
        (lambda a: T.threshold(a, 0.0, -1.0), x),
    ]
    for fn, arr in cases:
        _chk_cuda(fn, [arr])
    # 1M 大张量走 vec4 路径
    rng = np.random.default_rng(11)
    big = rng.normal(size=(1024, 1024)).astype(np.float32)
    for fn in (lambda a: T.hardsigmoid(a), lambda a: T.hardswish(a),
               lambda a: T.softsign(a), lambda a: T.threshold(a, 0.0, -1.0)):
        _chk_cuda(fn, [big], tol=2e-5, grad_tol=5e-4)
    st = NK.native_status()
    assert "ewise" in st["modules"] and not st["failed"]
    assert any(k.startswith("r233_fwd_hardsigmoid") for k in st["launched"])
    assert any(k.startswith("r233_bwd_hardswish") for k in st["launched"])


@CUDA
def test_native_pool2d_1d_and_3d():
    rng = np.random.default_rng(12)
    x2 = rng.normal(size=(2, 3, 9, 11)).astype(np.float32)
    cases2 = [
        lambda a: T.max_pool2d(a, 3, 2, 1),
        lambda a: T.max_pool2d(a, 3, 2, 1, ceil_mode=True),
        lambda a: T.max_pool2d(a, (2, 3), (1, 2), (1, 2)),
        lambda a: T.avg_pool2d(a, 3, 2, 1),
        lambda a: T.avg_pool2d(a, 3, 2, 1, ceil_mode=True),
        lambda a: T.avg_pool2d(a, (2, 3), (1, 2), (1, 2)),
        lambda a: T.avg_pool2d(a, 3, 2, 1, count_include_pad=False),
        lambda a: T.avg_pool2d(a, 3, 2, 1, divisor_override=7),
        lambda a: T.avg_pool2d(a, 3, 2, 1, ceil_mode=True, count_include_pad=False),
    ]
    for fn in cases2:
        _chk_cuda(fn, [x2])
    x1 = rng.normal(size=(2, 3, 17)).astype(np.float32)
    for fn in (lambda a: T.max_pool1d(a, 3, 2, 1, ceil_mode=True),
               lambda a: T.avg_pool1d(a, 4, 1, 2, count_include_pad=False),
               lambda a: T.avg_pool1d(a, 3, 2, 1, divisor_override=5)):
        _chk_cuda(fn, [x1])
    x3 = rng.normal(size=(2, 2, 5, 7, 6)).astype(np.float32)
    for fn in (lambda a: T.max_pool3d(a, (2, 3, 2), (1, 2, 2), (1, 1, 0)),
               lambda a: T.max_pool3d(a, 3, 2, 1, ceil_mode=True),
               lambda a: T.avg_pool3d(a, 3, 2, 1),
               lambda a: T.avg_pool3d(a, 3, 2, 1, count_include_pad=False),
               lambda a: T.avg_pool3d(a, (2, 2, 3), (1, 2, 1), (1, 0, 2), divisor_override=11)):
        _chk_cuda(fn, [x3])
    st = NK.native_status()
    assert "pool" in st["modules"] and not st["failed"]


@CUDA
def test_native_pool_ties_first_row_major():
    """并列最大值取窗口 row-major 第一个（与 CPU numpy argmax / torch CPU 一致）。"""
    rng = np.random.default_rng(13)
    x = rng.integers(-2, 3, size=(2, 3, 8, 8)).astype(np.float32)   # 大量并列
    _chk_cuda(lambda a: T.max_pool2d(a, 3, 2, 1), [x])
    _chk_cuda(lambda a: T.adaptive_max_pool2d(a, (3, 3)), [x])
    _chk_cuda(lambda a: T.max_pool3d(a, 3, 2, 1), [x.reshape(2, 3, 1, 8, 8)])


@CUDA
def test_native_adaptive_pool_1d_2d_3d():
    rng = np.random.default_rng(14)
    x1 = rng.normal(size=(2, 3, 17)).astype(np.float32)
    _chk_cuda(lambda a: T.adaptive_avg_pool1d(a, 5), [x1])
    _chk_cuda(lambda a: T.adaptive_max_pool1d(a, 5), [x1])
    x2 = rng.normal(size=(2, 3, 9, 11)).astype(np.float32)
    for out in (3, (2, 3), (None, 4), (7, 7)):
        _chk_cuda(lambda a, o=out: T.adaptive_avg_pool2d(a, o), [x2])
        _chk_cuda(lambda a, o=out: T.adaptive_max_pool2d(a, o), [x2])
    x2b = rng.normal(size=(2, 3, 56, 56)).astype(np.float32)
    _chk_cuda(lambda a: T.adaptive_avg_pool2d(a, (7, 7)), [x2b])
    _chk_cuda(lambda a: T.adaptive_max_pool2d(a, (7, 7)), [x2b])
    x3 = rng.normal(size=(1, 2, 5, 7, 6)).astype(np.float32)
    for out in ((2, 3, 2), (3, 4, 3)):
        _chk_cuda(lambda a, o=out: T.adaptive_avg_pool3d(a, o), [x3])
        _chk_cuda(lambda a, o=out: T.adaptive_max_pool3d(a, o), [x3])
    # return_indices=True 仍可用（当前走旧 gather 路径）
    xo = T.tensor(x2.copy(), device="cuda")
    y, idx = T.adaptive_max_pool2d(xo, (3, 3), return_indices=True)
    yc, idxc = T.adaptive_max_pool2d(T.tensor(x2.copy()), (3, 3), return_indices=True)
    assert _rel(y, yc) < 2e-5 and np.array_equal(idx.to_numpy(), idxc.to_numpy())


@CUDA
def test_native_amax_amin():
    rng = np.random.default_rng(15)
    x = rng.normal(size=(2, 3, 9, 11)).astype(np.float32)
    for fn in (T.amax, T.amin):
        for dim in (None, 0, 1, 2, 3, -1, -2):
            if dim is None:
                _chk_cuda(lambda a, f=fn: f(a), [x])
            else:
                _chk_cuda(lambda a, f=fn, d=dim: f(a, dim=d), [x])
        for dim in (1, -1):
            _chk_cuda(lambda a, f=fn, d=dim: f(a, dim=d, keepdim=True), [x])
    xb = rng.normal(size=(1024, 1024)).astype(np.float32)
    for fn in (T.amax, T.amin):
        _chk_cuda(lambda a, f=fn: f(a), [xb])
        _chk_cuda(lambda a, f=fn: f(a, dim=-1), [xb])
    st = NK.native_status()
    assert "reduce" in st["modules"] and not st["failed"]
    assert any(k.startswith("r233_rowwise_min") for k in st["launched"])
    assert any(k.startswith("r233_axis_extreme_fwd") for k in st["launched"])
    # 与 torch.amax/torch.amin 直接对拍（V100 有 torch）
    torch = pytest.importorskip("torch")
    xo = T.tensor(x.copy(), device="cuda")
    xt = torch.from_numpy(x.copy()).cuda()
    for dim in (None, 1, -1):
        yo = T.amax(xo, dim=dim) if dim is not None else T.amax(xo)
        yt = torch.amax(xt, dim=dim) if dim is not None else torch.amax(xt)
        assert float(np.abs(yo.to_numpy() - yt.cpu().numpy()).max()) < 1e-5
