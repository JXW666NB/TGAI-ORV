# -*- coding: utf-8 -*-
"""R229 CUDA parity for vision/video ops (pool1d/2d/3d, adaptive_avg_pool1d/3d,
instance_norm, conv_transpose1d) — ORV CUDA vs ORV CPU (CPU is torch-2.13 verified).

Skips cleanly when no CUDA device is present.  V100: run with CUDA_LAUNCH_BLOCKING=1.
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
    """fn(*tensors)->Tensor；比较 CPU 与 CUDA 前向/梯度。"""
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
def test_cuda_pooling_1d_2d_3d():
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=(2, 3, 17)).astype(np.float32)
    _chk_cuda(lambda a: T.max_pool1d(a, 3, stride=2, padding=1), [x1])
    _chk_cuda(lambda a: T.avg_pool1d(a, 3, stride=2, padding=1, ceil_mode=True), [x1])
    x2 = rng.normal(size=(2, 3, 8, 9)).astype(np.float32)
    _chk_cuda(lambda a: T.max_pool2d(a, 3, stride=2, padding=1), [x2])
    _chk_cuda(lambda a: T.avg_pool2d(a, 3, stride=2, padding=1, count_include_pad=False), [x2])
    x3 = rng.normal(size=(2, 3, 5, 6, 7)).astype(np.float32)
    _chk_cuda(lambda a: T.max_pool3d(a, (2, 3, 2), stride=(1, 2, 2), padding=(1, 1, 0)), [x3])
    _chk_cuda(lambda a: T.avg_pool3d(a, 3, stride=2, padding=1, ceil_mode=True), [x3])
    _chk_cuda(lambda a: T.avg_pool3d(a, 3, stride=2, padding=1, count_include_pad=False), [x3])
    # nn 模块 CUDA
    m = T.nn.MaxPool3d(2, stride=2)
    # 把模块参数（无）不涉及；直接跑 CUDA 输入
    y = m(T.tensor(x3.copy(), device="cuda"))
    assert getattr(y, "device", "cpu") == "cuda"


@CUDA
def test_cuda_adaptive_avg_pool():
    rng = np.random.default_rng(1)
    x1 = rng.normal(size=(2, 3, 17)).astype(np.float32)
    _chk_cuda(lambda a: T.adaptive_avg_pool1d(a, 5), [x1])
    x3 = rng.normal(size=(2, 3, 5, 6, 7)).astype(np.float32)
    _chk_cuda(lambda a: T.adaptive_avg_pool3d(a, (2, 3, 4)), [x3])
    _chk_cuda(lambda a: T.adaptive_avg_pool3d(a, (1, 1, 1)), [x3], seed=8)


@CUDA
def test_cuda_instance_norm_and_conv_transpose1d():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(2, 4, 5, 6)).astype(np.float32)
    w = rng.uniform(0.5, 1.5, size=(4,)).astype(np.float32)
    b = rng.normal(size=(4,)).astype(np.float32)
    _chk_cuda(lambda a, ww, bb: T.instance_norm(a, weight=ww, bias=bb, eps=1e-5),
              [x, w, b])
    # InstanceNorm2d 模块搬到 CUDA：先跑 CPU 参考，再用同一权重跑 CUDA
    m = T.nn.InstanceNorm2d(4, affine=True, eps=1e-4)
    m2 = T.nn.InstanceNorm2d(4, affine=True, eps=1e-4)
    m2.load_state_dict(m.state_dict())
    # 把 m2 的参数搬到 CUDA（用 R227 move_module）
    from tgai_go.train.multimodal_train import move_module
    move_module(m2, "cuda")
    yc = m(T.tensor(x.copy()))
    yg = m2(T.tensor(x.copy(), device="cuda"))
    assert getattr(yg, "device", "cpu") == "cuda"
    assert _rel(yg, yc) < 2e-5

    x1 = rng.normal(size=(2, 3, 7)).astype(np.float32)
    wt = rng.normal(size=(3, 4, 3)).astype(np.float32)
    bt = rng.normal(size=(4,)).astype(np.float32)
    _chk_cuda(lambda a, ww, bb: T.conv_transpose1d(a, ww, bb, stride=2, padding=1,
                                                   output_padding=1),
              [x1, wt, bt])
    bt9 = rng.normal(size=(9,)).astype(np.float32)   # groups=3 × Cout/g=3 → Cout=9
    _chk_cuda(lambda a, ww, bb: T.conv_transpose1d(a, ww, bb, groups=3, dilation=2),
              [x1, rng.normal(size=(3, 3, 3)).astype(np.float32), bt9], seed=9)
