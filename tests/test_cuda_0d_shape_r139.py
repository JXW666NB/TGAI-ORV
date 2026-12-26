# -*- coding: utf-8 -*-
"""R139: 0-d CUDA tensor shape — np.ascontiguousarray promoted 0-d to (1,) in h2d / Tensor cuda init.

Before fix: T.tensor(np.asarray(2.0)).cuda().shape == (1,) ; CE on CUDA returned shape (1,).
After fix: shape () / scalar.
Skip when no CUDA device.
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


@CUDA
def test_cuda_0d_tensor_shape_stays_scalar():
    s = T.tensor(np.asarray(2.0, np.float32))
    assert tuple(s.shape) == () and s.ndim == 0
    c = s.cuda()
    assert tuple(c.shape) == () and c.ndim == 0
    assert float(c.to_numpy()) == 2.0
    d = T.Tensor(np.asarray(2.0, np.float32), device="cuda")
    assert tuple(d.shape) == ()
    # 0-d 与标量运算后仍是 0-d
    e = c * 3.0
    assert tuple(e.shape) == () and float(e.to_numpy()) == 6.0


@CUDA
def test_cuda_cross_entropy_returns_scalar_and_0d_reductions():
    lg = T.tensor(np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]], np.float32)).cuda()
    y = T.tensor(np.array([2, 0], np.int64), dtype="int64")
    o = T.nn.functional.cross_entropy(lg, y)
    assert tuple(o.shape) == (), "CUDA cross_entropy 应返回 0-d 标量，实际 %r" % (tuple(o.shape),)
    np.testing.assert_allclose(float(o.to_numpy()), 0.40760612, rtol=1e-5)
    x = T.tensor(np.ones((2, 3), np.float32)).cuda()
    assert tuple(x.sum().shape) == ()
    assert tuple(x.mean().shape) == ()
    assert float(x.sum().to_numpy()) == 6.0
