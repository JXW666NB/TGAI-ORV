# -*- coding: utf-8 -*-
"""R147: CUDA paths for misc_ops signbit / argwhere (numpy value + CUDA bool/int64 tensor shells).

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
def test_cuda_signbit_including_negative_zero():
    torch = pytest.importorskip("torch")
    x_np = np.array([-1.0, -0.0, 0.0, 2.0, -3.5], np.float32)
    x = T.tensor(x_np.copy()).cuda()
    b = T.signbit(x)
    assert b.device == "cuda"
    out = b.to_numpy()
    np.testing.assert_array_equal(out, np.signbit(x_np))
    assert bool(out[1]) is True and bool(out[2]) is False      # -0.0 → True, +0.0 → False
    np.testing.assert_array_equal(out, torch.signbit(torch.tensor(x_np)).numpy())


@CUDA
def test_cuda_argwhere_values_and_dtype():
    torch = pytest.importorskip("torch")
    x_np = np.array([[0.0, 1.0, 0.0], [2.0, 0.0, 3.0]], np.float32)
    x = T.tensor(x_np.copy()).cuda()
    idx = T.argwhere(x)
    assert idx.device == "cuda"
    got = idx.to_numpy()
    exp = np.argwhere(x_np != 0)
    np.testing.assert_array_equal(got, exp)
    np.testing.assert_array_equal(got, torch.argwhere(torch.tensor(x_np).cuda()).cpu().numpy())
    assert got.dtype == np.int64 or str(got.dtype) == "int64"
    # empty result
    z = T.tensor(np.zeros((2, 3), np.float32)).cuda()
    e = T.argwhere(z)
    assert e.device == "cuda" and tuple(e.shape) == (0, 2)
