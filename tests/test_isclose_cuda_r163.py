# -*- coding: utf-8 -*-
"""R163: elementwise_math.isclose CUDA host-fallback (+allclose via to_numpy) — vs torch.isclose.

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

A = np.array([[1.0, 2.0, np.nan, np.inf], [-np.inf, 0.0, 1.00001, 5.0]], np.float32)
B = np.array([[1.0 + 1e-6, 2.00001, np.nan, np.inf], [np.inf, 0.0, 1.0, 5.0]], np.float32)


@CUDA
def test_cuda_isclose_and_allclose():
    torch = pytest.importorskip("torch")
    a = T.tensor(A.copy()).cuda()
    b = T.tensor(B.copy()).cuda()
    for eq_nan in (False, True):
        out = T.isclose(a, b, equal_nan=eq_nan)
        assert getattr(out, "device", None) == "cuda"
        ref = torch.isclose(torch.tensor(A, device="cuda"), torch.tensor(B, device="cuda"),
                            equal_nan=eq_nan)
        np.testing.assert_array_equal(out.to_numpy(), ref.cpu().numpy())
    # allclose → Python bool
    assert T.allclose(a, b) == torch.allclose(torch.tensor(A, device="cuda"),
                                               torch.tensor(B, device="cuda"))
    # scalar other / different tolerance
    out2 = T.isclose(a, 1.0, atol=1e-5)
    assert getattr(out2, "device", None) == "cuda"
    ref2 = torch.isclose(torch.tensor(A, device="cuda"), torch.tensor(1.0, device="cuda"), atol=1e-5)
    np.testing.assert_array_equal(out2.to_numpy(), ref2.cpu().numpy())
