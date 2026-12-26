# -*- coding: utf-8 -*-
"""R162: CUDA host-fallback for stats_ops.nanmedian(dim=None) — value + grad vs torch.nanmedian.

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

NAN = np.nan


@CUDA
def test_cuda_nanmedian_values_and_grad():
    torch = pytest.importorskip("torch")
    cases = [
        np.array([3.0, 1.0, NAN, 0.5, 4.0, -1.0], np.float32),   # 5 valid (odd)
        np.array([1.0, 2.0, NAN, 5.0, 9.0, 0.0], np.float32),
        np.array([2.0, 4.0], np.float32),                          # even count → lower median
        np.array([[3.0, 1.0, NAN], [0.5, 4.0, -1.0]], np.float32),
        np.array([[NAN, 2.0, 5.0], [1.0, NAN, 8.0]], np.float32),
    ]
    for i, arr in enumerate(cases):
        x = T.tensor(arr.copy(), requires_grad=True).cuda()
        y = T.nanmedian(x)
        assert y.device == "cuda"
        tx = torch.tensor(arr, requires_grad=True, device="cuda")
        ty = torch.nanmedian(tx)
        np.testing.assert_allclose(float(y.to_numpy()), float(ty.detach().cpu()), rtol=1e-6, err_msg=str(i))
        if np.isnan(float(ty.detach().cpu())):
            continue
        y.backward()
        ty.backward()
        np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-6, atol=1e-7, err_msg=str(i))
