# -*- coding: utf-8 -*-
"""R144: CUDA guards for linalg_ops host-numpy ops (+ misc_ops guards; misc all lifted by R148).
linalg guards remain: CUDA input raises NotImplementedError with an actionable message.

Verified on V100: these raised nothing before and returned CPU tensors (device drop).
After the guard they raise NotImplementedError with an actionable message.
CUDA-capable ones (clip, linalg.vector_norm, linalg.norm(dim=...)) must keep working on CUDA.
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


# R148: misc_ops 的 CUDA guard 已全部解除（R145 trace/trapezoid/block_diag、R147 signbit/argwhere、
# R148 lgamma/digamma/erfinv/sinc/i0/histc/cummax/cummin → host numpy + CUDA 壳）。
# 见 tests/test_misc_ops_cuda_r145.py / _r147.py / _r148.py。本文件只留 linalg 的 guard。


@CUDA
def test_cuda_linalg_guards():
    x = T.tensor(np.array([[2.0, 0.5], [0.5, 1.0]], np.float32)).cuda()
    cases = [
        ("det", lambda: T.linalg.det(x)),
        ("inv", lambda: T.linalg.inv(x)),
        ("solve", lambda: T.linalg.solve(x, x)),
        ("cholesky", lambda: T.linalg.cholesky(x)),
        ("qr", lambda: T.linalg.qr(x)),
        ("svd", lambda: T.linalg.svd(x)),
        ("eigvalsh", lambda: T.linalg.eigvalsh(x)),
        ("slogdet", lambda: T.linalg.slogdet(x)),
        ("matrix_rank", lambda: T.linalg.matrix_rank(x)),
    ]
    for nm, fn in cases:
        try:
            fn()
            raise AssertionError("%s: CUDA 输入应抛 NotImplementedError" % nm)
        except NotImplementedError as e:
            assert "CUDA" in str(e) and "linalg" in str(e)


@CUDA
def test_cuda_capable_ops_still_work():
    x = T.tensor(np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)).cuda()
    assert T.clip(x, 0.5, 3.5).device == "cuda"
    assert T.linalg.vector_norm(x, 2, dim=1).device == "cuda"
    assert T.linalg.norm(x, dim=1).device == "cuda"
    assert T.linalg.vector_norm(x, 2).device == "cuda"
    assert T.norm(x).device == "cuda"
