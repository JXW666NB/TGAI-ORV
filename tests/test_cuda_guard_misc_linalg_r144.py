# -*- coding: utf-8 -*-
"""R144: CUDA guards for misc_ops / linalg_ops host-numpy ops (no more silent CPU tensors on CUDA input).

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


@CUDA
def test_cuda_misc_ops_guards():
    x = T.tensor(np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)).cuda()
    cases = [
        ("trace", lambda: T.trace(x)),
        ("signbit", lambda: T.signbit(x)),
        ("block_diag", lambda: T.block_diag(x)),
        ("trapezoid", lambda: T.trapezoid(x)),
        ("lgamma", lambda: T.lgamma(x)),
        ("digamma", lambda: T.digamma(x)),
        ("erfinv", lambda: T.erfinv(x * 0.2)),
        ("sinc", lambda: T.sinc(x)),
        ("i0", lambda: T.i0(x)),
        ("histc", lambda: T.histc(x)),
        ("cummax", lambda: T.cummax(x, dim=1)),
        ("cummin", lambda: T.cummin(x, dim=1)),
        ("argwhere", lambda: T.argwhere(x)),
    ]
    for nm, fn in cases:
        try:
            fn()
            raise AssertionError("%s: CUDA 输入应抛 NotImplementedError" % nm)
        except NotImplementedError as e:
            assert "CUDA" in str(e) and ("misc_ops" in str(e))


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
