# -*- coding: utf-8 -*-
"""R133: CUDA scalar arithmetic — x+1 / x-1 / 1-x / maximum(scalar) / cosine_similarity on CUDA.

Found on V100 (torch 2.6.0+cu124) by a CUDA smoke of the R125–R131 ops:
`cuda_tensor + 1` → RuntimeError(add 不能混用 CPU 和 CUDA 张量) because `_add_cuda` did `_as_tensor(1)` → CPU.
`__sub__`/`__rsub__` same; `maximum/minimum` (built from +,-,abs) and `cosine_similarity` (denom.maximum(eps))
therefore failed on CUDA too.  CPU paths unchanged.  These tests skip when no CUDA device is present.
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

A = np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)


@CUDA
def test_cuda_scalar_add_sub_matches_torch():
    torch = pytest.importorskip("torch")
    x = T.tensor(A.copy()).cuda()
    tx = torch.tensor(A)
    pairs = [(x + 1, tx + 1), (x - 1, tx - 1), (1 - x, 1 - tx), (2.5 + x, 2.5 + tx),
             (x + 1.5, tx + 1.5), (x - 2.5, tx - 2.5), (x + 0.0, tx + 0.0)]
    for got, exp in pairs:
        assert got.device == "cuda", "结果掉回 CPU"
        np.testing.assert_allclose(got.to_numpy(), exp.numpy(), rtol=1e-6, atol=1e-6)
    # in-place style via += is not asserted (not changed by R133)


@CUDA
def test_cuda_maximum_minimum_scalar_and_cosine():
    torch = pytest.importorskip("torch")
    x = T.tensor(A.copy()).cuda()
    tx = torch.tensor(A)
    m = x.maximum(2.0)
    assert m.device == "cuda"
    np.testing.assert_allclose(m.to_numpy(), tx.maximum(torch.tensor(2.0)).numpy())
    m2 = x.minimum(2.5)
    assert m2.device == "cuda"
    np.testing.assert_allclose(m2.to_numpy(), tx.minimum(torch.tensor(2.5)).numpy())
    # cosine_similarity on CUDA == torch.nn.functional.cosine_similarity
    c = T.cosine_similarity(x, x, dim=-1)
    assert c.device == "cuda"
    tc = torch.nn.functional.cosine_similarity(tx, tx, dim=-1)
    np.testing.assert_allclose(c.to_numpy(), tc.numpy(), rtol=1e-6, atol=1e-6)
    # non-trivial pair (same rows but scaled)
    b = np.array([[1.0, 2.0], [-3.0, 0.5]], np.float32)
    xb = T.tensor(b.copy()).cuda()
    c2 = T.cosine_similarity(x, xb, dim=-1)
    tc2 = torch.nn.functional.cosine_similarity(tx, torch.tensor(b), dim=-1)
    np.testing.assert_allclose(c2.to_numpy(), tc2.numpy(), rtol=1e-5, atol=1e-6)
