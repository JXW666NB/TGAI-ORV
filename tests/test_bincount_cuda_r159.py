# -*- coding: utf-8 -*-
"""R159: CUDA host-fallback for numeric_ops.bincount (int64 CUDA input; weighted → grad to weights).

int64 CUDA tensors are built via Tensor._from_gpu(..., dtype=_wrap_dtype(int64)) because .cuda() is float32 leaf move.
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


def _int64_cuda(a):
    rt = T._cuda()
    return T.Tensor._from_gpu(rt.h2d(np.ascontiguousarray(np.asarray(a, np.float32))),
                              dtype=T._wrap_dtype(np.dtype("int64")))


@CUDA
def test_cuda_bincount_unweighted():
    torch = pytest.importorskip("torch")
    iv = np.array([0, 1, 1, 3, 1], np.int64)
    t = _int64_cuda(iv)
    out = T.bincount(t)
    assert out.device == "cuda"
    ref = torch.bincount(torch.from_numpy(iv))
    np.testing.assert_array_equal(out.to_numpy(), ref.numpy())
    assert out.to_numpy().dtype == np.int64
    # minlength
    out2 = T.bincount(t, minlength=6)
    ref2 = torch.bincount(torch.from_numpy(iv), minlength=6)
    np.testing.assert_array_equal(out2.to_numpy(), ref2.numpy())
    # empty input
    e = _int64_cuda(np.zeros(0, np.int64))
    out3 = T.bincount(e, minlength=3)
    np.testing.assert_array_equal(out3.to_numpy(), np.zeros(3, np.int64))


@CUDA
def test_cuda_bincount_weighted_and_grad():
    torch = pytest.importorskip("torch")
    iv = np.array([0, 1, 1, 3, 1], np.int64)
    w_np = np.array([0.5, 1.0, -2.0, 3.0, 4.0], np.float32)
    t = _int64_cuda(iv)
    w = T.tensor(w_np.copy(), requires_grad=True).cuda()
    out = T.bincount(t, weights=w)
    assert out.device == "cuda"
    tw = torch.tensor(w_np, requires_grad=True, device="cuda")
    tout = torch.bincount(torch.from_numpy(iv).cuda(), weights=tw)
    np.testing.assert_allclose(out.to_numpy(), tout.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    g = np.array([1.0, -0.5, 2.0, 0.25], np.float32)
    (out * T.tensor(g).cuda()).sum().backward()
    # torch.bincount 没有权重的 autograd（derivative for aten::bincount is not implemented）
    # → 用解析式 dL/dw_i = g[input_i] 校验
    np.testing.assert_allclose(w.grad.to_numpy(), g[iv].astype(np.float32), rtol=1e-5, atol=1e-6)
    # minlength with weights
    out2 = T.bincount(t, weights=w, minlength=6)
    ref2 = torch.bincount(torch.from_numpy(iv).cuda(), weights=tw, minlength=6)
    np.testing.assert_allclose(out2.to_numpy(), ref2.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
