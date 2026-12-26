# -*- coding: utf-8 -*-
"""R166: searchsorted(out_int32=True) — int32 output (was NotImplementedError); CPU + CUDA host-fallback."""
import numpy as np
import pytest
import torch

import tgai_go.train as T

SEQ = np.array([0.0, 1.5, 2.5, 5.0], np.float32)
VAL = np.array([-1.0, 0.0, 1.5, 2.0, 5.0, 6.0], np.float32)


def _has_cuda():
    try:
        rt = T._cuda()
        return bool(rt is not None and rt.free_device_bytes() is not None)
    except Exception:
        return False


CUDA = pytest.mark.skipif(not _has_cuda(), reason="没有可用 CUDA 设备")


def test_searchsorted_out_int32_cpu():
    s = T.tensor(SEQ.copy())
    v = T.tensor(VAL.copy())
    out = T.searchsorted(s, v, out_int32=True)
    assert out.to_numpy().dtype == np.int32
    ref = torch.searchsorted(torch.from_numpy(SEQ), torch.from_numpy(VAL), out_int32=True)
    assert ref.dtype == torch.int32
    np.testing.assert_array_equal(out.to_numpy(), ref.numpy())
    out_r = T.searchsorted(s, v, right=True, out_int32=True)
    ref_r = torch.searchsorted(torch.from_numpy(SEQ), torch.from_numpy(VAL), right=True, out_int32=True)
    np.testing.assert_array_equal(out_r.to_numpy(), ref_r.numpy())
    # default still int64
    d = T.searchsorted(s, v)
    assert d.to_numpy().dtype == np.int64
    # ND batched
    seq2 = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]], np.float32)
    val2 = np.array([[2.0, 5.0], [15.0, 30.0]], np.float32)
    o2 = T.searchsorted(T.tensor(seq2.copy()), T.tensor(val2.copy()), out_int32=True)
    r2 = torch.searchsorted(torch.from_numpy(seq2), torch.from_numpy(val2), out_int32=True)
    assert o2.to_numpy().dtype == np.int32
    np.testing.assert_array_equal(o2.to_numpy(), r2.numpy())


@CUDA
def test_searchsorted_out_int32_cuda():
    s = T.tensor(SEQ.copy()).cuda()
    v = T.tensor(VAL.copy()).cuda()
    out = T.searchsorted(s, v, out_int32=True)
    assert out.device == "cuda"
    assert out.to_numpy().dtype == np.int32
    ref = torch.searchsorted(torch.from_numpy(SEQ).cuda(), torch.from_numpy(VAL).cuda(), out_int32=True)
    np.testing.assert_array_equal(out.to_numpy(), ref.cpu().numpy())
    o2 = T.searchsorted(s, v, right=True, out_int32=True)
    np.testing.assert_array_equal(o2.to_numpy(),
                                  torch.searchsorted(torch.from_numpy(SEQ).cuda(),
                                                     torch.from_numpy(VAL).cuda(),
                                                     right=True, out_int32=True).cpu().numpy())
