# -*- coding: utf-8 -*-
"""R152: CUDA host-fallback for nonzero / unique / searchsorted (+ bucketize via searchsorted).

- nonzero used to silently return a CPU tensor on CUDA (device drop).
- unique / searchsorted raised NotImplementedError.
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
def test_cuda_nonzero_and_as_tuple():
    torch = pytest.importorskip("torch")
    x_np = np.array([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]], np.float32)
    x = T.tensor(x_np.copy()).cuda()
    nz = T.nonzero(x)
    assert nz.device == "cuda"
    got = nz.to_numpy()
    np.testing.assert_array_equal(got, np.argwhere(x_np != 0))
    np.testing.assert_array_equal(got, torch.nonzero(torch.tensor(x_np).cuda()).cpu().numpy())
    assert got.dtype == np.int64
    tup = T.nonzero(x, as_tuple=True)
    assert len(tup) == 2 and all(t.device == "cuda" for t in tup)
    tt = torch.nonzero(torch.tensor(x_np).cuda(), as_tuple=True)
    for a, b in zip(tup, tt):
        np.testing.assert_array_equal(a.to_numpy(), b.cpu().numpy())


@CUDA
def test_cuda_unique_with_inverse_and_counts():
    x_np = np.array([3.0, 1.0, 2.0, 1.0, 3.0, 0.5], np.float32)
    x = T.tensor(x_np.copy()).cuda()
    u = T.unique(x)
    assert u.device == "cuda"
    np.testing.assert_allclose(u.to_numpy(), np.unique(x_np))
    u2, inv, counts = T.unique(x, return_inverse=True, return_counts=True)
    assert u2.device == "cuda" and inv.device == "cuda" and counts.device == "cuda"
    ref_u, ref_inv, ref_counts = np.unique(x_np, return_inverse=True, return_counts=True)
    np.testing.assert_allclose(u2.to_numpy(), ref_u)
    np.testing.assert_array_equal(inv.to_numpy(), ref_inv)
    np.testing.assert_array_equal(counts.to_numpy(), ref_counts)


@CUDA
def test_cuda_searchsorted_and_bucketize():
    torch = pytest.importorskip("torch")
    seq_np = np.array([0.0, 1.5, 2.5, 5.0], np.float32)
    val_np = np.array([-1.0, 0.0, 1.5, 2.0, 5.0, 6.0], np.float32)
    seq = T.tensor(seq_np.copy()).cuda()
    val = T.tensor(val_np.copy()).cuda()
    out = T.searchsorted(seq, val)
    assert out.device == "cuda"
    np.testing.assert_array_equal(out.to_numpy(), np.searchsorted(seq_np, val_np))
    np.testing.assert_array_equal(out.to_numpy(),
                                  torch.searchsorted(torch.tensor(seq_np), torch.tensor(val_np)).numpy())
    out_r = T.searchsorted(seq, val, right=True)
    np.testing.assert_array_equal(out_r.to_numpy(), np.searchsorted(seq_np, val_np, side="right"))

    # batched ND: sorted_sequence (2,3), values (2,1)
    seq2 = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]], np.float32)
    val2 = np.array([[2.5], [25.0]], np.float32)
    r = T.searchsorted(T.tensor(seq2.copy()).cuda(), T.tensor(val2.copy()).cuda())
    assert r.device == "cuda"
    exp = np.array([[np.searchsorted(seq2[i], val2[i])[0]] for i in range(2)], np.int64)
    np.testing.assert_array_equal(r.to_numpy(), exp)

    # bucketize (was NotImplementedError before — it calls searchsorted)
    b = T.bucketize(val, seq)
    assert b.device == "cuda"
    np.testing.assert_array_equal(b.to_numpy(), np.searchsorted(seq_np, val_np))
