# -*- coding: utf-8 -*-
"""R165: torch.unique(dim=...) — unique slices along a dim (CPU path; previously NotImplementedError).

sorted=True → lexicographic (matches torch); sorted=False → ORV 用 first-occurrence 顺序（torch 未定义该顺序，仅验集合）。
"""
import numpy as np
import pytest
import torch

import tgai_go.train as T


def _has_cuda():
    try:
        rt = T._cuda()
        return bool(rt is not None and rt.free_device_bytes() is not None)
    except Exception:
        return False


CUDA = pytest.mark.skipif(not _has_cuda(), reason="没有可用 CUDA 设备")


@CUDA
def test_cuda_unique_dim_matches_torch():
    x_np = np.array([[3.0, 1.0], [1.0, 2.0], [3.0, 1.0], [0.0, 5.0]], np.float32)
    x = T.tensor(x_np.copy()).cuda()
    for dim in (0, 1):
        v, inv, cnt = T.unique(x, dim=dim, return_inverse=True, return_counts=True)
        assert v.device == "cuda"
        tv, tinv, tcnt = torch.unique(torch.from_numpy(x_np), dim=dim,
                                      return_inverse=True, return_counts=True)
        np.testing.assert_allclose(v.to_numpy(), tv.numpy())
        np.testing.assert_array_equal(inv.to_numpy(), tinv.numpy())
        np.testing.assert_array_equal(cnt.to_numpy(), tcnt.numpy())


def test_unique_dim0_and_counts_vs_torch():
    x_np = np.array([[3.0, 1.0], [1.0, 2.0], [3.0, 1.0], [0.0, 5.0]], np.float32)
    x = T.tensor(x_np.copy())
    v = T.unique(x, dim=0)
    tv = torch.unique(torch.from_numpy(x_np), dim=0)
    np.testing.assert_allclose(v.to_numpy(), tv.numpy())
    v2, inv, cnt = T.unique(x, dim=0, return_inverse=True, return_counts=True)
    tv2, tinv, tcnt = torch.unique(torch.from_numpy(x_np), dim=0, return_inverse=True, return_counts=True)
    np.testing.assert_allclose(v2.to_numpy(), tv2.numpy())
    np.testing.assert_array_equal(inv.to_numpy(), tinv.numpy())
    np.testing.assert_array_equal(cnt.to_numpy(), tcnt.numpy())


def test_unique_dim1_vs_torch():
    x_np = np.array([[3.0, 1.0], [1.0, 2.0], [3.0, 1.0], [0.0, 5.0]], np.float32)
    x = T.tensor(x_np.copy())
    v = T.unique(x, dim=1)
    tv = torch.unique(torch.from_numpy(x_np), dim=1)
    np.testing.assert_allclose(v.to_numpy(), tv.numpy())
    v2, inv, cnt = T.unique(x, dim=1, return_inverse=True, return_counts=True)
    tv2, tinv, tcnt = torch.unique(torch.from_numpy(x_np), dim=1, return_inverse=True, return_counts=True)
    np.testing.assert_allclose(v2.to_numpy(), tv2.numpy())
    np.testing.assert_array_equal(inv.to_numpy(), tinv.numpy())
    np.testing.assert_array_equal(cnt.to_numpy(), tcnt.numpy())


def test_unique_dim_3d_and_negative_dim_vs_torch():
    base = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    base[:, 2] = base[:, 0]
    x_np = base.copy()
    x = T.tensor(x_np.copy())
    for dim in (1, -2):
        v = T.unique(x, dim=dim)
        tv = torch.unique(torch.from_numpy(x_np), dim=dim)
        np.testing.assert_allclose(v.to_numpy(), tv.numpy())
        v2, inv, cnt = T.unique(x, dim=dim, return_inverse=True, return_counts=True)
        tv2, tinv, tcnt = torch.unique(torch.from_numpy(x_np), dim=dim, return_inverse=True, return_counts=True)
        np.testing.assert_allclose(v2.to_numpy(), tv2.numpy())
        np.testing.assert_array_equal(inv.to_numpy(), tinv.numpy())
        np.testing.assert_array_equal(cnt.to_numpy(), tcnt.numpy())


def test_unique_dim_unsorted_first_occurrence_order():
    x_np = np.array([[3.0, 1.0], [1.0, 2.0], [3.0, 1.0], [0.0, 5.0]], np.float32)
    x = T.tensor(x_np.copy())
    v, inv, cnt = T.unique(x, dim=0, sorted=False, return_inverse=True, return_counts=True)
    np.testing.assert_allclose(v.to_numpy(), np.array([[3.0, 1.0], [1.0, 2.0], [0.0, 5.0]], np.float32))
    np.testing.assert_array_equal(inv.to_numpy(), [0, 1, 0, 2])
    np.testing.assert_array_equal(cnt.to_numpy(), [2, 1, 1])
