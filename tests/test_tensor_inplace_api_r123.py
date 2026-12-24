# -*- coding: utf-8 -*-
"""R123: torch-style Tensor clone/requires_grad_/zero_/fill_/copy_/swapaxes/swapdims/split/chunk
+ grad-mode API T.is_grad_enabled() / T.enable_grad / T.set_grad_enabled."""
import numpy as np
import pytest
import torch

import tgai_go.train as T


def test_clone_is_independent_and_grad_connected():
    x_np = np.array([1.0, 2.0, 3.0], np.float32)
    x = T.tensor(x_np.copy(), requires_grad=True)
    c = x.clone()
    assert c.requires_grad is True and c is not x
    np.testing.assert_array_equal(c.to_numpy(), x_np)
    c.fill_(9.0)
    np.testing.assert_array_equal(x.to_numpy(), x_np)        # original untouched
    # backward through clone
    x2 = T.tensor(x_np.copy(), requires_grad=True)
    y = (x2.clone() * 2.0).sum()
    y.backward()
    np.testing.assert_allclose(np.asarray(x2.grad), np.full(3, 2.0))
    # non-grad clone requires_grad False
    assert T.tensor(x_np.copy()).clone().requires_grad is False


def test_requires_grad_inplace():
    x = T.tensor(np.array([1.0, 2.0], np.float32))
    assert x.requires_grad is False
    r = x.requires_grad_()
    assert r is x and x.requires_grad is True
    x.requires_grad_(False)
    assert x.requires_grad is False
    # int tensors cannot require grad
    i = T.tensor(np.array([1, 2], np.int64), dtype="int64")
    with pytest.raises(RuntimeError):
        i.requires_grad_()


def test_inplace_zero_fill_copy():
    x = T.tensor(np.array([[1.0, 2.0], [3.0, 4.0]], np.float32))
    assert x.zero_() is x
    np.testing.assert_array_equal(x.to_numpy(), np.zeros((2, 2), np.float32))
    assert x.fill_(5.5) is x
    np.testing.assert_array_equal(x.to_numpy(), np.full((2, 2), 5.5, np.float32))
    src = T.tensor(np.array([[7.0, 8.0], [9.0, 10.0]], np.float32))
    assert x.copy_(src) is x
    np.testing.assert_array_equal(x.to_numpy(), src.to_numpy())
    # shape mismatch in copy_
    with pytest.raises(RuntimeError):
        x.copy_(T.tensor(np.array([1.0, 2.0], np.float32)))
    # torch parity of zero_/fill_/copy
    tx = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    tx.zero_(); np.testing.assert_array_equal(x.to_numpy() * 0, tx.numpy())
    tx.fill_(5.5); np.testing.assert_array_equal(T.tensor(np.zeros((2, 2), np.float32)).fill_(5.5).to_numpy(), tx.numpy())


def test_swapaxes_and_swapdims():
    x = T.tensor(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
    y = x.swapaxes(0, 2)
    assert tuple(y.shape) == (4, 3, 2) == tuple(torch.tensor(np.arange(24.0).reshape(2, 3, 4)).swapaxes(0, 2).shape)
    np.testing.assert_array_equal(y.to_numpy(), np.swapaxes(np.arange(24, dtype=np.float32).reshape(2, 3, 4), 0, 2))
    np.testing.assert_array_equal(x.swapdims(1, 2).to_numpy(), np.swapaxes(np.arange(24, dtype=np.float32).reshape(2, 3, 4), 1, 2))


def test_tensor_split_and_chunk():
    x_np = np.arange(12, dtype=np.float32).reshape(4, 3)
    x = T.tensor(x_np.copy())
    ss = x.split(2)
    assert [tuple(s.shape) for s in ss] == [(2, 3), (2, 3)]
    ts = torch.tensor(x_np).split(2)
    for a, b in zip(ss, ts):
        np.testing.assert_array_equal(a.to_numpy(), b.numpy())
    cc = x.chunk(3)
    assert [tuple(c.shape) for c in cc] == [(2, 3), (2, 3)] == [tuple(c.shape) for c in torch.tensor(x_np).chunk(3)]
    # along dim=1
    c1 = x.split(1, dim=1)
    assert [tuple(c.shape) for c in c1] == [(4, 1), (4, 1), (4, 1)]


def test_grad_mode_api():
    assert T.is_grad_enabled() is True == torch.is_grad_enabled()
    with T.no_grad():
        assert T.is_grad_enabled() is False
    assert T.is_grad_enabled() is True
    with T.no_grad():
        with T.enable_grad():
            assert T.is_grad_enabled() is True
        assert T.is_grad_enabled() is False
    with T.set_grad_enabled(False):
        assert T.is_grad_enabled() is False
    assert T.is_grad_enabled() is True
    with T.set_grad_enabled(True):
        assert T.is_grad_enabled() is True
    # nesting restores properly
    with T.set_grad_enabled(False):
        with T.set_grad_enabled(True):
            assert T.is_grad_enabled() is True
        assert T.is_grad_enabled() is False
    assert T.is_grad_enabled() is True
    # torch parity of the context APIs
    with torch.set_grad_enabled(False):
        assert torch.is_grad_enabled() is False


def test_inplace_cuda_guard_message():
    """CUDA 张量（data is None）上的就地写应明确 NotImplementedError（本机无 GPU 时跳过构造）。"""
    try:
        rt = T._cuda()
        if rt is None or rt.free_device_bytes() is None:
            pytest.skip("没有可用 CUDA 设备")
    except Exception:
        pytest.skip("没有可用 CUDA 设备")
    x = T.tensor(np.array([1.0, 2.0], np.float32)).cuda()
    with pytest.raises(NotImplementedError):
        x.fill_(1.0)
