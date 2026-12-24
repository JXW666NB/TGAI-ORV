# -*- coding: utf-8 -*-
"""R122: basic torch-style Tensor API — item(), tolist(), len(), iter(), bool(), is_leaf, is_floating_point(), mT."""
import numpy as np
import pytest
import torch

import tgai_go.train as T


def test_item_scalar():
    assert T.tensor(np.array([3.5], np.float32)).item() == 3.5
    assert isinstance(T.tensor(np.array([3.5], np.float32)).item(), float)
    assert T.tensor(np.array(2.0, np.float32)).item() == 2.0
    assert T.tensor(np.array([2.0, 3.0], np.float32)).sum().item() == 5.0
    # int / bool dtype
    assert T.tensor(np.array([7], np.int64), dtype="int64").item() == 7
    assert isinstance(T.tensor(np.array([7], np.int64), dtype="int64").item(), int)
    assert T.tensor(np.array([1], np.int32), dtype="int32").item() == 1
    assert T.tensor(np.array([1], np.int32), dtype="int32").item() is True or T.tensor(np.array([1], np.int32), dtype="int32").item() == 1
    with pytest.raises(RuntimeError):
        T.tensor(np.array([[1.0, 2.0]], np.float32)).item()
    with pytest.raises(RuntimeError):
        T.tensor(np.array([], np.float32)).item()


def test_tolist():
    x = T.tensor(np.array([[1.0, 2.0], [3.0, 4.0]], np.float32))
    assert x.tolist() == [[1.0, 2.0], [3.0, 4.0]] == torch.tensor([[1.0, 2.0], [3.0, 4.0]]).tolist()
    assert T.tensor(np.array(2.5, np.float32)).tolist() == 2.5
    assert T.tensor(np.array([1, 0], np.int64), dtype="int64").tolist() == [1, 0]


def test_len_and_iter():
    x = T.tensor(np.arange(6, dtype=np.float32).reshape(2, 3))
    assert len(x) == 2 == len(torch.tensor([[0., 1., 2.], [3., 4., 5.]]))
    rows = [r.tolist() for r in x]
    assert rows == [[0., 1., 2.], [3., 4., 5.]]
    assert len(rows) == 2 and rows[0] == [0.0, 1.0, 2.0]
    with pytest.raises(TypeError):
        len(T.tensor(np.array(1.0, np.float32)))
    with pytest.raises(TypeError):
        list(T.tensor(np.array(1.0, np.float32)))
    # iterating a requires_grad tensor rows keeps connected
    y = T.tensor(np.array([[1.0, 2.0], [3.0, 4.0]], np.float32), requires_grad=True)
    ss = sum(r.sum() for r in y)
    ss.backward()
    assert np.allclose(np.asarray(y.grad), np.ones((2, 2)))


def test_bool_semantics():
    assert bool(T.tensor(np.array([0.0], np.float32))) is False
    assert bool(T.tensor(np.array([2.0], np.float32))) is True
    with pytest.raises(RuntimeError):
        bool(T.tensor(np.array([1.0, 2.0], np.float32)))

def test_bool_1elem_any_ndim_allowed():
    assert bool(T.tensor(np.array([[1.0]], np.float32))) is True
    assert bool(torch.tensor([[1.0]])) is True


def test_is_leaf_and_is_floating_point():
    x = T.tensor(np.array([1.0, 2.0], np.float32), requires_grad=True)
    assert x.is_leaf is True
    y = (x * 2.0).sum()
    assert y.is_leaf is False
    assert x.is_floating_point() is True
    assert T.tensor(np.array([1, 2], np.int64), dtype="int64").is_floating_point() is False
    assert T.tensor(np.array([1, 0]), dtype="bool").is_floating_point() is False
    # torch parity for is_leaf
    tx = torch.tensor([1.0, 2.0], requires_grad=True)
    ty = (tx * 2.0).sum()
    assert tx.is_leaf is True and ty.is_leaf is False


def test_mT_batch_transpose_and_grad():
    x_np = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    x = T.tensor(x_np.copy(), requires_grad=True)
    y = x.mT
    assert tuple(y.shape) == (2, 4, 3) == tuple(torch.tensor(x_np).mT.shape)
    np.testing.assert_array_equal(y.to_numpy(), np.swapaxes(x_np, -1, -2))
    g = np.random.default_rng(0).normal(size=(2, 4, 3)).astype(np.float32)
    y.backward(g)
    np.testing.assert_allclose(np.asarray(x.grad), np.swapaxes(g, -1, -2), rtol=1e-6)
    # 2-D
    m = T.tensor(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], np.float32))
    np.testing.assert_array_equal(m.mT.to_numpy(), m.T.to_numpy())
    # <2-D raises
    with pytest.raises(RuntimeError):
        _ = T.tensor(np.array([1.0, 2.0], np.float32)).mT
    with pytest.raises(RuntimeError):
        _ = T.tensor(np.array(1.0, np.float32)).mT
