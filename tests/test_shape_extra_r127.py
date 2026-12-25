# -*- coding: utf-8 -*-
"""R127: shape/index extras vs torch — swapaxes, broadcast_to, broadcast_tensors, expand_as, view_as,
unflatten, select, tensor_split, hsplit, vsplit."""
import numpy as np
import pytest
import torch

import tgai_go.train as T


def _c(n):
    return T.tensor(np.arange(n, dtype=np.float32))


def test_swapaxes_and_broadcast_to():
    a_np = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    a = T.tensor(a_np.copy()); ta = torch.tensor(a_np)
    np.testing.assert_array_equal(T.swapaxes(a, 0, 2).to_numpy(), ta.swapaxes(0, 2).numpy())
    np.testing.assert_array_equal(a.swapaxes(1, 2).to_numpy(), ta.swapaxes(1, 2).numpy())
    x_np = np.arange(6, dtype=np.float32).reshape(2, 1, 3)
    x = T.tensor(x_np.copy()); tx = torch.tensor(x_np)
    b = T.broadcast_to(x, (2, 4, 3))
    assert tuple(b.shape) == tuple(torch.broadcast_to(tx, (2, 4, 3)).shape) == (2, 4, 3)
    np.testing.assert_array_equal(b.to_numpy(), torch.broadcast_to(tx, (2, 4, 3)).numpy())
    # leading dims added
    v = T.tensor(np.array([1.0, 2.0, 3.0], np.float32))
    np.testing.assert_array_equal(T.broadcast_to(v, (4, 3)).to_numpy(),
                                  torch.broadcast_to(torch.tensor([1.0, 2.0, 3.0]), (4, 3)).numpy())
    with pytest.raises(RuntimeError):
        T.broadcast_to(T.tensor(np.arange(6, dtype=np.float32).reshape(2, 3)), (2, 4, 3))


def test_broadcast_tensors_expand_as_view_as():
    a = T.tensor(np.zeros((2, 1, 3), np.float32)); b = T.tensor(np.zeros((1, 4, 1), np.float32))
    r = T.broadcast_tensors(a, b)
    assert [tuple(t.shape) for t in r] == [(2, 4, 3), (2, 4, 3)]
    np.testing.assert_array_equal(r[0].to_numpy(), np.zeros((2, 4, 3), np.float32))
    x = T.tensor(np.arange(6, dtype=np.float32).reshape(1, 2, 3))
    y = T.expand_as(x, T.tensor(np.zeros((4, 2, 3), np.float32)))
    assert tuple(y.shape) == (4, 2, 3)
    np.testing.assert_array_equal(y.to_numpy()[0], np.arange(6, dtype=np.float32).reshape(2, 3))
    v = T.tensor(np.arange(6, dtype=np.float32).reshape(2, 3))
    np.testing.assert_array_equal(v.view_as(T.tensor(np.zeros((3, 2), np.float32))).to_numpy(),
                                  np.arange(6, dtype=np.float32).reshape(3, 2))


def test_unflatten():
    b_np = np.arange(12, dtype=np.float32).reshape(2, 6)
    b = T.tensor(b_np.copy()); tb = torch.tensor(b_np)
    for dim, sizes in ((1, (2, 3)), (-1, (2, -1)), (0, (1, 2))):
        o = T.unflatten(b, dim, sizes); t = tb.unflatten(dim, sizes)
        assert tuple(o.shape) == tuple(t.shape)
        np.testing.assert_array_equal(o.to_numpy(), t.numpy())
    with pytest.raises(RuntimeError):
        T.unflatten(b, 1, (4, 4))
    # torch allows a single -1 anywhere → (2,3,-1) → (2,2,3,1)
    o = T.unflatten(b, 1, (2, 3, -1))
    assert tuple(o.shape) == tuple(tb.unflatten(1, (2, 3, -1)).shape) == (2, 2, 3, 1)
    with pytest.raises(RuntimeError):
        T.unflatten(b, 1, (2, -1, -1))      # more than one -1


def test_select():
    a_np = np.arange(6, dtype=np.float32).reshape(2, 3)
    a = T.tensor(a_np.copy()); ta = torch.tensor(a_np)
    for dim, idx in ((0, 1), (1, 2), (1, -1), (0, -2)):
        o = T.select(a, dim, idx); t = ta.select(dim, idx)
        np.testing.assert_array_equal(o.to_numpy(), t.numpy())
        assert tuple(o.shape) == tuple(t.shape)
    with pytest.raises(IndexError):
        T.select(a, 1, 5)
    # autograd: selected row's grad = ones
    w = T.tensor(a_np.copy(), requires_grad=True)
    T.select(w, 0, 1).sum().backward()
    np.testing.assert_array_equal(np.asarray(w.grad), [[0, 0, 0], [1, 1, 1]])


def test_tensor_split_hsplit_vsplit():
    b_np = np.arange(12, dtype=np.float32).reshape(2, 6)
    b = T.tensor(b_np.copy()); tb = torch.tensor(b_np)
    for sec in (4, 3, [2, 4], [0, 3, 6]):
        o = T.tensor_split(b, sec, dim=1); t = tb.tensor_split(sec, dim=1)
        assert [tuple(p.shape) for p in o] == [tuple(p.shape) for p in t], sec
        for p, q in zip(o, t):
            np.testing.assert_array_equal(p.to_numpy(), q.numpy())
    c_np = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    c = T.tensor(c_np.copy()); tc = torch.tensor(c_np)
    o = T.hsplit(c, 3); t = tc.hsplit(3)
    assert [tuple(p.shape) for p in o] == [tuple(p.shape) for p in t] == [(2, 1, 4)] * 3
    for p, q in zip(o, t):
        np.testing.assert_array_equal(p.to_numpy(), q.numpy())
    o2 = T.vsplit(c, 2); t2 = tc.vsplit(2)
    assert [tuple(p.shape) for p in o2] == [tuple(p.shape) for p in t2]
    with pytest.raises(RuntimeError):
        T.vsplit(T.tensor(np.arange(3, dtype=np.float32)), 1)


def test_exports_on_T_and_tensor():
    x = T.tensor(np.arange(6, dtype=np.float32).reshape(2, 3))
    for nm in ("swapaxes", "broadcast_to", "broadcast_tensors", "expand_as", "view_as",
               "unflatten", "select", "tensor_split", "hsplit", "vsplit"):
        assert callable(getattr(T, nm)), "T." + nm
        assert callable(getattr(T.functional, nm)), "functional." + nm
        if nm != "broadcast_tensors":
            assert callable(getattr(x, nm)), "Tensor." + nm
    # Tensor.swapaxes is the R123 method (still works)
    np.testing.assert_array_equal(x.swapaxes(0, 1).to_numpy(), x.T.to_numpy())
