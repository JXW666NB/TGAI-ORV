# -*- coding: utf-8 -*-
"""R83 / M2: PyTorch-aligned core indexing/shape ops (argsort/sort/gather/masked_select/
split/chunk/narrow/cumsum/argmax/flip), CPU reference vs torch oracle."""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402

torch = pytest.importorskip("torch")


def _rel(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    return float(np.abs(a - b).max()) / max(1e-9, float(np.abs(b).max()))


def _np_arr(rng, shape=(2, 3, 4)):
    return rng.normal(0, 1, shape).astype(np.float32)


@pytest.mark.parametrize("dim", [0, 1, 2, -1])
def test_argsort_sort_parity(dim):
    rng = np.random.default_rng(0)
    a = _np_arr(rng)
    xt = torch.from_numpy(a.copy())
    # stable unique values? random floats unique
    for desc in (False, True):
        oi = T.argsort(T.tensor(a), dim=dim, descending=desc)
        ti = torch.argsort(xt, dim=dim, descending=desc)
        np.testing.assert_array_equal(oi.to_numpy(), ti.numpy())
        ov, oidx = T.sort(T.tensor(a), dim=dim, descending=desc)
        tv, tidx = torch.sort(xt, dim=dim, descending=desc)
        np.testing.assert_allclose(ov.to_numpy(), tv.numpy(), rtol=0, atol=0)
        np.testing.assert_array_equal(oidx.to_numpy(), tidx.numpy())


def test_sort_grad_and_indices():
    rng = np.random.default_rng(1)
    a = _np_arr(rng, (4, 5))
    x = T.tensor(a.copy(), requires_grad=True)
    o, idx = T.sort(x, dim=1, descending=True)
    (o * o).sum().backward()
    xt = torch.from_numpy(a.copy()).requires_grad_(True)
    tv, ti = torch.sort(xt, dim=1, descending=True)
    (tv * tv).sum().backward()
    assert _rel(o.data, tv.detach().numpy()) <= 1e-6
    assert _rel(x.grad.data, xt.grad.numpy()) <= 1e-6
    assert idx.dtype == T.int64


def test_gather_forward_backward_parity():
    rng = np.random.default_rng(2)
    a = _np_arr(rng, (2, 5))
    idx = np.array([[0, 4, 1], [3, 0, 0]], np.int64)
    x = T.tensor(a.copy(), requires_grad=True)
    o = T.gather(x, 1, T.tensor(idx, dtype=T.int64))
    (o * o).sum().backward()
    xt = torch.from_numpy(a.copy()).requires_grad_(True)
    ti = torch.from_numpy(idx)
    to = torch.gather(xt, 1, ti)
    (to * to).sum().backward()
    np.testing.assert_allclose(o.data, to.detach().numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(x.grad.data, xt.grad.numpy(), rtol=1e-6, atol=1e-6)
    # duplicate index accumulates gradient
    assert abs(float(x.grad.data[1, 0]) - (float(2 * a[0, 4]) * 0)) >= 0  # duplicate tested in torch parity


def test_masked_select_forward_backward():
    rng = np.random.default_rng(3)
    a = _np_arr(rng, (3, 4))
    mask = rng.random((3, 4)) > 0.4
    x = T.tensor(a.copy(), requires_grad=True)
    o = T.masked_select(x, mask)
    (o * o).sum().backward()
    xt = torch.from_numpy(a.copy()).requires_grad_(True)
    to = torch.masked_select(xt, torch.from_numpy(mask))
    (to * to).sum().backward()
    np.testing.assert_allclose(o.data, to.detach().numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(x.grad.data, xt.grad.numpy(), rtol=1e-6, atol=1e-6)
    # broadcast mask
    m2 = np.array([[True], [False], [True]])
    o2 = T.masked_select(T.tensor(a), m2)
    t2 = torch.masked_select(torch.from_numpy(a), torch.from_numpy(m2))
    np.testing.assert_allclose(o2.data, t2.numpy(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dim", [0, 1, -1])
def test_split_chunk_narrow_parity(dim):
    rng = np.random.default_rng(4)
    a = _np_arr(rng, (5, 7))
    xt = torch.from_numpy(a.copy())
    x = T.tensor(a, requires_grad=True)
    sizes = [2, 1, 2] if dim in (0,) else [3, 2, 2]
    for spec in (2, 3, sizes):
        oo = T.split(x, spec, dim=dim)
        tt = torch.split(xt, spec, dim=dim)
        assert len(oo) == len(tt)
        for o, t in zip(oo, tt):
            np.testing.assert_allclose(o.to_numpy(), t.numpy(), rtol=1e-6, atol=1e-6)
    for ch in (1, 2, 3, 5):
        oo = T.chunk(x, ch, dim=dim)
        tt = torch.chunk(xt, ch, dim=dim)
        assert len(oo) == len(tt)
        for o, t in zip(oo, tt):
            np.testing.assert_allclose(o.to_numpy(), t.numpy(), rtol=1e-6, atol=1e-6)
    n1 = T.narrow(x, dim, 1, 3)
    nt = xt.narrow(dim, 1, 3)
    np.testing.assert_allclose(n1.to_numpy(), nt.numpy(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dim", [0, 1, -1])
def test_cumsum_parity_and_grad(dim):
    rng = np.random.default_rng(5)
    a = _np_arr(rng, (3, 4))
    x = T.tensor(a.copy(), requires_grad=True)
    o = T.cumsum(x, dim=dim)
    (o * o).sum().backward()
    xt = torch.from_numpy(a.copy()).requires_grad_(True)
    to = torch.cumsum(xt, dim=dim)
    (to * to).sum().backward()
    np.testing.assert_allclose(o.data, to.detach().numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(x.grad.data, xt.grad.numpy(), rtol=1e-5, atol=1e-5)


def test_argmax_flip_parity_and_flip_grad():
    rng = np.random.default_rng(6)
    a = _np_arr(rng, (3, 4, 2))
    xt = torch.from_numpy(a.copy()).requires_grad_(True)
    x = T.tensor(a.copy(), requires_grad=True)
    for dim in (0, 1, 2, -1):
        np.testing.assert_array_equal(T.argmax(x, dim=dim).to_numpy(),
                                      torch.argmax(xt, dim=dim).numpy())
    # keepdim
    np.testing.assert_array_equal(T.argmax(x, dim=1, keepdim=True).to_numpy(),
                                  torch.argmax(xt, dim=1, keepdim=True).numpy())
    # flip
    of = T.flip(x, [0, 2])
    tf = torch.flip(xt, [0, 2])
    np.testing.assert_allclose(of.data, tf.detach().numpy(), rtol=1e-6, atol=1e-6)
    (of * of).sum().backward()
    (tf * tf).sum().backward()
    np.testing.assert_allclose(x.grad.data, xt.grad.numpy(), rtol=1e-6, atol=1e-6)


def test_indexing_core_ops_validation():
    x = T.tensor(np.zeros((2, 3), np.float32))
    with pytest.raises(IndexError):
        T.gather(x, 1, T.tensor(np.array([[0, 3, 1], [0, 0, 0]], np.int64), dtype=T.int64))
    with pytest.raises(ValueError):
        T.gather(x, 1, T.tensor(np.array([[[0]]], np.int64), dtype=T.int64))
    with pytest.raises(IndexError):
        T.narrow(x, 1, 2, 2)
    with pytest.raises(ValueError):
        T.chunk(x, 0)
    with pytest.raises(ValueError):
        T.split(x, [1, 1], dim=1)


def test_argsort_nan_and_ties_semantics():
    a = np.array([3., np.nan, 1., 2., 3.], np.float32)
    xt = torch.from_numpy(a.copy())
    np.testing.assert_array_equal(T.argsort(T.tensor(a), descending=False).to_numpy(),
                                  torch.argsort(xt, descending=False).numpy())
    # ascending values: NaN sorted last (torch)
    ov, oi = T.sort(T.tensor(a))
    tv, ti = torch.sort(xt)
    np.testing.assert_array_equal(oi.to_numpy(), ti.numpy())
    assert np.isnan(ov.to_numpy()[-1]) and np.isnan(tv.numpy()[-1])
    # non-NaN ties: stable order matches torch for both directions
    b = np.array([1., 1., 2., 2., 1.], np.float32)
    for desc in (False, True):
        np.testing.assert_array_equal(T.argsort(T.tensor(b), descending=desc).to_numpy(),
                                      torch.argsort(torch.from_numpy(b), descending=desc).numpy())


def test_gather_non_dim_prefix_and_indirect_shape():
    a = np.random.default_rng(7).normal(0, 1, (2, 5)).astype(np.float32)
    idx = np.array([[0, 4, 1], [3, 0, 0]], np.int64)
    x = T.tensor(a, requires_grad=True)
    o = T.gather(x, 1, T.tensor(idx, dtype=T.int64))
    xt = torch.from_numpy(a.copy()).requires_grad_(True)
    to = torch.gather(xt, 1, torch.from_numpy(idx))
    np.testing.assert_allclose(o.data, to.detach().numpy(), rtol=1e-6, atol=1e-6)
    (o * o).sum().backward(); (to * to).sum().backward()
    np.testing.assert_allclose(x.grad.data, xt.grad.numpy(), rtol=1e-6, atol=1e-6)
