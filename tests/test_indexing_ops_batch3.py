# -*- coding: utf-8 -*-
"""R85 / M2: PyTorch-aligned batch 3 ops — nonzero/unique/scatter_add/scatter/index_put/prod/amax/amin."""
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


def test_nonzero_parity():
    a = np.array([[0., 2., 0.], [3., 0., -1.]], np.float32)
    xt = torch.from_numpy(a)
    np.testing.assert_array_equal(T.nonzero(T.tensor(a)).to_numpy(), torch.nonzero(xt).numpy())
    tu = T.nonzero(T.tensor(a), as_tuple=True)
    tt = torch.nonzero(xt, as_tuple=True)
    for o, t in zip(tu, tt):
        np.testing.assert_array_equal(o.to_numpy(), t.numpy())


def test_unique_parity():
    a = np.array([3., 1., 2., 1., 3., 2., 2.], np.float32)
    xt = torch.from_numpy(a)
    tv, ti, tc = torch.unique(xt, return_inverse=True, return_counts=True)
    ov, oi, oc = T.unique(T.tensor(a), return_inverse=True, return_counts=True)
    np.testing.assert_array_equal(ov.to_numpy(), tv.numpy())
    np.testing.assert_array_equal(oi.to_numpy(), ti.numpy())
    np.testing.assert_array_equal(oc.to_numpy(), tc.numpy())


def test_scatter_add_scatter_and_grad():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, (3, 4)).astype(np.float32)
    idx = np.array([[0, 2, 1, 3], [3, 0, 2, 1], [1, 1, 0, 2]], np.int64)
    src = rng.normal(0, 1, (3, 4)).astype(np.float32)
    xt = torch.from_numpy(a.copy()).requires_grad_(True)
    st = torch.from_numpy(src.copy()).requires_grad_(True)
    ti = torch.from_numpy(idx)
    to = torch.scatter_add(xt, 1, ti, st)
    (to * to).sum().backward()
    x = T.tensor(a.copy(), requires_grad=True)
    s = T.tensor(src.copy(), requires_grad=True)
    o = T.scatter_add(x, 1, T.tensor(idx, dtype=T.int64), s)
    (o * o).sum().backward()
    np.testing.assert_allclose(o.data, to.detach().numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(x.grad.data, xt.grad.numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(s.grad.data, st.grad.numpy(), rtol=1e-6, atol=1e-6)
    # scatter overwrite (duplicate index: last write wins in row-major order)
    to2 = torch.scatter(torch.from_numpy(a.copy()), 1, ti, st)
    o2 = T.scatter(T.tensor(a.copy()), 1, T.tensor(idx, dtype=T.int64), T.tensor(src.copy()))
    np.testing.assert_allclose(o2.to_numpy(), to2.detach().numpy(), rtol=1e-6, atol=1e-6)
    # reduce='add' equals scatter_add
    to3 = torch.scatter(torch.from_numpy(a.copy()), 1, ti, st, reduce="add")
    o3 = T.scatter(T.tensor(a.copy()), 1, T.tensor(idx, dtype=T.int64), T.tensor(src.copy()), reduce="add")
    np.testing.assert_allclose(o3.to_numpy(), to3.detach().numpy(), rtol=1e-6, atol=1e-6)


def test_index_put_parity():
    a = np.random.default_rng(1).normal(0, 1, (4, 3)).astype(np.float32)
    r = np.array([0, 3, 2], np.int64); c = np.array([1, 0, 2], np.int64)
    vals = np.array([9., 8., 7.], np.float32)
    xt = torch.from_numpy(a.copy())
    to = xt.clone().index_put_((torch.from_numpy(r), torch.from_numpy(c)), torch.from_numpy(vals))
    o = T.index_put(T.tensor(a.copy()), (r, c), T.tensor(vals))
    np.testing.assert_allclose(o.to_numpy(), to.numpy(), rtol=1e-6, atol=1e-6)
    # accumulate=true
    to2 = xt.clone().index_put_((torch.from_numpy(r), torch.from_numpy(c)), torch.from_numpy(vals), accumulate=True)
    o2 = T.index_put(T.tensor(a.copy()), (r, c), T.tensor(vals), accumulate=True)
    np.testing.assert_allclose(o2.to_numpy(), to2.numpy(), rtol=1e-6, atol=1e-6)
    # duplicate indices with accumulate
    x = T.tensor(np.zeros(4, np.float32), requires_grad=True)
    v = T.tensor(np.array([1., 2., 3.], np.float32), requires_grad=True)
    od = T.index_put(x, (np.array([0, 0, 2]),), v, accumulate=True)
    np.testing.assert_allclose(od.to_numpy(), [3., 0., 3., 0.], rtol=1e-6)


def test_prod_grad_parity():
    rng = np.random.default_rng(2)
    a = rng.normal(0, 1, (2, 3)).astype(np.float32)
    for dim in (None, 0, 1, -1):
        x = T.tensor(a.copy(), requires_grad=True)
        o = T.prod(x, dim=dim)
        (o * o).sum().backward()
        xt = torch.from_numpy(a.copy()).requires_grad_(True)
        to = torch.prod(xt) if dim is None else torch.prod(xt, dim=dim)
        (to * to).sum().backward()
        assert _rel(o.data, to.detach().numpy()) <= 1e-5, dim
        assert _rel(x.grad.data, xt.grad.numpy()) <= 1e-4, (dim, "grad")
    # zero-containing product: gradient still matches torch (exclude-self semantics)
    z = np.array([[0., 2., 3.], [1., 0., 0.]], np.float32)
    for dim in (None, 1):
        x = T.tensor(z.copy(), requires_grad=True)
        o = T.prod(x, dim=dim); (o * o).sum().backward()
        xt = torch.from_numpy(z.copy()).requires_grad_(True)
        to = torch.prod(xt) if dim is None else torch.prod(xt, dim=dim); (to * to).sum().backward()
        np.testing.assert_allclose(o.data, to.detach().numpy(), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(x.grad.data, xt.grad.numpy(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dim", [None, 0, 1, -1])
def test_amax_amin_parity(dim):
    rng = np.random.default_rng(3)
    a = rng.normal(0, 1, (3, 4)).astype(np.float32)
    for name, our_fn, torch_fn in (("amax", T.amax, torch.amax), ("amin", T.amin, torch.amin)):
        x = T.tensor(a.copy(), requires_grad=True)
        o = our_fn(x, dim=dim)
        (o * o).sum().backward()
        xt = torch.from_numpy(a.copy()).requires_grad_(True)
        to = torch_fn(xt, dim=dim)
        (to * to).sum().backward()
        assert _rel(o.data, to.detach().numpy()) <= 1e-6, (name, dim)
        assert _rel(x.grad.data, xt.grad.numpy()) <= 1e-6, (name, dim, "grad")
