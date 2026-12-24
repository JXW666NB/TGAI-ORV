# -*- coding: utf-8 -*-
"""R124: torch-style factory / random tensor functions — empty, randint, randperm, rand_like, randn_like, normal."""
import numpy as np
import pytest

import tgai_go.train as T


def test_empty():
    e = T.empty(2, 3)
    assert tuple(e.shape) == (2, 3) and str(e.dtype) == "torch.float32"
    e2 = T.empty((4,))
    assert tuple(e2.shape) == (4,)
    assert T.empty(2, 2, requires_grad=True).requires_grad is True


def test_randint_shapes_ranges_dtypes():
    T.manual_seed(0)
    r = T.randint(0, 10, (2, 3))
    assert tuple(r.shape) == (2, 3) and str(r.dtype) == "torch.int64"
    arr = r.to_numpy()
    assert arr.dtype == np.int64 and arr.min() >= 0 and arr.max() < 10
    # old form: randint(high, size)
    r2 = T.randint(5, (2, 2))
    assert r2.to_numpy().min() >= 0 and r2.to_numpy().max() < 5
    # keyword form
    r3 = T.randint(low=1, high=4, size=(3, 3))
    assert r3.to_numpy().min() >= 1 and r3.to_numpy().max() < 4
    # dtype
    ri = T.randint(0, 10, (4,), dtype="int32")
    assert str(ri.dtype) == "torch.int32" and ri.to_numpy().dtype == np.int32
    # high<=low raises; float dtype rejected
    with pytest.raises(RuntimeError):
        T.randint(5, 5, (2,))
    with pytest.raises(TypeError):
        T.randint(0, 5, (2,), dtype="float32")
    # distribution sanity: all values appear for a big sample; uniform-ish mean
    big = T.randint(0, 4, (4000,)).to_numpy()
    counts = np.bincount(big, minlength=4)
    assert (counts > 900).all() and abs(counts.mean() - 1000) < 60


def test_randperm_is_permutation():
    T.manual_seed(1)
    p = T.randperm(8)
    assert str(p.dtype) == "torch.int64"
    arr = p.to_numpy()
    assert sorted(arr.tolist()) == list(range(8))
    assert str(T.randperm(3, dtype="int32").dtype) == "torch.int32"
    assert T.randperm(0).to_numpy().tolist() == []
    # different seeds -> different permutations (probabilistic but for n=16 overwhelmingly true)
    T.manual_seed(2); a = T.randperm(16).to_numpy()
    T.manual_seed(3); b = T.randperm(16).to_numpy()
    assert not np.array_equal(a, b)


def test_rand_like_and_randn_like():
    x = T.zeros(2, 3)
    rl = T.rand_like(x)
    assert tuple(rl.shape) == (2, 3) and str(rl.dtype) == "torch.float32"
    a = rl.to_numpy(); assert a.min() >= 0.0 and a.max() < 1.0
    rn = T.randn_like(x)
    assert tuple(rn.shape) == (2, 3)
    b = rn.to_numpy(); assert b.mean() != 0.0 or b.std() != 0.0  # not all zero
    z = T.randn_like(x, dtype="float32", requires_grad=True)
    assert z.requires_grad is True
    # same seed -> same randn_like
    T.manual_seed(5); s1 = T.randn_like(x).to_numpy()
    T.manual_seed(5); s2 = T.randn_like(x).to_numpy()
    np.testing.assert_array_equal(s1, s2)


def test_normal():
    T.manual_seed(0)
    n = T.normal(0.0, 1.0, (4, 4))
    assert tuple(n.shape) == (4, 4) and str(n.dtype) == "torch.float32"
    n2 = T.normal(10.0, 0.01, (64,)).to_numpy()
    assert abs(n2.mean() - 10.0) < 0.01
    # tensor mean/std (same shape and broadcast)
    m = T.tensor(np.array([1.0, 2.0, 3.0], np.float32))
    s = T.tensor(np.array([0.0, 0.0, 0.0], np.float32))
    r = T.normal(m, s).to_numpy()
    np.testing.assert_allclose(r, [1.0, 2.0, 3.0], atol=1e-6)
    rb = T.normal(m, T.tensor(np.array([0.0], np.float32)))
    assert tuple(rb.shape) == (3,)
    with pytest.raises(TypeError):
        T.normal("bad", "bad")


def test_manual_seed_reproducible_across_factories():
    T.manual_seed(42); a = T.randn(2, 2).to_numpy(); i = T.randint(0, 100, (3,)).to_numpy()
    T.manual_seed(42); b = T.randn(2, 2).to_numpy(); j = T.randint(0, 100, (3,)).to_numpy()
    np.testing.assert_array_equal(a, b); np.testing.assert_array_equal(i, j)
