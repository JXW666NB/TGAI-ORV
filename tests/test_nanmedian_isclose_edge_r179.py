# -*- coding: utf-8 -*-
"""R179: CPU regressions for two bugs found by V100 verification (R162 nanmedian, R163 isclose).

1) nanmedian(dim=None) even count must be the **lower** median (torch) — np.nanmedian averages the two middle.
2) isclose: finite vs ±inf → False; same-sign inf → True; opposite-sign inf → False (numpy/torch semantics).
"""
import numpy as np
import pytest
import torch

import tgai_go.train as T


@pytest.mark.parametrize("arr", [
    np.array([2.0, 4.0], np.float32),
    np.array([4.0, 2.0], np.float32),
    np.array([1.0, 2.0, np.nan, 10.0], np.float32),
    np.array([3.0, 1.0, np.nan, 0.5, 4.0, -1.0], np.float32),
    np.array([[2.0, 4.0], [10.0, 20.0]], np.float32),
])
def test_nanmedian_even_count_lower_median_matches_torch(arr):
    y = T.nanmedian(T.tensor(arr.copy()))
    ty = torch.nanmedian(torch.tensor(arr)).item()
    assert float(y.to_numpy()) == pytest.approx(ty, rel=1e-6), (arr, float(y.to_numpy()), ty)


def test_nanmedian_lower_median_grad_matches_torch():
    arr = np.array([2.0, 4.0], np.float32)
    x = T.tensor(arr.copy(), requires_grad=True)
    y = T.nanmedian(x)
    y.backward()
    tx = torch.tensor(arr, requires_grad=True)
    torch.nanmedian(tx).backward()
    np.testing.assert_allclose(np.asarray(x.grad, np.float32), tx.grad.numpy())


def test_isclose_inf_semantics_match_torch():
    a = np.array([np.inf, -np.inf, 1.0, np.inf, np.nan, 1.0, np.inf], np.float32)
    b = np.array([np.inf, -np.inf, -np.inf, 1.0, 1.0, np.nan, -np.inf], np.float32)
    for eq in (False, True):
        got = T.isclose(T.tensor(a.copy()), T.tensor(b.copy()), equal_nan=eq).to_numpy()
        want = torch.isclose(torch.tensor(a), torch.tensor(b), equal_nan=eq).numpy()
        np.testing.assert_array_equal(got, want, err_msg="equal_nan=%s" % eq)
