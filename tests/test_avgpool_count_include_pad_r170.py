# -*- coding: utf-8 -*-
"""R170: AvgPool2d/AvgPool1d count_include_pad=False — vs torch (values + grads)."""
import numpy as np
import pytest
import torch

import tgai_go.train as T
from tgai_go.train.layers_extra import AvgPool1d, AvgPool2d


@pytest.mark.parametrize("k,s,p", [(3, 2, 1), (2, 2, 1), (4, 1, 2), (2, 2, 0)])
def test_avgpool2d_count_include_pad_false(k, s, p):
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, (2, 3, 6, 6)).astype(np.float32)
    for cip in (False, True):
        m = AvgPool2d(k, stride=s, padding=p, count_include_pad=cip)
        xt = T.tensor(x.copy(), requires_grad=True)
        y = m(xt)
        tx = torch.tensor(x, requires_grad=True)
        ref = torch.nn.AvgPool2d(k, stride=s, padding=p, count_include_pad=cip)(tx)
        np.testing.assert_allclose(y.to_numpy(), ref.detach().numpy(), rtol=1e-5, atol=1e-6)
        w = rng.normal(size=tuple(ref.shape)).astype(np.float32)
        (y * T.tensor(w)).sum().backward()
        (ref * torch.from_numpy(w)).sum().backward()
        np.testing.assert_allclose(np.asarray(xt.grad, np.float32), tx.grad.numpy(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("k,s,p", [(3, 2, 1), (2, 2, 1), (4, 1, 2)])
def test_avgpool1d_count_include_pad_false(k, s, p):
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, (2, 3, 7)).astype(np.float32)
    for cip in (False, True):
        m = AvgPool1d(k, stride=s, padding=p, count_include_pad=cip)
        xt = T.tensor(x.copy(), requires_grad=True)
        y = m(xt)
        tx = torch.tensor(x, requires_grad=True)
        ref = torch.nn.AvgPool1d(k, stride=s, padding=p, count_include_pad=cip)(tx)
        np.testing.assert_allclose(y.to_numpy(), ref.detach().numpy(), rtol=1e-5, atol=1e-6)
        w = rng.normal(size=tuple(ref.shape)).astype(np.float32)
        (y * T.tensor(w)).sum().backward()
        (ref * torch.from_numpy(w)).sum().backward()
        np.testing.assert_allclose(np.asarray(xt.grad, np.float32), tx.grad.numpy(), rtol=1e-5, atol=1e-6)
