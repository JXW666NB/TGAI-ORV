# -*- coding: utf-8 -*-
"""R176: MaxPool/AvgPool ceil_mode=True — vs torch (values + grads)."""
import numpy as np
import pytest
import torch

import tgai_go.train as T
from tgai_go.train.layers_extra import AvgPool1d, AvgPool2d, MaxPool1d, MaxPool2d


@pytest.mark.parametrize("k,s,p", [(2, 2, 0), (3, 2, 0), (2, 2, 1), (3, 2, 1), (3, 1, 1), (2, 1, 1)])
def test_avgpool2d_ceil_mode(k, s, p):
    rng = np.random.default_rng(5)
    x = rng.normal(0, 1, (2, 3, 7, 7)).astype(np.float32)
    for cip in (True, False):
        m = AvgPool2d(k, stride=s, padding=p, count_include_pad=cip, ceil_mode=True)
        xt = T.tensor(x.copy(), requires_grad=True)
        y = m(xt)
        tx = torch.tensor(x, requires_grad=True)
        ref = torch.nn.AvgPool2d(k, stride=s, padding=p, count_include_pad=cip, ceil_mode=True)(tx)
        np.testing.assert_allclose(y.to_numpy(), ref.detach().numpy(), rtol=1e-5, atol=1e-6)
        w = rng.normal(size=tuple(ref.shape)).astype(np.float32)
        (y * T.tensor(w)).sum().backward()
        (ref * torch.from_numpy(w)).sum().backward()
        np.testing.assert_allclose(np.asarray(xt.grad, np.float32), tx.grad.numpy(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("k,s,p", [(2, 2, 0), (3, 2, 1), (3, 1, 1)])
def test_maxpool2d_ceil_mode(k, s, p):
    rng = np.random.default_rng(6)
    x = rng.normal(0, 1, (2, 3, 7, 7)).astype(np.float32)
    m = MaxPool2d(k, stride=s, padding=p, ceil_mode=True)
    xt = T.tensor(x.copy(), requires_grad=True)
    y = m(xt)
    tx = torch.tensor(x, requires_grad=True)
    ref = torch.nn.MaxPool2d(k, stride=s, padding=p, ceil_mode=True)(tx)
    np.testing.assert_allclose(y.to_numpy(), ref.detach().numpy(), rtol=1e-5, atol=1e-6)
    w = rng.normal(size=tuple(ref.shape)).astype(np.float32)
    (y * T.tensor(w)).sum().backward()
    (ref * torch.from_numpy(w)).sum().backward()
    np.testing.assert_allclose(np.asarray(xt.grad, np.float32), tx.grad.numpy(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("k,s,p", [(2, 2, 0), (3, 2, 1), (2, 1, 1)])
def test_avgpool1d_ceil_mode(k, s, p):
    rng = np.random.default_rng(7)
    x = rng.normal(0, 1, (2, 3, 9)).astype(np.float32)
    for cip in (True, False):
        m = AvgPool1d(k, stride=s, padding=p, count_include_pad=cip, ceil_mode=True)
        xt = T.tensor(x.copy(), requires_grad=True)
        y = m(xt)
        tx = torch.tensor(x, requires_grad=True)
        ref = torch.nn.AvgPool1d(k, stride=s, padding=p, count_include_pad=cip, ceil_mode=True)(tx)
        np.testing.assert_allclose(y.to_numpy(), ref.detach().numpy(), rtol=1e-5, atol=1e-6)
        w = rng.normal(size=tuple(ref.shape)).astype(np.float32)
        (y * T.tensor(w)).sum().backward()
        (ref * torch.from_numpy(w)).sum().backward()
        np.testing.assert_allclose(np.asarray(xt.grad, np.float32), tx.grad.numpy(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("k,s,p", [(2, 2, 0), (3, 2, 1)])
def test_maxpool1d_ceil_mode(k, s, p):
    rng = np.random.default_rng(8)
    x = rng.normal(0, 1, (2, 3, 9)).astype(np.float32)
    m = MaxPool1d(k, stride=s, padding=p, ceil_mode=True)
    xt = T.tensor(x.copy(), requires_grad=True)
    y = m(xt)
    tx = torch.tensor(x, requires_grad=True)
    ref = torch.nn.MaxPool1d(k, stride=s, padding=p, ceil_mode=True)(tx)
    np.testing.assert_allclose(y.to_numpy(), ref.detach().numpy(), rtol=1e-5, atol=1e-6)
    w = rng.normal(size=tuple(ref.shape)).astype(np.float32)
    (y * T.tensor(w)).sum().backward()
    (ref * torch.from_numpy(w)).sum().backward()
    np.testing.assert_allclose(np.asarray(xt.grad, np.float32), tx.grad.numpy(), rtol=1e-5, atol=1e-6)
