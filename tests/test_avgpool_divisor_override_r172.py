# -*- coding: utf-8 -*-
"""R172: AvgPool1d/2d divisor_override — vs torch.nn.functional.avg_pool{1,2}d(..., divisor_override=)."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

import tgai_go.train as T
from tgai_go.train.layers_extra import AvgPool1d, AvgPool2d


@pytest.mark.parametrize("k,s,p,d", [(3, 2, 1, 4), (2, 2, 0, 8), (3, 1, 1, 5)])
def test_avgpool2d_divisor_override(k, s, p, d):
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, (2, 3, 6, 6)).astype(np.float32)
    m = AvgPool2d(k, stride=s, padding=p, divisor_override=d)
    xt = T.tensor(x.copy(), requires_grad=True)
    y = m(xt)
    tx = torch.tensor(x, requires_grad=True)
    ref = F.avg_pool2d(tx, k, stride=s, padding=p, divisor_override=d)
    np.testing.assert_allclose(y.to_numpy(), ref.detach().numpy(), rtol=1e-5, atol=1e-6)
    w = rng.normal(size=tuple(ref.shape)).astype(np.float32)
    (y * T.tensor(w)).sum().backward()
    (ref * torch.from_numpy(w)).sum().backward()
    np.testing.assert_allclose(np.asarray(xt.grad, np.float32), tx.grad.numpy(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("k,s,p,d", [(3, 2, 1, 4), (2, 2, 0, 8)])
def test_avgpool1d_divisor_override(k, s, p, d):
    rng = np.random.default_rng(4)
    x = rng.normal(0, 1, (2, 3, 7)).astype(np.float32)
    m = AvgPool1d(k, stride=s, padding=p, divisor_override=d)
    xt = T.tensor(x.copy(), requires_grad=True)
    y = m(xt)
    tx = torch.tensor(x, requires_grad=True)
    # torch 2.6 的 avg_pool1d 无 divisor_override 参数 → 用等价的 avg_pool2d(1×k) 做 oracle（同 _pool1d 内部 reshape）
    ref = F.avg_pool2d(tx.reshape(2, 3, 1, 7), (1, k), stride=(1, s), padding=(0, p), divisor_override=d).reshape(tx.shape[0], tx.shape[1], -1)
    np.testing.assert_allclose(y.to_numpy(), ref.detach().numpy(), rtol=1e-5, atol=1e-6)
    w = rng.normal(size=tuple(ref.shape)).astype(np.float32)
    (y * T.tensor(w)).sum().backward()
    (ref * torch.from_numpy(w)).sum().backward()
    np.testing.assert_allclose(np.asarray(xt.grad, np.float32), tx.grad.numpy(), rtol=1e-5, atol=1e-6)


def test_divisor_override_takes_precedence_over_count_include_pad():
    x = np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)
    y = AvgPool2d(2, stride=2, count_include_pad=False, divisor_override=3)(T.tensor(x.copy()))
    ref = F.avg_pool2d(torch.tensor(x), 2, stride=2, count_include_pad=False, divisor_override=3)
    np.testing.assert_allclose(y.to_numpy(), ref.numpy(), rtol=1e-5, atol=1e-6)
