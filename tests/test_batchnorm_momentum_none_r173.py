# -*- coding: utf-8 -*-
"""R173: BatchNorm momentum=None → cumulative moving average (1/num_batches_tracked), vs torch."""
import numpy as np
import torch

import tgai_go.train as T
from tgai_go.train.layers_extra import BatchNorm1d, BatchNorm2d


def test_batchnorm1d_momentum_none_cumulative():
    rng = np.random.default_rng(0)
    bn = BatchNorm1d(3, momentum=None)
    ref = torch.nn.BatchNorm1d(3, momentum=None)
    for i in range(4):
        x = (rng.normal(size=(4, 3)) * (i + 1)).astype(np.float32)
        y = bn(T.tensor(x.copy()))
        ty = ref(torch.tensor(x.copy()))
        np.testing.assert_allclose(y.to_numpy(), ty.detach().numpy(), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(bn.running_mean, ref.running_mean.numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(bn.running_var, ref.running_var.numpy(), rtol=1e-5, atol=1e-6)
        assert bn.num_batches_tracked == int(ref.num_batches_tracked)


def test_batchnorm2d_momentum_none():
    rng = np.random.default_rng(1)
    bn = BatchNorm2d(3, momentum=None)
    ref = torch.nn.BatchNorm2d(3, momentum=None)
    for i in range(2):
        x = rng.normal(size=(2, 3, 4, 4)).astype(np.float32)
        y = bn(T.tensor(x.copy()))
        ty = ref(torch.tensor(x.copy()))
        np.testing.assert_allclose(y.to_numpy(), ty.detach().numpy(), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(bn.running_mean, ref.running_mean.numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(bn.running_var, ref.running_var.numpy(), rtol=1e-5, atol=1e-6)


def test_batchnorm_default_momentum_unchanged():
    rng = np.random.default_rng(2)
    bn = BatchNorm1d(3, momentum=0.1)
    ref = torch.nn.BatchNorm1d(3, momentum=0.1)
    x = rng.normal(size=(4, 3)).astype(np.float32)
    bn(T.tensor(x.copy()))
    ref(torch.tensor(x.copy()))
    np.testing.assert_allclose(bn.running_mean, ref.running_mean.numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(bn.running_var, ref.running_var.numpy(), rtol=1e-5, atol=1e-6)
