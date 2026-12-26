# -*- coding: utf-8 -*-
"""R171: BatchNorm1d/2d track_running_stats=False — always batch stats, no running stats update (vs torch)."""
import numpy as np
import torch

import tgai_go.train as T
from tgai_go.train.layers_extra import BatchNorm1d, BatchNorm2d


def test_batchnorm1d_track_running_stats_false_train_and_eval():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 3)).astype(np.float32)
    bn = BatchNorm1d(3, track_running_stats=False)
    xt = T.tensor(x.copy(), requires_grad=True)
    y = bn(xt)
    ref = torch.nn.BatchNorm1d(3, track_running_stats=False)
    tx = torch.tensor(x, requires_grad=True)
    ty = ref(tx)
    np.testing.assert_allclose(y.to_numpy(), ty.detach().numpy(), rtol=1e-4, atol=1e-5)
    (y * 1.5).sum().backward()
    (ty * 1.5).sum().backward()
    np.testing.assert_allclose(np.asarray(xt.grad, np.float32), tx.grad.numpy(), rtol=1e-4, atol=1e-5)
    # eval 模式：track_running_stats=False → 仍用 batch 统计（torch 同）
    bn.eval()
    ref.eval()
    y2 = bn(T.tensor(x.copy()))
    ty2 = ref(torch.tensor(x.copy()))
    np.testing.assert_allclose(y2.to_numpy(), ty2.detach().numpy(), rtol=1e-4, atol=1e-5)


def test_batchnorm2d_track_running_stats_false():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, 3, 4, 4)).astype(np.float32)
    bn = BatchNorm2d(3, track_running_stats=False)
    y = bn(T.tensor(x.copy()))
    ty = torch.nn.BatchNorm2d(3, track_running_stats=False)(torch.tensor(x.copy()))
    np.testing.assert_allclose(y.to_numpy(), ty.detach().numpy(), rtol=1e-4, atol=1e-5)
    bn.eval()
    y2 = bn(T.tensor(x.copy()))
    np.testing.assert_allclose(y2.to_numpy(), ty.detach().numpy(), rtol=1e-4, atol=1e-5)


def test_batchnorm_track_running_stats_true_unchanged():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(4, 3)).astype(np.float32)
    bn = BatchNorm1d(3)
    ref = torch.nn.BatchNorm1d(3)
    y = bn(T.tensor(x.copy()))
    ty = ref(torch.tensor(x.copy()))
    np.testing.assert_allclose(y.to_numpy(), ty.detach().numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(bn.running_mean, ref.running_mean.numpy(), rtol=1e-5, atol=1e-6)
    assert bn.track_running_stats is True
