# -*- coding: utf-8 -*-
"""R177: BatchNorm.reset_running_stats() — reset running_mean/var/num_batches_tracked (vs torch)."""
import numpy as np
import torch

import tgai_go.train as T
from tgai_go.train.layers_extra import BatchNorm1d


def test_reset_running_stats_matches_torch():
    rng = np.random.default_rng(0)
    bn = BatchNorm1d(3, momentum=0.5)
    ref = torch.nn.BatchNorm1d(3, momentum=0.5)
    for _ in range(2):
        x = rng.normal(size=(4, 3)).astype(np.float32)
        bn(T.tensor(x.copy()))
        ref(torch.tensor(x.copy()))
    assert not np.allclose(bn.running_mean, np.zeros(3, np.float32))
    bn.reset_running_stats()
    ref.reset_running_stats()
    np.testing.assert_allclose(bn.running_mean, ref.running_mean.numpy())
    np.testing.assert_allclose(bn.running_var, ref.running_var.numpy())
    assert bn.num_batches_tracked == int(ref.num_batches_tracked) == 0
    # after reset, eval uses running stats = identity-ish (mean 0, var 1)
    bn.eval(); ref.eval()
    x = rng.normal(size=(4, 3)).astype(np.float32)
    y = bn(T.tensor(x.copy())); ty = ref(torch.tensor(x.copy()))
    np.testing.assert_allclose(y.to_numpy(), ty.detach().numpy(), rtol=1e-5, atol=1e-6)
