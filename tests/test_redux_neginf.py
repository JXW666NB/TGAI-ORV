# -*- coding: utf-8 -*-
"""R101: Tensor.max/min CPU must handle -inf / +inf like torch (old one-hot-mask
implementation produced NaN via -inf * 0)."""
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402


def test_tensor_max_handles_neginf_like_torch():
    x = np.array([[1., -np.inf, 2.],
                  [-np.inf, -np.inf, -np.inf],
                  [3., 4., 5.]], np.float32)
    t = T.tensor(x.copy(), requires_grad=True)
    y = t.max(axis=1)
    ty = torch.tensor(x).max(dim=1).values
    np.testing.assert_array_equal(y.to_numpy(), ty.numpy())
    assert y.to_numpy()[1] == -np.inf
    # gradient goes to the argmax position (row 1 -> index 0), same as torch
    g = np.array([1.0, 2.0, 3.0], np.float32)
    (y * T.tensor(g)).sum().backward()
    tt = torch.tensor(x.copy()).requires_grad_(True)
    (tt.max(dim=1).values * torch.tensor(g)).sum().backward()
    np.testing.assert_array_equal(t.grad, tt.grad.numpy())
    # keepdims / full reduction / min symmetric
    t2 = T.tensor(x.copy())
    np.testing.assert_array_equal(t2.max(axis=1, keepdims=True).to_numpy(),
                                  torch.tensor(x).max(dim=1, keepdim=True).values.numpy())
    assert t2.max().to_numpy() == 5.0
    m = T.tensor(np.array([[1., np.inf, 2.]], np.float32)).min(axis=1).to_numpy()
    np.testing.assert_array_equal(m, torch.tensor([[1., np.inf, 2.]]).min(dim=1).values.numpy())
