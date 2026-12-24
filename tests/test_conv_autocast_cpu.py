# -*- coding: utf-8 -*-
"""R120: T.autocast_policy wired into conv2d (operands rounded to fp16/bf16, fp32 accumulate,
autograd to fp32 masters) — matches the ORV autocast matmul semantics."""
import numpy as np
import pytest
import torch

import tgai_go.train as T


def _data(seed=0, shape=(2, 3, 6, 6), kshape=(4, 3, 3, 3)):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1, shape).astype(np.float32), rng.normal(0, 1, kshape).astype(np.float32)


def _round_fp16(a):
    return np.asarray(a, np.float32).astype(np.float16).astype(np.float32)


def test_conv2d_autocast_fp16_matches_rounded_operand_reference():
    x_np, w_np = _data()
    x = T.tensor(x_np.copy(), requires_grad=True); w = T.tensor(w_np.copy(), requires_grad=True)
    with T.autocast_policy(dtype="fp16"):
        y = T.conv2d(x, w, padding=1)
    y.sum().backward()
    xr = torch.tensor(_round_fp16(x_np), requires_grad=True)
    wr = torch.tensor(_round_fp16(w_np), requires_grad=True)
    yr = torch.nn.functional.conv2d(xr, wr, padding=1)
    yr.sum().backward()
    np.testing.assert_allclose(y.to_numpy(), yr.detach().numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(np.asarray(x.grad), xr.grad.numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(np.asarray(w.grad), wr.grad.numpy(), rtol=1e-4, atol=1e-5)


def test_conv2d_autocast_bf16_matches_rounded_operand_reference():
    from tgai_go.train.autocast_cpu import _to_low
    x_np, w_np = _data(1)
    x = T.tensor(x_np.copy(), requires_grad=True); w = T.tensor(w_np.copy(), requires_grad=True)
    with T.autocast_policy(dtype="bf16"):
        y = T.conv2d(x, w, padding=1)
    xr = torch.tensor(_to_low(x_np, "bf16"), requires_grad=True)
    wr = torch.tensor(_to_low(w_np, "bf16"), requires_grad=True)
    yr = torch.nn.functional.conv2d(xr, wr, padding=1)
    np.testing.assert_allclose(y.to_numpy(), yr.detach().numpy(), rtol=1e-4, atol=1e-5)


def test_conv2d_without_autocast_is_fp32_unchanged():
    x_np, w_np = _data(2)
    x = T.tensor(x_np.copy()); w = T.tensor(w_np.copy())
    y = T.conv2d(x, w, padding=1)
    yr = torch.nn.functional.conv2d(torch.tensor(x_np), torch.tensor(w_np), padding=1)
    np.testing.assert_allclose(y.to_numpy(), yr.detach().numpy(), rtol=1e-5, atol=1e-6)


def test_conv_autocast_outside_scope_and_policy_restored():
    x_np, w_np = _data(3)
    x = T.tensor(x_np.copy()); w = T.tensor(w_np.copy())
    with T.autocast_policy(dtype="fp16"):
        assert T.autocast_dtype_for("conv2d") == "fp16"
        y_ac = T.conv2d(x, w, padding=1)
    assert T.autocast_dtype_for("conv2d") == "fp32"          # restored after scope
    y_plain = T.conv2d(x, w, padding=1)
    assert float(np.abs(y_ac.to_numpy() - y_plain.to_numpy()).max()) > 1e-5   # autocast did round


def test_conv1d_autocast():
    rng = np.random.default_rng(4)
    x_np = rng.normal(0, 1, (2, 3, 7)).astype(np.float32)
    w_np = rng.normal(0, 1, (4, 3, 3)).astype(np.float32)
    x = T.tensor(x_np.copy(), requires_grad=True); w = T.tensor(w_np.copy(), requires_grad=True)
    with T.autocast_policy(dtype="fp16"):
        y = T.conv1d(x, w, padding=1)
    y.sum().backward()
    assert np.isfinite(np.asarray(x.grad)).all()
    xr = torch.tensor(_round_fp16(x_np), requires_grad=True)
    wr = torch.tensor(_round_fp16(w_np), requires_grad=True)
    yr = torch.nn.functional.conv1d(xr, wr, padding=1)
    np.testing.assert_allclose(y.to_numpy(), yr.detach().numpy(), rtol=1e-3, atol=1e-4)

def test_nn_conv2d_module_autocast():
    rng = np.random.default_rng(5)
    x_np = rng.normal(0, 1, (1, 2, 5, 5)).astype(np.float32)
    m = T.nn.Conv2d(2, 3, 3, padding=1)
    x = T.tensor(x_np.copy())
    with T.autocast_policy(dtype="fp16"):
        y = m(x)
    assert y.shape == (1, 3, 5, 5) and np.isfinite(y.to_numpy()).all()
