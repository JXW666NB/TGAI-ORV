# -*- coding: utf-8 -*-
"""R121: Tensor dtype conversion API vs torch — .half()/.bfloat16()/.float()/.double()/.int()/.long()/.bool()/.byte()/.to(dtype)."""
import numpy as np
import pytest
import torch

import tgai_go.train as T


X = np.array([1.5, -2.25, 0.1, 3.1415927, -0.0], np.float32)


def test_half_matches_torch():
    x = T.tensor(X.copy())
    h = x.half()
    th = torch.tensor(X.copy()).half()
    assert str(h.dtype) == "torch.float16"
    assert h.to_numpy().dtype == np.float16
    np.testing.assert_array_equal(h.to_numpy(), th.numpy())
    np.testing.assert_allclose(h.float().to_numpy(), th.float().numpy(), rtol=0, atol=0)
    assert str(h.float().dtype) == "torch.float32"
    # values: fp16 rounding of 0.1 is 0.09997559
    assert abs(float(x.half().to_numpy()[2]) - 0.09997559) < 1e-7


def test_bfloat16_matches_torch():
    x = T.tensor(X.copy())
    b = x.bfloat16()
    tb = torch.tensor(X.copy()).bfloat16()
    assert str(b.dtype) == "torch.bfloat16"
    # compare value (bf16 -> float32)
    np.testing.assert_allclose(b.float().to_numpy(), tb.float().numpy(), rtol=0, atol=0)
    # bf16 keeps fp32 exponent range (1e30 stays finite unlike fp16)
    big = T.tensor(np.array([1e30, 1e-30], np.float32)).bfloat16()
    assert np.isfinite(big.float().to_numpy()).all()
    assert np.isinf(T.tensor(np.array([1e30], np.float32)).half().float().to_numpy()).all()  # fp16 overflow → inf like torch


def test_int_long_bool_byte():
    x = T.tensor(np.array([1.9, -2.9, 0.0, 3.0], np.float32))
    tx = torch.tensor([1.9, -2.9, 0.0, 3.0])
    np.testing.assert_array_equal(x.int().to_numpy(), tx.int().numpy())   # trunc toward zero
    np.testing.assert_array_equal(x.long().to_numpy(), tx.long().numpy())
    np.testing.assert_array_equal(x.bool().to_numpy(), tx.bool().numpy())
    assert str(x.int().dtype) == "torch.int32" and str(x.long().dtype) == "torch.int64"
    assert str(x.bool().dtype) == "torch.bool" and str(x.byte().dtype) == "torch.uint8"
    assert np.asarray(x.int().to_numpy()).dtype == np.int32
    assert np.asarray(x.long().to_numpy()).dtype == np.int64
    assert np.asarray(x.bool().to_numpy()).dtype == bool
    # int/bool tensors do not take grad (torch)
    g = T.tensor(X.copy(), requires_grad=True)
    for f in (g.int, g.long, g.bool, g.byte):
        assert f().requires_grad is False


def test_float_double_dtype_labels():
    x = T.tensor(X.copy())
    assert str(x.float().dtype) == "torch.float32"
    d = x.double()
    assert str(d.dtype) == "torch.float64"
    assert d.to_numpy().dtype == np.float64
    np.testing.assert_allclose(d.to_numpy(), torch.tensor(X).double().numpy(), rtol=0, atol=0)
    # back to float32 clears the label
    assert str(d.float().dtype) == "torch.float32"


def test_to_dtype_variants():
    x = T.tensor(X.copy())
    assert str(x.to("float16").dtype) == "torch.float16"
    assert str(x.to(np.float16).dtype) == "torch.float16"
    assert str(x.to(T.float64).dtype) == "torch.float64"
    assert str(x.to(dtype="bfloat16").dtype) == "torch.bfloat16"
    assert x.to("cpu") is x                                   # same device: no-op
    assert str(x.to("cpu", T.float64).dtype) == "torch.float64"
    np.testing.assert_array_equal(x.to("float16").to_numpy(), torch.tensor(X).half().numpy())


def test_half_autograd_flows():
    a = T.tensor(np.array([1.0, 2.0, 3.0], np.float32), requires_grad=True)
    y = (a.half() * 2.0).sum()
    y.backward()
    assert np.allclose(np.asarray(a.grad), [2.0, 2.0, 2.0])
    # unary op on half tensor keeps working
    h = T.tensor(np.array([[-1.0, 0.0], [1.0, 2.0]], np.float32)).half()
    np.testing.assert_allclose(T.softmax(h, 1).to_numpy(), torch.softmax(torch.tensor([[-1.0, 0.0], [1.0, 2.0]]), 1).numpy(), rtol=1e-6, atol=1e-7)


def test_half_roundtrip_idempotent_and_comparisons():
    x = T.tensor(X.copy())
    h1 = x.half(); h2 = h1.half()
    np.testing.assert_array_equal(h1.to_numpy(), h2.to_numpy())
    assert str(h2.dtype) == "torch.float16"
    assert str(h1.float().dtype) == "torch.float32"
