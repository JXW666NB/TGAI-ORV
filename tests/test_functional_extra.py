# -*- coding: utf-8 -*-
"""R116 / M2 batch 9: functional nn-style ops vs torch 2.13 CPU oracle.

Ops: layer_norm, rms_norm, elu, selu, mish, softplus, logaddexp, addcmul, addcdiv,
clamp_min, clamp_max, frac, copysign, heaviside — forward + backward parity.
"""
import numpy as np
import pytest
import torch

import tgai_go.train as T


X = np.array([-2.0, -0.5, 0.0, 0.5, 2.0], np.float32)
G = np.array([1.0, 2.0, 3.0, 4.0, 5.0], np.float32)


def _pair(arr=X):
    return T.tensor(arr.copy(), requires_grad=True), torch.tensor(arr.copy(), requires_grad=True)


def _chk(name, ofn, tfn, arr=X, g=G, rtol=1e-5, atol=1e-6):
    a, b = _pair(arr)
    o = ofn(a); t = tfn(b)
    np.testing.assert_allclose(o.to_numpy(), t.detach().numpy(), rtol=rtol, atol=atol, err_msg=name + " fwd")
    o.backward(g)
    t.backward(torch.tensor(g))
    np.testing.assert_allclose(np.asarray(a.grad), b.grad.numpy(), rtol=rtol * 5, atol=1e-5,
                               err_msg=name + " grad")


def test_elu_selu():
    _chk("elu", T.elu, torch.nn.functional.elu)
    _chk("elu alpha=1.5", lambda z: T.elu(z, 1.5), lambda z: torch.nn.functional.elu(z, 1.5))
    _chk("selu", T.selu, torch.nn.functional.selu)
    # x=0 走负分支：elu'(0)=alpha、selu'(0)=scale*alpha（torch 同）
    a = T.tensor(np.array([0.0], np.float32), requires_grad=True)
    T.elu(a, 1.5).backward(np.array([1.0], np.float32))
    assert abs(float(np.asarray(a.grad)[0]) - 1.5) < 1e-6
    b = T.tensor(np.array([0.0], np.float32), requires_grad=True)
    T.selu(b).backward(np.array([1.0], np.float32))
    assert abs(float(np.asarray(b.grad)[0]) - 1.0507009873554805 * 1.6732632423543772) < 1e-5


def test_mish_softplus():
    _chk("mish", T.mish, torch.nn.functional.mish)
    _chk("softplus", T.softplus, torch.nn.functional.softplus)
    _chk("softplus beta=2", lambda z: T.softplus(z, beta=2.0), lambda z: torch.nn.functional.softplus(z, beta=2.0))
    _chk("softplus threshold=-1", lambda z: T.softplus(z, threshold=-1.0),
         lambda z: torch.nn.functional.softplus(z, threshold=-1.0))
    # x=0: softplus'=0.5, mish'=0.6（torch 同）
    a = T.tensor(np.array([0.0], np.float32), requires_grad=True)
    T.softplus(a).backward(np.array([1.0], np.float32))
    assert abs(float(np.asarray(a.grad)[0]) - 0.5) < 1e-6
    b = T.tensor(np.array([0.0], np.float32), requires_grad=True)
    T.mish(b).backward(np.array([1.0], np.float32))
    assert abs(float(np.asarray(b.grad)[0]) - 0.6) < 1e-5
    # 数值稳定：大 x 不溢出
    big = T.tensor(np.array([100.0, -100.0], np.float32))
    assert np.all(np.isfinite(T.softplus(big).to_numpy()))


def test_logaddexp():
    b2 = X * 0.5 + 0.25
    _chk("logaddexp", lambda z: T.logaddexp(z, T.tensor(b2)), lambda z: torch.logaddexp(z, torch.tensor(b2)))
    # tie at 0: 各 0.5
    a = T.tensor(np.array([0.0], np.float32), requires_grad=True)
    T.logaddexp(a, T.tensor(np.array([0.0], np.float32))).backward(np.array([1.0], np.float32))
    assert abs(float(np.asarray(a.grad)[0]) - 0.5) < 1e-6


def test_addcmul_addcdiv_and_clamps():
    _chk("addcmul", lambda z: T.addcmul(z, z, z, 0.5), lambda z: torch.addcmul(z, z, z, value=0.5))
    _chk("addcdiv", lambda z: T.addcdiv(z, z, z + 3.0, 0.5), lambda z: torch.addcdiv(z, z, z + 3.0, value=0.5))
    _chk("clamp_min", lambda z: T.clamp_min(z, 0.25), lambda z: torch.clamp_min(z, 0.25))
    _chk("clamp_max", lambda z: T.clamp_max(z, 0.25), lambda z: torch.clamp_max(z, 0.25))


def test_frac_copysign_heaviside():
    _chk("frac", T.frac, torch.frac, arr=np.array([-2.25, -0.5, 0.0, 0.5, 2.75], np.float32))
    other = np.array([-1.0, 1.0, 0.0, -1.0, 1.0], np.float32)
    _chk("copysign", lambda z: T.copysign(z, T.tensor(other)), lambda z: torch.copysign(z, torch.tensor(other)))
    v = np.array([0.5, 0.5, 0.7, 0.5, 0.5], np.float32)
    a, b = _pair()
    o = T.heaviside(a, T.tensor(v))
    t = torch.heaviside(b, torch.tensor(v))
    np.testing.assert_allclose(o.to_numpy(), t.detach().numpy(), rtol=1e-6, atol=1e-7)


def test_layer_norm_matches_torch():
    x = np.arange(24, dtype=np.float32).reshape(2, 2, 2, 3) / 7.0
    w = np.array([1.5, 0.5, 2.0], np.float32); bias = np.array([0.1, -0.2, 0.3], np.float32)
    for use_affine in (False, True):
        a = T.tensor(x.copy(), requires_grad=True); b = torch.tensor(x.copy(), requires_grad=True)
        o = T.layer_norm(a, (3,), T.tensor(w) if use_affine else None, T.tensor(bias) if use_affine else None, 1e-5)
        t = torch.nn.functional.layer_norm(b, (3,), torch.tensor(w) if use_affine else None,
                                           torch.tensor(bias) if use_affine else None, 1e-5)
        np.testing.assert_allclose(o.to_numpy(), t.detach().numpy(), rtol=1e-4, atol=1e-5)
        g = np.random.default_rng(3).normal(size=x.shape).astype(np.float32)
        o.backward(g); t.backward(torch.tensor(g))
        # fp32 组合方差/均值 vs torch Welford：近零元素上绝对误差 ~1.5e-5（相对 ~0.5%）→ atol 5e-5
        np.testing.assert_allclose(np.asarray(a.grad), b.grad.numpy(), rtol=1e-3, atol=5e-5)
    # 2-D normalized_shape：对最后两维 (2,3) 归一化（输入 (2,2,2,3)）
    a = T.tensor(x.copy(), requires_grad=True); b = torch.tensor(x.copy(), requires_grad=True)
    o = T.layer_norm(a, (2, 3), eps=1e-5)
    t = torch.nn.functional.layer_norm(b, (2, 3), eps=1e-5)
    np.testing.assert_allclose(o.to_numpy(), t.detach().numpy(), rtol=1e-4, atol=1e-5)
    assert tuple(o.shape) == tuple(x.shape)


def test_rms_norm_matches_reference():
    x = (np.arange(12, dtype=np.float32).reshape(2, 6) - 5.0) / 3.0
    w = np.linspace(0.5, 1.5, 6, dtype=np.float32)
    a = T.tensor(x.copy(), requires_grad=True)
    o = T.rms_norm(a, (6,), T.tensor(w), 1e-6)
    ref = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * w
    np.testing.assert_allclose(o.to_numpy(), ref, rtol=1e-5, atol=1e-6)
    g = np.ones_like(x)
    o.backward(g)
    assert np.isfinite(np.asarray(a.grad)).all()
    # 对拍 torch autograd（完整梯度）
    xt = torch.tensor(x, requires_grad=True); wt = torch.tensor(w)
    ot = xt / torch.sqrt((xt * xt).mean(-1, keepdim=True) + 1e-6) * wt
    ot.backward(torch.ones_like(xt))
    np.testing.assert_allclose(np.asarray(a.grad), xt.grad.numpy(), rtol=1e-4, atol=1e-5)


def test_exported_on_T_functional_and_tensor():
    x = T.tensor(X.copy())
    for nm in ("layer_norm", "rms_norm", "elu", "selu", "mish", "softplus",
               "logaddexp", "addcmul", "addcdiv", "clamp_min", "clamp_max",
               "frac", "copysign", "heaviside"):
        assert callable(getattr(T, nm)), nm
        assert callable(getattr(T.functional, nm)), nm
        assert callable(getattr(T.Tensor, nm)), nm
