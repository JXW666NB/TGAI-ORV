# -*- coding: utf-8 -*-
"""R229: vision/video ops — full-dim pooling (max/avg 1D/2D/3D), adaptive_avg_pool1d/3d,
instance_norm, conv_transpose1d — PyTorch 2.13 CPU parity (fwd + grad)."""
import numpy as np
import pytest

import tgai_go.train as T

torch = pytest.importorskip("torch")
import torch.nn.functional as TF  # noqa: E402


def _rel(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return float(np.abs(a - b).max()) / max(1e-9, float(np.abs(b).max()))


def _chk(fn_orv, fn_torch, arrays, tol=2e-5, grad_tol=2e-4):
    ts = [T.tensor(a.copy(), requires_grad=True) for a in arrays]
    ys = fn_orv(*ts)
    rs = [torch.from_numpy(a.copy()).requires_grad_(True) for a in arrays]
    yr = fn_torch(*rs)
    assert tuple(ys.shape) == tuple(yr.shape), (tuple(ys.shape), tuple(yr.shape))
    assert _rel(ys.to_numpy(), yr.detach().numpy()) < tol
    w = np.random.default_rng(7).normal(size=tuple(ys.shape)).astype(np.float32)
    (T.tensor(w) * ys).sum().backward()
    (torch.from_numpy(w) * yr).sum().backward()
    for i, (t, rr) in enumerate(zip(ts, rs)):
        assert np.allclose(np.asarray(t.grad, np.float32), rr.grad.numpy(),
                           rtol=grad_tol, atol=1e-5), (i, _rel(t.grad, rr.grad.numpy()))


def test_pool1d_matches_torch():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 3, 17)).astype(np.float32)
    for name, orv, ref in [("max", T.max_pool1d, TF.max_pool1d),
                           ("avg", T.avg_pool1d, TF.avg_pool1d)]:
        for kw in [dict(kernel_size=3, stride=2, padding=1),
                   dict(kernel_size=3, stride=2, padding=1, ceil_mode=True),
                   dict(kernel_size=4, stride=1, padding=2, count_include_pad=False),
                   dict(kernel_size=4)]:
            kw2 = {k: v for k, v in kw.items()
                   if not (name == "max" and k in ("divisor_override", "count_include_pad"))}
            _chk(lambda a, f=orv, k=kw2: f(a, **k), lambda a, f=ref, k=kw2: f(a, **k), [x])


def test_pool2d_functional_matches_torch():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, 3, 8, 9)).astype(np.float32)
    for name, orv, ref in [("max", T.max_pool2d, TF.max_pool2d),
                           ("avg", T.avg_pool2d, TF.avg_pool2d)]:
        for kw in [dict(kernel_size=3, stride=2, padding=1),
                   dict(kernel_size=3, stride=2, padding=1, ceil_mode=True),
                   dict(kernel_size=(2, 3), stride=(1, 2), padding=(1, 0)),
                   dict(kernel_size=3, stride=2, padding=1, count_include_pad=False),
                   dict(kernel_size=3, stride=2, padding=1, divisor_override=7),
                   dict(kernel_size=3)]:
            kw2 = {k: v for k, v in kw.items()
                   if not (name == "max" and k in ("divisor_override", "count_include_pad"))}
            _chk(lambda a, f=orv, k=kw2: f(a, **k), lambda a, f=ref, k=kw2: f(a, **k), [x])


def test_pool3d_matches_torch_and_modules():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(2, 3, 5, 6, 7)).astype(np.float32)
    for name, orv, ref in [("max", T.max_pool3d, TF.max_pool3d),
                           ("avg", T.avg_pool3d, TF.avg_pool3d)]:
        for kw in [dict(kernel_size=2, stride=2),
                   dict(kernel_size=(2, 3, 2), stride=(1, 2, 2), padding=(1, 1, 0)),
                   dict(kernel_size=3, stride=2, padding=1, ceil_mode=True),
                   dict(kernel_size=3, stride=2, padding=1, count_include_pad=False),
                   dict(kernel_size=3, stride=2, padding=1, divisor_override=9),
                   dict(kernel_size=2)]:
            kw2 = {k: v for k, v in kw.items()
                   if not (name == "max" and k in ("divisor_override", "count_include_pad"))}
            _chk(lambda a, f=orv, k=kw2: f(a, **k), lambda a, f=ref, k=kw2: f(a, **k), [x])
    # nn 模块
    m1 = T.nn.MaxPool3d(2, stride=2)
    m2 = TF.max_pool3d(torch.from_numpy(x.copy()), 2, stride=2).numpy()
    np.testing.assert_allclose(m1(T.tensor(x.copy())).to_numpy(), m2, rtol=1e-5, atol=1e-6)
    a1 = T.nn.AvgPool3d(3, stride=2, padding=1, count_include_pad=False)
    a2 = TF.avg_pool3d(torch.from_numpy(x.copy()), 3, stride=2, padding=1,
                       count_include_pad=False).numpy()
    np.testing.assert_allclose(a1(T.tensor(x.copy())).to_numpy(), a2, rtol=1e-5, atol=1e-6)
    with pytest.raises(NotImplementedError):
        T.max_pool3d(T.tensor(x.copy()), 2, return_indices=True)


def test_adaptive_avg_pool1d_matches_torch():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(2, 3, 17)).astype(np.float32)
    for osz in [5, (1,), (7,), 17]:
        _chk(lambda a, o=osz: T.adaptive_avg_pool1d(a, o),
             lambda a, o=osz: TF.adaptive_avg_pool1d(a, o), [x])


def test_adaptive_avg_pool3d_matches_torch():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(2, 3, 5, 6, 7)).astype(np.float32)
    for osz in [(2, 3, 4), (1, 1, 1), (5, 6, 7), 2, (None, 3, 2)]:
        try:
            ref = TF.adaptive_avg_pool3d(torch.from_numpy(x.copy()), osz)
        except Exception:
            pytest.skip("torch 版本不支持该 adaptive_avg_pool3d 参数 %r" % (osz,))
        assert tuple(T.adaptive_avg_pool3d(T.tensor(x.copy()), osz).shape) == tuple(ref.shape)
        _chk(lambda a, o=osz: T.adaptive_avg_pool3d(a, o),
             lambda a, o=osz: TF.adaptive_avg_pool3d(a, o), [x])


def test_instance_norm_matches_torch_fwd_grad():
    rng = np.random.default_rng(5)
    for shape in [(2, 4, 7), (2, 4, 5, 6), (2, 4, 3, 4, 5)]:
        x = rng.normal(size=shape).astype(np.float32)
        C = shape[1]
        w = rng.uniform(0.5, 1.5, size=C).astype(np.float32)
        b = rng.normal(size=C).astype(np.float32)
        for eps in (1e-5, 1e-3):
            _chk(lambda a, ww, bb, e=eps: T.instance_norm(a, weight=ww, bias=bb, eps=e),
                 lambda a, ww, bb, e=eps: TF.instance_norm(a, weight=ww, bias=bb, eps=e),
                 [x, w, b])
        _chk(lambda a: T.instance_norm(a),
             lambda a: TF.instance_norm(a), [x])
    # eval 路径（use_input_stats=False，用给定 running 统计）
    x = rng.normal(size=(2, 3, 4, 5)).astype(np.float32)
    rm = rng.normal(size=(3,)).astype(np.float32)
    rv = rng.uniform(0.5, 1.5, size=(3,)).astype(np.float32)
    y1 = T.instance_norm(T.tensor(x.copy()), running_mean=rm, running_var=rv,
                         use_input_stats=False, eps=1e-5)
    y2 = TF.instance_norm(torch.from_numpy(x.copy()), running_mean=torch.from_numpy(rm),
                          running_var=torch.from_numpy(rv), use_input_stats=False, eps=1e-5)
    assert _rel(y1.to_numpy(), y2.numpy()) < 2e-5
    # 模块
    m = T.nn.InstanceNorm2d(3, affine=True, eps=1e-4)
    m2 = torch.nn.InstanceNorm2d(3, affine=True, eps=1e-4)
    with torch.no_grad():
        m2.weight.copy_(torch.from_numpy(np.asarray(m.weight.data)))
        m2.bias.copy_(torch.from_numpy(np.asarray(m.bias.data)))
    x4 = rng.normal(size=(2, 3, 4, 5)).astype(np.float32)
    np.testing.assert_allclose(m(T.tensor(x4.copy())).to_numpy(),
                               m2(torch.from_numpy(x4.copy())).detach().numpy(),
                               rtol=1e-5, atol=1e-5)


def test_conv_transpose1d_matches_torch_fwd_grad():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(2, 3, 7)).astype(np.float32)
    for kw in [dict(stride=1, padding=0),
               dict(stride=2, padding=1),
               dict(stride=2, padding=1, output_padding=1),
               dict(stride=3, padding=2, output_padding=2),
               dict(stride=1, padding=0, dilation=2)]:
        for groups in (1, 3):
            Cout = 6 if groups == 1 else 9
            w = rng.normal(size=(3, Cout // groups, 3)).astype(np.float32)
            b = rng.normal(size=(Cout,)).astype(np.float32)
            _chk(lambda a, ww, bb, k=kw, g=groups: T.conv_transpose1d(a, ww, bb, groups=g, **k),
                 lambda a, ww, bb, k=kw, g=groups: TF.conv_transpose1d(a, ww, bb, groups=g, **k),
                 [x, w, b])
    # nn.ConvTranspose1d 模块
    mod = T.nn.ConvTranspose1d(3, 5, 3, stride=2, padding=1, output_padding=1)
    x2 = rng.normal(size=(2, 3, 6)).astype(np.float32)
    ref = TF.conv_transpose1d(torch.from_numpy(x2.copy()),
                              torch.from_numpy(np.asarray(mod.weight.data)),
                              torch.from_numpy(np.asarray(mod.bias.data)),
                              stride=2, padding=1, output_padding=1)
    out = mod(T.tensor(x2.copy()))
    assert tuple(out.shape) == tuple(ref.shape)
    assert _rel(out.to_numpy(), ref.detach().numpy()) < 2e-5
    out.sum().backward()
    assert any(p.grad is not None for p in mod.parameters())
