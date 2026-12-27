# -*- coding: utf-8 -*-
"""R230: conv_transpose1d 快路径（余数类分解）—— 多配置 fwd + x/w/b 梯度 vs torch 2.13 CPU。"""
import itertools

import numpy as np
import pytest

import tgai_go.train as T

torch = pytest.importorskip("torch")
import torch.nn.functional as TF  # noqa: E402


def _rel(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(1e-9, float(np.abs(b).max())))


def _chk(fn_orv, fn_torch, arrays, tol=2e-5, grad_tol=5e-4):
    rng = np.random.default_rng(123)
    ts = [T.tensor(a.copy(), requires_grad=True) for a in arrays]
    rs = [torch.from_numpy(a.copy()).requires_grad_(True) for a in arrays]
    y = fn_orv(*ts)
    r = fn_torch(*rs)
    assert tuple(y.shape) == tuple(r.shape)
    assert _rel(y.to_numpy(), r.detach().numpy()) < tol
    gw = rng.normal(size=tuple(r.shape)).astype(np.float32)
    (y * T.tensor(gw.copy())).sum().backward()
    r.backward(torch.from_numpy(gw.copy()))
    for t, q in zip(ts, rs):
        if q.grad is None:
            assert t.grad is None
            continue
        assert _rel(t.grad, q.grad.detach().numpy()) < grad_tol


_CFGS = []
for s, p, k, d, g, op in itertools.product((1, 2, 3, 4), (0, 1, 2), (1, 2, 3),
                                           (1, 2), (1, 2), (0, 1)):
    if op >= max(s, d):
        continue
    # 抽样：避免全部 200+ 组合；保留所有 stride/op/groups/dilation 组合的代表
    if (s + p + k + d + g + op) % 3 != 0:
        continue
    _CFGS.append((s, p, k, d, g, op))


@pytest.mark.parametrize("s,p,k,d,g,op", _CFGS)
def test_conv_transpose1d_fast_path_matches_torch(s, p, k, d, g, op):
    rng = np.random.default_rng(s * 100 + p * 10 + k + d * 3 + g)
    N, Cin, L = 2, 6, 9
    Cout = 8 if g == 1 else 12
    x = rng.normal(size=(N, Cin, L)).astype(np.float32)
    w = rng.normal(size=(Cin, Cout // g, k)).astype(np.float32)
    b = rng.normal(size=(Cout,)).astype(np.float32)
    kw = dict(stride=s, padding=p, output_padding=op, groups=g, dilation=d)
    try:
        r0 = TF.conv_transpose1d(torch.from_numpy(x), torch.from_numpy(w),
                                 torch.from_numpy(b), **kw)
    except Exception:                                     # torch 拒绝的配置不测
        pytest.skip("torch rejects config")
    assert r0.numel() > 0
    _chk(lambda a, ww, bb: T.conv_transpose1d(a, ww, bb, **kw),
         lambda a, ww, bb: TF.conv_transpose1d(a, ww, bb, **kw),
         [x, w, b])


def test_conv_transpose1d_fast_path_large_shapes():
    """较大的长度/通道（多 tap、多余数类、非整除尾部）也要与 torch 对齐。"""
    rng = np.random.default_rng(9)
    x = rng.normal(size=(2, 8, 25)).astype(np.float32)
    for kw in [dict(stride=2, padding=1),
               dict(stride=2, padding=1, output_padding=1),
               dict(stride=4, padding=2, output_padding=1),
               dict(stride=3, padding=1, groups=2, dilation=2)]:
        g = kw.get("groups", 1)
        w = rng.normal(size=(8, 12 // g, 4)).astype(np.float32)
        b = rng.normal(size=(12,)).astype(np.float32)
        _chk(lambda a, ww, bb, kk=kw: T.conv_transpose1d(a, ww, bb, **kk),
             lambda a, ww, bb, kk=kw: TF.conv_transpose1d(a, ww, bb, **kk),
             [x, w, b])


def test_conv_transpose1d_fast_path_rejects_bad_output_padding():
    x = np.zeros((1, 2, 4), np.float32)
    w = np.zeros((2, 3, 3), np.float32)
    with pytest.raises(ValueError):
        T.conv_transpose1d(T.tensor(x), T.tensor(w), stride=2, output_padding=2)
