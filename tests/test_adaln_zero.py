# -*- coding: utf-8 -*-
"""R77 / M2: AdaLN-Zero adaptive modulation layer parity (torch reference, CPU)."""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402

torch = pytest.importorskip("torch")
import torch.nn.functional as TF  # noqa: E402


def _rel(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return float(np.abs(a - b).max()) / max(1e-9, float(np.abs(b).max()))


def _torch_adaln(x, cond, W, b, eps):
    D = x.shape[-1]
    h = TF.layer_norm(x, (D,), weight=None, bias=None, eps=eps)
    m = cond @ W.T + b
    shift, scale, gate = m.chunk(3, dim=-1)
    return h * (1 + scale) + shift, gate


def test_adaln_zero_init_identity_and_shapes():
    rng = np.random.default_rng(0)
    B, S, D = 2, 3, 8
    ad = T.nn.AdaLNZero(D, eps=1e-6)
    x = T.tensor(rng.normal(0, .5, (B, S, D)).astype(np.float32))
    for cshape in ((B, S, D), (B, 1, D)):
        cond = T.tensor(rng.normal(0, .5, cshape).astype(np.float32))
        mod, gate = ad(x, cond)
        ref = TF.layer_norm(torch.from_numpy(x.data), (D,), weight=None, bias=None, eps=1e-6)
        assert mod.shape == (B, S, D) and gate.shape == cshape
        assert _rel(mod.data, ref.numpy()) <= 1e-5
        assert float(np.abs(gate.data).max()) == 0.0
    with pytest.raises(ValueError, match="x 最后一维"):
        ad(T.tensor(np.zeros((B, S, D + 1), np.float32)), T.tensor(np.zeros((B, S, D), np.float32)))
    with pytest.raises(ValueError, match="cond 最后一维"):
        ad(x, T.tensor(np.zeros((B, S, D + 1), np.float32)))


def test_adaln_modulation_and_grads_match_torch():
    rng = np.random.default_rng(1)
    B, S, D = 2, 3, 6
    ad = T.nn.AdaLNZero(D, eps=1e-5, zero_init=False)
    Wn = rng.normal(0, .2, (3 * D, D)).astype(np.float32)
    bn = rng.normal(0, .2, (3 * D,)).astype(np.float32)
    ad.mod.weight.data[...] = Wn
    ad.mod.bias.data[...] = bn
    xn = rng.normal(0, .5, (B, S, D)).astype(np.float32)
    cn = rng.normal(0, .5, (B, 1, D)).astype(np.float32)
    un = rng.normal(0, .5, (B, S, D)).astype(np.float32)
    rn = rng.normal(0, .5, (B, S, D)).astype(np.float32)
    x = T.tensor(xn.copy(), requires_grad=True); cond = T.tensor(cn.copy(), requires_grad=True)
    mod, gate = ad(x, cond)
    upd = T.tensor(un.copy(), requires_grad=True); res = T.tensor(rn.copy(), requires_grad=True)
    y = T.apply_adaln_gate(res, upd + mod, gate)
    (y * y).sum().backward()
    tx = torch.from_numpy(xn.copy()).requires_grad_(True)
    tc = torch.from_numpy(cn.copy()).requires_grad_(True)
    tw = torch.from_numpy(Wn.copy()).requires_grad_(True)
    tb = torch.from_numpy(bn.copy()).requires_grad_(True)
    tu = torch.from_numpy(un.copy()).requires_grad_(True)
    tr = torch.from_numpy(rn.copy()).requires_grad_(True)
    tmod, tgate = _torch_adaln(tx, tc, tw, tb, 1e-5)
    ty = tr + tgate * (tu + tmod)
    (ty * ty).sum().backward()
    assert _rel(mod.data, tmod.detach().numpy()) <= 2e-5
    assert _rel(gate.data, tgate.detach().numpy()) <= 2e-5
    assert _rel(y.data, ty.detach().numpy()) <= 2e-5
    for nm, og, tg in (("x", x.grad, tx.grad), ("cond", cond.grad, tc.grad),
                       ("W", ad.mod.weight.grad, tw.grad), ("b", ad.mod.bias.grad, tb.grad),
                       ("upd", upd.grad, tu.grad), ("res", res.grad, tr.grad)):
        assert _rel(og.data, tg.numpy()) <= 5e-5, (nm, _rel(og.data, tg.numpy()))
