# -*- coding: utf-8 -*-
"""R74 / M2: selective SSM (Mamba-style) recurrence parity vs torch loop reference."""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402

torch = pytest.importorskip("torch")


def _rel(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return float(np.abs(a - b).max()) / max(1e-9, float(np.abs(b).max()))


def torch_ssm(x, dt, A, B, C, D, s0):
    Bsz, S, H, Dd = x.shape
    N = B.shape[-1]
    h = torch.zeros(Bsz, H, Dd, N) if s0 is None else s0
    A_scalar = (A.ndim == 1)
    A = A.reshape(H, 1) if A_scalar else A
    Dv = None if D is None else (D.reshape(H, 1) if D.ndim == 1 else D)
    ys = []
    for t in range(S):
        dt_t = dt[:, t].reshape(Bsz, H, 1, 1)
        A4 = A.reshape(1, H, 1, 1) if A_scalar else A.reshape(1, H, Dd, 1)
        a = torch.exp(dt_t * A4)
        h = a * h + (dt_t * B[:, t].reshape(Bsz, H, 1, N)) * x[:, t].reshape(Bsz, H, Dd, 1)
        y = (h * C[:, t].reshape(Bsz, H, 1, N)).sum(-1)
        if Dv is not None:
            y = y + Dv.reshape(1, H, Dd) * x[:, t]
        ys.append(y.reshape(Bsz, 1, H, Dd))
    return torch.cat(ys, dim=1), h


def test_selective_ssm_forward_grads_match_torch():
    rng = np.random.default_rng(0)
    Bs, S, H, Dd, N = 2, 4, 2, 3, 2
    xn = rng.normal(0, .5, (Bs, S, H, Dd)).astype(np.float32)
    dtn = rng.uniform(.1, 1.0, (Bs, S, H)).astype(np.float32)
    An = -np.exp(rng.normal(0, .5, (H, Dd))).astype(np.float32)
    Bn = rng.normal(0, .5, (Bs, S, H, N)).astype(np.float32)
    Cn = rng.normal(0, .5, (Bs, S, H, N)).astype(np.float32)
    Dn = rng.normal(0, .5, (H, Dd)).astype(np.float32)
    s0n = rng.normal(0, .2, (Bs, H, Dd, N)).astype(np.float32)
    x = T.tensor(xn.copy(), requires_grad=True); dt = T.tensor(dtn.copy(), requires_grad=True)
    A = T.tensor(An.copy(), requires_grad=True); BB = T.tensor(Bn.copy(), requires_grad=True)
    CC = T.tensor(Cn.copy(), requires_grad=True); DD = T.tensor(Dn.copy(), requires_grad=True)
    s0 = T.tensor(s0n.copy(), requires_grad=True)
    y, h = T.selective_ssm(x, dt, A, BB, CC, DD, s0)
    (y * y).sum().backward()
    tx = torch.from_numpy(xn.copy()).requires_grad_(True)
    tdt = torch.from_numpy(dtn.copy()).requires_grad_(True)
    tA = torch.from_numpy(An.copy()).requires_grad_(True)
    tB = torch.from_numpy(Bn.copy()).requires_grad_(True)
    tC = torch.from_numpy(Cn.copy()).requires_grad_(True)
    tD = torch.from_numpy(Dn.copy()).requires_grad_(True)
    ts = torch.from_numpy(s0n.copy()).requires_grad_(True)
    ty, th = torch_ssm(tx, tdt, tA, tB, tC, tD, ts)
    (ty * ty).sum().backward()
    assert y.shape == tuple(ty.shape) and h.shape == tuple(th.shape)
    assert _rel(y.data, ty.detach().numpy()) <= 2e-5
    assert _rel(h.data, th.detach().numpy()) <= 2e-5
    for nm, og, tg in (("x", x.grad, tx.grad), ("dt", dt.grad, tdt.grad),
                       ("A", A.grad, tA.grad), ("B", BB.grad, tB.grad),
                       ("C", CC.grad, tC.grad), ("D", DD.grad, tD.grad),
                       ("s0", s0.grad, ts.grad)):
        assert _rel(og.data, tg.numpy()) <= 5e-5, (nm, _rel(og.data, tg.numpy()))


def test_selective_ssm_scalar_A_no_D_and_validation():
    rng = np.random.default_rng(1)
    Bs, S, H, Dd, N = 1, 3, 2, 2, 2
    xn = rng.normal(0, .5, (Bs, S, H, Dd)).astype(np.float32)
    dtn = rng.uniform(.1, 1., (Bs, S, H)).astype(np.float32)
    An = -np.exp(rng.normal(0, .3, (H,))).astype(np.float32)
    Bn = rng.normal(0, .5, (Bs, S, H, N)).astype(np.float32)
    Cn = rng.normal(0, .5, (Bs, S, H, N)).astype(np.float32)
    y, h = T.selective_ssm(T.tensor(xn), T.tensor(dtn), T.tensor(An), T.tensor(Bn), T.tensor(Cn))
    ty, th = torch_ssm(torch.from_numpy(xn), torch.from_numpy(dtn), torch.from_numpy(An),
                       torch.from_numpy(Bn), torch.from_numpy(Cn), None, None)
    assert _rel(y.data, ty.numpy()) <= 2e-5 and _rel(h.data, th.numpy()) <= 2e-5
    with pytest.raises(ValueError, match="\\[B,S,H\\]"):
        T.selective_ssm(T.tensor(xn), T.tensor(dtn[:, :-1]), T.tensor(An), T.tensor(Bn), T.tensor(Cn))
    with pytest.raises(ValueError, match="A 需要"):
        T.selective_ssm(T.tensor(xn), T.tensor(dtn), T.tensor(np.zeros((3, 3), np.float32)),
                        T.tensor(Bn), T.tensor(Cn))
    with pytest.raises(ValueError, match="initial_state"):
        T.selective_ssm(T.tensor(xn), T.tensor(dtn), T.tensor(An), T.tensor(Bn), T.tensor(Cn),
                        initial_state=T.tensor(np.zeros((1, 2, 1, 1), np.float32)))
