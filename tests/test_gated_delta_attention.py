# -*- coding: utf-8 -*-
"""R67 / M2: gated delta-rule linear attention parity with a torch loop reference."""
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


def torch_gda(q, k, v, alpha, beta, s0):
    B, S, H, Dk = q.shape
    Dv = v.shape[-1]
    st = torch.zeros(B, H, Dk, Dv) if s0 is None else s0
    outs = []
    for t in range(S):
        kt = k[:, t].unsqueeze(-1)                 # [B,H,Dk,1]
        vt = v[:, t].unsqueeze(-2)                 # [B,H,1,Dv]
        qt = q[:, t].unsqueeze(-2)                 # [B,H,1,Dk]
        at = 1.0 if alpha is None else alpha[:, t].reshape(B, H, 1, 1)
        bt = 1.0 if beta is None else beta[:, t].reshape(B, H, 1, 1)
        pred = st.transpose(-1, -2) @ kt            # [B,H,Dv,1]
        err = vt - at * pred.transpose(-1, -2)     # [B,H,1,Dv]
        st = at * st + bt * (kt @ err)             # [B,H,Dk,Dv]
        outs.append(qt @ st)                       # [B,H,1,Dv]
    return torch.cat(outs, dim=2).permute(0, 2, 1, 3), st


def test_gated_delta_attention_forward_and_grads_match_torch():
    rng = np.random.default_rng(0)
    B, S, H, Dk, Dv = 2, 5, 2, 3, 4
    q = T.tensor(rng.normal(0, .5, (B, S, H, Dk)).astype(np.float32), requires_grad=True)
    k = T.tensor(rng.normal(0, .5, (B, S, H, Dk)).astype(np.float32), requires_grad=True)
    v = T.tensor(rng.normal(0, .5, (B, S, H, Dv)).astype(np.float32), requires_grad=True)
    al = 1.0 / (1.0 + np.exp(-rng.normal(0, 1, (B, S, H)))).astype(np.float32)
    be = 1.0 / (1.0 + np.exp(-rng.normal(0, 1, (B, S, H)))).astype(np.float32)
    alpha = T.tensor(al.copy(), requires_grad=True)
    beta = T.tensor(be.copy(), requires_grad=True)
    s0n = rng.normal(0, .2, (B, H, Dk, Dv)).astype(np.float32)
    s0 = T.tensor(s0n.copy(), requires_grad=True)
    o, st = T.gated_delta_attention(q, k, v, alpha, beta, s0)
    (o * o).sum().backward()
    tq = torch.from_numpy(q.data.copy()).requires_grad_(True)
    tk = torch.from_numpy(k.data.copy()).requires_grad_(True)
    tv = torch.from_numpy(v.data.copy()).requires_grad_(True)
    tal = torch.from_numpy(al.copy()).requires_grad_(True)
    tbe = torch.from_numpy(be.copy()).requires_grad_(True)
    ts0 = torch.from_numpy(s0n.copy()).requires_grad_(True)
    to, tst = torch_gda(tq, tk, tv, tal, tbe, ts0)
    (to * to).sum().backward()
    assert o.shape == tuple(to.shape) and st.shape == tuple(tst.shape)
    assert _rel(o.data, to.detach().numpy()) <= 2e-5
    assert _rel(st.data, tst.detach().numpy()) <= 2e-5
    for name, og, tg in (("q", q.grad, tq.grad), ("k", k.grad, tk.grad), ("v", v.grad, tv.grad),
                         ("alpha", alpha.grad, tal.grad), ("beta", beta.grad, tbe.grad),
                         ("s0", s0.grad, ts0.grad)):
        assert _rel(og.data, tg.numpy()) <= 5e-5, (name, _rel(og.data, tg.numpy()))


def test_gated_delta_attention_no_gates_and_validation():
    rng = np.random.default_rng(1)
    B, S, H, Dk, Dv = 1, 4, 2, 3, 2
    q = T.tensor(rng.normal(0, .5, (B, S, H, Dk)).astype(np.float32))
    k = T.tensor(rng.normal(0, .5, (B, S, H, Dk)).astype(np.float32))
    v = T.tensor(rng.normal(0, .5, (B, S, H, Dv)).astype(np.float32))
    o, st = T.gated_delta_attention(q, k, v)
    to, tst = torch_gda(torch.from_numpy(q.data.copy()), torch.from_numpy(k.data.copy()),
                        torch.from_numpy(v.data.copy()), None, None, None)
    assert _rel(o.data, to.numpy()) <= 2e-5 and _rel(st.data, tst.numpy()) <= 2e-5
    with pytest.raises(ValueError, match="4D"):
        T.gated_delta_attention(T.tensor(np.zeros((2, 3), np.float32)), k, v)
    with pytest.raises(ValueError, match="q/k"):
        T.gated_delta_attention(q, k[:, :, :, :2], v)
    with pytest.raises(ValueError, match="alpha"):
        T.gated_delta_attention(q, k, v, alpha=T.tensor(np.zeros((B, S, H + 1), np.float32)))
    with pytest.raises(ValueError, match="initial_state"):
        T.gated_delta_attention(q, k, v, initial_state=T.tensor(np.zeros((B, H, 1, 1), np.float32)))
