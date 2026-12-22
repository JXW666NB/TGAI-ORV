# -*- coding: utf-8 -*-
"""R76 / M2: generic MoE routing (arbitrary E/top-k, softmax/sigmoid/softmax_topk, shared experts)."""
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


def _torch_moe(x, W, gate, K):
    E = W["router"].shape[0]
    z = x @ W["router"].T
    idx = torch.topk(z, K, dim=-1).indices
    sel = torch.gather(z, 1, idx)
    if gate == "softmax":
        p_all = torch.softmax(z, dim=-1)
        p = torch.gather(p_all, 1, idx)
    elif gate == "softmax_topk":
        p = torch.softmax(sel, dim=-1)
    elif gate == "sigmoid":
        p = torch.sigmoid(sel)
    else:
        raise ValueError(gate)
    out = torch.zeros_like(x)
    for k in range(K):
        for e in range(E):
            mask = idx[:, k] == e
            if not bool(mask.any()):
                continue
            xe = x[mask]
            h = TF.silu(xe @ W["gate"][e].T) * (xe @ W["up"][e].T)
            out[mask] = out[mask] + p[mask, k:k + 1] * (h @ W["down"][e].T)
    for g, u, d in W.get("shared", []):
        hs = TF.silu(x @ g.T) * (x @ u.T)
        out = out + hs @ d.T
    return out


def _check(gate, E, K, n_shared, seed):
    rng = np.random.default_rng(seed)
    n, D, FF = 6, 8, 12
    x_np = rng.normal(0, .3, (n, D)).astype(np.float32)
    W = {"router": rng.normal(0, .2, (E, D)).astype(np.float32),
         "gate": [rng.normal(0, .2, (FF, D)).astype(np.float32) for _ in range(E)],
         "up": [rng.normal(0, .2, (FF, D)).astype(np.float32) for _ in range(E)],
         "down": [rng.normal(0, .2, (D, FF)).astype(np.float32) for _ in range(E)]}
    m = T.nn.MoE(D, FF, E, top_k=K, gate=gate, n_shared=n_shared,
                 shared_d_ff=7 if n_shared else None)
    m.router.weight.data[...] = W["router"]
    for e in range(E):
        m.experts[e].gate.weight.data[...] = W["gate"][e]
        m.experts[e].up.weight.data[...] = W["up"][e]
        m.experts[e].down.weight.data[...] = W["down"][e]
    W["shared"] = []
    for i in range(n_shared):
        g = rng.normal(0, .2, (7, D)).astype(np.float32)
        u = rng.normal(0, .2, (7, D)).astype(np.float32)
        d = rng.normal(0, .2, (D, 7)).astype(np.float32)
        m.shared_experts[i].gate.weight.data[...] = g
        m.shared_experts[i].up.weight.data[...] = u
        m.shared_experts[i].down.weight.data[...] = d
        W["shared"].append((g, u, d))
    xo = T.tensor(x_np.copy(), requires_grad=True)
    yo = m(xo)
    (yo * yo).sum().backward()
    xt = torch.from_numpy(x_np.copy()).requires_grad_(True)
    Wt = {"router": torch.from_numpy(W["router"]).requires_grad_(True),
          "gate": [torch.from_numpy(a).requires_grad_(True) for a in W["gate"]],
          "up": [torch.from_numpy(a).requires_grad_(True) for a in W["up"]],
          "down": [torch.from_numpy(a).requires_grad_(True) for a in W["down"]],
          "shared": [(torch.from_numpy(g).requires_grad_(True),
                      torch.from_numpy(u).requires_grad_(True),
                      torch.from_numpy(d).requires_grad_(True)) for g, u, d in W["shared"]]}
    yt = _torch_moe(xt, Wt, gate, K)
    (yt * yt).sum().backward()
    assert yo.shape == tuple(yt.shape)
    assert _rel(yo.data, yt.detach().numpy()) <= 2e-5, (gate, E, K, n_shared)
    assert _rel(xo.grad.data, xt.grad.numpy()) <= 5e-5, (gate, E, K, "xgrad")
    assert _rel(m.router.weight.grad.data, Wt["router"].grad.numpy()) <= 5e-5
    for e in range(E):
        for nm in ("gate", "up", "down"):
            g = getattr(m.experts[e], nm).weight.grad
            tg = Wt[nm][e].grad
            if g is None:      # 该专家在 top-k 中从未被选中（ORV 不产生梯度对象）
                assert tg is None or float(tg.abs().max()) == 0.0, (gate, E, K, e, nm, "unused expert")
                continue
            assert tg is not None
            assert _rel(g.data, tg.numpy()) <= 5e-5, (gate, E, K, e, nm)
    for i in range(n_shared):
        for j, nm in enumerate(("gate", "up", "down")):
            og = getattr(m.shared_experts[i], nm).weight.grad.data
            assert _rel(og, Wt["shared"][i][j].grad.numpy()) <= 5e-5, (gate, n_shared, i, nm)


@pytest.mark.parametrize("gate,E,K,n_shared,seed", [
    ("softmax", 5, 3, 0, 0),
    ("softmax", 3, 1, 1, 1),
    ("sigmoid", 5, 3, 0, 2),
    ("sigmoid", 4, 2, 1, 3),
    ("softmax_topk", 7, 4, 0, 4),
    ("softmax_topk", 6, 2, 1, 5),
])
def test_moe_generic_e_topk_parity(gate, E, K, n_shared, seed):
    _check(gate, E, K, n_shared, seed)
