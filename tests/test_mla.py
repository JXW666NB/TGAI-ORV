# -*- coding: utf-8 -*-
"""R56 / M2: generic DeepSeek-style MLA block parity with a torch reference (CPU)."""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))

import tgai_go.train as T  # noqa: E402
from tgai_go.train.qwen import rope_tables  # noqa: E402

torch = pytest.importorskip("torch")
import torch.nn.functional as TF  # noqa: E402


def _rel(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return float(np.abs(a - b).max()) / max(1e-9, float(np.abs(b).max()))


def _rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def torch_mla(x, m, P, theta):
    """Reference mirror of mla.MLA using torch SDPA; P = dict of torch leaf weights."""
    B, S, D = x.shape
    H = m.n_heads
    dn, dr, dv = m.qk_nope_head_dim, m.qk_rope_head_dim, m.v_head_dim
    h = x.reshape(B * S, D)
    if m.q_lora_rank is not None:
        q = _rms(h @ P["W_dq"].T, P["q_a_ln"], m.eps) @ P["W_uq"].T
    else:
        q = h @ P["W_uq"].T
    q = q.reshape(B, S, H, dn + dr)
    q_nope, q_pe = q[..., :dn], q[..., dn:]
    kv = h @ P["W_dkv"].T
    kv_lat = _rms(kv[:, :m.kv_lora_rank], P["kv_a_ln"], m.eps)
    k_pe = kv[:, m.kv_lora_rank:]
    kvb = (kv_lat @ P["W_ukv"].T).reshape(B, S, H, dn + dv)
    k_nope, v = kvb[..., :dn], kvb[..., dn:]
    cos, sin = rope_tables(S, dr, theta)
    cos = torch.from_numpy(cos.astype(np.float32)); sin = torch.from_numpy(sin.astype(np.float32))
    qh = dr // 2
    def rope(t):
        rot = torch.cat([-t[..., qh:], t[..., :qh]], -1)
        if t.dim() == 4:      # [B,S,H,dr]
            return t * cos[None, :, None, :] + rot * sin[None, :, None, :]
        if t.dim() == 2:      # [B*S, dr]
            return t * cos.repeat(B, 1) + rot * sin.repeat(B, 1)
        return t * cos[None, :, :] + rot * sin[None, :, :]   # [B,S,dr]
    q_pe = rope(q_pe)
    k_pe = rope(k_pe).reshape(B, S, dr).unsqueeze(2).expand(-1, -1, H, -1)
    qc = torch.cat([q_nope, q_pe], -1).permute(0, 2, 1, 3).reshape(B * H, S, dn + dr)
    kc = torch.cat([k_nope, k_pe], -1).permute(0, 2, 1, 3).reshape(B * H, S, dn + dr)
    vv = v.permute(0, 2, 1, 3).reshape(B * H, S, dv)
    if m.sink_logits is not None:
        scores = (qc @ kc.transpose(-1, -2)) / (float(dn + dr) ** 0.5)
        mask = torch.triu(torch.full((S, S), -1e9, dtype=x.dtype), 1)
        scores = scores + mask
        sink_bh = P["sink_logits"].repeat(B).reshape(B * H, 1, 1).expand(-1, S, -1)
        probs = torch.softmax(torch.cat([scores, sink_bh], -1), -1)
        v_aug = torch.cat([vv, torch.zeros(B * H, 1, dv, dtype=x.dtype)], 1)
        o = probs @ v_aug
    else:
        o = TF.scaled_dot_product_attention(qc, kc, vv, is_causal=True)
    o = o.reshape(B, H, S, dv).permute(0, 2, 1, 3).reshape(B * S, H * dv)
    if m.W_gate is not None:
        o = o * torch.sigmoid(h @ P["W_gate"].T)
    return (o @ P["W_o"].T).reshape(B, S, m.out_dim)


def _run_case(q_lora_rank, gated=False, sink=False):
    m = T.MLA(16, 2, kv_lora_rank=6, q_lora_rank=q_lora_rank,
              qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=4, seed=3,
              gated=gated, sink=sink)
    P = {}
    for name in ("W_dq", "W_gate", "W_uq", "W_dkv", "W_ukv", "W_o", "sink_logits"):
        w = getattr(m, name)
        if w is not None:
            P[name] = torch.from_numpy(np.asarray(w.data, np.float32).copy()).requires_grad_(True)
    for name in ("q_a_ln", "kv_a_ln"):
        mod = getattr(m, name)
        if mod is not None:
            P[name] = torch.from_numpy(np.asarray(mod.weight.data, np.float32).copy()).requires_grad_(True)
    rng = np.random.default_rng(7)
    x = rng.normal(0, 0.5, (2, 5, 16)).astype(np.float32)
    xt = T.tensor(x.copy(), requires_grad=True)
    y = m(xt)
    (y * y).sum().backward()
    xr = torch.from_numpy(x.copy()).requires_grad_(True)
    yr = torch_mla(xr, m, P, m.rope_theta)
    (yr * yr).sum().backward()
    assert y.shape == tuple(yr.shape)
    assert _rel(y.data, yr.detach().numpy()) <= 2e-5, _rel(y.data, yr.detach().numpy())
    assert _rel(xt.grad.data, xr.grad.numpy()) <= 2e-5, _rel(xt.grad.data, xr.grad.numpy())
    for name, wt in P.items():
        ours = getattr(m, name)
        gw = ours.weight.grad if hasattr(ours, "weight") else ours.grad
        assert gw is not None, name
        assert _rel(gw.data, wt.grad.numpy()) <= 2e-4, (name, _rel(gw.data, wt.grad.numpy()))


@pytest.mark.parametrize("q_lora_rank,gated,sink", [(8, False, False), (None, False, False),
                                                     (8, True, False), (8, False, True)])
def test_mla_forward_and_grad_match_torch(q_lora_rank, gated, sink):
    _run_case(q_lora_rank, gated, sink)


def test_mla_single_token_and_validation():
    m = T.MLA(8, 2, kv_lora_rank=4, q_lora_rank=None,
              qk_nope_head_dim=2, qk_rope_head_dim=2, v_head_dim=2, seed=1)
    x = T.tensor(np.zeros((1, 1, 8), np.float32), requires_grad=True)
    y = m(x)
    assert tuple(y.shape) == (1, 1, 8)
    y.sum().backward()
    assert x.grad is not None and tuple(x.grad.shape) == (1, 1, 8)
    with pytest.raises(ValueError, match="3D|期望"):
        m(T.tensor(np.zeros((2, 8), np.float32)))
    with pytest.raises(ValueError, match="d_model"):
        m(T.tensor(np.zeros((1, 2, 7), np.float32)))
