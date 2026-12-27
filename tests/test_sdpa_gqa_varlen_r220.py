# -*- coding: utf-8 -*-
"""R220: SDPA enable_gqa + varlen_attention (packed block-diagonal, no SxS mask) vs torch."""
import numpy as np
import pytest

import tgai_go.train as T

torch = pytest.importorskip("torch")
import torch.nn.functional as TF  # noqa: E402


def _rel(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return float(np.abs(a - b).max()) / max(1e-9, float(np.abs(b).max()))


def _torch_varlen(q, k, v, cu, causal, enable_gqa=False):
    """Reference: per-segment torch SDPA on [T,H,D] packed tensors."""
    if enable_gqa and k.shape[1] != q.shape[1]:
        rep = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    outs = []
    for i in range(len(cu) - 1):
        s, e = cu[i], cu[i + 1]
        if e <= s:
            continue
        o = TF.scaled_dot_product_attention(q[s:e].transpose(0, 1),
                                            k[s:e].transpose(0, 1),
                                            v[s:e].transpose(0, 1),
                                            is_causal=causal)
        outs.append(o.transpose(0, 1))
    return torch.cat(outs, 0)


def test_sdpa_enable_gqa_matches_torch_fwd_and_grad():
    rng = np.random.default_rng(0)
    B, Hq, Hkv, S, D = 2, 4, 2, 5, 8
    q = (rng.normal(size=(B, Hq, S, D)) * 0.3).astype(np.float32)
    k = (rng.normal(size=(B, Hkv, S, D)) * 0.3).astype(np.float32)
    v = (rng.normal(size=(B, Hkv, S, D)) * 0.3).astype(np.float32)
    for causal in (False, True):
        for scale in (None, 0.5):
            qt = T.tensor(q.copy(), requires_grad=True)
            kt = T.tensor(k.copy(), requires_grad=True)
            vt = T.tensor(v.copy(), requires_grad=True)
            o = T.functional.scaled_dot_product_attention(qt, kt, vt, causal=causal,
                                                          scale=scale, enable_gqa=True)
            (o * o).sum().backward()

            qr = torch.from_numpy(q.copy()).requires_grad_(True)
            kr = torch.from_numpy(k.copy()).requires_grad_(True)
            vr = torch.from_numpy(v.copy()).requires_grad_(True)
            orr = TF.scaled_dot_product_attention(qr, kr, vr, is_causal=causal,
                                                  scale=scale, enable_gqa=True)
            (orr * orr).sum().backward()

            assert _rel(o.to_numpy(), orr.detach().numpy()) < 2e-5
            assert _rel(qt.grad, qr.grad.numpy()) < 2e-5
            assert _rel(kt.grad, kr.grad.numpy()) < 2e-5
            assert _rel(vt.grad, vr.grad.numpy()) < 2e-5


def test_sdpa_enable_gqa_bad_heads_raises():
    q = T.tensor(np.zeros((1, 6, 2, 4), np.float32))
    k = T.tensor(np.zeros((1, 4, 2, 4), np.float32))
    v = T.tensor(np.zeros((1, 4, 2, 4), np.float32))
    try:
        T.functional.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_varlen_attention_matches_torch_per_segment_fwd_and_grad():
    rng = np.random.default_rng(1)
    cu = [0, 3, 3, 7, 11]          # one empty segment
    Tlen, Hq, Hkv, D = cu[-1], 3, 3, 8
    q = (rng.normal(size=(Tlen, Hq, D)) * 0.3).astype(np.float32)
    k = (rng.normal(size=(Tlen, Hkv, D)) * 0.3).astype(np.float32)
    v = (rng.normal(size=(Tlen, Hkv, D)) * 0.3).astype(np.float32)
    for causal in (True, False):
        qt = T.tensor(q.copy(), requires_grad=True)
        kt = T.tensor(k.copy(), requires_grad=True)
        vt = T.tensor(v.copy(), requires_grad=True)
        o = T.varlen_attention(qt, kt, vt, cu, causal=causal)
        (o * o).sum().backward()

        qr = torch.from_numpy(q.copy()).requires_grad_(True)
        kr = torch.from_numpy(k.copy()).requires_grad_(True)
        vr = torch.from_numpy(v.copy()).requires_grad_(True)
        orr = _torch_varlen(qr, kr, vr, cu, causal)
        (orr * orr).sum().backward()

        assert tuple(o.shape) == (Tlen, Hq, D)
        assert _rel(o.to_numpy(), orr.detach().numpy()) < 2e-5
        assert _rel(qt.grad, qr.grad.numpy()) < 2e-5
        assert _rel(kt.grad, kr.grad.numpy()) < 2e-5
        assert _rel(vt.grad, vr.grad.numpy()) < 2e-5


def test_varlen_attention_gqa_and_causal_isolation():
    rng = np.random.default_rng(2)
    cu = [0, 4, 9]
    Tlen, Hq, Hkv, D = 9, 4, 2, 4
    q = (rng.normal(size=(Tlen, Hq, D)) * 0.3).astype(np.float32)
    k = (rng.normal(size=(Tlen, Hkv, D)) * 0.3).astype(np.float32)
    v = (rng.normal(size=(Tlen, Hkv, D)) * 0.3).astype(np.float32)
    qt = T.tensor(q.copy(), requires_grad=True)
    kt = T.tensor(k.copy(), requires_grad=True)
    vt = T.tensor(v.copy(), requires_grad=True)
    o = T.varlen_attention(qt, kt, vt, cu, causal=True, enable_gqa=True)
    (o * o).sum().backward()

    qr = torch.from_numpy(q.copy()).requires_grad_(True)
    kr = torch.from_numpy(k.copy()).requires_grad_(True)
    vr = torch.from_numpy(v.copy()).requires_grad_(True)
    orr = _torch_varlen(qr, kr, vr, cu, True, enable_gqa=True)
    (orr * orr).sum().backward()
    assert _rel(o.to_numpy(), orr.detach().numpy()) < 2e-5
    assert _rel(qt.grad, qr.grad.numpy()) < 2e-5

    # segment isolation: perturbing tokens of segment 2 must not change segment 1 outputs
    v2 = v.copy(); v2[4:] += 5.0
    o2 = T.varlen_attention(T.tensor(q.copy()), T.tensor(k.copy()), T.tensor(v2),
                            cu, causal=True, enable_gqa=True)
    np.testing.assert_allclose(o2.to_numpy()[:4], o.to_numpy()[:4], atol=1e-6)


def test_varlen_attention_bad_cu_seqlens_raises():
    q = T.tensor(np.zeros((5, 2, 4), np.float32))
    k = T.tensor(np.zeros((5, 2, 4), np.float32))
    v = T.tensor(np.zeros((5, 2, 4), np.float32))
    for bad in ([0, 3], [0, 3, 9], [1, 5], [0, 4, 2, 5]):
        try:
            T.varlen_attention(q, k, v, bad)
            raise AssertionError("expected ValueError for %r" % (bad,))
        except ValueError:
            pass
