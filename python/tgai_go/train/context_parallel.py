# -*- coding: utf-8 -*-
"""M4 / R101: context-parallel (ring attention) blockwise online-softmax reference.

Single-process math reference for the ring-attention algorithm (long-context CP):

* The sequence is split into ``world`` contiguous blocks.  "rank r" owns query
  block r and computes its output rows against ALL key/value blocks, visiting
  them in **ring order** ``ring_kv_order(r, world) = [(r - t) % world]``.
* Each KV block is consumed with an **online softmax**: running row max ``m``,
  running normaliser ``l`` and running weighted value ``acc`` are rescaled by
  ``alpha = exp(m_old - m_new)`` whenever a block raises the row max.
  Cost is O(S * block) working memory instead of materialising the full S×S
  score matrix; that is the property context parallelism relies on.
* Causal masking is block-aware: blocks after the query block are skipped
  entirely; the diagonal block applies an upper-triangular mask.

Limitations (not claimed): only a single 2-D head ``[S, D]``; the "ring" is
simulated by block order in one process (no multi-process KV transport / p2p /
overlap), ORV autograd handles forward+backward because all blocks are local.
"""
import math

import numpy as np

__all__ = ["ring_kv_order", "ring_blockwise_attention",
           "ring_attention_same_math_selftest"]


def ring_kv_order(rank, world):
    """Order in which rank ``rank`` visits KV blocks: (rank - t) % world, t=0..W-1."""
    rank, world = int(rank), int(world)
    if world < 1 or not (0 <= rank < world):
        raise ValueError("rank=%r world=%r 非法" % (rank, world)
                         + "。修法：要求 world >= 1 且 0 <= rank < world")
    return [(rank - t) % world for t in range(world)]


def ring_blockwise_attention(q, k, v, world, causal=True, scale=None):
    """Blockwise online-softmax attention with ring KV-block order (ORV autograd).

    q, k, v: ORV Tensors of shape [S, D] (single head).  ``world`` must divide S.
    Returns out [S, D].  Differentiable via ORV autograd (dq/dk/dv).
    """
    import tgai_go.train as T
    S, D = int(q.shape[-2]), int(q.shape[-1])
    world = int(world)
    if world < 1:
        raise ValueError("world 必须 >= 1" + "。修法：至少 1 个块（world=1 等于普通 attention）")
    if S % world != 0:
        raise ValueError("seq %d 不能被 world=%d 整除" % (S, world)
                         + "。修法：把序列 pad 到 world 的倍数，或换 world")
    bs = S // world
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    outs = []
    for r in range(world):
        qr = q[r * bs:(r + 1) * bs]
        mrun = lrun = acc = None
        for j in ring_kv_order(r, world):
            if causal and j > r:          # future blocks: skipped completely
                continue
            kj = k[j * bs:(j + 1) * bs]
            vj = v[j * bs:(j + 1) * bs]
            s = (qr @ kj.T) * scale
            if causal and j == r:         # diagonal block: upper-triangular mask
                mask = np.triu(np.ones((bs, bs), dtype=bool), 1)
                s = s.masked_fill(mask, float("-inf"))
            rm = s.max(axis=1)            # [bs]
            if mrun is None:
                mrun = rm
                p = T.exp(s - mrun.reshape(bs, 1))
                lrun = p.sum(axis=1)
                acc = p @ vj
            else:
                mnew = mrun.maximum(rm)
                alpha = T.exp(mrun - mnew)
                p = T.exp(s - mnew.reshape(bs, 1))
                lrun = lrun * alpha + p.sum(axis=1)
                acc = acc * alpha.reshape(bs, 1) + p @ vj
                mrun = mnew
        outs.append(acc / lrun.reshape(bs, 1))
    return T.cat(outs, dim=0)


def ring_attention_same_math_selftest(world=2, seq=8, dim=4, causal=True, seed=0):
    """Compare ring blockwise attention vs full materialised attention.

    Both forward output and gradients (dq/dk/dv) under a random linear loss proxy
    ``sum(out * g)``; returns relative max errors.
    """
    import tgai_go.train as T
    rng = np.random.default_rng(int(seed))
    qn = rng.normal(0, .3, (seq, dim)).astype(np.float32)
    kn = rng.normal(0, .3, (seq, dim)).astype(np.float32)
    vn = rng.normal(0, .3, (seq, dim)).astype(np.float32)
    g = rng.normal(0, .3, (seq, dim)).astype(np.float32)
    scale = 1.0 / math.sqrt(dim)

    q1 = T.tensor(qn.copy(), requires_grad=True)
    k1 = T.tensor(kn.copy(), requires_grad=True)
    v1 = T.tensor(vn.copy(), requires_grad=True)
    s = (q1 @ k1.T) * scale
    if causal:
        s = s.masked_fill(np.triu(np.ones((seq, seq), dtype=bool), 1), float("-inf"))
    o1 = T.functional.softmax(s, dim=-1) @ v1
    (o1 * T.tensor(g)).sum().backward()

    q2 = T.tensor(qn.copy(), requires_grad=True)
    k2 = T.tensor(kn.copy(), requires_grad=True)
    v2 = T.tensor(vn.copy(), requires_grad=True)
    o2 = ring_blockwise_attention(q2, k2, v2, world, causal=causal, scale=scale)
    (o2 * T.tensor(g)).sum().backward()

    def rel(a, b):
        a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
        return float(np.abs(a - b).max() / max(1e-9, float(np.abs(b).max())))

    o1n = np.asarray(o1.to_numpy(), np.float32)
    o2n = np.asarray(o2.to_numpy(), np.float32)
    return {"world": int(world), "seq": int(seq), "dim": int(dim), "causal": bool(causal),
            "out_rel": rel(o2n, o1n),
            "dq_rel": rel(q2.grad, q1.grad),
            "dk_rel": rel(k2.grad, k1.grad),
            "dv_rel": rel(v2.grad, v1.grad)}
