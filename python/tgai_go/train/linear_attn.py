# -*- coding: utf-8 -*-
"""Gated delta-rule linear attention recurrence (M2 / R67).

Reference (non-fused) primitive for DeltaNet / Gated DeltaNet-style sequence
mixing.  NOT claiming the exact Kimi Delta Attention (KDA) formula; this is a
generic per-head delta-rule recurrence with optional scalar decay/step gates:

    S_t = alpha_t * S_{t-1} + beta_t * (v_t - alpha_t * S_{t-1}^T k_t) k_t^T
    o_t = S_t^T q_t

Shapes: q,k [B,S,H,Dk], v [B,S,H,Dv]; alpha,beta optional [B,S,H] (or
[B*H,S]); initial_state optional [B,H,Dk,Dv].  Returns (o [B,S,H,Dv], S_T).
Implemented with ORV ops inside a Python time loop (differentiable, CPU/CUDA);
slow O(S) loop — correctness reference, not a fast kernel.
"""
import numpy as np

from . import Tensor, _as_tensor

__all__ = ["gated_delta_attention"]


def _gate2d(g, B, H, S, name):
    if g is None:
        return None
    t = _as_tensor(g)
    if t.shape == (B, S, H):
        return t.permute(0, 2, 1).reshape(B * H, S)
    if t.shape == (B * H, S):
        return t
    raise ValueError("%s 需要形状 [B,S,H] 或 [B*H,S]，收到 %s" % (name, t.shape))


def gated_delta_attention(q, k, v, alpha=None, beta=None, initial_state=None):
    q = _as_tensor(q); k = _as_tensor(k); v = _as_tensor(v)
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("gated_delta_attention 需要 q,k,v 为 [B,S,H,D] 4D 张量")
    B, S, H, Dk = [int(x) for x in q.shape]
    if tuple(k.shape) != (B, S, H, Dk):
        raise ValueError("q/k 形状不匹配: %s vs %s" % (q.shape, k.shape))
    if v.shape[:3] != (B, S, H):
        raise ValueError("v 形状应为 [B,S,H,Dv]，收到 %s" % (v.shape,))
    Dv = int(v.shape[3])
    BH = B * H
    a = _gate2d(alpha, B, H, S, "alpha")
    b = _gate2d(beta, B, H, S, "beta")
    qf = q.permute(0, 2, 1, 3).reshape(BH, S, Dk)
    kf = k.permute(0, 2, 1, 3).reshape(BH, S, Dk)
    vf = v.permute(0, 2, 1, 3).reshape(BH, S, Dv)
    if initial_state is None:
        st = _as_tensor(np.zeros((BH, Dk, Dv), np.float32)).to(q.device)
    else:
        st = _as_tensor(initial_state)
        if st.shape == (B, H, Dk, Dv):
            st = st.reshape(BH, Dk, Dv)
        elif st.shape != (BH, Dk, Dv):
            raise ValueError("initial_state 需要 [B,H,Dk,Dv] 或 [B*H,Dk,Dv]，收到 %s"
                             % (st.shape,))
        st = st.to(q.device)
    outs = []
    for t in range(S):
        kt = kf[:, t, :].reshape(BH, Dk, 1)
        vt = vf[:, t, :].reshape(BH, 1, Dv)
        qt = qf[:, t, :].reshape(BH, 1, Dk)
        at = 1.0 if a is None else a[:, t].reshape(BH, 1, 1)
        bt = 1.0 if b is None else b[:, t].reshape(BH, 1, 1)
        # pred_t = S_{t-1}^T k_t  (shape [BH,Dv,1]); err = v_t - alpha_t pred_t^T
        pred = st.permute(0, 2, 1) @ kt
        err = vt - at * pred.permute(0, 2, 1)
        st = at * st + bt * (kt @ err)
        outs.append(qt @ st)                     # [BH,1,Dv]
    from . import cat as _cat
    o = _cat(outs, dim=1)
    o = o.reshape(B, H, S, Dv).permute(0, 2, 1, 3)
    return o, st.reshape(B, H, Dk, Dv)
