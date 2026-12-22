# -*- coding: utf-8 -*-
"""Selective SSM / Mamba-style recurrence reference (M2 / R74).

Per-head diagonal state-space recurrence (Mamba-style selective scan):

    a_t = exp(dt_t * A)                         A per-head scalar (or [H,D])
    h_t = a_t * h_{t-1} + (dt_t * B_t) x_t^T    h [B,H,D,N]
    y_t = (C_t * h_t).sum(-1) + D * x_t        [B,H,D]

Shapes: x [B,S,H,D], dt [B,S,H] (positive), B,C [B,S,H,N], A [H] or [H,D],
D optional [H,D] or [H] or None, initial_state optional [B,H,D,N].
Returns (y [B,S,H,D], h_T [B,H,D,N]).

Pure ORV Python time-loop (differentiable, CPU/CUDA), O(S) — a correctness
reference, NOT a fused/chunked Mamba-2 block (no conv1d, gating, scan kernel).
"""
import numpy as np

from . import Tensor, _as_tensor

__all__ = ["selective_ssm"]


def _t(x):
    return _as_tensor(x)


def selective_ssm(x, dt, A, B, C, D=None, initial_state=None):
    x = _t(x); dt = _t(dt); B = _t(B); C = _t(C)
    if x.ndim != 4:
        raise ValueError("selective_ssm 需要 x 为 [B,S,H,D]，收到 %s" % (x.shape,))
    Bsz, S, H, Dd = [int(v) for v in x.shape]
    if tuple(dt.shape) != (Bsz, S, H):
        raise ValueError("dt 需要 [B,S,H]，收到 %s" % (dt.shape,))
    for nm, arr in (("B", B), ("C", C)):
        if arr.ndim != 4 or tuple(arr.shape[:3]) != (Bsz, S, H):
            raise ValueError("%s 需要 [B,S,H,N]，收到 %s" % (nm, arr.shape))
    N = int(B.shape[3])
    if int(C.shape[3]) != N:
        raise ValueError("B/C 的 N 不一致: %d vs %d" % (N, int(C.shape[3])))
    A_t = _t(A)
    A_scalar = False
    if A_t.shape == (H,):
        A_hd = A_t.reshape(H, 1)
        A_scalar = True
    elif A_t.shape == (H, Dd):
        A_hd = A_t
    else:
        raise ValueError("A 需要 [H] 或 [H,D]，收到 %s" % (A_t.shape,))
    if D is None:
        D_t = None
    else:
        D_t = _t(D)
        if D_t.shape == (H,):
            D_t = D_t.reshape(H, 1)
        elif D_t.shape != (H, Dd):
            raise ValueError("D 需要 [H] 或 [H,D]，收到 %s" % (D_t.shape,))
    if initial_state is None:
        h = _t(np.zeros((Bsz, H, Dd, N), np.float32)).to(x.device)
    else:
        h = _t(initial_state)
        if tuple(h.shape) != (Bsz, H, Dd, N):
            raise ValueError("initial_state 需要 [B,H,D,N] = %s，收到 %s"
                             % ((Bsz, H, Dd, N), h.shape))
        h = h.to(x.device)
    ys = []
    for t in range(S):
        dt_t = dt[:, t, :].reshape(Bsz, H, 1, 1)          # [B,H,1,1]
        A4 = A_hd.reshape(1, H, 1, 1) if A_scalar else A_hd.reshape(1, H, Dd, 1)
        a = (dt_t * A4).exp()                              # [B,H,D,1] (broadcast)
        xt = x[:, t, :, :].reshape(Bsz, H, Dd, 1)          # [B,H,D,1]
        bt = B[:, t, :, :].reshape(Bsz, H, 1, N)           # [B,H,1,N]
        ct = C[:, t, :, :].reshape(Bsz, H, 1, N)
        h = a * h + (dt_t * bt) * xt
        y = (h * ct).sum(axis=-1, keepdims=False)          # [B,H,D]
        if D_t is not None:
            y = y + D_t.reshape(1, H, Dd) * x[:, t, :, :]
        ys.append(y.reshape(Bsz, 1, H, Dd))
    from . import cat as _cat
    out = _cat(ys, dim=1) if len(ys) > 1 else ys[0]
    return out, h
