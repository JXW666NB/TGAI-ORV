# -*- coding: utf-8 -*-
"""CPU reference autocast execution (M3 / R87).

A *simulator* of PyTorch ``torch.autocast`` semantics for a small set of ops,
usable on CPU without any CUDA/bf16 hardware: float32 master inputs, low-
precision ops (matmul/gemm/conv* …) cast operands to ``dtype`` (float16 or
bfloat16) before computing and return the low-precision dtype; fp32-policy
ops (softmax/log_softmax/logsumexp/layer_norm/group_norm/cross_entropy/
reductions/exp/log/sqrt/sigmoid/tanh) compute and return float32.

This is intentionally a **reference** to validate the autocast dtype contract
and numerics; it is NOT wired into ORV's kernel dispatch (the CUDA engine still
uses the GEMM-cast ``T.amp()`` and ``amp_mlp`` paths, which are tested on V100).

API:
    x, w = tf32  # float32 numpy/Tensor-like arrays
    with T.autocast_policy(dtype="fp16"):  # optional: only affects dtype_for queries
        y = autocast_matmul(x, w)         # returns np.float32 by default (master out)
    dtypes are tracked by resulting arrays' dtype.
"""
import numpy as np

from .amp_api import autocast_dtype_for, _norm_autocast_dtype

__all__ = ["autocast_cast", "autocast_matmul", "autocast_softmax", "autocast_layernorm_row"]


_DTYPES = {"fp16": np.float16, "bf16": None, "fp32": np.float32}


def _to_low(a, dt):
    """Cast float array to low precision. bf16 approximated by float32 (ORV has no bf16 numpy dtype)."""
    d = _norm_autocast_dtype(dt)
    if d == "fp16":
        return np.asarray(a, np.float32).astype(np.float16).astype(np.float32)  # value rounded to fp16
    if d == "bf16":
        # emulate bfloat16 rounding: keep top 16 bits of float32 (round-to-nearest)
        f = np.asarray(a, np.float32)
        u = f.view(np.uint32)
        lsb = (u >> 16) & 1
        r = ((u + 0x7FFF + lsb) & 0xFFFF0000)
        return r.view(np.float32)
    return np.asarray(a, np.float32)


def autocast_cast(a, dtype=None):
    """Cast array to the low dtype if the op is low-precision under current autocast scope.

    Query autocast_dtype_for(op) in callers; this helper only performs rounding.
    """
    return _to_low(a, dtype or autocast_dtype_for("matmul"))


def autocast_matmul(a, b, dtype=None):
    """matmul under autocast: operands rounded to fp16/bf16 (fp32 accumulate), return fp32 master."""
    dt = _norm_autocast_dtype(dtype) if dtype is not None else autocast_dtype_for("matmul")
    a32 = _to_low(a, dt); b32 = _to_low(b, dt)
    return (a32 @ b32).astype(np.float32)


def autocast_softmax(a, axis=-1, dtype=None):
    """softmax under autocast: fp32 policy (compute in fp32 regardless of autocast dtype)."""
    # Per policy: softmax is fp32 even in autocast scope. Input is fp32 master here.
    x = np.asarray(a, np.float32)
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return (e / e.sum(axis=axis, keepdims=True)).astype(np.float32)


def autocast_layernorm_row(x, weight=None, bias=None, eps=1e-5):
    """LayerNorm last-dim in fp32 under autocast (norm is fp32-policy)."""
    x = np.asarray(x, np.float32)
    mu = x.mean(axis=-1, keepdims=True)
    xc = x - mu
    var = (xc * xc).mean(axis=-1, keepdims=True)
    y = xc / np.sqrt(var + eps)
    if weight is not None:
        y = y * np.asarray(weight, np.float32)
    if bias is not None:
        y = y + np.asarray(bias, np.float32)
    return y.astype(np.float32)
