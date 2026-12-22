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

__all__ = ["autocast_cast", "autocast_matmul", "autocast_softmax", "autocast_layernorm_row",
           "autocast_matmul_tensor", "autocast_mlp_tensor"]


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


def autocast_matmul_tensor(a, b, dtype=None):
    """ORV Tensor-level 2D matmul under autocast (CPU host reference; differentiable).

    a,b: ORV Tensor [M,K], [K,N] (CPU).  Operands are rounded to fp16 (or bf16
    software rounding) before the matmul; accumulation/output are fp32 master.
    Backward: dA = g @ round(B)^T, dB = round(A)^T @ g (grads wrt fp32 masters;
    this mirrors casting operands for the matmul and letting autograd flow to
    the master inputs, NOT through the rounding cast).
    """
    from . import Tensor, _as_tensor, _acc
    ta = _as_tensor(a); tb = _as_tensor(b)
    if getattr(ta, "device", "cpu") != "cpu" or getattr(tb, "device", "cpu") != "cpu":
        raise NotImplementedError("autocast_matmul_tensor 仅支持 CPU 张量（host 参考）")
    if ta.ndim != 2 or tb.ndim != 2:
        raise ValueError("autocast_matmul_tensor 需要 2D 张量，收到 %s @ %s" % (ta.shape, tb.shape))
    if int(ta.shape[1]) != int(tb.shape[0]):
        raise ValueError("autocast_matmul_tensor K 不匹配: %s @ %s" % (ta.shape, tb.shape))
    dt = _norm_autocast_dtype(dtype) if dtype is not None else autocast_dtype_for("matmul")
    a_np = np.asarray(ta.to_numpy(), np.float32)
    b_np = np.asarray(tb.to_numpy(), np.float32)
    a_low = _to_low(a_np, dt); b_low = _to_low(b_np, dt)
    out_np = (a_low @ b_low).astype(np.float32)
    rg = bool(ta.requires_grad or tb.requires_grad)
    out = Tensor(np.ascontiguousarray(out_np), requires_grad=rg, _parents=(ta, tb))

    def bw(g, grads):
        gg = np.asarray(g, np.float32)
        if ta.requires_grad:
            _acc(grads, ta, gg @ b_low.T)
        if tb.requires_grad:
            _acc(grads, tb, a_low.T @ gg)

    out._backward = bw
    return out


def autocast_mlp_tensor(h, W1, W2, W3, dtype=None):
    """ORV Tensor-level SwiGLU MLP under autocast (CPU host reference, differentiable).

    y = (silu(h @ W1^T) * (h @ W2^T)) @ W3^T
    The two matmuls run with fp16/bf16-rounded operands (fp32 accumulate, fp32
    master outputs); silu and the elementwise product run in fp32 (fp32-policy
    ops, per T.autocast_dtype_for).  Backward flows through ORV autograd on the
    fp32 master parameters (same structure as amp_mlp.mlp on CUDA, but CPU/fp32).
    """
    from . import nn as _nn
    h = _as_tensor_pub(h); W1 = _as_tensor_pub(W1); W2 = _as_tensor_pub(W2); W3 = _as_tensor_pub(W3)
    dt = dtype if dtype is not None else autocast_dtype_for("matmul")
    for t in (h, W1, W2, W3):
        if getattr(t, "device", "cpu") != "cpu":
            raise NotImplementedError("autocast_mlp_tensor 仅支持 CPU Tensor（host 参考）")
    if h.ndim != 2 or W1.ndim != 2 or W2.ndim != 2 or W3.ndim != 2:
        raise ValueError("autocast_mlp_tensor 需要 2D 张量：h [N,D], W1/W2 [FF,D], W3 [D,FF]")
    if int(h.shape[1]) != int(W1.shape[1]) or tuple(W1.shape) != tuple(W2.shape) or int(W3.shape[0]) != int(h.shape[1]) or int(W3.shape[1]) != int(W1.shape[0]):
        raise ValueError("autocast_mlp_tensor 形状不匹配: h %s W1 %s W2 %s W3 %s"
                         % (h.shape, W1.shape, W2.shape, W3.shape))
    g = autocast_matmul_tensor(h, W1.T, dtype=dt)
    u = autocast_matmul_tensor(h, W2.T, dtype=dt)
    act = _nn.functional.silu(g) * u
    return autocast_matmul_tensor(act, W3.T, dtype=dt)


def _as_tensor_pub(x):
    from . import _as_tensor
    return _as_tensor(x)
