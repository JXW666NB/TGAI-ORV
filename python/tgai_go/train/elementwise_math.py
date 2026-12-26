# -*- coding: utf-8 -*-
"""M2 batch 6 (R105) + R108 CUDA-first kernels: elementwise math primitives.

Ops: erf, erfc, sigmoid, log1p, expm1, log2, log10, rsqrt, square, sign,
trunc, round, sinh, cosh, leaky_relu, isclose, allclose.
Plus: exact (erf-based) GELU — `nn_ops.gelu(x)` default now matches torch
(F.gelu default approximate='none') instead of silently tanh.

R108 (strategy: CUDA first): CUDA tensors run the elementwise kernels defined in
`cuda.py` (`_R108_ELEMENTWISE_KERNELS` + CudaRuntime methods) for all of the
above except isclose/allclose; CPU numpy path remains as the reference fallback.
Non-floating inputs are converted to float32 (PyTorch would promote most of
these to float32); output is float32.
"""
import math

import numpy as np

from . import Tensor, _acc

__all__ = ["erf", "erfc", "sigmoid", "log1p", "expm1", "log2", "log10", "rsqrt",
           "square", "sign", "trunc", "round", "sinh", "cosh", "leaky_relu",
           "isclose", "allclose"]

_F32 = np.float32
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)


def _is_cuda(t):
    return getattr(t, "device", "cpu") == "cuda"


def _require_cpu(t):
    if isinstance(t, Tensor) and _is_cuda(t):
        raise NotImplementedError(
            "该 elementwise 算子（isclose/allclose）目前只支持 CPU 张量（host 参考实现）"
            + "。修法：在 CPU 上算（.cpu()），或等 CUDA 内核补上")


def _as_f32(t):
    """Tensor/array-like → float32 numpy array (copy not needed for read-only)."""
    t = _as_tensor(t)
    if isinstance(t, Tensor):
        arr = t.to_numpy() if hasattr(t, "to_numpy") else t.data
    else:
        arr = t
    arr = np.asarray(arr, dtype=_F32)
    return arr


def _as_tensor(x):
    if isinstance(x, Tensor):
        return x
    from . import tensor as _tensor
    return _tensor(np.asarray(x, dtype=_F32))


def _cuda_unary(input, fwd, bwd, bwd_on_y=False, slope=None):
    """CUDA-first path: run the R108 elementwise kernel in cuda.py.

    Returns the output Tensor, or None when input is not a CUDA tensor
    (caller falls back to the CPU-numpy path).
    """
    if not (isinstance(input, Tensor) and getattr(input, "device", "cpu") == "cuda"):
        return None
    from . import _cuda
    rt = _cuda()
    buf = getattr(rt, fwd)(input._gpu) if slope is None else getattr(rt, fwd)(input._gpu, float(slope))
    need = bool(input.requires_grad)
    out = Tensor._from_gpu(buf, requires_grad=need, _parents=(input,) if need else ())
    if need:
        if bwd is None:          # sign/trunc/round: zero grad (same as CPU path)
            def bw0(g, grads):
                rt2 = _cuda()
                _acc(grads, input, rt2.zeros(input._gpu.shape))
            out._backward = bw0
        else:
            def bw(g, grads):
                rt2 = _cuda()
                base = out._gpu if bwd_on_y else input._gpu
                if slope is None:
                    dx = getattr(rt2, bwd)(base, g)
                else:
                    dx = getattr(rt2, bwd)(base, g, float(slope))
                _acc(grads, input, dx)
            out._backward = bw
    return out


def _erf64(x):
    """vectorized erf in float64 (math.erf; numpy has no erf)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty(x.shape, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index", "refs_ok", "zerosize_ok"])
    flat_in = x.reshape(-1)
    flat_out = out.reshape(-1)
    for i, v in enumerate(flat_in):
        flat_out[i] = math.erf(float(v))
    return out


def _unary_op(name, fwd, bwd_deriv, bwd_on_y=False):
    """Build an elementwise op `op(x)`: fwd(x)->y array; bwd_deriv(x, y, g)->dx.

    Inputs: Tensor or array-like. Returns float32 Tensor with custom backward
    (gradient wrt x = bwd_deriv(x, y, g)).  Non-Tensor inputs are lifted via
    `tensor()` but not tracked for grads (consistent with other ORV ops).
    """
    def op(input):
        _cu_bwd = None if name in ("sign", "trunc", "round") else name + "_bwd"
        cu = _cuda_unary(input, name, _cu_bwd, bwd_on_y=bwd_on_y)
        if cu is not None:
            return cu
        t = _as_tensor(input)
        _require_cpu(t)
        x = np.asarray(t.data if isinstance(t, Tensor) else t, dtype=_F32)
        with np.errstate(all="ignore"):
            y = np.asarray(fwd(x.astype(np.float64) if fwd is not None else x), dtype=_F32)
        need = bool(isinstance(t, Tensor) and t.requires_grad)
        out = Tensor(np.ascontiguousarray(y, dtype=_F32), requires_grad=need,
                     _parents=(t,) if need else ())
        if need:
            def bw(g, grads):
                gg = np.asarray(g, dtype=_F32)
                with np.errstate(all="ignore"):
                    dx = np.asarray(bwd_deriv(x, y, gg), dtype=_F32)
                _acc(grads, t, dx)
            out._backward = bw
        return out

    op.__name__ = name
    op.__doc__ = "torch.%s 语义（float32, 逐元素；CPU host；autograd 自定义反向）" % name
    return op


# ---------------------------------------------------------------------------
# erf / erfc / sigmoid
# ---------------------------------------------------------------------------

def erf(input):
    """torch.erf：误差函数 erf(x) = 2/sqrt(pi) * ∫_0^x e^{-t^2} dt。"""
    cu = _cuda_unary(input, "erf", "erf_bwd")
    if cu is not None:
        return cu
    t = _as_tensor(input)
    _require_cpu(t)
    x = np.asarray(t.data, dtype=_F32) if isinstance(t, Tensor) else _as_f32(t)
    y = _erf64(x.astype(np.float64)).astype(_F32)
    need = bool(isinstance(t, Tensor) and t.requires_grad)
    out = Tensor(np.ascontiguousarray(y, dtype=_F32), requires_grad=need,
                 _parents=(t,) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g, dtype=_F32)
            xd = x.astype(np.float64)
            dx = (gg.astype(np.float64) * _TWO_OVER_SQRT_PI * np.exp(-xd * xd)).astype(_F32)
            _acc(grads, t, dx)
        out._backward = bw
    return out


def erfc(input):
    """torch.erfc：互补误差函数 1 - erf(x)（大 x 时避免 1-erf 的抵消）。"""
    cu = _cuda_unary(input, "erfc", "erfc_bwd")
    if cu is not None:
        return cu
    t = _as_tensor(input)
    _require_cpu(t)
    x = np.asarray(t.data, dtype=_F32) if isinstance(t, Tensor) else _as_f32(t)
    y = np.asarray([math.erfc(float(v)) for v in x.astype(np.float64).reshape(-1)],
                   dtype=np.float64).astype(_F32).reshape(x.shape)
    need = bool(isinstance(t, Tensor) and t.requires_grad)
    out = Tensor(np.ascontiguousarray(y, dtype=_F32), requires_grad=need,
                 _parents=(t,) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g, dtype=_F32)
            xd = x.astype(np.float64)
            dx = (gg.astype(np.float64) * (-_TWO_OVER_SQRT_PI) * np.exp(-xd * xd)).astype(_F32)
            _acc(grads, t, dx)
        out._backward = bw
    return out


def sigmoid(input):
    """torch.sigmoid：1/(1+exp(-x))。浮点 dtype 下走 float64 稳定计算，返回 float32。"""
    cu = _cuda_unary(input, "sigmoid", "sigmoid_bwd", bwd_on_y=True)
    if cu is not None:
        return cu
    t = _as_tensor(input)
    _require_cpu(t)
    x = np.asarray(t.data, dtype=_F32) if isinstance(t, Tensor) else _as_f32(t)
    xd = x.astype(np.float64)
    # 稳定 sigmoid（避免 exp(-x) overflow 的 warning / inf）
    y64 = np.where(xd >= 0, 1.0 / (1.0 + np.exp(-xd)), np.exp(xd) / (1.0 + np.exp(xd)))
    y = np.asarray(y64, dtype=_F32)
    need = bool(isinstance(t, Tensor) and t.requires_grad)
    out = Tensor(np.ascontiguousarray(y, dtype=_F32), requires_grad=need,
                 _parents=(t,) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g, dtype=_F32)
            _acc(grads, t, (gg * y * (np.float32(1.0) - y)).astype(_F32))
        out._backward = bw
    return out


# ---------------------------------------------------------------------------
# log-ish / power-ish
# ---------------------------------------------------------------------------

def log1p(input):
    """torch.log1p：log(1+x)（x 很小不丢精度）。"""
    return _unary_op("log1p", lambda x: np.log1p(x),
                     lambda x, y, g: g / (np.float32(1.0) + x.astype(_F32)))(input)


def expm1(input):
    """torch.expm1：exp(x)-1（x 很小时稳定）。"""
    return _unary_op("expm1", lambda x: np.expm1(x),
                     lambda x, y, g: g * np.exp(x.astype(_F32)))(input)


def log2(input):
    """torch.log2。"""
    return _unary_op("log2", lambda x: np.log2(x),
                     lambda x, y, g: g / (x.astype(_F32) * np.float32(math.log(2.0))))(input)


def log10(input):
    """torch.log10。"""
    return _unary_op("log10", lambda x: np.log10(x),
                     lambda x, y, g: g / (x.astype(_F32) * np.float32(math.log(10.0))))(input)


def rsqrt(input):
    """torch.rsqrt：1/sqrt(x)。"""
    return _unary_op("rsqrt", lambda x: 1.0 / np.sqrt(x),
                     lambda x, y, g: -0.5 * g * y * y * y, bwd_on_y=True)(input)


def square(input):
    """torch.square。"""
    return _unary_op("square", lambda x: x * x,
                     lambda x, y, g: 2.0 * g * x)(input)


# ---------------------------------------------------------------------------
# sign / trunc / round
# ---------------------------------------------------------------------------

def sign(input):
    """torch.sign：符号（-1/0/+1）；梯度 0（同 torch 的 sign 反传）。"""
    return _unary_op("sign", lambda x: np.sign(x),
                     lambda x, y, g: np.zeros_like(x, dtype=_F32))(input)


def trunc(input):
    """torch.trunc：向零取整；梯度 0（同 torch）。"""
    return _unary_op("trunc", lambda x: np.trunc(x),
                     lambda x, y, g: np.zeros_like(x, dtype=_F32))(input)


def round(input):
    """torch.round：四舍六入五成双（banker's rounding）；梯度 0。"""
    return _unary_op("round", lambda x: np.round(x),
                     lambda x, y, g: np.zeros_like(x, dtype=_F32))(input)


# ---------------------------------------------------------------------------
# hyperbolic
# ---------------------------------------------------------------------------

def sinh(input):
    """torch.sinh。"""
    return _unary_op("sinh", lambda x: np.sinh(x),
                     lambda x, y, g: g * np.cosh(x.astype(_F32)))(input)


def cosh(input):
    """torch.cosh。"""
    return _unary_op("cosh", lambda x: np.cosh(x),
                     lambda x, y, g: g * np.sinh(x.astype(_F32)))(input)


# ---------------------------------------------------------------------------
# leaky_relu
# ---------------------------------------------------------------------------

def leaky_relu(input, negative_slope=0.01, inplace=False):
    """torch.nn.functional.leaky_relu：x>=0 ? x : negative_slope*x。"""
    if inplace:
        raise NotImplementedError("leaky_relu: inplace=True 未实现"
                                  + "。修法：用 inplace=False 并以返回值重新赋值")
    cu = _cuda_unary(input, "leaky_relu", "leaky_relu_bwd", slope=negative_slope)
    if cu is not None:
        return cu
    ns = float(negative_slope)
    return _unary_op("leaky_relu", lambda x: np.where(x > 0, x, ns * x),
                     lambda x, y, g: g * np.where(x > 0, 1.0, ns))(input)


# ---------------------------------------------------------------------------
# isclose / allclose
# ---------------------------------------------------------------------------

def isclose(input, other, rtol=1e-5, atol=1e-8, equal_nan=False):
    """torch.isclose：|a-b| <= atol + rtol*|b|；返回 bool Tensor。

    R163: CUDA 输入走 host-fallback（numpy 比较 → bool CUDA 张量）；allclose 随之可用。
    """
    a = _as_tensor(input)
    b = _as_tensor(other)
    is_cuda = _is_cuda(a) or _is_cuda(b)
    if not is_cuda:
        _require_cpu(a)
        _require_cpu(b)
    av = _as_f32(a)
    bv = _as_f32(b)
    with np.errstate(invalid="ignore"):
        close = np.less_equal(np.abs(av - bv), atol + rtol * np.abs(bv))
    # R179: numpy/torch isclose 的 inf 语义 —— 一边 finite 一边 inf → False（否则 finite vs -inf 的
    #   |a−b|=inf <= atol+rtol*inf=inf 会误判 True）；两边 inf 同号 → True，异号 → False。
    fin_a = np.isfinite(av)
    fin_b = np.isfinite(bv)
    both_inf = np.isinf(av) & np.isinf(bv)
    close = (close & fin_a & fin_b) | (both_inf & (np.sign(av) == np.sign(bv)))
    if equal_nan:
        close = close | (np.isnan(av) & np.isnan(bv))
    if is_cuda:
        from . import _cuda as _cuda_fn
        from .stats_ops import _bool_cuda_tensor
        return _bool_cuda_tensor(_cuda_fn().h2d(np.ascontiguousarray(close.astype(np.float32))))
    return Tensor(np.ascontiguousarray(np.asarray(close, dtype=bool)), dtype="bool")


def allclose(input, other, rtol=1e-5, atol=1e-8, equal_nan=False):
    """torch.allclose：所有元素 isclose；返回 Python bool。"""
    return bool(np.all(isclose(input, other, rtol=rtol, atol=atol,
                               equal_nan=equal_nan).to_numpy()))


# ---------------------------------------------------------------------------
# exact GELU (erf based)
# ---------------------------------------------------------------------------

def _gelu_exact_fwd(x):
    xd = x.astype(np.float64)
    return (xd * 0.5 * (1.0 + _erf64(xd * _INV_SQRT2))).astype(_F32)


def gelu_exact(x, approximate="none"):
    """torch.nn.functional.gelu(x, approximate='none')：精确 GELU（erf 版）。

    公式 x * Φ(x) = x * 0.5 * (1 + erf(x/sqrt(2)))。gradient:
      Φ(x) + x * φ(x)，φ(x)=exp(-x²/2)/sqrt(2π)。
    """
    if approximate not in ("none", None):
        raise ValueError("gelu_exact 只对应 approximate='none'（收到 %r）" % (approximate,)
                         + "。修法：用 approximate='tanh' 时改用 gelu(x, approximate='tanh')")
    cu = _cuda_unary(x, "gelu_exact", "gelu_exact_bwd")
    if cu is not None:
        return cu
    t = _as_tensor(x)
    _require_cpu(t)
    xv = np.asarray(t.data, dtype=_F32) if isinstance(t, Tensor) else _as_f32(t)
    y = _gelu_exact_fwd(xv)
    need = bool(isinstance(t, Tensor) and t.requires_grad)
    out = Tensor(np.ascontiguousarray(y, dtype=_F32), requires_grad=need,
                 _parents=(t,) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g, dtype=_F32)
            xd = xv.astype(np.float64)
            cdf = 0.5 * (1.0 + _erf64(xd * _INV_SQRT2))
            pdf = np.exp(-0.5 * xd * xd) / math.sqrt(2.0 * math.pi)
            dx = (gg.astype(np.float64) * (cdf + xd * pdf)).astype(_F32)
            _acc(grads, t, dx)
        out._backward = bw
    return out
