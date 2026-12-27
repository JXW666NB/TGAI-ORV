# -*- coding: utf-8 -*-
"""R126 — 激活 / 数值补充（torch 对齐；CPU numpy 前向 + 解析反向 / 组合实现）.

新增：
  T.relu / T.tanh 顶层（torch 有顶层；ORV 之前只有 functional）
  T.relu6, T.hardtanh, T.celu, T.tanhshrink, T.hardshrink, T.softshrink,
  T.logsigmoid (别名 log_sigmoid), T.softmin,
  T.xlogy, T.xlog1py, T.logaddexp2, T.entr

边界导数按 torch：
  relu6:      grad 1 for 0<x<6（x=0 与 x=6 为 0）
  hardtanh:   grad 1 for min_val<x<max_val（边界 0）
  celu:       x<0 → alpha*(exp(x/alpha)-1), 否则 x（x=0 grad 1）
  hardshrink: |x|>lambd → x 否则 0；softshrink: x-lambd / x+lambd / 0
  xlogy:      x==0 → 0（对 y 的梯度亦 0），否则 x*log(y)
  xlog1py:    x==0 → 0，否则 x*log1p(y)
  entr:       -x*log(x) for x>0 else 0（x≤0 → 0）
  logaddexp2: log2(2^a + 2^b) = logaddexp(a ln2, b ln2)/ln2
  logsigmoid: -softplus(-x)
  softmin:    softmax(-x, dim)
"""
import math
import numpy as np

from . import Tensor, _as_tensor, _acc

__all__ = ["relu6", "hardtanh", "celu", "tanhshrink", "hardshrink", "softshrink",
           "logsigmoid", "log_sigmoid", "softmin", "xlogy", "xlog1py",
           "logaddexp2", "entr"]


def _cpu_data(t):
    if getattr(t, "device", "cpu") == "cuda":
        return np.asarray(t.to_numpy(), np.float32)
    return np.asarray(t.data, np.float32)


def _try_native_unary(name, t, **params):
    """R233: CUDA 原生一元内核（native_kernels）；CPU/不可用时返回 None 走旧实现。"""
    if getattr(t, "device", "cpu") != "cuda":
        return None
    from .native_kernels import unary as _native_unary
    return _native_unary(name, t, **params)


def _unary_masked(t, fwd, bwd, name=""):
    """CPU numpy fwd/bwd with mask constants; autograd flows to t from masks only."""
    x = _cpu_data(t).astype(np.float64)
    with np.errstate(all="ignore"):
        y = np.asarray(fwd(x), dtype=np.float32)
    need = bool(getattr(t, "requires_grad", False))
    out = Tensor(np.ascontiguousarray(y), requires_grad=need, _parents=(t,) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g, np.float64)
            with np.errstate(all="ignore"):
                dx = np.asarray(bwd(x, gg), dtype=np.float32)
            _acc(grads, t, dx)
        out._backward = bw
    return out


# ---------------------------------------------------------------------------
# relu6 / hardtanh
# ---------------------------------------------------------------------------

def relu6(input):
    """torch.nn.functional.relu6: min(max(x,0),6)；梯度 1 仅当 0<x<6（边界 0，同 torch）。"""
    t = _as_tensor(input)
    res = _try_native_unary("relu6", t)
    if res is not None:
        return res
    if getattr(t, "device", "cpu") == "cuda":
        return _relu6_cuda(t)
    x = _cpu_data(t).astype(np.float64)
    y = np.clip(x, 0.0, 6.0).astype(np.float32)
    need = bool(getattr(t, "requires_grad", False))
    out = Tensor(np.ascontiguousarray(y), requires_grad=need, _parents=(t,) if need else ())
    if need:
        m = ((x > 0.0) & (x < 6.0)).astype(np.float32)
        def bw(g, grads):
            _acc(grads, t, np.asarray(g, np.float32) * m)
        out._backward = bw
    return out


def hardtanh(input, min_val=-1.0, max_val=1.0):
    """torch.nn.functional.hardtanh(x, min_val=-1, max_val=1)；边界梯度 0（torch）。"""
    t = _as_tensor(input)
    res = _try_native_unary("hardtanh", t, lo=float(min_val), hi=float(max_val))
    if res is not None:
        return res
    if getattr(t, "device", "cpu") == "cuda":
        return _hardtanh_cuda(t, float(min_val), float(max_val))
    lo, hi = float(min_val), float(max_val)
    x = _cpu_data(t).astype(np.float64)
    y = np.clip(x, lo, hi).astype(np.float32)
    need = bool(getattr(t, "requires_grad", False))
    out = Tensor(np.ascontiguousarray(y), requires_grad=need, _parents=(t,) if need else ())
    if need:
        m = ((x > lo) & (x < hi)).astype(np.float32)
        def bw(g, grads):
            _acc(grads, t, np.asarray(g, np.float32) * m)
        out._backward = bw
    return out


# ---------------------------------------------------------------------------
# celu / tanhshrink
# ---------------------------------------------------------------------------

def celu(input, alpha=1.0):
    """torch.nn.functional.celu: max(0,x) + min(0, alpha*(exp(x/alpha)-1))；x=0 导数 1（torch）。"""
    t = _as_tensor(input)
    res = _try_native_unary("celu", t, alpha=float(alpha))
    if res is not None:
        return res
    if getattr(t, "device", "cpu") == "cuda":
        return _celu_cuda(t, float(alpha))
    a = float(alpha)
    x = _cpu_data(t).astype(np.float64)
    neg = x < 0.0
    y = np.where(neg, a * (np.exp(np.minimum(x / a, 0.0)) - 1.0), x).astype(np.float32)
    need = bool(getattr(t, "requires_grad", False))
    out = Tensor(np.ascontiguousarray(y), requires_grad=need, _parents=(t,) if need else ())
    if need:
        d = np.where(neg, np.exp(np.minimum(x / a, 0.0)), 1.0).astype(np.float32)
        def bw(g, grads):
            _acc(grads, t, np.asarray(g, np.float32) * d)
        out._backward = bw
    return out


def tanhshrink(input):
    """torch.nn.functional.tanhshrink: x - tanh(x)（组合，可微）。"""
    t = _as_tensor(input)
    res = _try_native_unary("tanhshrink", t)
    if res is not None:
        return res
    return t - t.tanh()


# ---------------------------------------------------------------------------
# hardshrink / softshrink
# ---------------------------------------------------------------------------

def hardshrink(input, lambd=0.5):
    """torch.nn.functional.hardshrink: x if |x|>lambd else 0；梯度 1 if |x|>lambd else 0."""
    t = _as_tensor(input)
    res = _try_native_unary("hardshrink", t, lambd=float(lambd))
    if res is not None:
        return res
    if getattr(t, "device", "cpu") == "cuda":
        return _hardshrink_cuda(t, float(lambd))
    lam = float(lambd)
    x = _cpu_data(t).astype(np.float64)
    m = (np.abs(x) > lam).astype(np.float32)
    need = bool(getattr(t, "requires_grad", False))
    out = Tensor(np.ascontiguousarray((x * m).astype(np.float32)), requires_grad=need,
                 _parents=(t,) if need else ())
    if need:
        def bw(g, grads):
            _acc(grads, t, np.asarray(g, np.float32) * m)
        out._backward = bw
    return out


def softshrink(input, lambd=0.5):
    """torch.nn.functional.softshrink: x-lambd if x>lambd; x+lambd if x<-lambd; else 0（梯度 1/1/0）."""
    t = _as_tensor(input)
    res = _try_native_unary("softshrink", t, lambd=float(lambd))
    if res is not None:
        return res
    if getattr(t, "device", "cpu") == "cuda":
        return _softshrink_cuda(t, float(lambd))
    lam = float(lambd)
    x = _cpu_data(t).astype(np.float64)
    y = np.where(x > lam, x - lam, np.where(x < -lam, x + lam, 0.0))
    m = ((x > lam) | (x < -lam)).astype(np.float32)
    need = bool(getattr(t, "requires_grad", False))
    out = Tensor(np.ascontiguousarray(y.astype(np.float32)), requires_grad=need,
                 _parents=(t,) if need else ())
    if need:
        def bw(g, grads):
            _acc(grads, t, np.asarray(g, np.float32) * m)
        out._backward = bw
    return out


# ---------------------------------------------------------------------------
# logsigmoid / softmin
# ---------------------------------------------------------------------------

def logsigmoid(input):
    """torch.nn.functional.logsigmoid: log(sigmoid(x)) = -softplus(-x)；稳定实现，可微。"""
    t = _as_tensor(input)
    res = _try_native_unary("logsigmoid", t)
    if res is not None:
        return res
    if getattr(t, "device", "cpu") == "cuda":
        return _logsigmoid_cuda(t)
    from .functional_extra import softplus as _sp
    return _sp(t * -1.0, beta=1.0, threshold=20.0) * -1.0


log_sigmoid = logsigmoid


def softmin(input, dim=None, dtype=None):
    """torch.nn.functional.softmin：沿 dim 的 softmax(-x)；dim=None（torch 要求 dim）→ 取 -1。"""
    t = _as_tensor(input)
    from .indexing import softmax as _sm
    if dim is None:
        dim = 0 if len(tuple(t.shape)) == 1 else 1
    return _sm(t * -1.0, dim=int(dim))


# ---------------------------------------------------------------------------
# 数值辅助：xlogy / xlog1py / logaddexp2 / entr
# ---------------------------------------------------------------------------

def xlogy(input, other):
    """torch.xlogy: x==0 → 0（对 y 的梯度也 0）；否则 x*log(y)。"""
    a = _as_tensor(input)
    b = _as_tensor(other)
    if getattr(a, "device", "cpu") == "cuda" or getattr(b, "device", "cpu") == "cuda":
        return _xlogy_cuda(a, b)
    xa = _cpu_data(a).astype(np.float64)
    xb = _cpu_data(b).astype(np.float64)
    zero = xa == 0.0
    with np.errstate(all="ignore"):
        y = np.where(zero, 0.0, xa * np.log(xb)).astype(np.float32)
    need = bool(a.requires_grad or b.requires_grad)
    out = Tensor(np.ascontiguousarray(y), requires_grad=need,
                 _parents=(a, b) if need else ())
    if need:
        with np.errstate(all="ignore"):
            # R142: torch 语义：dx = log(y)（x==0 且 y<=0 → 0）；dy = x/y（0/0 → nan）
            dx = np.where(zero & (xb <= 0.0), 0.0, np.log(xb))
            dy = xa / xb
        def bw(g, grads):
            gg = np.asarray(g, np.float32)
            if a.requires_grad:
                _acc(grads, a, (gg * dx).astype(np.float32))
            if b.requires_grad:
                _acc(grads, b, (gg * dy).astype(np.float32))
        out._backward = bw
    return out

def xlog1py(input, other):
    """torch.special.xlog1py: x==0 → 0；否则 x*log1p(y)。"""
    a = _as_tensor(input)
    b = _as_tensor(other)
    if getattr(a, "device", "cpu") == "cuda" or getattr(b, "device", "cpu") == "cuda":
        return _xlog1py_cuda(a, b)
    xa = _cpu_data(a).astype(np.float64)
    xb = _cpu_data(b).astype(np.float64)
    zero = xa == 0.0
    with np.errstate(all="ignore"):
        y = np.where(zero, 0.0, xa * np.log1p(xb)).astype(np.float32)
    need = bool(a.requires_grad or b.requires_grad)
    out = Tensor(np.ascontiguousarray(y), requires_grad=need,
                 _parents=(a, b) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g, np.float32)
            if a.requires_grad:
                _acc(grads, a, (gg * np.log1p(xb)).astype(np.float32))   # R142: torch 语义不掩码
            if b.requires_grad:
                _acc(grads, b, (gg * (xa / (1.0 + xb))).astype(np.float32))
        out._backward = bw
    return out


def logaddexp2(input, other):
    """torch.logaddexp2: log2(2^a + 2^b)，数值稳定 = logaddexp(a·ln2, b·ln2)/ln2。"""
    a = _as_tensor(input); b = _as_tensor(other)
    if getattr(a, "device", "cpu") == "cuda" or getattr(b, "device", "cpu") == "cuda":
        return _logaddexp2_cuda(a, b)
    from .functional_extra import logaddexp as _lae
    ln2 = math.log(2.0)
    return _lae(a * ln2, b * ln2) * (1.0 / ln2)


def entr(input):
    """torch.special.entr: x>0 → -x*log(x)；x==0 → 0；x<0 → -inf（torch 语义）。"""
    t = _as_tensor(input)
    if getattr(t, "device", "cpu") == "cuda":
        return _entr_cuda(t)
    x = _cpu_data(t).astype(np.float64)
    pos = x > 0.0
    zero = x == 0.0
    with np.errstate(all="ignore"):
        y = np.where(pos, -x * np.log(np.where(pos, x, 1.0)), np.where(zero, 0.0, -np.inf)).astype(np.float32)
    need = bool(getattr(t, "requires_grad", False))
    out = Tensor(np.ascontiguousarray(y), requires_grad=need, _parents=(t,) if need else ())
    if need:
        with np.errstate(all="ignore"):
            # torch: x>0 → -(log x + 1)；x==0 → +inf；x<0 → nan
            d = np.where(pos, -(np.log(np.where(pos, x, 1.0)) + 1.0),
                         np.where(zero, np.inf, np.nan)).astype(np.float32)
        def bw(g, grads):
            _acc(grads, t, np.asarray(g, np.float32) * d)
        out._backward = bw
    return out


# ---------------------------------------------------------------------------
# R142: CUDA 路径（tensor-op 组合；依赖 R136 的 CUDA where + R133 标量算术）
# ---------------------------------------------------------------------------

def _act_where(cond, x, y):
    """CUDA where 包装：x/y 都是 CPU 标量时 where() 会走 CPU 分支返回 CPU 张量；
    这里直接调 `_where_cuda`（它会把 0-d 标量 .cuda()）。"""
    from . import where as _w, _as_tensor as _at, _where_cuda
    xt = _at(x)
    yt = _at(y)
    if getattr(xt, "device", "cpu") == "cuda" or getattr(yt, "device", "cpu") == "cuda":
        return _w(cond, xt, yt)
    return _where_cuda(np.asarray(cond, dtype=bool), xt, yt)


def _relu6_cuda(t):
    xn = np.asarray(t.to_numpy(), np.float32)
    return _act_where((xn > 0.0) & (xn < 6.0), t, _act_where(xn >= 6.0, 6.0, 0.0))


def _hardtanh_cuda(t, lo, hi):
    xn = np.asarray(t.to_numpy(), np.float32)
    return _act_where((xn > lo) & (xn < hi), t, _act_where(xn <= lo, lo, hi))


def _celu_cuda(t, a):
    xn = np.asarray(t.to_numpy(), np.float32)
    neg = xn < 0.0
    z = (t * (1.0 / a)).clamp(max=0.0)      # x>=0 侧钳到 0，避免 exp 溢出
    e = z.exp()
    return _act_where(neg, a * (e - 1.0), t)


def _hardshrink_cuda(t, lam):
    xn = np.asarray(t.to_numpy(), np.float32)
    return _act_where(np.abs(xn) > lam, t, 0.0)


def _softshrink_cuda(t, lam):
    xn = np.asarray(t.to_numpy(), np.float32)
    pos = xn > lam
    neg = xn < -lam
    return _act_where(pos, t - lam, _act_where(neg, t + lam, 0.0))


def _logsigmoid_cuda(t):
    """CUDA logsigmoid：分段 where（避免 |x| 在 0 处 sign(0)=0 导致 x=0 梯度错）。

    x>0: −log(1+exp(−x))；x<=0: x − log(1+exp(x))。两侧 clamp 后 exp 参数 ≤0，不溢出。
    """
    xn = np.asarray(t.to_numpy(), np.float32)
    pos = xn > 0.0
    xc = t.clamp(max=0.0)
    v_neg = xc - (xc.exp() + 1.0).log()
    xp = t.clamp(min=0.0)
    v_pos = -(((xp * (-1.0)).exp() + 1.0).log())
    return _act_where(pos, v_pos, v_neg)


def _xlogy_cuda(a, b):
    """CUDA xlogy（torch 梯度语义）：dx = log(y)（x==0 且 y<=0 → 0）；dy = x/y（0/0 → nan）。"""
    from . import _cuda as _cuda_fn
    rt = _cuda_fn()
    xa = np.asarray(a.to_numpy(), np.float32)
    xb = np.asarray(b.to_numpy(), np.float32)
    xa2, xb2 = np.broadcast_arrays(xa, xb)
    shp = tuple(xa2.shape)
    zero = xa2 == 0.0
    with np.errstate(all="ignore"):
        y = np.where(zero, 0.0, xa2 * np.log(xb2)).astype(np.float32)
        dx = np.where(zero & (xb2 <= 0.0), 0.0, np.log(xb2)).astype(np.float32)
        dy = (xa2 / xb2).astype(np.float32)
    need = bool(getattr(a, "requires_grad", False) or getattr(b, "requires_grad", False))
    out = Tensor._from_gpu(rt.h2d(np.ascontiguousarray(y)), requires_grad=need,
                           _parents=(a, b) if need else ())
    if need:
        dx_t = Tensor(np.ascontiguousarray(dx)).cuda()
        dy_t = Tensor(np.ascontiguousarray(dy)).cuda()

        def bw(g, grads):
            if getattr(a, "requires_grad", False):
                ga = rt.mul(g, dx_t._gpu)
                if tuple(xa.shape) != shp:
                    ga = rt.unbroadcast(ga, tuple(xa.shape))
                _acc(grads, a, ga)
            if getattr(b, "requires_grad", False):
                gb = rt.mul(g, dy_t._gpu)
                if tuple(xb.shape) != shp:
                    gb = rt.unbroadcast(gb, tuple(xb.shape))
                _acc(grads, b, gb)

        out._backward = bw
    return out


def _xlog1py_cuda(a, b):
    """CUDA xlog1py（torch 梯度语义）：dx = log1p(y)；dy = x/(1+y)（不做 x==0 掩码）。"""
    from . import _cuda as _cuda_fn
    rt = _cuda_fn()
    xa = np.asarray(a.to_numpy(), np.float32)
    xb = np.asarray(b.to_numpy(), np.float32)
    xa2, xb2 = np.broadcast_arrays(xa, xb)
    shp = tuple(xa2.shape)
    zero = xa2 == 0.0
    with np.errstate(all="ignore"):
        y = np.where(zero, 0.0, xa2 * np.log1p(xb2)).astype(np.float32)
        dx = np.log1p(xb2).astype(np.float32)
        dy = (xa2 / (1.0 + xb2)).astype(np.float32)
    need = bool(getattr(a, "requires_grad", False) or getattr(b, "requires_grad", False))
    out = Tensor._from_gpu(rt.h2d(np.ascontiguousarray(y)), requires_grad=need,
                           _parents=(a, b) if need else ())
    if need:
        dx_t = Tensor(np.ascontiguousarray(dx)).cuda()
        dy_t = Tensor(np.ascontiguousarray(dy)).cuda()

        def bw(g, grads):
            if getattr(a, "requires_grad", False):
                ga = rt.mul(g, dx_t._gpu)
                if tuple(xa.shape) != shp:
                    ga = rt.unbroadcast(ga, tuple(xa.shape))
                _acc(grads, a, ga)
            if getattr(b, "requires_grad", False):
                gb = rt.mul(g, dy_t._gpu)
                if tuple(xb.shape) != shp:
                    gb = rt.unbroadcast(gb, tuple(xb.shape))
                _acc(grads, b, gb)

        out._backward = bw
    return out


def _logaddexp2_cuda(a, b):
    ln2 = 0.6931471805599453
    d = (a - b).abs()
    m = (a + b + d) * 0.5                  # max(a,b) = (a+b+|a−b|)/2
    return m + ((d * (-ln2)).exp() + 1.0).log() * (1.0 / ln2)


def _entr_cuda(t):
    """CUDA entr：值 = CPU 公式（x<0 → −inf）；梯度用显式 d（x==0 → +inf，x<0 → nan，同 torch/CPU）。"""
    from . import _cuda as _cuda_fn
    rt = _cuda_fn()
    x = _cpu_data(t).astype(np.float64)
    pos = x > 0.0
    zero = x == 0.0
    with np.errstate(all="ignore"):
        y = np.where(pos, -x * np.log(np.where(pos, x, 1.0)),
                     np.where(zero, 0.0, -np.inf)).astype(np.float32)
    buf = rt.h2d(np.ascontiguousarray(y))
    need = bool(getattr(t, "requires_grad", False))
    out = Tensor._from_gpu(buf, requires_grad=need, _parents=(t,) if need else ())
    if need:
        with np.errstate(all="ignore"):
            d = np.where(pos, -(np.log(np.where(pos, x, 1.0)) + 1.0),
                         np.where(zero, np.inf, np.nan)).astype(np.float32)
        d_t = Tensor(d).cuda()

        def bw(g, grads):
            _acc(grads, t, rt.mul(g, d_t._gpu))

        out._backward = bw
    return out
