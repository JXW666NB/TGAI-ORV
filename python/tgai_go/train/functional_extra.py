# -*- coding: utf-8 -*-
"""M2 batch 9 (R116): functional / nn-style ops — PyTorch aligned (精确解析反向, CPU; CUDA 组合回退).

Ops: layer_norm, rms_norm, elu, selu, mish, softplus, logaddexp, addcmul, addcdiv,
clamp_min, clamp_max, frac, copysign, heaviside.

设计（对照 PyTorch）：
  * 激活类（elu/selu/mish/softplus/logaddexp）走 numpy 前向 + 解析反向 —— 原因是 ORV 的
    `maximum/abs` 在并列点（例如 x=0）次梯度取 0，用组合链会在 x=0 与 torch 差 1 个导数
    （实测 elu'(0)=alpha、selu'(0)=scale*alpha、softplus'(0)=0.5、mish'(0)=0.6、logaddexp 并列 0.5）。
  * layer_norm / rms_norm / addcmul / addcdiv / clamp_min / clamp_max 用 ORV 组合（均值/方差/乘加，自动可微）。
  * frac / copysign / heaviside 用组合 + 常量 mask。
  CUDA：这一批目前 CPU host（numpy）；CUDA 张量明确 NotImplementedError（除组合型 op 可在 CUDA 上走组合）。
"""
import math
import numpy as np

from . import Tensor, _acc, _as_tensor
from . import functional as _F

__all__ = ["layer_norm", "rms_norm", "elu", "selu", "mish", "softplus",
           "logaddexp", "addcmul", "addcdiv", "clamp_min", "clamp_max",
           "frac", "copysign", "heaviside"]

_F32 = np.float32
_SELU_ALPHA = 1.6732632423543772848170429916717
_SELU_SCALE = 1.0507009873554804934193349852946


def _is_cuda_tensor(x):
    return isinstance(x, Tensor) and getattr(x, "device", "cpu") == "cuda"


def _norm_dim(dim, ndim, name="dim"):
    d = int(dim)
    if not (-ndim <= d < ndim):
        raise IndexError("%s=%d 越界（张量维度 ndim=%d）" % (name, d, ndim)
                         + "。修法：dim 取 [-ndim, ndim)")
    return d + ndim if d < 0 else d


def _host(t):
    """CPU numpy float64 副本（CUDA 张量明确报错：这些激活目前是 CPU host 参考）。"""
    if _is_cuda_tensor(t):
        raise NotImplementedError(
            "该 functional op 目前只有 CPU host 实现（numpy 前向 + 解析反向）"
            + "。修法：在 CPU 上算（.cpu()），或等 CUDA 内核补上")
    return np.asarray(t.to_numpy() if hasattr(t, "to_numpy") else t.data, dtype=np.float64)


def _unary(name, fwd64, bwd64, doc=""):
    """构造 host 一元 op：fwd64(x)->y(float64)；bwd64(x, y, g)->dx(float64)。

    R161: CUDA 输入走 host-fallback（numpy 前向/解析反向 → CUDA 壳；grad h2d 回 `_acc`）。
    """
    def op(input):
        t = input if isinstance(input, Tensor) else _as_tensor(np.asarray(input, dtype=_F32))
        is_cuda = _is_cuda_tensor(t)
        if is_cuda:
            from . import _cuda as _cuda_fn
            rt = _cuda_fn()
            x = np.asarray(t.to_numpy(), dtype=np.float64)
        else:
            x = _host(t)
        with np.errstate(all="ignore"):
            y = np.asarray(fwd64(x), dtype=_F32)
        need = bool(isinstance(t, Tensor) and getattr(t, "requires_grad", False))
        if is_cuda:
            y_h = np.ascontiguousarray(y) if y.ndim > 0 else y
            out = Tensor._from_gpu(rt.h2d(y_h), requires_grad=need,
                                   _parents=(t,) if need else ())
        else:
            out = Tensor(np.ascontiguousarray(y), requires_grad=need, _parents=(t,) if need else ())
        if need:
            def bw(g, grads):
                gg = np.asarray(g.to_numpy() if is_cuda else g, dtype=np.float64)
                with np.errstate(all="ignore"):
                    dx = np.asarray(bwd64(x, y.astype(np.float64), gg), dtype=_F32)
                if is_cuda:
                    dx_h = np.ascontiguousarray(dx) if dx.ndim > 0 else dx
                    _acc(grads, t, rt.h2d(dx_h))
                else:
                    _acc(grads, t, dx)
            out._backward = bw
        return out
    op.__name__ = name
    op.__doc__ = doc
    return op


# ---------------------------------------------------------------------------
# activations（精确解析反向，与 PyTorch CUDA/CPU 的 0 点约定一致）
# ---------------------------------------------------------------------------

def _elu_fwd(x, alpha):
    a = float(alpha)
    # torch: x > 0 ? x : alpha*(exp(x)-1)；x=0 归负分支（值 0，导 alpha）
    return np.where(x > 0.0, x, a * np.expm1(np.minimum(x, 0.0)))


def _elu_bwd(x, y, g, alpha):
    a = float(alpha)
    return g * np.where(x > 0.0, 1.0, a * np.exp(np.minimum(x, 0.0)))


def elu(input, alpha=1.0):
    """torch.nn.functional.elu: x>0 ? x : alpha*(exp(x)-1)；x=0 走负分支（导=alpha，同 torch）。"""
    a = float(alpha)
    return _unary("elu", lambda x: _elu_fwd(x, a), lambda x, y, g: _elu_bwd(x, y, g, a),
                  "torch.nn.functional.elu（解析反向；x=0 导数 = alpha）")(input)


def _selu_fwd(x):
    return _SELU_SCALE * _elu_fwd(x, _SELU_ALPHA)


def _selu_bwd(x, y, g):
    return _SELU_SCALE * _elu_bwd(x, y, g, _SELU_ALPHA)


def selu(input):
    """torch.nn.functional.selu（scale=1.0507009873554805, alpha=1.6732632423543772）。"""
    return _unary("selu", _selu_fwd, _selu_bwd,
                  "torch.nn.functional.selu（解析反向）")(input)


def _sp64(x, beta=1.0, threshold=20.0):
    """softplus float64：beta*x > threshold → x；否则 (max(a,0) + log1p(exp(-|a|)))/beta。"""
    a = np.asarray(x, dtype=np.float64) * float(beta)
    out = np.log1p(np.exp(-np.abs(a))) + np.maximum(a, 0.0)
    out = out / float(beta)
    if threshold is not None:
        out = np.where(a > float(threshold), np.asarray(x, dtype=np.float64), out)
    return out


def _sp_bwd64(x, g, beta=1.0, threshold=20.0):
    a = np.asarray(x, dtype=np.float64) * float(beta)
    s = 1.0 / (1.0 + np.exp(-np.clip(a, -60.0, 60.0)))     # sigmoid(beta*x)，x=0 → 0.5
    if threshold is not None:
        s = np.where(a > float(threshold), 1.0, s)
    return g * s


def softplus(input, beta=1.0, threshold=20.0):
    """torch.nn.functional.softplus: 1/beta*log(1+exp(beta*x))；beta*x>threshold 时线性。"""
    b = float(beta)
    return _unary("softplus", lambda x: _sp64(x, b, threshold),
                  lambda x, y, g: _sp_bwd64(x, g, b, threshold),
                  "torch.nn.functional.softplus（解析反向 sigmoid(beta*x)；x=0 导数 0.5）")(input)


def _mish_fwd(x):
    a = np.asarray(x, dtype=np.float64)
    return a * np.tanh(_sp64(a))


def _mish_bwd(x, y, g):
    a = np.asarray(x, dtype=np.float64)
    sp = _sp64(a)
    th = np.tanh(sp)
    sig = 1.0 / (1.0 + np.exp(-np.clip(a, -60.0, 60.0)))
    return g * (th + a * (1.0 - th * th) * sig)


def mish(input):
    """torch.nn.functional.mish: x * tanh(softplus(x))（解析反向；x=0 导数 0.6）。"""
    return _unary("mish", _mish_fwd, _mish_bwd, "torch.nn.functional.mish（解析反向）")(input)


def logaddexp(input, other):
    """torch.logaddexp: log(exp(a) + exp(b))；稳定式 a + softplus(b - a)（并列点导数各 0.5）。"""
    a = _as_tensor(input)
    b = _as_tensor(other)
    d = b - a
    return a + softplus(d, beta=1.0, threshold=20.0)


# ---------------------------------------------------------------------------
# normalisation（组合：mean/var/sqrt；自动可微）
# ---------------------------------------------------------------------------

def _norm_axes_check(shape, ns, name):
    if len(shape) < len(ns) or shape[-len(ns):] != ns:
        raise RuntimeError("%s: 输入最后 %d 维 %s 与 normalized_shape %s 不一致"
                           % (name, len(ns), shape[-len(ns):] if len(shape) >= len(ns) else shape, ns)
                           + "。修法：检查输入形状")
    return tuple(range(len(shape) - len(ns), len(shape)))


def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
    """torch.nn.functional.layer_norm（最后 len(normalized_shape) 维归一化，eps 加在方差上）。"""
    x = _as_tensor(input)
    ns = (int(normalized_shape),) if isinstance(normalized_shape, (int, np.integer)) \
        else tuple(int(v) for v in normalized_shape)
    if not ns:
        raise RuntimeError("layer_norm: normalized_shape 不能为空" + "。修法：传正整数或元组")
    shape = tuple(int(s) for s in x.shape)
    axes = _norm_axes_check(shape, ns, "layer_norm")
    if len(axes) == 1:                     # ORV 的 mean 只支持单轴；多轴时逐轴 reduce
        mu = x.mean(axis=axes[0], keepdims=True)
    else:
        mu = x.mean()
        # 多轴：先整体 reshape 成 (outer, inner) 再沿最后一维求 mean（等价）
        outer = int(np.prod(shape[:axes[0]])) if axes[0] > 0 else 1
        inner = int(np.prod(shape[axes[0]:]))
        xr = x.reshape((outer, inner))
        mu = xr.mean(axis=1, keepdims=True).reshape(shape[:axes[0]] + (1,) * len(axes))
        xc = xr - mu.reshape((outer, 1))
        var = (xc * xc).mean(axis=1, keepdims=True)
        y = (xc / (var + float(eps)).sqrt()).reshape(shape)
        if weight is not None:
            y = y * _as_tensor(weight)
        if bias is not None:
            y = y + _as_tensor(bias)
        return y
    xc = x - mu
    var = (xc * xc).mean(axis=axes[0], keepdims=True)
    y = xc / (var + float(eps)).sqrt()
    if weight is not None:
        y = y * _as_tensor(weight)
    if bias is not None:
        y = y + _as_tensor(bias)
    return y


def rms_norm(input, normalized_shape, weight=None, eps=1e-6):
    """RMSNorm: x / sqrt(mean(x^2) + eps) * weight（最后 len(normalized_shape) 维）。"""
    x = _as_tensor(input)
    ns = (int(normalized_shape),) if isinstance(normalized_shape, (int, np.integer)) \
        else tuple(int(v) for v in normalized_shape)
    shape = tuple(int(s) for s in x.shape)
    axes = _norm_axes_check(shape, ns, "rms_norm")
    if len(axes) == 1:
        ms = (x * x).mean(axis=axes[0], keepdims=True)
        y = x / (ms + float(eps)).sqrt()
    else:
        outer = int(np.prod(shape[:axes[0]])) if axes[0] > 0 else 1
        inner = int(np.prod(shape[axes[0]:]))
        xr = x.reshape((outer, inner))
        ms = (xr * xr).mean(axis=1, keepdims=True)
        y = (xr / (ms + float(eps)).sqrt()).reshape(shape)
    if weight is not None:
        y = y * _as_tensor(weight)
    return y


# ---------------------------------------------------------------------------
# elementwise helpers
# ---------------------------------------------------------------------------

def addcmul(input, tensor1, tensor2, value=1.0):
    """torch.addcmul: input + value * tensor1 * tensor2。"""
    return _as_tensor(input) + _as_tensor(tensor1) * _as_tensor(tensor2) * float(value)


def addcdiv(input, tensor1, tensor2, value=1.0):
    """torch.addcdiv: input + value * tensor1 / tensor2。"""
    return _as_tensor(input) + _as_tensor(tensor1) / _as_tensor(tensor2) * float(value)


def clamp_min(input, min_val):
    """torch.clamp_min（= torch.clamp(input, min=min_val)）。"""
    return _as_tensor(input).maximum(float(min_val))


def clamp_max(input, max_val):
    """torch.clamp_max。"""
    return _as_tensor(input).minimum(float(max_val))


def frac(input):
    """torch.frac: x - trunc(x)（小数部分，符号随 x；梯度同 x：非整数处 1，整数处 0——取 torch 语义）。"""
    x = _as_tensor(input)
    from . import trunc as _trunc_impl
    return x - _trunc_impl(x)


def copysign(input, other):
    """torch.copysign: |input| 取 other 的符号位（other>=0 → +，<0 → -；-0 归 +）。"""
    x = _as_tensor(input)
    y = _as_tensor(other)
    ax = x.abs()
    m = (np.asarray(y.to_numpy() if hasattr(y, "to_numpy") else y.data) >= 0.0).astype(np.float32)
    sign = _as_tensor(m * 2.0 - 1.0)
    if _is_cuda_tensor(ax):
        sign = sign.cuda()          # R161: 常量 mask 要在 CUDA 上（此前 CPU mask 与 CUDA ax 混用 → RuntimeError）
    # 用常量 mask 组合：|x| * (2m-1)，mask 无梯度 → 梯度 = sign_mask * sign(x)（0 处 torch = 0）
    return ax * sign.reshape(tuple(ax.shape)) if tuple(m.shape) == tuple(ax.shape) \
        else ax * sign


def heaviside(input, values):
    """torch.heaviside: x>0 → 1, x<0 → 0, x==0 → values（逐元素）。"""
    x = _as_tensor(input)
    v = _as_tensor(values)
    xn = np.asarray(x.to_numpy() if hasattr(x, "to_numpy") else x.data)
    ones = (xn > 0.0).astype(np.float32)
    eq0 = (xn == 0.0).astype(np.float32)
    if _is_cuda_tensor(x) or _is_cuda_tensor(v):
        # R161: CUDA 输出（此前返回 CPU 张量 = device drop）
        from . import _cuda as _cuda_fn
        rt = _cuda_fn()
        ot = Tensor._from_gpu(rt.h2d(np.ascontiguousarray(ones)))
        et = Tensor._from_gpu(rt.h2d(np.ascontiguousarray(eq0)))
        if not _is_cuda_tensor(v):
            if int(np.prod(tuple(v.shape))) == 1:      # 标量 values（Python float / 0-d Tensor）→ CUDA 标量
                v = v.cuda()
            else:
                raise RuntimeError("heaviside: CUDA input 时 values 须为 CUDA 张量或标量")
        return ot + et * v
    return _as_tensor(ones) + _as_tensor(eq0) * v
