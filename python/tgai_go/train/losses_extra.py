# -*- coding: utf-8 -*-
"""R128 — 通用损失函数 / one_hot / normalize（torch 对齐；numpy float64 前向 + 解析反向）.

新增：
  mse_loss(input, target, reduction='mean'|'sum'|'none')
  l1_loss(input, target, reduction=...)
  smooth_l1_loss(input, target, beta=1.0, reduction=...)
  huber_loss(input, target, delta=1.0, reduction=...)
  nll_loss(input, target, weight=None, ignore_index=-100, reduction=...)
  kl_div(input, target, reduction='batchmean'|'sum'|'mean'|'none', log_target=False)
  binary_cross_entropy(input, target, weight=None, reduction=...)
  binary_cross_entropy_with_logits(input, target, weight=None, reduction=..., pos_weight=None)
  one_hot(tensor, num_classes=-1) -> int64 Tensor
  normalize(input, p=2.0, dim=1, eps=1e-12)   （F.normalize）
边界与 torch 一致：smooth_l1 beta=1 时为 0.5d² (|d|<1) / |d|-0.5；huber delta=1 同式但 beta=delta；
kl_div = xlogy(t,y) - y log x（reduction batchmean 除 batch 大小 = target.size(0)）；nll ignore_index 不贡献 grad。
"""
import numpy as np

from . import Tensor, _as_tensor, _acc

__all__ = ["mse_loss", "l1_loss", "smooth_l1_loss", "huber_loss", "nll_loss", "kl_div",
           "binary_cross_entropy", "binary_cross_entropy_with_logits", "one_hot", "normalize"]


def _np(t):
    return np.asarray(t.to_numpy() if hasattr(t, "to_numpy") else t, np.float32)


def _raw(t):
    """不强制 float32 的原始 numpy（整数/布尔标签用）。"""
    return np.asarray(t.to_numpy() if hasattr(t, "to_numpy") else t)


def _red_factor(reduction, n):
    if reduction == "mean":
        return 1.0 / float(n) if n > 0 else 0.0
    if reduction == "sum":
        return 1.0
    if reduction == "none":
        return None
    raise ValueError("reduction 必须是 'mean'/'sum'/'none'，收到 %r" % (reduction,)
                     + "。修法：用 torch 的三选一")


def _make_out(y, need, t_inputs):
    """从 numpy 结果造 Tensor（reduction=none 时保留数组；已乘好系数）。"""
    arr = np.asarray(y, np.float32)
    return Tensor(np.ascontiguousarray(arr), requires_grad=bool(need),
                  _parents=tuple(t_inputs) if need else ())


# ---------------------------------------------------------------------------
# 回归损失（elementwise + reduction）
# ---------------------------------------------------------------------------

def _elementwise_loss(input, target, fwd, bwd, reduction, t_inputs, name):
    a = _as_tensor(input)
    b = _as_tensor(target)
    xa = _np(a).astype(np.float64); xb = _np(b).astype(np.float64)
    if xa.shape != xb.shape:
        try:
            bs = tuple(np.broadcast_shapes(xa.shape, xb.shape))
            xa = np.broadcast_to(xa, bs); xb = np.broadcast_to(xb, bs)
        except Exception:
            raise RuntimeError("%s: input %s 与 target %s 不可广播" % (name, xa.shape, xb.shape)
                               + "。修法：两者同形或可广播")
    with np.errstate(all="ignore"):
        v = np.asarray(fwd(xa, xb), np.float64)        # elementwise loss
        d = np.asarray(bwd(xa, xb), np.float64)        # dL/dx 逐元素
    n = v.size
    if reduction == "mean":
        y = np.asarray(v.mean(), np.float32); coef = 1.0 / n
    elif reduction == "sum":
        y = np.asarray(v.sum(), np.float32); coef = 1.0
    elif reduction == "none":
        y = v.astype(np.float32); coef = None
    else:
        raise ValueError("reduction 必须是 'mean'/'sum'/'none'，收到 %r" % (reduction,))
    need = bool(getattr(a, "requires_grad", False) or getattr(b, "requires_grad", False))
    out = Tensor(np.asarray(y, np.float32) if np.ndim(y) == 0 else np.ascontiguousarray(y),
                 requires_grad=need, _parents=(a, b) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g, np.float64)
            if coef is None:
                dx = d * gg
                if getattr(a, "requires_grad", False):
                    _acc(grads, a, np.asarray(dx, np.float32))
                if getattr(b, "requires_grad", False):
                    _acc(grads, b, np.asarray(-dx, np.float32))
            else:
                dx = d * (gg * coef) if np.ndim(gg) else d * float(gg) * coef
                if getattr(a, "requires_grad", False):
                    _acc(grads, a, np.asarray(dx, np.float32))
                if getattr(b, "requires_grad", False):
                    _acc(grads, b, np.asarray(-dx, np.float32))
        out._backward = bw
    return out


def _is_cuda(t):
    return getattr(t, "device", "cpu") == "cuda"


def _cuda_guard(name, *tensors):
    """CUDA 输入但目前是 host-numpy 实现的算子：明确报错（以前会静默返回 CPU 张量）。"""
    for t in tensors:
        if getattr(t, "device", "cpu") == "cuda":
            raise NotImplementedError(
                "%s: CUDA 输入尚未实现（当前为 numpy host 实现，以前会静默返回 CPU 张量）" % name
                + "。修法：先 .cpu() 再算（仅值/日志），或改用 CUDA 可用的组合"
                  "（如 T.log_softmax + T.cross_entropy；回归损失 mse/l1/smooth_l1/huber 已支持 CUDA）")


def _elementwise_loss_cuda(a, b, kind, reduction, param=None):
    """CUDA 组合实现（tensor ops + autograd）。

    CUDA 的 where 尚未实现（R135 探针），所以 smooth_l1/huber 用 clamp(max=) 变形：
      u = |d|.clamp(max=beta) -> 0.5/beta*u^2 + (|d| - u)   （u<beta 时 = 0.5 d^2/beta；否则 |d|-0.5beta）
    结果与 torch 对拍一致（V100）。
    """
    d = a - b
    if kind == "mse":
        v = d * d
    elif kind == "l1":
        v = d.abs()
    elif kind == "smooth_l1":
        ab = d.abs(); u = ab.clamp(max=param)
        v = (0.5 / param) * (u * u) + (ab - u)
    elif kind == "huber":
        ab = d.abs(); u = ab.clamp(max=param)
        v = 0.5 * (u * u) + param * (ab - u)
    else:
        raise ValueError("_elementwise_loss_cuda: unknown kind %r" % (kind,))
    if reduction == "mean":
        return v.mean()
    if reduction == "sum":
        return v.sum()
    if reduction == "none":
        return v
    raise ValueError("reduction 必须是 'mean'/'sum'/'none'，收到 %r" % (reduction,)
                     + "。修法：用 torch 的三选一")


def _cuda_weight(wt):
    """weight / pos_weight → CUDA 张量（CPU 标量/数组自动 .cuda()；None → None）。"""
    if wt is None:
        return None
    t = _as_tensor(wt)
    if getattr(t, "device", "cpu") != "cuda":
        t = t.cuda()
    return t


def _cuda_reduce_loss(v, reduction, name):
    if reduction == "none":
        return v
    if reduction == "sum":
        return v.sum()
    if reduction == "mean":
        return v.mean()
    raise ValueError(name + ": reduction 必须是 mean/sum/none，收到 %r" % (reduction,))


def _bce_with_logits_cuda(a, b, weight, reduction, pos_weight):
    """CUDA: (1−t)·x + lw·(log(1+exp(−|x|)) + max(−x,0))，lw=1+(pw−1)·t（同 torch，R137 修正）。"""
    neg_abs = a.abs() * (-1.0)
    log_term = (neg_abs.exp() + 1.0).log() + (a * (-1.0)).clamp(min=0.0)
    if pos_weight is not None:
        pw = _cuda_weight(pos_weight)
        lw = 1.0 + (pw - 1.0) * b
        v = (1.0 - b) * a + lw * log_term
    else:
        v = (1.0 - b) * a + log_term
    if weight is not None:
        v = v * _cuda_weight(weight)
    return _cuda_reduce_loss(v, reduction, "binary_cross_entropy_with_logits")


def _bce_cuda(a, b, weight, reduction):
    """CUDA: −(t·log x + (1−t)·log(1−x))；autograd 自动给梯度。"""
    v = -(b * a.log() + (1.0 - b) * (1.0 - a).log())
    if weight is not None:
        v = v * _cuda_weight(weight)
    return _cuda_reduce_loss(v, reduction, "binary_cross_entropy")


def _kl_div_cuda(a, b, reduction, log_target):
    """CUDA kl_div；log_target=False 用 T.where 掩掉 t<=0 的项（t·log t → 0）。"""
    from . import where as _where
    if log_target:
        v = b.exp() * (b - a)
    else:
        cond = np.asarray(b.to_numpy() > 0, dtype=bool)
        safe = _where(cond, b, 1.0)
        v = _where(cond, b * (safe.log() - a), 0.0)
    if reduction == "batchmean":
        n = int(v.shape[0]) if len(tuple(v.shape)) else 1
        return v.sum() / float(n)
    if reduction == "none":
        return v
    if reduction == "sum":
        return v.sum()
    if reduction == "mean":
        return v.mean()
    raise ValueError("kl_div: reduction 必须是 batchmean/sum/mean/none，收到 %r" % (reduction,))


def _nll_loss_cuda(a, tgt, weight, ignore_index, reduction):
    """CUDA nll_loss via one-hot mask: elem_i = −Σ_c a[i,c]·onehot(ignored→0)；autograd 流回 a。"""
    tg = np.asarray(_raw(tgt)).astype(np.int64).reshape(-1)
    shp = tuple(int(s) for s in a.shape)
    if len(shp) == 1:
        x = a.reshape(1, shp[0])
        N, C = 1, shp[0]
    else:
        x = a
        N, C = shp[0], shp[1]
    if tg.size != N:
        raise RuntimeError("nll_loss: target 长度 %d 与 input 的 batch %d 不一致" % (tg.size, N)
                           + "。修法：target 形状 [N]")
    wt = None if weight is None else np.asarray(_np(weight), np.float64).reshape(-1)
    ign = int(ignore_index)
    valid = tg != ign
    idx = np.where(valid, tg, 0)
    if np.any(idx < 0) or np.any(idx >= C):
        raise IndexError("nll_loss: target 越界（需 0<=t<%d 或等于 ignore_index）" % C)
    oh = np.zeros((N, C), np.float32)
    oh[np.arange(N), idx] = 1.0
    oh_t = Tensor(oh).cuda()
    elem = -(x * oh_t).sum(axis=1)                   # (N,)
    if wt is not None:
        wv = np.where(valid, wt[idx], 0.0).astype(np.float32)
        elem = elem * Tensor(wv).cuda()
    else:
        elem = elem * Tensor(valid.astype(np.float32)).cuda()
    if reduction == "none":
        return elem
    if reduction == "sum":
        return elem.sum()
    if reduction == "mean":
        denom = float((wt[idx][valid].sum() if wt is not None else valid.sum()))
        ssum = elem.sum()
        return ssum / denom if denom > 0 else ssum * 0.0
    raise ValueError("reduction 必须是 'mean'/'sum'/'none'，收到 %r" % (reduction,))


def _normalize_cuda(t, p, dim, eps):
    """CUDA F.normalize: 范数用 CUDA sum/abs/max；denom=max(norm,eps)；零行 via where → 梯度 0（同 torch）。

    p=2 时零行不能用 sqrt(0) 反传（0/0 → nan；V100 实测）：先 `sq_safe = where(zero, 1.0, sq)` 再开方，
    然后 `y = where(zero, 0.0, t/denom)`，零行值 0 且梯度 0（对拍 torch F.normalize）。
    """
    from . import where as _where
    pf = float(p)
    nd = len(tuple(t.shape))
    dd = int(dim)
    if dd < 0:
        dd += nd
    if dd < 0 or dd >= nd:
        raise IndexError("normalize: dim=%r 越界（ndim=%d）" % (dim, nd) + "。修法：dim 取 [-ndim, ndim)")
    if pf == 2.0:
        sq = (t * t).sum(axis=dd, keepdims=True)
        zero = np.asarray(sq.to_numpy() < float(eps) * float(eps), dtype=bool)
        if zero.any():
            sq_safe = _where(zero, 1.0, sq)
            nrm = sq_safe.sqrt()
            denom = nrm.maximum(float(eps))
            return _where(zero, 0.0, t / denom)
        return t / sq.sqrt().maximum(float(eps))
    if pf == 1.0:
        nrm = t.abs().sum(axis=dd, keepdims=True)
    elif pf == float("inf"):
        nrm = t.abs().max(axis=dd, keepdims=True)
    else:
        nrm = (t.abs() ** pf).sum(axis=dd, keepdims=True) ** (1.0 / pf)
    denom = nrm.maximum(float(eps))
    return t / denom


def mse_loss(input, target, reduction="mean"):
    """torch.nn.functional.mse_loss: (input - target)^2，按 reduction 归约。"""
    a = _as_tensor(input); b = _as_tensor(target)
    if _is_cuda(a) or _is_cuda(b):
        return _elementwise_loss_cuda(a, b, "mse", reduction)
    return _elementwise_loss(input, target, lambda x, y: (x - y) ** 2,
                             lambda x, y: 2.0 * (x - y), reduction, (input, target), "mse_loss")


def l1_loss(input, target, reduction="mean"):
    """torch.nn.functional.l1_loss: |input - target|，按 reduction 归约。"""
    a = _as_tensor(input); b = _as_tensor(target)
    if _is_cuda(a) or _is_cuda(b):
        return _elementwise_loss_cuda(a, b, "l1", reduction)
    return _elementwise_loss(input, target, lambda x, y: np.abs(x - y),
                             lambda x, y: np.sign(x - y), reduction, (input, target), "l1_loss")


def smooth_l1_loss(input, target, beta=1.0, reduction="mean"):
    """torch.nn.functional.smooth_l1_loss（beta 默认 1.0）：|d|<beta → 0.5d²/beta；否则 |d|-0.5β."""
    be = float(beta)
    if be <= 0:
        raise ValueError("smooth_l1_loss: beta 必须 > 0，收到 %r" % (beta,))
    a = _as_tensor(input); b = _as_tensor(target)
    if _is_cuda(a) or _is_cuda(b):
        return _elementwise_loss_cuda(a, b, "smooth_l1", reduction, param=be)
    return _elementwise_loss(
        input, target,
        lambda x, y: np.where(np.abs(x - y) < be, 0.5 * (x - y) ** 2 / be, np.abs(x - y) - 0.5 * be),
        lambda x, y: np.where(np.abs(x - y) < be, (x - y) / be, np.sign(x - y)),
        reduction, (input, target), "smooth_l1_loss")


def huber_loss(input, target, delta=1.0, reduction="mean"):
    """torch.nn.functional.huber_loss（delta 默认 1.0）：|d|<delta → 0.5d²；否则 delta(|d|-0.5delta)."""
    de = float(delta)
    if de <= 0:
        raise ValueError("huber_loss: delta 必须 > 0，收到 %r" % (delta,))
    a = _as_tensor(input); b = _as_tensor(target)
    if _is_cuda(a) or _is_cuda(b):
        return _elementwise_loss_cuda(a, b, "huber", reduction, param=de)
    return _elementwise_loss(
        input, target,
        lambda x, y: np.where(np.abs(x - y) < de, 0.5 * (x - y) ** 2, de * (np.abs(x - y) - 0.5 * de)),
        lambda x, y: np.where(np.abs(x - y) < de, (x - y), de * np.sign(x - y)),
        reduction, (input, target), "huber_loss")


# ---------------------------------------------------------------------------
# nll_loss / kl_div / bce / bce_with_logits
# ---------------------------------------------------------------------------

def nll_loss(input, target, weight=None, ignore_index=-100, reduction="mean"):
    """torch.nn.functional.nll_loss: input 为 log-probs [N,C]（或 [C]），target 为类别；支持 ignore_index / weight."""
    a = _as_tensor(input)
    tgt = _as_tensor(target)
    if _is_cuda(a) or _is_cuda(tgt):
        return _nll_loss_cuda(a, tgt, weight, ignore_index, reduction)
    _cuda_guard("nll_loss", a, tgt)
    xa = _np(a).astype(np.float64)
    tg = np.asarray(_raw(tgt)).astype(np.int64).reshape(-1)
    if xa.ndim == 1:
        xa = xa.reshape(1, -1)
    N, C = xa.shape
    if tg.size != N:
        raise RuntimeError("nll_loss: target 长度 %d 与 input 的 batch %d 不一致" % (tg.size, N)
                           + "。修法：target 形状 [N]")
    wt = None if weight is None else np.asarray(_np(weight), np.float64).reshape(-1)
    ign = int(ignore_index)
    valid = tg != ign
    idx = np.where(valid, tg, 0)
    if np.any(idx < 0) or np.any(idx >= C):
        raise IndexError("nll_loss: target 越界（需 0<=t<%d 或等于 ignore_index）" % C)
    pick = xa[np.arange(N), idx]                     # log prob of the right class
    loss = -pick
    if wt is not None:
        loss = loss * wt[idx]
    loss = np.where(valid, loss, 0.0)
    if reduction == "none":
        y = loss.astype(np.float32)
    elif reduction == "sum":
        y = np.float32(loss.sum())
    elif reduction == "mean":
        denom = float((wt[idx][valid].sum() if wt is not None else valid.sum()))
        y = np.float32(loss.sum() / denom) if denom > 0 else np.float32(0.0)
    else:
        raise ValueError("reduction 必须是 'mean'/'sum'/'none'，收到 %r" % (reduction,))
    need = bool(getattr(a, "requires_grad", False) or getattr(tgt, "requires_grad", False))
    # 注意：target 是整数标签（不可微）；只给 input 传梯度
    out = Tensor(np.asarray(y, np.float32) if np.ndim(y) == 0 else np.ascontiguousarray(y),
                 requires_grad=need, _parents=(a,) if need else ())
    if need:
        coef = 1.0
        if reduction == "mean":
            coef = 1.0 / denom if denom > 0 else 0.0
        elif reduction == "none":
            coef = None
        def bw(g, grads):
            gg = np.asarray(g, np.float64)
            dx = np.zeros_like(xa)
            if coef is None:
                dx[np.arange(N), idx] = -np.where(valid, gg.reshape(-1), 0.0) * (wt[idx] if wt is not None else 1.0)
            else:
                dx[np.arange(N), idx] = -np.where(valid, 1.0, 0.0) * (wt[idx] if wt is not None else 1.0) * float(np.asarray(gg).reshape(-1)[0]) * coef
            _acc(grads, a, dx.astype(np.float32).reshape(tuple(a.shape)))
        out._backward = bw
    return out


def kl_div(input, target, reduction="mean", log_target=False):
    """torch.nn.functional.kl_div: target*log(target/input)（input 为 log-probs；或 log_target=True 时两者为 log-probs）."""
    a = _as_tensor(input)
    b = _as_tensor(target)
    if _is_cuda(a) or _is_cuda(b):
        return _kl_div_cuda(a, b, reduction, log_target)
    _cuda_guard("kl_div", a, b)
    xa = _np(a).astype(np.float64); xb = _np(b).astype(np.float64)
    if xa.shape != xb.shape:
        try:
            bs = tuple(np.broadcast_shapes(xa.shape, xb.shape))
            xa = np.broadcast_to(xa, bs); xb = np.broadcast_to(xb, bs)
        except Exception:
            raise RuntimeError("kl_div: input %s 与 target %s 不可广播" % (xa.shape, xb.shape))
    with np.errstate(all="ignore"):
        if log_target:
            # target 是 log-probs: kl = exp(t)*(t - x)
            v = np.exp(xb) * (xb - xa)
            dx = -np.exp(xb)
            dy = np.exp(xb) * (xb - xa + 1.0)
        else:
            # kl = xlogy(t, t) - t*x  (target 为 prob)
            v = np.where(xb > 0, xb * (np.log(np.where(xb > 0, xb, 1.0)) - xa), 0.0)
            dx = -xb
            dy = np.log(np.where(xb > 0, xb, 1.0)) + 1.0 - xa
            dy = np.where(xb > 0, dy, 0.0)
    n = v.size
    if reduction == "none":
        y = v.astype(np.float32); coef = None
    elif reduction == "sum":
        y = np.float32(v.sum()); coef = 1.0
    elif reduction == "mean":
        y = np.float32(v.mean()); coef = 1.0 / n
    elif reduction == "batchmean":
        y = np.float32(v.sum() / xa.shape[0]); coef = 1.0 / xa.shape[0]
    else:
        raise ValueError("kl_div: reduction 必须是 batchmean/sum/mean/none，收到 %r" % (reduction,))
    need = bool(getattr(a, "requires_grad", False) or getattr(b, "requires_grad", False))
    out = Tensor(np.asarray(y, np.float32) if np.ndim(y) == 0 else np.ascontiguousarray(y),
                 requires_grad=need, _parents=(a, b) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g, np.float64)
            if coef is None:
                _acc(grads, a, (dx * gg).astype(np.float32)) if getattr(a, "requires_grad", False) else None
                _acc(grads, b, (dy * gg).astype(np.float32)) if getattr(b, "requires_grad", False) else None
            else:
                c = float(np.asarray(gg).reshape(-1)[0]) * coef
                if getattr(a, "requires_grad", False):
                    _acc(grads, a, (dx * c).astype(np.float32))
                if getattr(b, "requires_grad", False):
                    _acc(grads, b, (dy * c).astype(np.float32))
        out._backward = bw
    return out


def binary_cross_entropy(input, target, weight=None, reduction="mean"):
    """torch.nn.functional.binary_cross_entropy: -(t log x + (1-t) log(1-x))；支持 weight."""
    a = _as_tensor(input); b = _as_tensor(target)
    if _is_cuda(a) or _is_cuda(b):
        return _bce_cuda(a, b, weight, reduction)
    _cuda_guard("binary_cross_entropy", a, b)
    xa = _np(a).astype(np.float64); xb = _np(b).astype(np.float64)
    with np.errstate(all="ignore"):
        v = -(xb * np.log(xa) + (1.0 - xb) * np.log(1.0 - xa))
        d = -(xb / xa) + (1.0 - xb) / (1.0 - xa)
    return _reduce_weighted(a, b, v, d, weight, reduction, name="binary_cross_entropy", t_inputs=(a, b))


def _reduce_weighted(a, b, v, d, weight, reduction, name, t_inputs, dy=None):
    wt = None if weight is None else np.asarray(_np(weight), np.float64)
    if wt is not None:
        if wt.shape != v.shape:
            try:
                wt = np.broadcast_to(wt, v.shape)
            except Exception:
                raise RuntimeError(name + ": weight 形状 %s 与输入 %s 不匹配" % (wt.shape, v.shape))
        v = v * wt
        d = d * wt
    n = v.size
    if reduction == "none":
        y = v.astype(np.float32); coef = None
    elif reduction == "sum":
        y = np.float32(v.sum()); coef = 1.0
    elif reduction == "mean":
        y = np.float32(v.mean()); coef = 1.0 / n
    else:
        raise ValueError(name + ": reduction 必须是 mean/sum/none，收到 %r" % (reduction,))
    need = bool(getattr(a, "requires_grad", False) or getattr(b, "requires_grad", False))
    out = Tensor(np.asarray(y, np.float32) if np.ndim(y) == 0 else np.ascontiguousarray(y),
                 requires_grad=need, _parents=tuple(t_inputs) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g, np.float64)
            if coef is None:
                if getattr(a, "requires_grad", False):
                    _acc(grads, a, (d * gg).astype(np.float32))
                if getattr(b, "requires_grad", False) and dy is not None:
                    _acc(grads, b, (dy * wt * gg if wt is not None else dy * gg).astype(np.float32))
            else:
                c = float(np.asarray(gg).reshape(-1)[0]) * coef
                if getattr(a, "requires_grad", False):
                    _acc(grads, a, (d * c).astype(np.float32))
                if getattr(b, "requires_grad", False) and dy is not None:
                    _acc(grads, b, (dy * (wt if wt is not None else 1.0) * c).astype(np.float32))
        out._backward = bw
    return out


def binary_cross_entropy_with_logits(input, target, weight=None, reduction="mean", pos_weight=None):
    """torch.nn.functional.binary_cross_entropy_with_logits: 稳定式 max(x,0) - x*t + log1p(exp(-|x|)).

    pos_weight: 每元素乘子 lw = 1 + (pos_weight - 1) * t（正样本加权；同 torch）。
    """
    a = _as_tensor(input); b = _as_tensor(target)
    if _is_cuda(a) or _is_cuda(b):
        return _bce_with_logits_cuda(a, b, weight, reduction, pos_weight)
    _cuda_guard("binary_cross_entropy_with_logits", a, b)
    xa = _np(a).astype(np.float64); xb = _np(b).astype(np.float64)
    with np.errstate(all="ignore"):
        base = np.maximum(xa, 0.0) - xa * xb + np.log1p(np.exp(-np.abs(xa)))
        db = 1.0 / (1.0 + np.exp(-np.clip(xa, -60, 60))) - xb
    if pos_weight is not None:
        pw = np.asarray(_np(pos_weight), np.float64)
        lw = 1.0 + (pw - 1.0) * xb
        try:
            lw = np.broadcast_to(lw, base.shape)
        except Exception:
            raise RuntimeError("bce_with_logits: pos_weight 形状不可广播到输入")
        # R137 fix（torch 语义）：torch 的 pos_weight 乘在「正类那一项」上：
        #   loss = (1−t)·x + lw·(log1p(exp(−|x|)) + max(−x,0)),  lw = 1 + (pw−1)·t
        # 旧实现 base·lw 在 soft target (0<t<1) 上与 torch 不一致（R128 测试只用了 0/1 target 没抓到）；
        # 梯度 dL/dx = (1−t) + lw·(sigmoid(x) − 1)。
        sig = 1.0 / (1.0 + np.exp(-np.clip(xa, -60, 60)))
        v = (1.0 - xb) * xa + lw * (np.log1p(np.exp(-np.abs(xa))) + np.maximum(-xa, 0.0))
        d = (1.0 - xb) + lw * (sig - 1.0)
    else:
        v = base
        d = db
    return _reduce_weighted(a, b, v, d, weight, reduction,
                            name="binary_cross_entropy_with_logits", t_inputs=(a, b), dy=None)

# ---------------------------------------------------------------------------
# one_hot / normalize
# ---------------------------------------------------------------------------

def one_hot(tensor, num_classes=-1):
    """torch.nn.functional.one_hot: 整数张量 → 末维加 num_classes 的 int64 one-hot；num_classes=-1 → max+1."""
    t = _as_tensor(tensor)
    _cuda_guard("one_hot", t)
    arr = np.asarray(_raw(t))
    if np.issubdtype(arr.dtype, np.floating):
        raise RuntimeError("one_hot: 需要整数张量（收到 float）" + "。修法：先 .long()")
    idx = arr.astype(np.int64)
    if idx.size and idx.min() < 0:
        raise RuntimeError("one_hot: 输入含负索引" + "。修法：类别索引须 >= 0")
    nc = int(num_classes)
    if nc < 0:
        nc = int(idx.max()) + 1 if idx.size else 0
    elif nc > 0 and idx.size and idx.max() >= nc:
        raise RuntimeError("one_hot: 输入最大索引 %d >= num_classes %d" % (int(idx.max()), nc)
                           + "。修法：num_classes 覆盖最大索引")
    out = np.zeros(idx.shape + (nc,), dtype=np.int64)
    if idx.size:
        flat = idx.reshape(-1)
        out.reshape(-1, nc)[np.arange(flat.size), flat] = 1
    return Tensor(out, requires_grad=False, dtype=_int64_dtype())


def _int64_dtype():
    from . import int64 as _i64
    return _i64


def normalize(input, p=2.0, dim=1, eps=1e-12, out=None):
    """torch.nn.functional.normalize: input / max(||input||_p, eps)（显式解析反向，可微）.

    注意：零行（norm < eps）时按 torch 语义梯度为 0（不是 1/eps•g；torch 的 norm 在 0 处梯度 0）。
    """
    t = _as_tensor(input)
    if _is_cuda(t):
        return _normalize_cuda(t, p, dim, eps)
    _cuda_guard("normalize", t)
    pf = float(p)
    d = int(dim)
    xa = _np(t).astype(np.float64)
    nd = xa.ndim
    dd = d + nd if d < 0 else d
    if pf == 2.0:
        nrm = np.sqrt((xa * xa).sum(axis=dd, keepdims=True))
    elif pf == 1.0:
        nrm = np.abs(xa).sum(axis=dd, keepdims=True)
    elif pf == float("inf"):
        nrm = np.abs(xa).max(axis=dd, keepdims=True)
    else:
        nrm = (np.abs(xa) ** pf).sum(axis=dd, keepdims=True) ** (1.0 / pf)
    denom = np.maximum(nrm, float(eps))
    y = (xa / denom).astype(np.float32)
    need = bool(getattr(t, "requires_grad", False))
    out_t = Tensor(np.ascontiguousarray(y), requires_grad=need, _parents=(t,) if need else ())
    if need:
        sign = np.sign(xa)
        def bw(g, grads):
            gg = np.asarray(g, np.float64)
            if pf == 2.0:
                dot = (gg * xa).sum(axis=dd, keepdims=True)
                dx = gg / denom - xa * dot / (denom ** 3)
            else:
                # 一般 p 范数：d nrm/dx = sign(x)*|x|^(p-1) / nrm^(p-1)
                with np.errstate(all="ignore"):
                    dn = sign * (np.abs(xa) ** (pf - 1.0)) / (nrm ** (pf - 1.0))
                dot = (gg * xa).sum(axis=dd, keepdims=True)
                dx = gg / denom - xa * (gg * dn).sum(axis=dd, keepdims=True) / (denom ** 2)
            # 零行：norm < eps（denom == eps 且 nrm < eps）→ 梯度为 0（同 torch）
            zero_row = (nrm < float(eps))
            dx = np.where(zero_row, 0.0, dx)
            _acc(grads, t, dx.astype(np.float32))
        out_t._backward = bw
    return out_t
