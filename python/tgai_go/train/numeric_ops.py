# -*- coding: utf-8 -*-
"""M2 batch 5 (R102): numeric / utility primitives — PyTorch-aligned CPU host refs.

Ops: nan_to_num, isnan, isinf, isfinite, logcumsumexp, diff, bincount,
searchsorted, addmm, outer, tensordot.

CUDA: 明确 NotImplementedError（除非下面某 op 明确标注走已有 ORV 算子组合）。
"""
import numpy as np

from . import Tensor, _as_tensor

__all__ = ["nan_to_num", "isnan", "isinf", "isfinite", "logcumsumexp", "diff",
           "bincount", "searchsorted", "addmm", "outer", "tensordot"]

_F32_MAX = float(np.finfo(np.float32).max)


def _is_cuda(t):
    return getattr(t, "device", "cpu") == "cuda"


def _require_not_cuda(*ts):
    for t in ts:
        if isinstance(t, Tensor) and _is_cuda(t):
            raise NotImplementedError(
                "该数值算子目前只支持 CPU 张量（host 参考实现）"
                + "。修法：先在 CPU 上跑（.cpu()），或等 CUDA 内核补上")


def _np_of(t):
    """float32 numpy view/copy from an ORV Tensor (or array-like)."""
    t = _as_tensor(t)
    return np.asarray(t.to_numpy() if hasattr(t, "to_numpy") else t.data, np.float32)


def _np_raw(t):
    """numpy array keeping the tensor's own dtype (bool/int64/float32)."""
    t = _as_tensor(t)
    return np.asarray(t.to_numpy() if hasattr(t, "to_numpy") else t.data)


def _accum_grad(grads, t, dx32):
    old = grads.get(id(t))
    grads[id(t)] = dx32 if old is None else old + dx32


def _norm_dim(dim, ndim, name="dim"):
    d = int(dim)
    if not (-ndim <= d < ndim):
        raise IndexError("%s=%d 越界（ndim=%d）" % (name, d, ndim)
                         + "。修法：dim 取 [-ndim, ndim)")
    return d + ndim if d < 0 else d


# ===========================================================================
# nan_to_num / isnan / isinf / isfinite
# ===========================================================================


def _nan_to_num_cuda(t, nan, posinf, neginf):
    """R157: CUDA nan_to_num host-fallback（grad 只过有限位置）。"""
    from . import _cuda as _cuda_fn, _acc
    rt = _cuda_fn()
    a = np.asarray(t.to_numpy(), np.float32)
    nv = np.float32(0.0 if nan is None else nan)
    pv = np.float32(_F32_MAX if posinf is None else posinf)
    qv = np.float32(-_F32_MAX if neginf is None else neginf)
    y = np.where(np.isnan(a), nv,
                 np.where(np.isposinf(a), pv,
                          np.where(np.isneginf(a), qv, a))).astype(np.float32)
    need = bool(getattr(t, "requires_grad", False))
    out = Tensor._from_gpu(rt.h2d(np.ascontiguousarray(y)), requires_grad=need, _parents=(t,))
    if need:
        def bw(g, grads):
            _acc(grads, t, rt.h2d(np.ascontiguousarray(
                np.asarray(g.to_numpy(), np.float32) * np.isfinite(a).astype(np.float32))))
        out._backward = bw
    return out


def _pred_cuda(t, fn):
    """R157: CUDA isnan/isinf/isfinite → bool CUDA Tensor（numpy 判定 → float 0/1 h2d → bool 壳）。"""
    from . import _cuda as _cuda_fn
    from .stats_ops import _bool_cuda_tensor
    rt = _cuda_fn()
    m = fn(np.asarray(t.to_numpy()))
    return _bool_cuda_tensor(rt.h2d(np.ascontiguousarray(np.asarray(m, np.float32))))


def _logcumsumexp_cuda(t, dim):
    """R157: CUDA logcumsumexp host-fallback（numpy 前向 + 同 CPU O(n²) 反向；h2d 回 _acc）。"""
    from . import _cuda as _cuda_fn, _acc
    rt = _cuda_fn()
    a = np.asarray(t.to_numpy(), np.float64)
    if a.ndim == 0:
        raise IndexError("logcumsumexp 需要至少 1 维输入" + "。修法：传入 dim 指定的张量")
    d = _norm_dim(dim, a.ndim, "dim")
    y = np.logaddexp.accumulate(a, axis=d)
    need = bool(getattr(t, "requires_grad", False))
    out = Tensor._from_gpu(rt.h2d(np.ascontiguousarray(y.astype(np.float32))),
                           requires_grad=need, _parents=(t,))
    if need:
        def bw(g, grads):
            gg = np.asarray(g.to_numpy(), np.float64)
            xm = np.moveaxis(a, d, -1)
            ym = np.moveaxis(y, d, -1)
            gm = np.moveaxis(gg, d, -1)
            n = xm.shape[-1]
            if n == 0:
                _acc(grads, t, rt.h2d(np.zeros(a.shape, np.float32)))
                return
            diff = xm[..., :, None] - ym[..., None, :]
            mask = np.triu(np.ones((n, n), dtype=bool), 0)
            D = np.exp(np.where(mask, diff, -np.inf))
            dx = np.einsum("...ji,...i->...j", D, gm)
            dx = np.moveaxis(dx, -1, d)
            _acc(grads, t, rt.h2d(np.ascontiguousarray(dx.astype(np.float32))))
        out._backward = bw
    return out


def _diff_cuda(t, n, dim, prepend, append):
    """R157: CUDA diff host-fallback（numpy diff；反向同 CPU 的 ± 差分累积；h2d 回 _acc）。"""
    from . import _cuda as _cuda_fn, _acc
    rt = _cuda_fn()
    a = np.asarray(t.to_numpy(), np.float32)
    if a.ndim == 0:
        raise RuntimeError("diff 需要至少 1 维输入" + "。修法：使用 (N,) 或 (..., N) 张量")
    d = _norm_dim(dim, a.ndim, "dim")
    n = int(n)
    if n < 0:
        raise RuntimeError("diff: n 必须 >= 0（收到 %d）" % n
                           + "。修法：检查 diff 的阶数参数")
    parts = []
    pre_len = 0
    if prepend is not None:
        pa = _prepend_arr(prepend, a.shape, d, "prepend")
        pre_len = int(pa.shape[d])
        parts.append(pa)
    parts.append(a)
    if append is not None:
        pa = _prepend_arr(append, a.shape, d, "append")
        parts.append(pa)
    padded = np.concatenate(parts, axis=d) if len(parts) > 1 else a
    if padded.shape[d] < n:
        raise RuntimeError("diff: dim=%d 长度 %d 小于 n=%d" % (d, padded.shape[d], n)
                           + "。修法：减小 n 或加长输入")
    y = np.diff(padded, n=n, axis=d) if n > 0 else padded
    need = bool(getattr(t, "requires_grad", False))
    out = Tensor._from_gpu(rt.h2d(np.ascontiguousarray(y.astype(np.float32))),
                           requires_grad=need, _parents=(t,))
    if need:
        def bw(g, grads):
            gm = np.moveaxis(np.asarray(g.to_numpy(), np.float64), d, -1)
            cur = gm
            for _ in range(n):
                L = cur.shape[-1] + 1
                z = np.zeros(cur.shape[:-1] + (L,), np.float64)
                z[..., :-1] -= cur
                z[..., 1:] += cur
                cur = z
            cur = cur[..., pre_len:pre_len + a.shape[d]]
            dx = np.moveaxis(cur, -1, d)
            _acc(grads, t, rt.h2d(np.ascontiguousarray(dx.astype(np.float32))))
        out._backward = bw
    return out


def nan_to_num(input, nan=0.0, posinf=None, neginf=None):
    """torch.nan_to_num：NaN→nan，+inf→posinf（默认 float32 max），-inf→neginf。

    梯度与 torch 一致：仅原值有限的位置通过（被替换的位置梯度 0）。
    """
    t = _as_tensor(input)
    if _is_cuda(t):
        return _nan_to_num_cuda(t, nan, posinf, neginf)
    _require_not_cuda(t)
    a = _np_of(t)
    nv = np.float32(0.0 if nan is None else nan)
    pv = np.float32(_F32_MAX if posinf is None else posinf)
    qv = np.float32(-_F32_MAX if neginf is None else neginf)
    y = np.where(np.isnan(a), nv,
                 np.where(np.isposinf(a), pv,
                          np.where(np.isneginf(a), qv, a))).astype(np.float32)
    need = bool(getattr(t, "requires_grad", False))
    out = Tensor(np.ascontiguousarray(y), requires_grad=need, _parents=(t,))
    if need:
        def bw(g, grads):
            _accum_grad(grads, t, np.asarray(g, np.float32) * np.isfinite(a).astype(np.float32))
        out._backward = bw
    return out


def _bool_out(mask):
    return Tensor(np.ascontiguousarray(np.asarray(mask, dtype=bool)), dtype="bool")


def isnan(input):
    """torch.isnan → bool Tensor（无梯度）。"""
    t = _as_tensor(input)
    if _is_cuda(t):
        return _pred_cuda(t, np.isnan)
    _require_not_cuda(t)
    return _bool_out(np.isnan(_np_of(t)))


def isinf(input):
    """torch.isinf → bool Tensor（无梯度）。"""
    t = _as_tensor(input)
    if _is_cuda(t):
        return _pred_cuda(t, np.isinf)
    _require_not_cuda(t)
    return _bool_out(np.isinf(_np_of(t)))


def isfinite(input):
    """torch.isfinite → bool Tensor（无梯度）。"""
    t = _as_tensor(input)
    if _is_cuda(t):
        return _pred_cuda(t, np.isfinite)
    _require_not_cuda(t)
    return _bool_out(np.isfinite(_np_of(t)))


# ===========================================================================
# logcumsumexp
# ===========================================================================


def logcumsumexp(input, dim):
    """torch.logcumsumexp(input, dim)：y_i = log Σ_{j<=i} exp(x_j)（沿 dim）。

    前向用 np.logaddexp.accumulate（稳定）；反向
      dx_j = Σ_{i>=j} g_i · exp(x_j − y_i)
    该指数对 i>=j 恒 ≤ 1（因 y_i ≥ x_j），故直接向量化 O(n²) 无溢出；
    CPU host 参考，长序列请用分块实现。
    """
    t = _as_tensor(input)
    if _is_cuda(t):
        return _logcumsumexp_cuda(t, dim)
    _require_not_cuda(t)
    a = _np_of(t).astype(np.float64)
    if a.ndim == 0:
        raise IndexError("logcumsumexp 需要至少 1 维输入" + "。修法：传入 dim 指定的张量")
    d = _norm_dim(dim, a.ndim, "dim")
    y = np.logaddexp.accumulate(a, axis=d)
    need = bool(getattr(t, "requires_grad", False))
    out = Tensor(np.ascontiguousarray(y.astype(np.float32)), requires_grad=need,
                 _parents=(t,))
    if need:
        def bw(g, grads):
            gg = np.asarray(g, np.float64)
            xm = np.moveaxis(a, d, -1)
            ym = np.moveaxis(y, d, -1)
            gm = np.moveaxis(gg, d, -1)
            n = xm.shape[-1]
            if n == 0:
                _accum_grad(grads, t, np.zeros(a.shape, np.float32))
                return
            # D[..., j, i] = exp(x_j - y_i) for i >= j else 0
            diff = xm[..., :, None] - ym[..., None, :]
            mask = np.triu(np.ones((n, n), dtype=bool), 0)
            D = np.exp(np.where(mask, diff, -np.inf))
            dx = np.einsum("...ji,...i->...j", D, gm)
            dx = np.moveaxis(dx, -1, d)
            _accum_grad(grads, t, dx.astype(np.float32))
        out._backward = bw
    return out


# ===========================================================================
# diff
# ===========================================================================


def _prepend_arr(x, shape, d, name):
    """Convert prepend/append argument to an array of shape with dim=d size 1."""
    if isinstance(x, Tensor):
        if getattr(x, "requires_grad", False):
            raise NotImplementedError(
                "diff: 对 %s 张量求导尚未支持" % name
                + "。修法：把 %s 当常数传入（requires_grad=False）或先 detach" % name)
        x = x.to_numpy() if hasattr(x, "to_numpy") else x.data
    p = np.asarray(x, np.float32)
    if p.ndim == 0:
        sh = list(shape)
        sh[d] = 1
        return np.full(tuple(sh), np.float32(p), np.float32)
    if p.ndim == len(shape):
        exp = list(shape)
        exp[d] = p.shape[d]
        if tuple(p.shape) != tuple(exp):
            raise RuntimeError("diff: %s 形状 %s 不匹配（应为 input 除 dim=%d 外同形）"
                               % (name, p.shape, d)
                               + "。修法：把 %s 做成与 input 同形、仅 dim 维可不同" % name)
        return p.astype(np.float32, copy=False)
    raise RuntimeError("diff: %s 的维度 %d 不合法" % (name, p.ndim)
                       + "。修法：传标量，或与 input 同 ndim 的数组")


def diff(input, n=1, dim=-1, prepend=None, append=None):
    """torch.diff(input, n=1, dim=-1, prepend=None, append=None)（CPU host，可微）。

    第 n 阶前向差分。prepend/append 支持标量或同 ndim 数组（常数，不求导）。
    """
    t = _as_tensor(input)
    if _is_cuda(t):
        return _diff_cuda(t, n, dim, prepend, append)
    _require_not_cuda(t)
    a = _np_of(t)
    if a.ndim == 0:
        raise RuntimeError("diff 需要至少 1 维输入" + "。修法：使用 (N,) 或 (..., N) 张量")
    d = _norm_dim(dim, a.ndim, "dim")
    n = int(n)
    if n < 0:
        raise RuntimeError("diff: n 必须 >= 0（收到 %d）" % n
                           + "。修法：检查 diff 的阶数参数")
    parts = []
    pre_len = 0
    if prepend is not None:
        pa = _prepend_arr(prepend, a.shape, d, "prepend")
        pre_len = int(pa.shape[d])
        parts.append(pa)
    parts.append(a)
    if append is not None:
        pa = _prepend_arr(append, a.shape, d, "append")
        parts.append(pa)
    padded = np.concatenate(parts, axis=d) if len(parts) > 1 else a
    if padded.shape[d] < n:
        raise RuntimeError("diff: dim=%d 长度 %d 小于 n=%d" % (d, padded.shape[d], n)
                           + "。修法：减小 n 或加长输入")
    y = np.diff(padded, n=n, axis=d) if n > 0 else padded
    need = bool(getattr(t, "requires_grad", False))
    out = Tensor(np.ascontiguousarray(y.astype(np.float32)), requires_grad=need,
                 _parents=(t,))
    if need:
        def bw(g, grads):
            gm = np.moveaxis(np.asarray(g, np.float64), d, -1)
            cur = gm
            for _ in range(n):
                L = cur.shape[-1] + 1
                z = np.zeros(cur.shape[:-1] + (L,), np.float64)
                z[..., :-1] -= cur
                z[..., 1:] += cur
                cur = z
            # drop prepend / append contributions; keep the slice of `input`
            cur = cur[..., pre_len:pre_len + a.shape[d]]
            dx = np.moveaxis(cur, -1, d)
            _accum_grad(grads, t, dx.astype(np.float32))
        out._backward = bw
    return out


# ===========================================================================
# bincount
# ===========================================================================


def _bincount_cuda(t, weights, minlength):
    """R159: CUDA bincount host-fallback（numpy bincount；weighted 对 weights 可微）。"""
    from . import _cuda as _cuda_fn, _wrap_dtype, _acc
    rt = _cuda_fn()
    iv = np.asarray(t.to_numpy())
    if iv.ndim != 1:
        raise RuntimeError("bincount 只支持 1-D 输入（收到 %dD）" % iv.ndim
                           + "。修法：先 reshape(-1)")
    if not np.issubdtype(iv.dtype, np.integer):
        raise RuntimeError("bincount 的 input 必须是整数 dtype（收到 %s）" % iv.dtype
                           + "。修法：用 int64 Tensor（T.int64）或 .to(...)")
    if iv.size and int(iv.min()) < 0:
        raise RuntimeError("bincount: input 不能含负数（min=%d）" % int(iv.min())
                           + "。修法：先过滤/偏移到非负")
    ml = int(minlength)
    if ml < 0:
        raise RuntimeError("bincount: minlength 必须 >= 0（收到 %d）" % ml
                           + "。修法：传非负整数")
    out_len = max(ml, int(iv.max()) + 1 if iv.size else 0)
    if weights is None:
        if iv.size == 0:
            cnt64 = np.zeros(out_len, np.int64)
        else:
            cnt64 = np.bincount(iv, minlength=ml).astype(np.int64)
        return Tensor._from_gpu(rt.h2d(np.ascontiguousarray(cnt64.astype(np.float32))),
                                 dtype=_wrap_dtype(np.dtype("int64")))
    w = _as_tensor(weights)
    wv = np.asarray(w.to_numpy(), np.float32).reshape(-1)
    if wv.size != iv.size:
        raise RuntimeError("bincount: weights 长度 %d != input 长度 %d"
                           % (wv.size, iv.size) + "。修法：给每个 input 元素一个 weight")
    if iv.size == 0:
        cnt = np.zeros(out_len, np.float32)
    else:
        cnt = np.bincount(iv, weights=wv.astype(np.float64),
                          minlength=ml).astype(np.float32)
    need = bool(getattr(w, "requires_grad", False))
    out = Tensor._from_gpu(rt.h2d(np.ascontiguousarray(cnt.astype(np.float32))),
                           requires_grad=need, _parents=(w,) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g.to_numpy(), np.float32)
            dw = gg[iv].astype(np.float32)
            if _is_cuda(w):
                _acc(grads, w, rt.h2d(np.ascontiguousarray(dw)))
            else:
                _accum_grad(grads, w, dw)
        out._backward = bw
    return out


def bincount(input, weights=None, minlength=0):
    """torch.bincount(input, weights=None, minlength=0)：1-D 非负整数计数。

    无 weights → int64 输出；有 weights → float32 输出（对 weights 可微：
    dL/dw_i = g[input_i]）。input 必须是整数 dtype（float 输入报错，同 torch）。
    """
    t = _as_tensor(input)
    if _is_cuda(t):
        return _bincount_cuda(t, weights, minlength)
    _require_not_cuda(t)
    iv = _np_raw(t)
    if iv.ndim != 1:
        raise RuntimeError("bincount 只支持 1-D 输入（收到 %dD）" % iv.ndim
                           + "。修法：先 reshape(-1)")
    if not np.issubdtype(iv.dtype, np.integer):
        raise RuntimeError("bincount 的 input 必须是整数 dtype（收到 %s）" % iv.dtype
                           + "。修法：用 int64 Tensor（T.int64）或 .to(...)")
    if iv.size and int(iv.min()) < 0:
        raise RuntimeError("bincount: input 不能含负数（min=%d）" % int(iv.min())
                           + "。修法：先过滤/偏移到非负")
    ml = int(minlength)
    if ml < 0:
        raise RuntimeError("bincount: minlength 必须 >= 0（收到 %d）" % ml
                           + "。修法：传非负整数")
    out_len = max(ml, int(iv.max()) + 1 if iv.size else 0)
    if weights is None:
        if iv.size == 0:
            return Tensor(np.zeros(out_len, np.int64), dtype="int64")
        return Tensor(np.bincount(iv, minlength=ml).astype(np.int64), dtype="int64")
    w = _as_tensor(weights)
    _require_not_cuda(w)
    wv = _np_of(w).reshape(-1)
    if wv.size != iv.size:
        raise RuntimeError("bincount: weights 长度 %d != input 长度 %d"
                           % (wv.size, iv.size) + "。修法：给每个 input 元素一个 weight")
    if iv.size == 0:
        cnt = np.zeros(out_len, np.float32)
    else:
        cnt = np.bincount(iv, weights=wv.astype(np.float64),
                          minlength=ml).astype(np.float32)
    need = bool(getattr(w, "requires_grad", False))
    out = Tensor(np.ascontiguousarray(cnt), requires_grad=need,
                 _parents=(w,) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g, np.float32)
            _accum_grad(grads, w, gg[iv].astype(np.float32))
        out._backward = bw
    return out


# ===========================================================================
# searchsorted
# ===========================================================================


def searchsorted(sorted_sequence, values, *, out_int32=False, right=False,
                 side=None, sorter=None):
    """torch.searchsorted：在 sorted_sequence 的内层升序维度里查 values 的插入位置。

    支持 1-D 序列（values 任意 shape，numpy 广播）；ND 序列按 batch 广播逐行查。
    out_int32=True / sorter 仅支持 1-D 序列透传。
    """
    s = _as_tensor(sorted_sequence)
    v = _as_tensor(values)
    if _is_cuda(s) or _is_cuda(v):
        # R152: host fallback —— numpy 查表 → int64 CUDA 结果
        res = searchsorted(Tensor(np.ascontiguousarray(s.to_numpy())),
                           Tensor(np.ascontiguousarray(v.to_numpy())),
                           out_int32=out_int32, right=right, side=side, sorter=sorter)
        from . import _cuda as _cuda_fn, _wrap_dtype
        rt = _cuda_fn()
        arr = np.asarray(res.to_numpy(), np.int64)
        dt = np.dtype("int32") if out_int32 else np.dtype("int64")
        return Tensor._from_gpu(rt.h2d(np.ascontiguousarray(arr.astype(np.float32))),
                                dtype=_wrap_dtype(dt))
    _require_not_cuda(s, v)
    sn = _np_raw(s)
    vn = _np_raw(v)
    if side is None:
        side = "right" if right else "left"
    if side not in ("left", "right"):
        raise ValueError("searchsorted: side 只能是 'left'/'right'（收到 %r）" % (side,)
                         + "。修法：检查 side 参数")
    if sn.ndim == 0:
        raise RuntimeError("searchsorted: sorted_sequence 至少 1 维"
                           + "。修法：传入升序的一维或 (..., N) 序列")
    if sn.ndim == 1:
        res = np.searchsorted(sn, vn, side=side, sorter=sorter)
    else:
        if sorter is not None:
            raise NotImplementedError("searchsorted: ND 序列的 sorter 未实现"
                                      + "。修法：先用 sorter 重排序列，再传 sorter=None")
        bshape = np.broadcast_shapes(sn.shape[:-1], vn.shape[:-1])
        sb = np.broadcast_to(sn, bshape + (sn.shape[-1],))
        vb = np.broadcast_to(vn, bshape + (vn.shape[-1],))
        res = np.empty(bshape + (vn.shape[-1],), dtype=np.int64)
        for idx in np.ndindex(*bshape):
            res[idx] = np.searchsorted(sb[idx], vb[idx], side=side)
    if out_int32:
        return Tensor(np.ascontiguousarray(np.asarray(res, np.int32)), dtype="int32")
    return Tensor(np.ascontiguousarray(np.asarray(res, np.int64)), dtype="int64")


# ===========================================================================
# addmm / outer / tensordot  (ORV op composition → autograd comes for free)
# ===========================================================================


def addmm(input, mat1, mat2, *, beta=1, alpha=1):
    """torch.addmm(input, mat1, mat2, beta=1, alpha=1) = β·input + α·(mat1 @ mat2)。"""
    a = _as_tensor(mat1)
    b = _as_tensor(mat2)
    inp = _as_tensor(input)
    if a.ndim != 2 or b.ndim != 2:
        raise RuntimeError("addmm 需要 2-D mat1/mat2（收到 %dD x %dD）" % (a.ndim, b.ndim)
                           + "。修法：用 T.addmm 的 2D 形式，或改用 @ + 广播加法")
    if int(a.shape[1]) != int(b.shape[0]):
        raise RuntimeError("addmm 形状不匹配: %s @ %s" % (tuple(a.shape), tuple(b.shape))
                           + "。修法：mat1 最后一维要等于 mat2 倒数第二维")
    n, m = int(a.shape[0]), int(b.shape[1])
    prod = a @ b
    al = float(alpha)
    be = float(beta)
    if al != 1.0:
        prod = prod * al
    if inp.ndim == 0:
        ib = inp
    elif inp.ndim == 1:
        if int(inp.shape[0]) != m:
            raise RuntimeError("addmm: 1-D input 长度 %d != m=%d" % (int(inp.shape[0]), m)
                               + "。修法：input 形如 (m,) 或 (n,m) 或标量")
        ib = inp.reshape(1, m)
    elif inp.ndim == 2:
        if tuple(inp.shape) != (n, m):
            raise RuntimeError("addmm: input 形状 %s 不能广播到 (%d,%d)"
                               % (tuple(inp.shape), n, m)
                               + "。修法：input 形如 (n,m)/(m,)/标量")
        ib = inp
    else:
        raise RuntimeError("addmm: input 不能超过 2 维（收到 %dD）" % inp.ndim
                           + "。修法：input 形如 (n,m)/(m,)/标量")
    if be == 0.0:
        return prod
    return prod + ib * be


def outer(input, vec2):
    """torch.outer(input, vec2)：1-D × 1-D 的外积 [n, m]（可微）。"""
    a = _as_tensor(input)
    b = _as_tensor(vec2)
    if a.ndim != 1 or b.ndim != 1:
        raise RuntimeError("outer 需要 1-D 输入（收到 %dD x %dD）" % (a.ndim, b.ndim)
                           + "。修法：先 reshape(-1) 或改用 einsum")
    return a.reshape(-1, 1) * b.reshape(1, -1)


def _parse_tensordot_dims(dims, nda, ndb):
    if isinstance(dims, (int, np.integer)):
        n = int(dims)
        if n < 0 or n > min(nda, ndb):
            raise ValueError("tensordot: dims=%d 超出范围" % n
                             + "。修法：dims 在 [0, min(a.ndim, b.ndim)] 内")
        return list(range(nda - n, nda)), list(range(n))
    if isinstance(dims, (list, tuple)) and len(dims) == 2:
        da, db = dims
        if isinstance(da, (int, np.integer)) and isinstance(db, (int, np.integer)):
            da, db = [int(da)], [int(db)]
        da = [int(x) for x in da]
        db = [int(x) for x in db]
        if len(da) != len(db):
            raise ValueError("tensordot: 两侧收缩维数量 %d != %d" % (len(da), len(db))
                             + "。修法：让 dims 的两列表等长")
        return da, db
    raise ValueError("tensordot: 不支持的 dims 形式 %r" % (dims,)
                     + "。修法：传 int 或 ([a_dims], [b_dims])")


def tensordot(a, b, dims=2):
    """torch.tensordot(a, b, dims=2)：通用张量收缩（ORV 算子组合 → 自动可微）。"""
    ta = _as_tensor(a)
    tb = _as_tensor(b)
    nda, ndb = int(ta.ndim), int(tb.ndim)
    da, db = _parse_tensordot_dims(dims, nda, ndb)
    da = [_norm_dim(x, nda, "dims") for x in da]
    db = [_norm_dim(x, ndb, "dims") for x in db]
    if len(set(da)) != len(da) or len(set(db)) != len(db):
        raise ValueError("tensordot: 收缩维有重复" + "。修法：每个维度最多收缩一次")
    sa = tuple(int(x) for x in ta.shape)
    sb = tuple(int(x) for x in tb.shape)
    for x, y in zip(da, db):
        if sa[x] != sb[y]:
            raise RuntimeError("tensordot: 收缩维大小不一致 %s[%d]=%d vs %s[%d]=%d"
                               % (sa, x, sa[x], sb, y, sb[y])
                               + "。修法：检查 dims 对应的维度长度")
    free_a = [i for i in range(nda) if i not in da]
    free_b = [i for i in range(ndb) if i not in db]
    order_a = free_a + da
    order_b = db + free_b
    at = ta.permute(tuple(order_a)) if order_a != list(range(nda)) else ta
    bt = tb.permute(tuple(order_b)) if order_b != list(range(ndb)) else tb
    P = int(np.prod([sa[i] for i in free_a])) if free_a else 1
    C = int(np.prod([sa[i] for i in da])) if da else 1
    Q = int(np.prod([sb[i] for i in free_b])) if free_b else 1
    a2 = at.reshape(P, C)
    b2 = bt.reshape(C, Q)
    out_shape = tuple(sa[i] for i in free_a) + tuple(sb[i] for i in free_b)
    res = a2 @ b2
    return res.reshape(out_shape)
