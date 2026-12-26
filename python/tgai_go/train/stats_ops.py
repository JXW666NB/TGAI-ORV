# -*- coding: utf-8 -*-
"""M2 batch 8 (R107): comparisons / logic / order statistics / NaN-aware reductions /
tensor-like creators — PyTorch-aligned CPU host references.

Ops: gt, ge, lt, le, eq, ne, logical_and, logical_or, logical_xor, logical_not,
any, all, nanmean, nansum, kthvalue, median, nanmedian, nanquantile, quantile,
masked_fill, equal, zeros_like, ones_like, full_like, empty_like.

CPU host; CUDA: 明确 NotImplementedError. Result dtypes: comparisons/logic ->
bool; order statistics/reductions -> float32 (or int64 for `equal`? no, equal
returns Python bool).
"""
import numpy as np

from . import Tensor, _acc, _as_tensor

__all__ = ["gt", "ge", "lt", "le", "eq", "ne", "logical_and", "logical_or",
           "logical_xor", "logical_not", "any", "all", "nanmean", "nansum",
           "kthvalue", "median", "nanmedian", "nanquantile", "quantile",
           "masked_fill", "equal", "zeros_like", "ones_like", "full_like",
           "empty_like"]


def _require_cpu(*ts):
    for t in ts:
        if isinstance(t, Tensor) and getattr(t, "device", "cpu") == "cuda":
            raise NotImplementedError(
                "该统计/比较算子目前只支持 CPU 张量（host 参考实现）"
                + "。修法：在 CPU 上算（.cpu()），或等 CUDA 内核补上")


def _t(x):
    return x if isinstance(x, Tensor) else _as_tensor(x)


def _np(x):
    t = x if isinstance(x, Tensor) else None
    a = t.to_numpy() if (t is not None and hasattr(t, "to_numpy")) else (
        t.data if t is not None else x)
    return np.asarray(a)


def _np_f32(x):
    return np.asarray(_np(x), dtype=np.float32)


def _bool_tensor(arr):
    return Tensor(np.ascontiguousarray(np.asarray(arr, dtype=bool)), dtype="bool")


def _norm_dim(dim, ndim, name="dim"):
    d = int(dim)
    if not (-ndim <= d < ndim):
        raise IndexError("%s=%d 越界（张量维度 ndim=%d）" % (name, d, ndim)
                         + "。修法：dim 取 [-ndim, ndim)")
    return d + ndim if d < 0 else d


# ---------------------------------------------------------------------------
# comparisons
# ---------------------------------------------------------------------------

# ---- R111: CUDA bool tensors（comparisons / logical / any / all） ----
_CMP_OPCODE = {"gt": 0, "ge": 1, "lt": 2, "le": 3, "eq": 4, "ne": 5}
_CMP_FLIP = {"gt": "lt", "ge": "le", "lt": "gt", "le": "ge", "eq": "eq", "ne": "ne"}
_LOGIC_OPCODE = {"logical_and": 0, "logical_or": 1, "logical_xor": 2}


def _is_cuda_t(x):
    return isinstance(x, Tensor) and getattr(x, "device", "cpu") == "cuda"


def _bool_cuda_tensor(buf):
    """float 0/1 的 CUDA buffer → dtype=torch.bool 的 CUDA Tensor（R111 dtype 跟踪）。"""
    from . import _wrap_dtype
    return Tensor._from_gpu(buf, dtype=_wrap_dtype(np.dtype("bool")))


def _cuda_broadcast_pair(ta, tb):
    """shape 不同的两个 CUDA 张量用 +zeros 广播到共同 shape（ORV CUDA 支持 broadcast add）。"""
    import tgai_go.train as T
    bs = tuple(np.broadcast_shapes(tuple(ta.shape), tuple(tb.shape)))
    z = T.zeros(*bs, device="cuda")
    return ta + z, tb + z


def _cuda_cmp(ta, b, name):
    """ta 是 CUDA Tensor；b 为 CUDA Tensor / 标量 / numpy 数组 / CPU 0-d 张量。"""
    from . import _cuda
    rt = _cuda()
    op = _CMP_OPCODE[name]
    if _is_cuda_t(b):
        if tuple(ta.shape) == tuple(b.shape):
            return _bool_cuda_tensor(rt.cmp_tt(ta._gpu, b._gpu, op))
        ta2, b2 = _cuda_broadcast_pair(ta, b)
        return _bool_cuda_tensor(rt.cmp_tt(ta2._gpu, b2._gpu, op))
    bnp = _np(b) if isinstance(b, Tensor) else np.asarray(b)
    if bnp.ndim == 0:
        return _bool_cuda_tensor(rt.cmp_ts(ta._gpu, float(bnp), op))
    import tgai_go.train as T
    tb = T.tensor(np.asarray(bnp, np.float32)).cuda()
    return _cuda_cmp(ta, tb, name)


def _cmp(a, b, op, name):
    ta = _t(a)
    tb = _t(b)
    if _is_cuda_t(ta):
        return _cuda_cmp(ta, tb, name)
    if _is_cuda_t(tb):
        return _cuda_cmp(tb, ta, _CMP_FLIP[name])
    _require_cpu(ta, tb)
    av = np.asarray(_np(ta), dtype=np.float64)
    bv = np.asarray(_np(tb), dtype=np.float64)
    return _bool_tensor(op(av, bv))


def gt(input, other):
    """torch.gt → bool Tensor（input > other）。"""
    return _cmp(input, other, np.greater, "gt")


def ge(input, other):
    """torch.ge → bool Tensor。"""
    return _cmp(input, other, np.greater_equal, "ge")


def lt(input, other):
    """torch.lt → bool Tensor。"""
    return _cmp(input, other, np.less, "lt")


def le(input, other):
    """torch.le → bool Tensor。"""
    return _cmp(input, other, np.less_equal, "le")


def eq(input, other):
    """torch.eq → bool Tensor。"""
    return _cmp(input, other, np.equal, "eq")


def ne(input, other):
    """torch.ne → bool Tensor。"""
    return _cmp(input, other, np.not_equal, "ne")


# ---------------------------------------------------------------------------
# logical ops
# ---------------------------------------------------------------------------

def _logical(a, b, op, name):
    ta = _t(a)
    tb = _t(b)
    if _is_cuda_t(ta) and _is_cuda_t(tb):
        from . import _cuda
        rt = _cuda()
        if tuple(ta.shape) != tuple(tb.shape):
            ta, tb = _cuda_broadcast_pair(ta, tb)
        return _bool_cuda_tensor(rt.logical_tt(ta._gpu, tb._gpu, _LOGIC_OPCODE[name]))
    if _is_cuda_t(ta) != _is_cuda_t(tb):
        # 标量 other 可提升为 CUDA 全量张量；其它混用明确报错
        if _is_cuda_t(ta) and np.ndim(_np(tb)) == 0:
            import tgai_go.train as T
            tb = T.full(tuple(ta.shape), float(_np(tb)), device="cuda")
            return _logical(ta, tb, op, name)
        if _is_cuda_t(tb) and np.ndim(_np(ta)) == 0:
            import tgai_go.train as T
            ta = T.full(tuple(tb.shape), float(_np(ta)), device="cuda")
            return _logical(ta, tb, op, name)
        raise NotImplementedError(
            "logical_* 不能混用 CPU 和 CUDA 张量" + "。修法：把两个张量放到同一设备（.cuda()/.cpu()）")
    _require_cpu(ta, tb)
    return _bool_tensor(op(np.asarray(_np(ta)).astype(bool),
                           np.asarray(_np(tb)).astype(bool)))


def logical_and(input, other):
    """torch.logical_and → bool Tensor。"""
    return _logical(input, other, np.logical_and, "logical_and")


def logical_or(input, other):
    """torch.logical_or → bool Tensor。"""
    return _logical(input, other, np.logical_or, "logical_or")


def logical_xor(input, other):
    """torch.logical_xor → bool Tensor。"""
    return _logical(input, other, np.logical_xor, "logical_xor")


def logical_not(input):
    """torch.logical_not → bool Tensor。"""
    t = _t(input)
    if _is_cuda_t(t):
        from . import _cuda
        return _bool_cuda_tensor(_cuda().logical_not(t._gpu))
    _require_cpu(t)
    return _bool_tensor(np.logical_not(np.asarray(_np(t)).astype(bool)))


def any(input=None, dim=None, keepdim=False):
    """torch.any（输入为 Tensor 时）；非 Tensor（迭代器/bool 列表等）时回退内置 any。

    这样导出到模块级别名 `any` 不会破坏 tgai_go.train 内部 `any(gen)` 的 builtin 用法。
    """
    import builtins as _b
    if not isinstance(input, Tensor):
        return _b.any(input)
    t = _t(input)
    if _is_cuda_t(t):
        if dim is None:
            return bool(np.any(np.asarray(_np(t)).astype(bool)))
        from . import _cuda
        rt = _cuda()
        d = _norm_dim(dim, len(tuple(t.shape)), "dim")
        bm = _bool_cuda_tensor(rt.cmp_ts(t._gpu, 0.0, 5))          # x != 0
        sres = bm.sum(axis=d, keepdims=bool(keepdim))
        return _bool_cuda_tensor(rt.cmp_ts(sres._gpu, 0.0, 0))     # sum > 0
    _require_cpu(t)
    a = np.asarray(_np(t)).astype(bool)
    if dim is None:
        return bool(np.any(a))
    d = _norm_dim(dim, a.ndim, "dim")
    y = np.any(a, axis=d, keepdims=bool(keepdim))
    return _bool_tensor(y)


def all(input=None, dim=None, keepdim=False):
    """torch.all（输入为 Tensor 时）；非 Tensor 时回退内置 all（保护模块级 builtin 用法）。"""
    import builtins as _b
    if not isinstance(input, Tensor):
        return _b.all(input)
    t = _t(input)
    if _is_cuda_t(t):
        if dim is None:
            return bool(np.all(np.asarray(_np(t)).astype(bool)))
        from . import _cuda
        rt = _cuda()
        shp = tuple(t.shape)
        d = _norm_dim(dim, len(shp), "dim")
        n_along = int(shp[d])
        bm = _bool_cuda_tensor(rt.cmp_ts(t._gpu, 0.0, 5))          # x != 0
        sres = bm.sum(axis=d, keepdims=bool(keepdim))
        return _bool_cuda_tensor(rt.cmp_ts(sres._gpu, float(n_along), 4))  # sum == n
    _require_cpu(t)
    a = np.asarray(_np(t)).astype(bool)
    if dim is None:
        return bool(np.all(a))
    d = _norm_dim(dim, a.ndim, "dim")
    y = np.all(a, axis=d, keepdims=bool(keepdim))
    return _bool_tensor(y)


# ---------------------------------------------------------------------------
# NaN-aware reductions
# ---------------------------------------------------------------------------

def _nan_reduce(input, dim, keepdim, fn, name, grad_kind="sum"):
    t = _t(input)
    _require_cpu(t)
    a = np.asarray(_np(t), dtype=np.float32)
    if dim is None:
        y = fn(a, axis=None, keepdims=bool(keepdim))
        y = np.asarray(y, dtype=np.float32)
        if y.ndim == 0:
            y = y.reshape(())
    else:
        d = _norm_dim(dim, a.ndim, "dim")
        y = fn(a, axis=d, keepdims=bool(keepdim)).astype(np.float32)
    need = bool(isinstance(t, Tensor) and getattr(t, "requires_grad", False))
    out = Tensor(np.ascontiguousarray(y), requires_grad=need, _parents=(t,) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g, dtype=np.float32)
            mask = ~np.isnan(a)
            if dim is None:
                if grad_kind == "sum":
                    dx = np.where(mask, gg, np.float32(0)).astype(np.float32)
                else:
                    cnt = mask.sum()
                    if cnt == 0:
                        dx = np.zeros_like(a, np.float32)
                    else:
                        dx = np.where(mask, gg / np.float32(cnt), np.float32(0)).astype(np.float32)
            else:
                ggk = gg if keepdim else np.expand_dims(gg, d)
                if grad_kind == "sum":
                    dx = np.where(mask, ggk, np.float32(0)).astype(np.float32)
                else:
                    cnt = mask.sum(axis=d, keepdims=True)
                    denom = np.where(cnt > 0, cnt, 1).astype(np.float32)
                    dx = np.where(mask, ggk / denom, np.float32(0)).astype(np.float32)
            _acc(grads, t, dx)
        out._backward = bw
    return out


def _cuda_nan_reduce(x, dim, keepdim, mean):
    """nansum/nanmean 的 CUDA 组合路径：nan_to_zero 内核 + sum + notnan 计数。

    nansum = sum(nan_to_zero(x))；nanmean = sum / count（全 NaN 切片 0/0 → nan）。
    backward：nan_to_zero_bwd 在 NaN 处写 g*0（g=inf 时 0*inf=nan，与 torch 全 NaN 梯度一致）。
    """
    from . import _cuda
    rt = _cuda()
    nd = len(tuple(x.shape))
    if dim is not None:
        d = _norm_dim(dim, nd, "dim")
    need = bool(x.requires_grad)
    z = Tensor._from_gpu(rt.nan_to_zero(x._gpu), requires_grad=need,
                         _parents=(x,) if need else ())
    if need:
        def bw(g, grads):
            _acc(grads, x, rt.nan_to_zero_bwd(g, x._gpu))
        z._backward = bw
    if dim is None:
        sres = z.sum()
        if not mean:
            return sres
        cnt = Tensor._from_gpu(rt.notnan(x._gpu), requires_grad=False).sum()
        return sres / cnt
    sres = z.sum(axis=d, keepdims=bool(keepdim))
    if not mean:
        return sres
    cnt = Tensor._from_gpu(rt.notnan(x._gpu), requires_grad=False).sum(axis=d, keepdims=bool(keepdim))
    return sres / cnt


def nansum(input, dim=None, keepdim=False):
    """torch.nansum：NaN 当 0 求和（grad：NaN 位置为 0，其余 1）。"""
    t = _t(input)
    if getattr(t, "device", "cpu") == "cuda":
        return _cuda_nan_reduce(t, dim, keepdim, False)
    return _nan_reduce(input, dim, keepdim, np.nansum, "nansum", grad_kind="sum")


def nanmean(input, dim=None, keepdim=False):
    """torch.nanmean：忽略 NaN 的均值（全 NaN 切片 → nan / 梯度 nan；grad 均分给非 NaN 位置）。"""
    t = _t(input)
    if getattr(t, "device", "cpu") == "cuda":
        return _cuda_nan_reduce(t, dim, keepdim, True)
    _require_cpu(t)
    a = np.asarray(_np(t), dtype=np.float32)
    with np.errstate(all="ignore"):
        if dim is None:
            y = np.asarray(np.nanmean(a), dtype=np.float32)
            if y.ndim == 0:
                y = y.reshape(())
        else:
            d = _norm_dim(dim, a.ndim, "dim")
            y = np.nanmean(a, axis=d, keepdims=bool(keepdim)).astype(np.float32)
    need = bool(isinstance(t, Tensor) and getattr(t, "requires_grad", False))
    out = Tensor(np.ascontiguousarray(y), requires_grad=need, _parents=(t,) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g, dtype=np.float32)
            mask = ~np.isnan(a)
            if dim is None:
                cnt = mask.sum()
                if cnt > 0:
                    dx = np.where(mask, gg / np.float32(cnt), np.float32(0)).astype(np.float32)
                else:                      # 全 NaN：与 torch 一致，梯度为 NaN（0/0）
                    dx = np.full(a.shape, np.float32("nan"), dtype=np.float32)
            else:
                ggk = gg if keepdim else np.expand_dims(gg, d)
                cnt = mask.sum(axis=d, keepdims=True)
                denom = np.where(cnt > 0, cnt, 1).astype(np.float32)
                dx = np.where(mask & (cnt > 0), ggk / denom,
                              np.where(cnt > 0, np.float32(0), np.float32("nan"))).astype(np.float32)
            _acc(grads, t, dx)
        out._backward = bw
    return out


# ---------------------------------------------------------------------------
# order statistics: kthvalue / median / quantile (with grad via arg-sort)
# ---------------------------------------------------------------------------

def _kth_indices(a_f32, d_axis, k):
    """gather k-th order statistic indices along axis (numpy stable argsort)."""
    order = np.argsort(a_f32, axis=d_axis, kind="stable")
    return np.take(order, k, axis=d_axis)


def _cuda_kthvalue(t, k, dim, keepdim):
    """R154: CUDA kthvalue host-fallback（numpy 值 + CUDA 壳；grad scatter 回；indices int64 CUDA）。"""
    from . import _cuda as _cuda_fn, _wrap_dtype
    rt = _cuda_fn()
    a = np.asarray(t.to_numpy(), np.float32)
    if a.ndim == 0:
        raise RuntimeError("kthvalue: 0-d 输入不支持" + "。修法：传入至少 1-D")
    d = _norm_dim(dim, a.ndim, "dim")
    n = a.shape[d]
    k = int(k)
    if k < 1 or k > n:
        raise IndexError("kthvalue: k=%d 越界（dim=%d 长度 %d）" % (k, d, n)
                         + "。修法：k 取 [1, 该维长度]")
    idx = _kth_indices(a, d, k - 1)
    idx_keep = np.expand_dims(idx, d)
    vals = np.take_along_axis(a, idx_keep, axis=d)
    if not keepdim:
        vals = np.squeeze(vals, axis=d)
        idx_out = idx
    else:
        idx_out = idx_keep
    need = bool(getattr(t, "requires_grad", False))
    vals = np.asarray(vals, dtype=np.float32)
    if vals.ndim > 0:
        vals = np.ascontiguousarray(vals)
    y = Tensor._from_gpu(rt.h2d(vals), requires_grad=need, _parents=(t,) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g.to_numpy(), dtype=np.float32)
            gk = gg if keepdim else np.expand_dims(gg, d)
            dx = np.zeros_like(a, dtype=np.float32)
            np.put_along_axis(dx, idx_keep, gk.astype(np.float32), axis=d)
            _acc(grads, t, rt.h2d(np.ascontiguousarray(dx)))
        y._backward = bw
    from collections import namedtuple
    K = namedtuple("KthvalueResult", ["values", "indices"])
    idx_arr = np.asarray(idx_out, dtype=np.int64)
    if idx_arr.ndim > 0:
        idx_arr = np.ascontiguousarray(idx_arr)
    return K(y, Tensor._from_gpu(rt.h2d(np.ascontiguousarray(idx_arr.astype(np.float32))),
                                 dtype=_wrap_dtype(np.dtype("int64"))))


def _cuda_median(t, dim, keepdim):
    """R154: CUDA median host-fallback（dim=None → 全张量中位数 + 梯度到 lower-middle 位置；dim 给 → kthvalue）。"""
    from . import _cuda as _cuda_fn
    if dim is not None:
        a = np.asarray(t.to_numpy(), np.float32)
        d = _norm_dim(dim, a.ndim, "dim")
        return _cuda_kthvalue(t, (a.shape[d] + 1) // 2, d, keepdim)
    rt = _cuda_fn()
    a = np.asarray(t.to_numpy(), np.float32)
    vals = np.sort(a.reshape(-1))
    n = vals.size
    if n == 0:
        raise RuntimeError("median: 空张量没有中位数" + "。修法：传入非空张量")
    idx_flat = (n - 1) // 2
    med = np.float32(vals[idx_flat])
    need = bool(getattr(t, "requires_grad", False))
    y = Tensor._from_gpu(rt.h2d(np.asarray(med, np.float32)), requires_grad=need,
                         _parents=(t,) if need else ())
    if need:
        pos = np.argsort(a.reshape(-1), kind="stable")[idx_flat]
        def bw(g, grads):
            dx = np.zeros(a.size, dtype=np.float32)
            dx[pos] = np.asarray(g.to_numpy(), np.float32).reshape(-1)[0]
            _acc(grads, t, rt.h2d(np.ascontiguousarray(dx.reshape(a.shape))))
        y._backward = bw
    return y


def kthvalue(input, k, dim=-1, keepdim=False):
    """torch.kthvalue → (values, indices) named tuple-like (k is 1-based)."""
    t = _t(input)
    if getattr(t, "device", "cpu") == "cuda":
        return _cuda_kthvalue(t, k, dim, keepdim)
    _require_cpu(t)
    a = np.asarray(_np(t), dtype=np.float32)
    if a.ndim == 0:
        raise RuntimeError("kthvalue: 0-d 输入不支持" + "。修法：传入至少 1-D")
    d = _norm_dim(dim, a.ndim, "dim")
    n = a.shape[d]
    k = int(k)
    if k < 1 or k > n:
        raise IndexError("kthvalue: k=%d 越界（dim=%d 长度 %d）" % (k, d, n)
                         + "。修法：k 取 [1, 该维长度]")
    idx = _kth_indices(a, d, k - 1)          # shape with axis d removed
    idx_keep = np.expand_dims(idx, d)        # restore axis (length 1)
    vals = np.take_along_axis(a, idx_keep, axis=d)
    if not keepdim:
        vals = np.squeeze(vals, axis=d)
        idx_out = idx
    else:
        idx_out = idx_keep
    need = bool(isinstance(t, Tensor) and getattr(t, "requires_grad", False))
    vals = np.asarray(vals, dtype=np.float32)
    if vals.ndim > 0:                       # np.ascontiguousarray(0-d) -> (1,)，保持 0-d
        vals = np.ascontiguousarray(vals)
    y = Tensor(vals, requires_grad=need,
               _parents=(t,) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g, dtype=np.float32)
            gk = gg if keepdim else np.expand_dims(gg, d)
            dx = np.zeros_like(a, dtype=np.float32)
            np.put_along_axis(dx, idx_keep, gk.astype(np.float32), axis=d)
            _acc(grads, t, dx)
        y._backward = bw
    from collections import namedtuple
    K = namedtuple("KthvalueResult", ["values", "indices"])
    idx_arr = np.asarray(idx_out, dtype=np.int64)
    if idx_arr.ndim > 0:
        idx_arr = np.ascontiguousarray(idx_arr)
    return K(y, Tensor(idx_arr, dtype="int64"))


def median(input, dim=None, keepdim=False):
    """torch.median：dim=None → 全张量中位数（Tensor）；指定 dim → namedtuple (values, indices)。"""
    t = _t(input)
    if getattr(t, "device", "cpu") == "cuda":
        return _cuda_median(t, dim, keepdim)
    _require_cpu(t)
    a = np.asarray(_np(t), dtype=np.float32)
    if dim is None:
        vals = np.sort(a.reshape(-1))
        n = vals.size
        if n == 0:
            raise RuntimeError("median: 空张量没有中位数" + "。修法：传入非空张量")
        # torch: even n -> lower of the two middle elements
        idx_flat = (n - 1) // 2
        med = np.float32(vals[idx_flat])
        need = bool(isinstance(t, Tensor) and getattr(t, "requires_grad", False))
        y = Tensor(np.asarray(med, dtype=np.float32), requires_grad=need,
                   _parents=(t,) if need else ())
        if need:
            # gradient goes to the element at lower-middle position (torch picks lower)
            pos = np.argsort(a.reshape(-1), kind="stable")[idx_flat]
            def bw(g, grads):
                dx = np.zeros(a.size, dtype=np.float32)
                dx[pos] = np.asarray(g, np.float32).reshape(-1)[0]
                _acc(grads, t, dx.reshape(a.shape))
            y._backward = bw
        return y
    d = _norm_dim(dim, a.ndim, "dim")
    n = a.shape[d]
    if keepdim:
        k = (n + 1) // 2
    else:
        k = (n + 1) // 2
    return kthvalue(t, k, dim=d, keepdim=keepdim)


def _nanmedian_dim_np(a, d, keepdim):
    """R167: numpy nanmedian along dim → (values, indices)（lower median；NaN 忽略；全 NaN → nan, idx 0）。"""
    am = np.moveaxis(a, d, -1)
    valid = ~np.isnan(am)
    key = np.where(valid, am, np.inf)
    order = np.argsort(key, axis=-1, kind="stable")
    cnt = valid.sum(axis=-1)
    kk = np.maximum((cnt - 1) // 2, 0)
    idx = np.take_along_axis(order, kk[..., None], axis=-1)[..., 0]
    vals = np.take_along_axis(am, idx[..., None], axis=-1)[..., 0]
    vals = np.where(cnt > 0, vals, np.nan).astype(np.float32)
    idx = np.where(cnt > 0, idx, 0).astype(np.int64)
    if keepdim:
        vals = np.expand_dims(vals, d)
        idx = np.expand_dims(idx, d)
    return vals, idx


def _nanmedian_lower_np(a):
    """R179: torch.nanmedian(dim=None) 语义 —— 忽略 NaN；**偶数 count 取 lower median**（不是 np.nanmedian 的平均值）。
    例: [2, 4] → 2（torch）；np.nanmedian → 3 ✗。全 NaN → nan。"""
    a1 = np.asarray(a, np.float64).reshape(-1)
    valid = a1[~np.isnan(a1)]
    if valid.size == 0:
        return float("nan")
    k = (valid.size - 1) // 2
    return float(np.partition(valid, k)[k])


def _nanmedian_cuda(t):
    """R162: CUDA nanmedian(dim=None) host-fallback —— lower median 值 + 同 CPU 的 grad 约定（首个中位数位置）。"""
    from . import _cuda as _cuda_fn, _acc
    rt = _cuda_fn()
    a = np.asarray(t.to_numpy(), np.float32)
    v = _nanmedian_lower_np(a)
    need = bool(getattr(t, "requires_grad", False))
    v32 = np.asarray(np.float32(v), np.float32)
    y = Tensor._from_gpu(rt.h2d(v32), requires_grad=False)
    if need:
        mask_valid = ~np.isnan(a)
        flat = np.where(mask_valid, a, np.inf)
        sv = np.sort(flat.reshape(-1))
        cnt = mask_valid.sum()
        kk = (cnt - 1) // 2 if cnt > 0 else 0
        target = sv[kk] if cnt > 0 else np.nan
        pos = np.nonzero((a.reshape(-1) == target) & mask_valid.reshape(-1))[0]
        if pos.size > 0:
            pos = pos[:1]
        y = Tensor._from_gpu(rt.h2d(v32), requires_grad=True, _parents=(t,))
        def bw(g, grads):
            dx = np.zeros(a.size, dtype=np.float32)
            if pos.size:
                dx[pos] = np.asarray(g.to_numpy(), np.float32).reshape(-1)[0]
            _acc(grads, t, rt.h2d(np.ascontiguousarray(dx.reshape(a.shape))))
        y._backward = bw
    return y


def nanmedian(input, dim=None, keepdim=False):
    """torch.nanmedian：忽略 NaN 的中位数（dim=None → Tensor；dim 指定 → namedtuple）。"""
    t = _t(input)
    if getattr(t, "device", "cpu") == "cuda":
        if dim is not None:
            raise NotImplementedError("nanmedian(dim=...) 尚未实现"
                                      + "。修法：用 dim=None 或在调用方自行处理 NaN")
        return _nanmedian_cuda(t)
    _require_cpu(t)
    a = np.asarray(_np(t), dtype=np.float32)
    if dim is None:
        v = _nanmedian_lower_np(a)          # R179: lower median（偶数 count），与 torch.nanmedian 一致
        need = bool(isinstance(t, Tensor) and getattr(t, "requires_grad", False))
        y = Tensor(np.asarray(np.float32(v)), requires_grad=False)
        if need:
            # gradient: distribute 1/count to non-nan elements (torch semantics approx:
            # picks argmedian position; we allocate to the nanmedian position(s))
            # torch nanmedian backward gives 1 to the median position only when odd count
            # We implement: equal split among elements equal to median (non-NaN).
            mask_valid = ~np.isnan(a)
            flat = np.where(mask_valid, a, np.inf)
            # lower median index among valid
            sv = np.sort(flat.reshape(-1))
            cnt = mask_valid.sum()
            kk = (cnt - 1) // 2 if cnt > 0 else 0
            target = sv[kk] if cnt > 0 else np.nan
            pos = np.nonzero((a.reshape(-1) == target) & mask_valid.reshape(-1))[0]
            if pos.size > 0:
                pos = pos[:1]
            y = Tensor(np.asarray(np.float32(v)), requires_grad=True, _parents=(t,))
            def bw(g, grads):
                dx = np.zeros(a.size, dtype=np.float32)
                if pos.size:
                    dx[pos] = np.asarray(g, np.float32).reshape(-1)[0]
                _acc(grads, t, dx.reshape(a.shape))
            y._backward = bw
        return y
    # R167: dim 指定 → (values, indices) namedtuple（忽略 NaN；lower median；全 NaN → nan, idx 0）
    d = _norm_dim(dim, a.ndim, "dim")
    vals, idx = _nanmedian_dim_np(a, d, bool(keepdim))
    need = bool(isinstance(t, Tensor) and getattr(t, "requires_grad", False))
    from collections import namedtuple
    _NanmedianResult = namedtuple("NanmedianResult", ["values", "indices"])
    vt = np.ascontiguousarray(vals) if vals.ndim > 0 else vals
    y = Tensor(vt, requires_grad=need, _parents=(t,) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g, np.float32)
            idx_b = idx
            if keepdim:
                gg = np.squeeze(gg, axis=d)
                idx_b = np.squeeze(idx, axis=d)
            dx = np.zeros_like(a, dtype=np.float32)
            dxm = np.moveaxis(dx, d, -1)
            np.put_along_axis(dxm, idx_b[..., None], gg[..., None].astype(np.float32), axis=-1)
            _acc(grads, t, np.moveaxis(dxm, -1, d).astype(np.float32))
        y._backward = bw
    it = np.ascontiguousarray(idx) if idx.ndim > 0 else idx
    return _NanmedianResult(y, Tensor(it, dtype="int64"))


def _quantile_np(a, q, d=None, keepdim=False):
    """numpy linear-interpolation quantile matching torch default."""
    with np.errstate(all="ignore"):
        if d is None:
            r = np.quantile(a, q, axis=None, method="linear")
        else:
            r = np.quantile(a, q, axis=d, method="linear", keepdims=bool(keepdim))
    return np.asarray(r, dtype=np.float32)


def quantile(input, q, dim=None, keepdim=False):
    """torch.quantile（线性插值）：q ∈ [0,1] 标量或 1-D Tensor；CPU host 前向（无梯度）。"""
    t = _t(input)
    if getattr(t, "device", "cpu") == "cuda":
        return quantile(Tensor(np.ascontiguousarray(t.to_numpy())), q, dim=dim,
                        keepdim=keepdim).cuda()                       # R154 host fallback
    _require_cpu(t)
    a = np.asarray(_np(t), dtype=np.float32)
    qq = _np(q) if not isinstance(q, (int, float)) else q
    qa = np.asarray(qq, dtype=np.float64)
    if np.any(qa < 0) or np.any(qa > 1):
        raise RuntimeError("quantile: q 必须在 [0, 1] 内" + "。修法：检查分位点")
    if dim is None:
        y = _quantile_np(a, qa if qa.ndim else float(qa))
    else:
        d = _norm_dim(dim, a.ndim, "dim")
        if qa.ndim == 0:
            y = _quantile_np(a, float(qa), d=d, keepdim=keepdim)
        else:
            parts = [_quantile_np(a, float(v), d=d, keepdim=keepdim) for v in qa.reshape(-1)]
            y = np.stack(parts, axis=0).reshape(tuple(qa.shape) + parts[0].shape)
    _arr = np.asarray(y, dtype=np.float32)
    if _arr.ndim > 0:                         # R154b: 保留 0-d 标量（ascontiguousarray(0-d) -> (1,)）
        _arr = np.ascontiguousarray(_arr)
    return Tensor(_arr, requires_grad=False)


def nanquantile(input, q, dim=None, keepdim=False):
    """torch.nanquantile（忽略 NaN，线性插值）。"""
    t = _t(input)
    if getattr(t, "device", "cpu") == "cuda":
        return nanquantile(Tensor(np.ascontiguousarray(t.to_numpy())), q, dim=dim,
                           keepdim=keepdim).cuda()                    # R154 host fallback
    _require_cpu(t)
    a = np.asarray(_np(t), dtype=np.float32)
    qa = np.asarray(q, dtype=np.float64) if not isinstance(q, (int, float)) else float(q)
    if np.any(np.asarray(qa) < 0) or np.any(np.asarray(qa) > 1):
        raise RuntimeError("nanquantile: q 必须在 [0, 1] 内" + "。修法：检查分位点")
    with np.errstate(all="ignore"):
        if dim is None:
            y = np.nanquantile(a, qa, method="linear")
        else:
            d = _norm_dim(dim, a.ndim, "dim")
            if np.asarray(qa).ndim == 0:
                y = np.nanquantile(a, float(qa), axis=d, method="linear", keepdims=bool(keepdim))
            else:
                parts = [np.nanquantile(a, float(v), axis=d, method="linear", keepdims=bool(keepdim))
                         for v in np.asarray(qa).reshape(-1)]
                y = np.stack(parts, axis=0).reshape(tuple(np.asarray(qa).shape) + parts[0].shape)
    _arr = np.asarray(y, dtype=np.float32)
    if _arr.ndim > 0:                         # R154b: 保留 0-d 标量（ascontiguousarray(0-d) -> (1,)）
        _arr = np.ascontiguousarray(_arr)
    return Tensor(_arr, requires_grad=False)


# ---------------------------------------------------------------------------
# masked_fill (functional) / equal / *_like creators
# ---------------------------------------------------------------------------

def masked_fill(input, mask, value):
    """torch.masked_fill(input, mask, value)：mask True 位置填 value（返回新 Tensor，可微）。"""
    t = _t(input)
    if _is_cuda_t(t):
        # CUDA：组合实现 x*(1-m) + m*v（同 Tensor.masked_fill 的 CUDA 分支）；bool CUDA/CPU mask 均可
        import tgai_go.train as T
        m = (mask.to_numpy() if isinstance(mask, Tensor) else np.asarray(mask, dtype=bool))
        m = np.asarray(m, dtype=bool)
        if tuple(m.shape) != tuple(t.shape):
            try:
                m = np.broadcast_to(m, tuple(t.shape))
            except Exception:
                raise ValueError("masked_fill: mask 形状 %s 不能广播到输入 %s"
                                 % (m.shape, tuple(t.shape)) + "。修法：mask 与 input 同形或可广播")
        mt = T.tensor(np.ascontiguousarray(m.astype(np.float32))).cuda()
        # CUDA 上标量减张量/标量加张量不支持（_add_cuda 要求两个 CUDA tensor）→
        # 用 ones + mt*(-1) 构造 1-m（都是 CUDA 同形张量）。
        notm = T.ones(*tuple(t.shape), device="cuda") + mt * (-1.0)
        return t * notm + mt * float(value)
    _require_cpu(t)
    mv = _np(mask) if not isinstance(mask, Tensor) else _np(mask)
    m = np.asarray(mv, dtype=bool)
    a = np.asarray(_np(t), dtype=np.float32)
    if m.shape != a.shape:
        try:
            m = np.broadcast_to(m, a.shape)
        except Exception:
            raise ValueError("masked_fill: mask 形状 %s 不能广播到输入 %s" % (m.shape, a.shape)
                             + "。修法：mask 与 input 同形或可广播")
    val = np.asarray(value, dtype=np.float32)
    y = np.where(m, val, a).astype(np.float32)
    need = bool(isinstance(t, Tensor) and getattr(t, "requires_grad", False))
    out = Tensor(np.ascontiguousarray(y), requires_grad=need, _parents=(t,) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g, dtype=np.float32)
            dx = np.where(m, np.float32(0), gg).astype(np.float32)
            _acc(grads, t, dx)
        out._backward = bw
    return out


def equal(input, other):
    """torch.equal：形状与元素完全相同 → Python bool（含 NaN 比较语义：NaN != NaN）。"""
    a = _np(_t(input)); b = _np(_t(other))
    return bool(a.shape == b.shape and np.array_equal(a, b))


def zeros_like(input, dtype=None, device=None, requires_grad=False, memory_format=None):
    """torch.zeros_like：形状/设备同 input 的全 0 张量（CUDA 走 T.zeros(device='cuda')）。"""
    t = _t(input)
    if getattr(t, "device", "cpu") == "cuda":
        import tgai_go.train as T
        return T.zeros(*tuple(int(s) for s in t.shape), device="cuda", requires_grad=bool(requires_grad))
    _require_cpu(t)
    return Tensor(np.zeros(tuple(t.shape), dtype=np.float32), requires_grad=bool(requires_grad))


def ones_like(input, dtype=None, device=None, requires_grad=False, memory_format=None):
    """torch.ones_like。"""
    t = _t(input)
    if getattr(t, "device", "cpu") == "cuda":
        import tgai_go.train as T
        return T.ones(*tuple(int(s) for s in t.shape), device="cuda", requires_grad=bool(requires_grad))
    _require_cpu(t)
    return Tensor(np.ones(tuple(t.shape), dtype=np.float32), requires_grad=bool(requires_grad))


def full_like(input, fill_value, dtype=None, device=None, requires_grad=False, memory_format=None):
    """torch.full_like。"""
    t = _t(input)
    if getattr(t, "device", "cpu") == "cuda":
        import tgai_go.train as T
        return T.full(tuple(int(s) for s in t.shape), float(fill_value), device="cuda",
                      requires_grad=bool(requires_grad))
    _require_cpu(t)
    return Tensor(np.full(tuple(t.shape), np.float32(fill_value)), requires_grad=bool(requires_grad))


def empty_like(input, dtype=None, device=None, requires_grad=False, memory_format=None):
    """torch.empty_like（这里返回全 0 占位，不保证未初始化内存语义）。"""
    t = _t(input)
    if getattr(t, "device", "cpu") == "cuda":
        import tgai_go.train as T
        return T.zeros(*tuple(int(s) for s in t.shape), device="cuda", requires_grad=bool(requires_grad))
    _require_cpu(t)
    return Tensor(np.zeros(tuple(t.shape), dtype=np.float32), requires_grad=bool(requires_grad))
