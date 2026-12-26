# -*- coding: utf-8 -*-
"""R131 — 杂项通用算子补充（torch 对齐；纯 numpy，不引入 scipy）.

新增：
  cummax(input, dim) / cummin(input, dim)   —— 返回 (values, indices)（命名对象）；indices int64
  trace(input)                               —— 矩阵迹（2-D 对角和）
  argwhere(input)                            —— 非零元素坐标（[N, ndim] int64）
  clip(input, min=None, max=None)            —— torch.clip（= clamp 别名）
  signbit(input)                             —— 符号位（bool Tensor；-0.0 → True）
  triu_indices / tril_indices(row, col, offset=0) —— 三角索引（[2, N] int64）
  block_diag(*tensors)                       —— 块对角矩阵
  trapezoid(y, x=None, dx=1.0, dim=-1)       —— 梯形积分
  lgamma / digamma                           —— 对数伽马 / 双伽马（numpy 高精度实现）
  erfinv(input)                              —— 逆误差函数（Newton 迭代；纯 numpy）
  sinc(input)                                —— sin(πx)/(πx)（= numpy.sinc）
  i0(input)                                  —— 第一类修正贝塞尔 I0（= numpy.i0）
  histc(input, bins=100, min=0, max=0)       —— 直方图计数（torch.histc 语义）
  bucketize(input, boundaries, right=False)  —— 分桶索引（= searchsorted）
"""
import math
import numpy as np

from . import Tensor, _as_tensor, _acc, int64 as _int64_dtype, float32 as _float32_dtype

__all__ = ["cummax", "cummin", "trace", "argwhere", "clip", "signbit", "triu_indices",
           "tril_indices", "block_diag", "trapezoid", "lgamma", "digamma", "erfinv",
           "sinc", "i0", "histc", "bucketize"]


def _np(t):
    # R144: CUDA 输入 → 明确报错（此前 to_numpy 后静默返回 CPU 张量 = device drop）
    if getattr(t, "device", "cpu") == "cuda":
        raise NotImplementedError(
            "misc_ops: CUDA 输入尚未实现（host numpy 参考实现，以前会静默返回 CPU 张量）"
            + "。修法：先 .cpu() 再算；clip 已支持 CUDA")
    return np.asarray(t.to_numpy() if hasattr(t, "to_numpy") else t, np.float32)


def _t(a, dtype=None):
    a = np.ascontiguousarray(a)
    if dtype is not None:
        return Tensor(a, requires_grad=False, dtype=dtype)
    return Tensor(a.astype(np.float32), requires_grad=False)


def _norm_dim(dim, ndim, name="dim"):
    d = int(dim)
    if not (-ndim <= d < ndim):
        raise IndexError("%s=%d 越界（维度 %d）" % (name, d, ndim) + "。修法：dim 取 [-ndim, ndim)")
    return d + ndim if d < 0 else d


# ---------------------------------------------------------------------------
# cummax / cummin
# ---------------------------------------------------------------------------
class _CumResult(object):
    """torch.return_types.cummax 的轻量替代：.values / .indices。"""
    def __init__(self, values, indices):
        self.values = values
        self.indices = indices

    def __iter__(self):
        yield self.values
        yield self.indices

    def __repr__(self):
        return "_CumResult(values=%r, indices=%r)" % (self.values, self.indices)


def _cum_impl(input, dim, fn, name):
    x = _as_tensor(input)
    if getattr(x, "device", "cpu") == "cuda":
        # R148: host numpy 算（同 CPU 语义；values 不可微）→ 结果装 CUDA 壳
        r = _cum_impl(Tensor(np.ascontiguousarray(x.to_numpy())), dim, fn, name)
        from . import _cuda as _cuda_fn, _wrap_dtype
        rt = _cuda_fn()
        vb = rt.h2d(np.ascontiguousarray(r.values.to_numpy().astype(np.float32)))
        ib = rt.h2d(np.ascontiguousarray(r.indices.to_numpy().astype(np.float32)))
        return _CumResult(Tensor._from_gpu(vb),
                          Tensor._from_gpu(ib, dtype=_wrap_dtype(np.dtype("int64"))))
    a = _np(x).astype(np.float64)
    nd = a.ndim
    d = _norm_dim(dim, nd, "dim")
    n = a.shape[d]
    if n == 0:
        z = np.zeros(a.shape, np.int64)
        return _CumResult(_t(a), _t(z, dtype=_int64_dtype))
    # 沿 dim 循环
    am = np.moveaxis(a, d, 0)
    out = np.empty_like(am)
    idx = np.empty(am.shape, np.int64)
    cur = am[0].copy()
    ci = np.zeros(am.shape[1:], np.int64)
    out[0] = cur
    idx[0] = ci
    for i in range(1, am.shape[0]):
        v = am[i]
        if name == "cummax":
            better = v >= cur
        else:
            better = v <= cur
        cur = np.where(better, v, cur)
        ci = np.where(better, i, ci)
        out[i] = cur
        idx[i] = ci
    out = np.moveaxis(out, 0, d)
    idx = np.moveaxis(idx, 0, d)
    # values 可微：等价于 x 的按 index 收集？torch 梯度：cummax 的值梯度按"当前最大值"来源；
    # 简单近似：values 不可微？torch 是可微的（把梯度回传到记录的最大位置）。这里返回 requires_grad=False（文档注明）
    return _CumResult(_t(out), _t(idx, dtype=_int64_dtype))


def cummax(input, dim):
    """torch.cummax(input, dim)：返回 (values, indices)。values/indices 不可微（本实现不传梯度）。"""
    return _cum_impl(input, dim, None, "cummax")


def cummin(input, dim):
    """torch.cummin(input, dim)：返回 (values, indices)。"""
    return _cum_impl(input, dim, None, "cummin")


# ---------------------------------------------------------------------------
# trace / argwhere / clip / signbit
# ---------------------------------------------------------------------------

def trace(input):
    """torch.trace(input)：2-D 矩阵的迹（对角元素之和）。"""
    x = _as_tensor(input)
    shp = tuple(int(s) for s in x.shape)
    if len(shp) != 2:
        raise RuntimeError("trace: 需要 2-D 矩阵，收到 %s" % (shp,) + "。修法：传 2-D 方阵")
    n = min(shp)
    if getattr(x, "device", "cpu") == "cuda":
        # R145: CUDA 组合（可微，torch.trace 亦可微）：(x * eye).sum()
        mask = Tensor(np.eye(shp[0], shp[1], dtype=np.float32)).cuda()
        return (x * mask).sum()
    a = _np(x).astype(np.float64)
    return Tensor(np.asarray(np.trace(a[:n, :n]) if shp[0] == shp[1] else np.trace(a), np.float32))


def argwhere(input):
    """torch.argwhere(input)：非零元素坐标 [N, ndim]（int64）。"""
    x = _as_tensor(input)
    if getattr(x, "device", "cpu") == "cuda":
        # R147: CUDA —— numpy argwhere → int64 索引；索引经 fp32 h2d 传输（<=2^24 精确）
        from . import _cuda as _cuda_fn, _wrap_dtype
        rt = _cuda_fn()
        a = np.asarray(x.to_numpy())
        idx = np.argwhere(a != 0).astype(np.int64)
        if idx.size == 0:
            idx = np.zeros((0, a.ndim), np.int64)
        buf = rt.h2d(np.ascontiguousarray(idx.astype(np.float32)))
        return Tensor._from_gpu(buf, dtype=_wrap_dtype(np.dtype("int64")))
    a = _np(x)
    idx = np.argwhere(a != 0).astype(np.int64)
    if idx.size == 0:
        idx = np.zeros((0, a.ndim), np.int64)
    return _t(idx, dtype=_int64_dtype)


def clip(input, min=None, max=None):
    """torch.clip(input, min=None, max=None)：= clamp（None 表示不限）。"""
    x = _as_tensor(input)
    if min is None and max is None:
        return x
    from . import clamp as _clamp
    if min is not None and max is not None:
        return _clamp(x, float(min), float(max))
    if min is not None:
        return _clamp(x, float(min), None) if True else x
    return _clamp(x, None, float(max))


def signbit(input):
    """torch.signbit(input)：符号位（bool Tensor；-0.0 → True）。"""
    x = _as_tensor(input)
    if getattr(x, "device", "cpu") == "cuda":
        # R147: CUDA —— numpy signbit（含 -0.0）→ float 0/1 h2d → CUDA bool Tensor
        from . import _cuda as _cuda_fn
        from .stats_ops import _bool_cuda_tensor
        rt = _cuda_fn()
        sb = np.signbit(np.asarray(x.to_numpy(), np.float32))
        return _bool_cuda_tensor(rt.h2d(np.ascontiguousarray(sb.astype(np.float32))))
    a = _np(x)
    return Tensor(np.signbit(a), dtype="bool")


# ---------------------------------------------------------------------------
# triu_indices / tril_indices / block_diag / trapezoid
# ---------------------------------------------------------------------------

def triu_indices(row, col, offset=0, *, device=None, dtype=None):
    """torch.triu_indices(row, col, offset=0)：上三角索引 [2, N] int64（行序：按行优先，同 torch）。"""
    r = int(row); c = int(col); off = int(offset)
    rows, cols = [], []
    for i in range(r):
        for j in range(c):
            if j - i >= off:
                rows.append(i); cols.append(j)
    idx = np.array([rows, cols], dtype=np.int64) if rows else np.zeros((2, 0), np.int64)
    dt = _int64_dtype if dtype is None else dtype
    return _t(idx, dtype=dt)


def tril_indices(row, col, offset=0, *, device=None, dtype=None):
    """torch.tril_indices(row, col, offset=0)：下三角索引 [2, N] int64（行优先，同 torch）。"""
    r = int(row); c = int(col); off = int(offset)
    rows, cols = [], []
    for i in range(r):
        for j in range(c):
            if j - i <= off:
                rows.append(i); cols.append(j)
    idx = np.array([rows, cols], dtype=np.int64) if rows else np.zeros((2, 0), np.int64)
    dt = _int64_dtype if dtype is None else dtype
    return _t(idx, dtype=dt)


def _block_diag_cuda(tensors):
    """CUDA block_diag: 每个块按 [left zeros, block, right zeros] 拼行，再行间 cat。"""
    from . import cat as _cat, zeros as _zeros
    ts = []
    for t in tensors:
        tt = _as_tensor(t)
        if getattr(tt, "device", "cpu") != "cuda":
            tt = tt.cuda()
        nsh = len(tuple(tt.shape))
        if nsh == 0:
            tt = tt.reshape(1, 1)
        elif nsh == 1:
            tt = tt.reshape(1, int(tt.shape[0]))
        ts.append(tt)
    shapes = [tuple(int(v) for v in t.shape) for t in ts]
    rows_total = sum(h for h, _ in shapes)
    cols_total = sum(w for _, w in shapes)
    rows = []
    c = 0
    for i, (h, w) in enumerate(shapes):
        parts = []
        if c > 0:
            parts.append(_zeros(h, c, device="cuda"))
        parts.append(ts[i])
        right = cols_total - c - w
        if right > 0:
            parts.append(_zeros(h, right, device="cuda"))
        rows.append(parts[0] if len(parts) == 1 else _cat(parts, dim=1))
        c += w
    if len(rows) == 1:
        return rows[0]
    return _cat(rows, dim=0)


def block_diag(*tensors):
    """torch.block_diag(*tensors)：块对角矩阵（各输入可为 0-D/1-D/2-D，torch 语义：0-D/1-D 视为单块行/列）。"""
    if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)) and len(tensors[0]) > 0 \
            and isinstance(tensors[0][0], Tensor):
        tensors = tuple(tensors[0])
    if any(getattr(t, "device", "cpu") == "cuda" for t in tensors if isinstance(t, Tensor)):
        return _block_diag_cuda(tensors)
    arrs = [_np(t) for t in tensors]
    if not arrs:
        return Tensor(np.zeros((0, 0), np.float32))
    # torch: 1-D → 1xN；0-D → 1x1
    fixed = []
    for a in arrs:
        if a.ndim == 0:
            fixed.append(a.reshape(1, 1))
        elif a.ndim == 1:
            fixed.append(a.reshape(1, -1))
        else:
            fixed.append(a)
    rows = sum(f.shape[0] for f in fixed)
    cols = sum(f.shape[1] for f in fixed)
    out = np.zeros((rows, cols), np.float32)
    r = c = 0
    for f in fixed:
        out[r:r + f.shape[0], c:c + f.shape[1]] = f
        r += f.shape[0]; c += f.shape[1]
    return _t(out)


def _trapezoid_cuda(y, x, dx, dim):
    """CUDA trapezoid: 区间和 (y[lo]+y[hi])/2 * dxs（x 为 None 时用端点 0.5 权重）。"""
    from . import zeros as _zeros
    shp = tuple(int(s) for s in y.shape)
    nd = len(shp)
    d = _norm_dim(dim, nd, "dim")
    n = shp[d]
    if n < 2:
        osh = shp[:d] + shp[d + 1:]
        if not osh:
            return Tensor(np.asarray(0.0, np.float32)).cuda()
        return _zeros(*osh, device="cuda")
    if x is None:
        w = np.ones(n, np.float32)
        w[0] = 0.5
        w[-1] = 0.5
        wsh = [1] * nd
        wsh[d] = n
        w_t = Tensor(w.reshape(wsh)).cuda()
        return (y * w_t).sum(axis=d) * float(dx)
    xt = _as_tensor(x)
    if getattr(xt, "device", "cpu") != "cuda":
        xt = xt.cuda()
    idx_lo = tuple(slice(None) for _ in range(d)) + (slice(None, -1),) + \
        tuple(slice(None) for _ in range(nd - d - 1))
    idx_hi = tuple(slice(None) for _ in range(d)) + (slice(1, None),) + \
        tuple(slice(None) for _ in range(nd - d - 1))
    seg = (y[idx_lo] + y[idx_hi]) * 0.5
    if len(tuple(xt.shape)) == 1:
        dxs = xt[1:] - xt[:-1]
        wsh = [1] * nd
        wsh[d] = n - 1
        dxs = dxs.reshape(*wsh)
    else:
        dxs = xt[idx_hi] - xt[idx_lo]
    return (seg * dxs).sum(axis=d)


def trapezoid(y, x=None, dx=1.0, dim=-1):
    """torch.trapezoid(y, x=None, dx=1.0, dim=-1)：梯形积分（沿 dim）。"""
    yt = _as_tensor(y)
    if getattr(yt, "device", "cpu") == "cuda":
        return _trapezoid_cuda(yt, x, dx, dim)
    yy = _np(y).astype(np.float64)
    nd = yy.ndim
    d = _norm_dim(dim, nd, "dim")
    if yy.shape[d] < 2:
        return _t(np.zeros(yy.shape[:d] + yy.shape[d + 1:], np.float32)) if nd > 1 else _t(np.asarray(0.0))
    y0 = np.moveaxis(yy, d, 0)
    if x is None:
        res = np.sum((y0[:-1] + y0[1:]) * 0.5 * float(dx), axis=0)
    else:
        xx = _np(x).astype(np.float64)
        if xx.ndim == 1:
            dxs = np.diff(xx)
            res = np.sum((y0[:-1] + y0[1:]) * 0.5 * dxs.reshape((dxs.size,) + (1,) * (y0.ndim - 1)), axis=0)
        else:
            xs = np.moveaxis(xx, d, 0)
            res = np.sum((y0[:-1] + y0[1:]) * 0.5 * np.diff(xs, axis=0), axis=0)
    # 归约后剩余维度 = 原维度去掉 dim（保持原顺序），无需再 moveaxis
    return _t(np.asarray(res, np.float32))


# ---------------------------------------------------------------------------
# special functions（纯 numpy）
# ---------------------------------------------------------------------------

def _lgamma_np(a):
    """numpy 向量化 lgamma（math.lgamma 精度=双精度，对标 torch.lgamma）；非正整数的极点→inf。"""
    a = np.asarray(a, np.float64)
    flat = a.reshape(-1)
    out = np.empty(flat.size, np.float64)
    for i, v in enumerate(flat.tolist()):
        try:
            out[i] = math.lgamma(v)
        except ValueError:
            out[i] = float("inf") if v == int(v) and v <= 0 else float("nan")
    return out.reshape(a.shape)


def lgamma(input):
    """torch.lgamma(input)：Γ(x) 的自然对数（连续可微；本实现常数/不可微，requires_grad=False）。"""
    t = _as_tensor(input)
    if getattr(t, "device", "cpu") == "cuda":
        return lgamma(Tensor(np.ascontiguousarray(t.to_numpy()))).cuda()   # R148 host fallback
    a = _np(t).astype(np.float64)
    return _t(_lgamma_np(a))


def _digamma_scalar(x):
    """双伽马 ψ(x)（Ipsen 方法：递推到 x>=8，渐近展开）。"""
    if x != x:  # nan
        return float("nan")
    r = 0.0
    if x <= 0.0:
        if x == int(x):
            return float("nan")
        # 反射公式 ψ(1-x)-ψ(x) = π cot(πx)
        return _digamma_scalar(1.0 - x) - math.pi / math.tan(math.pi * x)
    while x < 8.0:
        r -= 1.0 / x
        x += 1.0
    # 渐近展开
    f = 1.0 / (x * x)
    g = (1.0 / 12 - f * (1.0 / 120 - f * (1.0 / 252 - f * (1.0 / 240 - f * (1.0 / 132)))))
    return r + math.log(x) - 0.5 / x - f * g


def digamma(input):
    """torch.digamma(input)：ψ(x)=d/dx lnΓ(x)。（numpy 标量循环；requires_grad=False）"""
    t = _as_tensor(input)
    if getattr(t, "device", "cpu") == "cuda":
        return digamma(Tensor(np.ascontiguousarray(t.to_numpy()))).cuda()   # R148 host fallback
    a = _np(t).astype(np.float64)
    flat = a.reshape(-1)
    out = np.array([_digamma_scalar(v) for v in flat.tolist()], np.float64)
    return _t(out.reshape(a.shape))


def _erfinv_np(y):
    y = np.asarray(y, np.float64)
    out = np.empty_like(y)
    flat = y.reshape(-1)
    res = np.empty(flat.size, np.float64)
    for i, v in enumerate(flat.tolist()):
        if v != v:
            res[i] = float("nan"); continue
        if v == 0.0:
            res[i] = 0.0; continue
        if abs(v) >= 1.0:
            res[i] = float("inf") if v > 0 else float("-inf"); continue
        # 初值（Winitzki 近似）
        a = 0.147
        ln = math.log(1.0 - v * v)
        t = 0.5 * (2.0 / (math.pi * a) + ln / 2.0)
        x = math.copysign(math.sqrt(math.sqrt(t * t - ln / a) - t), v)
        # Newton 迭代（erf 用 math.erf）
        for _ in range(8):
            err = math.erf(x) - v
            d = 2.0 / math.sqrt(math.pi) * math.exp(-x * x)
            if d == 0:
                break
            dx = err / d
            x -= dx
            if abs(dx) < 1e-14 * max(1.0, abs(x)):
                break
        res[i] = x
    return res.reshape(y.shape)


def erfinv(input):
    """torch.erfinv(input)：误差函数逆（Newton 迭代，精度 ~1e-12）。"""
    t = _as_tensor(input)
    if getattr(t, "device", "cpu") == "cuda":
        return erfinv(Tensor(np.ascontiguousarray(t.to_numpy()))).cuda()   # R148 host fallback
    a = _np(t).astype(np.float64)
    return _t(_erfinv_np(a))


def sinc(input):
    """torch.sinc(input)：sin(πx)/(πx)（x=0 → 1）；= numpy.sinc。"""
    t = _as_tensor(input)
    if getattr(t, "device", "cpu") == "cuda":
        return sinc(Tensor(np.ascontiguousarray(t.to_numpy()))).cuda()   # R148 host fallback
    a = _np(t).astype(np.float64)
    return _t(np.sinc(a).astype(np.float32))


def i0(input):
    """torch.i0(input)：第一类修正贝塞尔函数 I₀（= numpy.i0）。"""
    t = _as_tensor(input)
    if getattr(t, "device", "cpu") == "cuda":
        return i0(Tensor(np.ascontiguousarray(t.to_numpy()))).cuda()   # R148 host fallback
    a = _np(t).astype(np.float64)
    return _t(np.i0(a).astype(np.float32))


# ---------------------------------------------------------------------------
# histc / bucketize
# ---------------------------------------------------------------------------

def histc(input, bins=100, min=0, max=0):
    """torch.histc(input, bins=100, min=0, max=0)：按 [min,max] 等宽 bins 计数（min==max → 用数据 min/max；
    值等于 max 归入最后一桶；越界丢弃 —— 同 torch）。"""
    x = _as_tensor(input)
    if getattr(x, "device", "cpu") == "cuda":
        return histc(Tensor(np.ascontiguousarray(x.to_numpy())), bins=bins, min=min, max=max).cuda()  # R148
    a = _np(x).astype(np.float64).reshape(-1)
    nb = int(bins)
    if nb <= 0:
        raise RuntimeError("histc: bins 必须 > 0，收到 %d" % nb)
    lo, hi = float(min), float(max)
    if lo == hi and a.size:
        lo, hi = float(a.min()), float(a.max())
    if lo > hi:
        raise RuntimeError("histc: min 必须 <= max（min=%g max=%g）" % (lo, hi) + "。修法：调整范围")
    if a.size == 0:
        return _t(np.zeros(nb, np.float32))
    if lo == hi:
        # 全部相等：torch 把值放进最后一个桶？检查：bin = (x-lo)/(hi-lo)*nb → 0/0
        out = np.zeros(nb, np.float32)
        out[nb - 1] = a.size
        return _t(out)
    sel = a[(a >= lo) & (a <= hi)]
    # torch 语义：x == hi 归最后一桶
    b = np.floor((sel - lo) / (hi - lo) * nb).astype(np.int64)
    b = np.clip(b, 0, nb - 1)
    out = np.bincount(b, minlength=nb).astype(np.float32)
    return _t(out)


def bucketize(input, boundaries, right=False, out_int32=False):
    """torch.bucketize(input, boundaries, right=False)：返回每个元素在边界中的插入索引。
    right=False → 等于边界值归左（side='left'）；right=True → side='right'（torch 语义）。"""
    from . import searchsorted as _ss
    return _ss(boundaries, input, right=bool(right))
