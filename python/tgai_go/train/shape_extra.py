# -*- coding: utf-8 -*-
"""R127 — 形状/索引补充（组合在 ORV Tensor 上，自动可微，torch 语义对齐）.

新增：
  swapaxes(x, d0, d1)             （= transpose）
  broadcast_to(x, shape)          （torch.broadcast_to；比 expand 更宽松：目标维数可多可少）
  broadcast_tensors(*tensors)     （返回各张量广播到共同形状后的列表，torch 同）
  expand_as(x, other) / view_as(x, other)
  unflatten(x, dim, sizes)        （把 dim 拆成 sizes 形状；sizes 可含 -1）
  select(x, dim, index)           （沿 dim 取第 index 个切片，去掉该维）
  tensor_split(x, indices_or_sections, dim=0)   （按份数或按索引列表切；不等分时剩余均摊，torch 同）
  hsplit(x, sections) / vsplit(x, sections)
"""
import numpy as np

from . import Tensor, _as_tensor

__all__ = ["swapaxes", "broadcast_to", "broadcast_tensors", "expand_as", "view_as",
           "unflatten", "select", "tensor_split", "hsplit", "vsplit", "unfold"]


def _norm_dim(dim, ndim, name="dim"):
    d = int(dim)
    if not (-ndim <= d < ndim):
        raise IndexError("%s=%d 越界（张量 ndim=%d）" % (name, d, ndim)
                         + "。修法：dim 取 [-ndim, ndim)")
    return d + ndim if d < 0 else d


def swapaxes(input, dim0, dim1):
    """torch.swapaxes(x, dim0, dim1)：交换两维（= transpose）。"""
    return _as_tensor(input).transpose(int(dim0), int(dim1))


def broadcast_to(input, shape):
    """torch.broadcast_to(x, shape)：广播到目标形状（目标维数可多于输入 —— 前导补 1）."""
    x = _as_tensor(input)
    if isinstance(shape, (int, np.integer)):
        shape = (int(shape),)
    shp = tuple(int(s) for s in shape)
    cur = tuple(int(s) for s in x.shape)
    if len(shp) < len(cur):
        raise RuntimeError("broadcast_to: 目标形状 %s 维数少于输入 %s" % (shp, cur)
                           + "。修法：目标形状至少与输入同维数")
    nd = len(shp)
    # 目标维数更多：前面补 1 再 expand
    xr = x.reshape((1,) * (nd - len(cur)) + cur) if nd > len(cur) else x
    return xr.expand(*shp)


def broadcast_tensors(*tensors):
    """torch.broadcast_tensors(*tensors)：全部广播到共同形状（np.broadcast_shapes）。"""
    ts = [_as_tensor(t) for t in tensors]
    if not ts:
        return []
    try:
        shape = tuple(np.broadcast_shapes(*[tuple(int(s) for s in t.shape) for t in ts]))
    except Exception as e:
        raise RuntimeError("broadcast_tensors: 形状不可广播 %s"
                           % ([tuple(t.shape) for t in ts],) + "。修法：检查各张量形状") from None
    return [broadcast_to(t, shape) for t in ts]


def expand_as(input, other):
    """torch.expand_as(x, other)：把 x 广播到 other 的形状（= broadcast_to(x, other.shape)）。"""
    o = _as_tensor(other)
    return broadcast_to(input, tuple(int(s) for s in o.shape))


def view_as(input, other):
    """torch.view_as(x, other)：reshape 到 other 的形状（元素数须相同）。"""
    o = _as_tensor(other)
    return _as_tensor(input).reshape(tuple(int(s) for s in o.shape))


def unflatten(input, dim, sizes):
    """torch.unflatten(x, dim, sizes)：把 dim 拆成 sizes（sizes 可含 -1）。"""
    x = _as_tensor(input)
    shp = tuple(int(s) for s in x.shape)
    nd = len(shp)
    d = _norm_dim(dim, nd, "dim")
    if isinstance(sizes, (int, np.integer)):
        sizes = (int(sizes),)
    sizes = tuple(int(v) for v in sizes)
    n = shp[d]
    # 解析 -1
    neg = [i for i, v in enumerate(sizes) if v == -1]
    if len(neg) > 1:
        raise RuntimeError("unflatten: sizes 最多只能有一个 -1，收到 %s" % (sizes,))
    if neg:
        known = int(np.prod([v for v in sizes if v != -1]))
        if known == 0 or n % known != 0:
            raise RuntimeError("unflatten: %d 不能被 %s 整除" % (n, sizes[neg[0]] if neg else sizes))
        sizes = tuple(n // known if v == -1 else v for v in sizes)
    if int(np.prod(sizes)) != n:
        raise RuntimeError("unflatten: sizes %s 的乘积 %d 不等于 dim=%d 的长度 %d"
                           % (sizes, int(np.prod(sizes)), d, n) + "。修法：sizes 乘积须等于该维长度")
    new_shape = shp[:d] + sizes + shp[d + 1:]
    return x.reshape(new_shape)


def select(input, dim, index):
    """torch.select(x, dim, index)：沿 dim 取第 index 个切片并去掉该维。"""
    x = _as_tensor(input)
    shp = tuple(int(s) for s in x.shape)
    nd = len(shp)
    d = _norm_dim(dim, nd, "dim")
    n = shp[d]
    i = int(index)
    if i < 0:
        i += n
    if i < 0 or i >= n:
        raise IndexError("select: index %d 越界（dim=%d 长度 %d）" % (int(index), d, n)
                         + "。修法：index 取 [-n, n)")
    idx = [slice(None)] * nd
    idx[d] = slice(i, i + 1)
    from . import squeeze as _sq
    return _sq(x[tuple(idx)], d)


def _tensor_split_shapes(n, sections):
    """torch.tensor_split 的分段（份数或索引）→ 长度列表."""
    if isinstance(sections, (int, np.integer)):
        k = int(sections)
        if k <= 0:
            raise RuntimeError("tensor_split: sections 必须 > 0，收到 %d" % k + "。修法：传正整数")
        # torch: 前 n%k 份多 1，其余少 1
        q, r = divmod(n, k)
        lens = [q + 1] * r + [q] * (k - r)
        return lens
    if isinstance(sections, (list, tuple, np.ndarray)):
        secs = [int(s) for s in sections]
        bounds = [0] + secs + [n]
        lens = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            a2 = max(0, min(a, n))
            b2 = max(0, min(b, n))
            lens.append(max(0, b2 - a2))
        return lens
    raise TypeError("tensor_split: sections 必须是 int 或索引列表")


def tensor_split(input, indices_or_sections, dim=0):
    """torch.tensor_split(x, indices_or_sections, dim=0)：按份数（前余数份多 1）或索引列表切分。"""
    x = _as_tensor(input)
    shp = tuple(int(s) for s in x.shape)
    nd = len(shp)
    d = _norm_dim(dim, nd, "dim")
    n = shp[d]
    lens = _tensor_split_shapes(n, indices_or_sections)
    parts = []
    start = 0
    for L in lens:
        if L == 0:
            # 空切片：用 getitem 构造形状 (...,0,...)
            idx = [slice(None)] * nd
            idx[d] = slice(0, 0)
            parts.append(x[tuple(idx)])
            continue
        idx = [slice(None)] * nd
        idx[d] = slice(start, start + L)
        parts.append(x[tuple(idx)])
        start += L
    return tuple(parts)


def hsplit(input, sections):
    """torch.hsplit(x, sections)：沿 dim=0 切（ndim>1 时取 dim=1；torch 语义：1-D 沿 0，否则沿 1）."""
    x = _as_tensor(input)
    nd = len(tuple(x.shape))
    return tensor_split(x, sections, dim=0 if nd <= 1 else 1)


def vsplit(input, sections):
    """torch.vsplit(x, sections)：沿 dim=0 切（ndim >= 2 才能分块；1-D 时与 torch 一致抛错/或按 0 切）."""
    x = _as_tensor(input)
    nd = len(tuple(x.shape))
    if nd < 2:
        raise RuntimeError("vsplit: 需要至少 2 维张量（收到 %dD）" % nd
                           + "。修法：对 1-D 用 tensor_split / split")
    return tensor_split(x, sections, dim=0)


def unfold(input, dimension, size, step):
    """torch.Tensor.unfold 语义：沿 `dimension` 以 size/step 滑窗。

    输出形状 = shape[:d] + ((L - size)//step + 1,) + shape[d+1:] + (size,)
    （与 torch.Tensor.unfold 一致：dim 维替换成窗口数，窗口内偏移 size 追加在最后）；
    **不是** `F.unfold`（im2col 那种把通道/空间拍平的版本，F.unfold 尚未实现）。
    用 gather_flat 实现 → 自动可微、CPU/CUDA 共用（R228，音频分帧 / patch 滑窗用）。
    """
    x = _as_tensor(input)
    nd = len(tuple(x.shape))
    if nd < 1:
        raise ValueError("unfold: 0-D 张量不能 unfold")
    d = _norm_dim(dimension, nd, "dimension")
    shape = tuple(int(s) for s in x.shape)
    L = shape[d]
    k = int(size)
    s = int(step)
    if k <= 0 or s <= 0:
        raise ValueError("unfold: size/step 必须 > 0，收到 size=%r step=%r" % (size, step))
    if k > L:
        raise ValueError("unfold: size=%d 大于 dim=%d 的长度 %d。修法：减小 size 或检查输入长度"
                         % (k, d, L))
    out_len = (L - k) // s + 1
    out_shape = shape[:d] + (out_len,) + shape[d + 1:] + (k,)
    if getattr(x, "device", "cpu") == "cuda":
        # R235: 原生滑窗内核（fwd 映射 + 输入中心确定性 bwd）；不适用时回退 gather 实现
        from .native_kernels import unfold as _native_unfold
        _res = _native_unfold(x, d, k, s)
        if _res is not None:
            return _res
    strides = [0] * nd
    acc = 1
    for i in range(nd - 1, -1, -1):
        strides[i] = acc
        acc *= shape[i]
    idx = np.zeros(out_shape, dtype=np.int64)
    for i in range(nd):
        if i == d:
            continue
        sh = [1] * len(out_shape)
        sh[i] = shape[i]
        idx = idx + np.arange(shape[i], dtype=np.int64).reshape(sh) * strides[i]
    t = np.arange(out_len, dtype=np.int64)[:, None]
    r = np.arange(k, dtype=np.int64)[None, :]
    win = (t * s + r) * strides[d]                     # [out_len, k]
    sh = [1] * len(out_shape)
    sh[d] = out_len
    sh[-1] = k
    idx = idx + win.reshape(sh)
    from .indexing import gather_flat
    y = gather_flat(x.reshape(-1), idx.reshape(-1))
    return y.reshape(out_shape)
