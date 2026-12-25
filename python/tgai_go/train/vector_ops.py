# -*- coding: utf-8 -*-
"""R125 — 向量范数 / 距离 / 相似度（torch 对齐，组合在 ORV Tensor 上，自动可微）.

新增顶层 & Tensor 方法：
  vector_norm(x, p=2, dim=None, keepdim=False)   —— torch.linalg.vector_norm / torch.norm 的 p 范数
  norm(x, p=2, dim=None, keepdim=False)          —— 顶层 torch.norm 风格（p: 1/2/"inf"/"-inf"/0/"fro"）
  cosine_similarity(x1, x2, dim=1, eps=1e-8)     —— torch.nn.functional.cosine_similarity
  dot(x, y) / vdot(x, y)                         —— 1D 内积
  pairwise_distance(x1, x2, p=2.0, eps=1e-6)     —— torch.nn.functional.pairwise_distance
  pdist(x, p=2.0)                                —— 行对欧氏/p 范数距离（i<j 的扁平向量，torch 同序）
说明：`T.dist` 在本引擎里已是分布式模块（`tgai_go.train.dist`），与 `torch.dist` 同名冲突 → 不提供顶层 dist
（可用 `Tensor.dist` 吗？也没有；需要两点距离用 `(x-y).norm()` 或 `pairwise_distance`）。
"""
import numpy as np

from . import Tensor, _as_tensor

__all__ = ["vector_norm", "norm", "cosine_similarity", "dot", "vdot",
           "pairwise_distance", "pdist"]


def _norm_dim(dim, ndim, name="dim"):
    d = int(dim)
    if not (-ndim <= d < ndim):
        raise IndexError("%s=%d 越界（张量 ndim=%d）" % (name, d, ndim)
                         + "。修法：dim 取 [-ndim, ndim)")
    return d + ndim if d < 0 else d


def _p_kind(p):
    """把 p 归一化成: '1','2','inf','-inf','0','fro' 或 float。"""
    if isinstance(p, str):
        ps = p.lower()
        if ps in ("inf", "infinity"):
            return "inf"
        if ps in ("-inf", "-infinity"):
            return "-inf"
        if ps == "fro":
            return "2"
        if ps == "nuc":
            raise NotImplementedError("vector_norm 不支持 p='nuc'（核范数需要 SVD）"
                                      + "。修法：用 " + "p=2 或 p=1")
        raise ValueError("不认识的 p 字符串 %r" % (p,) + "。修法：用 1/2/inf/-inf/0")
    if p is None:
        return "2"
    pf = float(p)
    if pf == float("inf"):
        return "inf"
    if pf == float("-inf"):
        return "-inf"
    if pf == 0.0:
        return "0"
    return pf


def vector_norm(x, ord=2, dim=None, keepdim=False):
    """torch.linalg.vector_norm(x, ord=2, dim=None, keepdim=False)（组合实现，可微）.

    ord: 1 | 2 | inf | -inf | 0 | 'fro'(=2)。dim=None → 展平整个张量（同 torch）；dim 为 int 或 tuple。
    0 范数（非零元素个数）不可微（torch 同样给出 0 梯度）。
    """
    t = _as_tensor(x)
    p = _p_kind(ord)
    shp = tuple(int(s) for s in t.shape)
    nd = len(shp)
    if dim is None:
        axes = None
    elif isinstance(dim, (tuple, list)):
        axes = tuple(_norm_dim(d, nd, "dim") for d in dim)
    else:
        axes = _norm_dim(dim, nd, "dim")
    if p == "0":
        # 0 范数 = 非零元素个数（常量 mask 求和；无梯度路径，同 torch 给 0 梯度）
        if t.device == "cpu":
            m = Tensor((np.asarray(t.data) != 0).astype(np.float32))
            return m.sum(axis=axes, keepdims=bool(keepdim)) if axes is not None else m.sum()
        from . import stats_ops as _so
        nz = _so.ne(t, 0.0)
        nzf = _so.eq(nz, 1.0)
        return nzf.sum(axis=axes, keepdims=bool(keepdim)) if axes is not None else nzf.sum()
    if p == "inf":
        a = t.abs()
        return a.max(axis=axes, keepdims=bool(keepdim)) if axes is not None else a.max()
    if p == "-inf":
        a = t.abs()
        return a.min(axis=axes, keepdims=bool(keepdim)) if axes is not None else a.min()
    pf = float(p) if p != "2" else 2.0
    if pf == 2.0:
        sq = t * t
        s = sq.sum(axis=axes, keepdims=bool(keepdim)) if axes is not None else sq.sum()
        return s.sqrt()
    if pf == 1.0:
        return t.abs().sum(axis=axes, keepdims=bool(keepdim)) if axes is not None else t.abs().sum()
    a = t.abs()
    s = (a ** pf).sum(axis=axes, keepdims=bool(keepdim)) if axes is not None else (a ** pf).sum()
    return s ** (1.0 / pf)


def norm(input, p="fro", dim=None, keepdim=False, *, dtype=None):
    """torch.norm(input, p='fro', dim=None, keepdim=False)（p: 1/2/inf/-inf/0/'fro'）。"""
    return vector_norm(input, ord=p, dim=dim, keepdim=keepdim)


def cosine_similarity(x1, x2, dim=1, eps=1e-8):
    """torch.nn.functional.cosine_similarity(x1, x2, dim=1, eps=1e-8)（组合实现，可微）."""
    a = _as_tensor(x1)
    b = _as_tensor(x2)
    sa = tuple(int(s) for s in a.shape)
    sb = tuple(int(s) for s in b.shape)
    if sa != sb:
        try:
            bs = tuple(np.broadcast_shapes(sa, sb))
        except Exception:
            raise RuntimeError("cosine_similarity: shape 不可广播 %s vs %s" % (sa, sb)
                               + "。修法：让两输入同形或可广播")
        if sa != bs:
            a = a + zeros_like_expand(bs, a.device) if hasattr(Tensor, "expand") is False else a
        # 简单：a + 0 广播
        from . import zeros as _z
        a = a + _z(*bs, device=a.device)
        b = b + _z(*bs, device=b.device)
        sa = sb = bs
    nd = len(sa)
    d = _norm_dim(dim, nd, "dim")
    na = (a * a).sum(axis=d, keepdims=True).sqrt()
    nb = (b * b).sum(axis=d, keepdims=True).sqrt()
    denom = na * nb
    # 同 torch: 分母为 0 的分量置 eps（clamp_min(eps)）
    denom = denom.maximum(float(eps))
    num = (a * b).sum(axis=d, keepdims=True)
    y = num / denom
    # 去掉 dim（同 torch：dim 维度被归约掉）
    from . import squeeze as _sq
    return _sq(y, d)


def zeros_like_expand(shape, device):
    from . import zeros as _z
    return _z(*shape, device=device)


def dot(x, y):
    """torch.dot: 两个 1-D 张量的内积（标量张量）。"""
    a = _as_tensor(x); b = _as_tensor(y)
    sa = tuple(int(s) for s in a.shape); sb = tuple(int(s) for s in b.shape)
    if len(sa) != 1 or len(sb) != 1:
        raise RuntimeError("dot: 需要两个 1-D 张量，收到 %s 和 %s" % (sa, sb) + "。修法：先 reshape(-1)")
    if sa[0] != sb[0]:
        raise RuntimeError("dot: 长度不匹配 %d vs %d" % (sa[0], sb[0]) + "。修法：确保元素数相同")
    return (a * b).sum()


def vdot(x, y):
    """torch.vdot: 展平后内积（可多维，元素数须相同）。"""
    a = _as_tensor(x); b = _as_tensor(y)
    return (a.reshape(-1) * b.reshape(-1)).sum()


def pairwise_distance(x1, x2, p=2.0, eps=1e-6, keepdim=False):
    """torch.nn.functional.pairwise_distance: 沿最后一维的 p 范数距离 (x1-x2).abs()^p 求和开 p 次方 + eps（torch 同式）。"""
    a = _as_tensor(x1); b = _as_tensor(x2)
    d = (a - b).abs()
    pf = float(p)
    if pf == 2.0:
        s = (d * d).sum(axis=-1, keepdims=bool(keepdim))
        return (s + float(eps)).sqrt()
    s = (d ** pf).sum(axis=-1, keepdims=bool(keepdim))
    return (s + float(eps)) ** (1.0 / pf)


def pdist(x, p=2.0):
    """torch.nn.functional.pdist: 2-D 输入的行对距离（i<j 扁平，与 torch 同序）。"""
    t = _as_tensor(x)
    shp = tuple(int(s) for s in t.shape)
    if len(shp) != 2:
        raise RuntimeError("pdist: 需要 2-D 张量，收到 %s" % (shp,) + "。修法：传 [N, D]")
    n = shp[0]
    pf = float(p)
    from . import stack as _stack
    parts = []
    for i in range(n):
        for j in range(i + 1, n):
            row_i = t[i]; row_j = t[j]
            d = (row_i - row_j).abs()
            if pf == 2.0:
                parts.append((d * d).sum().sqrt())
            else:
                parts.append((d ** pf).sum() ** (1.0 / pf))
    if not parts:
        return Tensor(np.zeros(0, np.float32))
    return _stack(parts, dim=0)
