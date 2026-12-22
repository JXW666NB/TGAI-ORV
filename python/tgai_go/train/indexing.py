# -*- coding: utf-8 -*-
"""可微的索引算子：`gather` / `index_select`（对齐 torch 语义）。

为什么要它：
  * 阶段 B 要求补 gather；它同时解决两处**每步 134 MB 的主机往返**（embedding 行取值、
    embedding 梯度累加）和 `align.token_logprobs` 的 `[T,V]` one-hot。
  * 后端原先只有**仿射索引计划**（base/div/stride，用于 slice/permute/cat），
    表达不了任意索引，所以新增了 `gather_rows` / `gather_flat` 内核与对应的 atomicAdd 反向。

语义（与 torch 一致的部分）：
  * `index_select(x, dim, index)`：沿 dim 取，index 是 1 维整数数组；
  * `gather_flat(x, flat_index)`：`out[i] = x.reshape(-1)[flat_index[i]]`（对应 torch.gather
    的扁平化用法）。

数值：CPU 路径走 numpy；CUDA 路径走新内核（反向 atomicAdd）。
"""
import numpy as np

from . import Tensor, _as_tensor, _cuda

__all__ = ["index_select", "gather_flat", "scatter_flat",
           "argsort", "sort", "gather", "masked_select", "split", "chunk",
           "narrow", "cumsum", "argmax", "flip",
           "logsumexp", "softmax", "log_softmax", "argmin"]


def _is_cuda(t):
    return getattr(t, "device", "cpu") == "cuda"


def _np_of(t):
    return np.asarray(t.to_numpy() if hasattr(t, "to_numpy") else t.data, np.float32)


def _out_tensor(arr, parents, requires_grad, backward):
    out = Tensor(np.ascontiguousarray(arr, np.float32), requires_grad=requires_grad,
                 _parents=tuple(parents))
    out._backward = backward
    return out


def index_select(x, dim, index):
    """沿 dim 取行（torch.index_select 语义）。反向把梯度 atomicAdd 回原位置。"""
    x = _as_tensor(x)
    idx = np.asarray(index, np.int64).reshape(-1)
    shape = tuple(int(s) for s in x.shape)
    d = int(dim)
    if d < 0:
        d += len(shape)
    if not (0 <= d < len(shape)):
        raise ValueError("index_select 的 dim=%d 越界（shape=%s）。修法：dim 必须在 [0, %d)"
                         % (dim, shape, len(shape)))
    n_src = shape[d]
    if idx.size and (idx.min() < 0 or idx.max() >= n_src):
        raise ValueError("index_select 下标越界：范围 [%d, %d]，该维长度 %d。修法：检查索引来源"
                         % (int(idx.min()), int(idx.max()), n_src))
    outer = int(np.prod(shape[:d])) if d else 1
    inner = int(np.prod(shape[d + 1:])) if d + 1 < len(shape) else 1
    out_rows = idx.size
    out_shape = shape[:d] + (out_rows,) + shape[d + 1:]
    need = bool(getattr(x, "requires_grad", False))

    if not _is_cuda(x):
        arr = _np_of(x).reshape(outer, n_src, inner)
        gathered = arr[:, idx, :].reshape(out_shape)

        def bw(g, grads):
            gg = np.asarray(g, np.float32).reshape(outer, out_rows, inner)
            dx = np.zeros((outer, n_src, inner), np.float32)
            np.add.at(dx, (slice(None), idx, slice(None)), gg)
            ddx = dx.reshape(shape)
            old = grads.get(id(x))
            grads[id(x)] = ddx if old is None else old + ddx

        return _out_tensor(gathered, [x], need, bw)

    rt = _cuda()
    id_buf = rt.h2d(idx.astype(np.int32), dtype=np.int32)
    src = x._gpu
    # 沿 dim 取值：先按 (outer, n_src, inner) 的行形态做 outer*inner 次行 gather 不划算，
    # 这里用「等价重排」——把 dim 移到最外再用行 gather：此处只支持 outer==1 的常见情形
    # （Embedding / 词表行取值 / 批次首维），其余情况先转置到主机再算并注明。
    if outer == 1:
        out_buf = rt.gather_rows(src, id_buf, n_src, inner, out_rows)

        def bw_c(g, grads):
            # CUDA 路径下 g 直接是 GpuBuf（不是 Tensor），别包成 Tensor
            dxbuf = rt.scatter_add_rows(g, id_buf, n_src, inner, out_rows)
            old = grads.get(id(x))
            if old is None:
                grads[id(x)] = dxbuf
            else:
                grads[id(x)] = rt.add(old, dxbuf)

        out = Tensor._from_gpu(out_buf, requires_grad=need, _parents=(x,))
        out._backward = bw_c
        return out

    # 兜底：outer>1 时走主机（正确但慢；文档已注明）
    arr = _np_of(x).reshape(outer, n_src, inner)
    gathered = arr[:, idx, :].reshape(out_shape)

    def bw_h(g, grads):
        gg = np.asarray(g, np.float32).reshape(outer, out_rows, inner)
        dx = np.zeros((outer, n_src, inner), np.float32)
        np.add.at(dx, (slice(None), idx, slice(None)), gg)
        ddx = dx.reshape(shape)
        old = grads.get(id(x))
        grads[id(x)] = ddx if old is None else old + ddx

    return _out_tensor(gathered, [x], need, bw_h)


def gather_flat(x, flat_index, n_src=None):
    """逐元素 gather：out[i] = x.reshape(-1)[flat_index[i]]（反向 atomicAdd 回原扁平位置）。"""
    x = _as_tensor(x)
    idx = np.asarray(flat_index, np.int64).reshape(-1)
    n = int(np.prod([int(s) for s in x.shape])) if len(x.shape) else 1
    if idx.size and (idx.min() < 0 or idx.max() >= n):
        raise ValueError("gather_flat 下标越界：范围 [%d, %d]，扁平长度 %d。修法：检查索引来源"
                         % (int(idx.min()), int(idx.max()), n))
    need = bool(getattr(x, "requires_grad", False))

    if not _is_cuda(x):
        flat = _np_of(x).reshape(-1)
        out = flat[idx]

        xshape = tuple(int(v) for v in x.shape)

        def bw(g, grads):
            gg = np.asarray(g, np.float32)
            dx = np.zeros(n, np.float32)
            np.add.at(dx, idx, gg)
            dx = dx.reshape(xshape)          # 必须还原成参数形状
            old = grads.get(id(x))
            grads[id(x)] = dx if old is None else old + dx

        return _out_tensor(out, [x], need, bw)

    rt = _cuda()
    id_buf = rt.h2d(idx.astype(np.int32), dtype=np.int32)
    out_buf = rt.gather_flat(x._gpu, id_buf, idx.size)

    xshape = tuple(int(v) for v in x.shape)

    def bw_c(g, grads):
        # CUDA 路径下 g 直接是 GpuBuf
        buf = rt.scatter_add_flat(g, id_buf, n, idx.size)
        dxbuf = Tensor._from_gpu(buf, requires_grad=False).reshape(xshape)._gpu
        old = grads.get(id(x))
        if old is None:
            grads[id(x)] = dxbuf
        else:
            grads[id(x)] = rt.add(old, dxbuf)

    out = Tensor._from_gpu(out_buf, requires_grad=need, _parents=(x,))
    out._backward = bw_c
    return out


def scatter_flat(src, flat_index, n_out):
    """`gather_flat` 的转置：out = zeros(n_out); out[idx] += src（重复下标累加）。

    反向就是 `gather_flat(g, idx)` —— 这是把「逐 token 取到的值放回 [T] 位置」的关键，
    它让 `token_logprobs` 不必再造一份 [T, V] 的 one-hot。
    """
    x = _as_tensor(src)
    idx = np.asarray(flat_index, np.int64).reshape(-1)
    n_out = int(n_out)
    n = int(np.prod([int(s) for s in x.shape])) if len(x.shape) else 1
    if idx.size != n:
        raise ValueError("scatter_flat 的索引数 %d 与源元素数 %d 不一致。修法：两者必须一一对应"
                         % (idx.size, n))
    if idx.size and (idx.min() < 0 or idx.max() >= n_out):
        raise ValueError("scatter_flat 下标越界：范围 [%d, %d]，输出长度 %d。修法：检查索引来源"
                         % (int(idx.min()), int(idx.max()), n_out))
    need = bool(getattr(x, "requires_grad", False))
    out_shape = (n_out,)

    if not _is_cuda(x):
        def bw(g, grads):
            gg = np.asarray(g, np.float32).reshape(-1)[idx]
            old = grads.get(id(x))
            grads[id(x)] = gg if old is None else old + gg

        arr = np.zeros(n_out, np.float32)
        np.add.at(arr, idx, _np_of(x).reshape(-1))
        return _out_tensor(arr, [x], need, bw)

    rt = _cuda()
    id_buf = rt.h2d(idx.astype(np.int32), dtype=np.int32)
    buf = rt.scatter_add_flat(x._gpu, id_buf, n_out, idx.size)

    def bw_c(g, grads):
        picked = rt.gather_flat(g, id_buf, idx.size)
        old = grads.get(id(x))
        if old is None:
            grads[id(x)] = picked
        else:
            grads[id(x)] = rt.add(old, picked)

    out = Tensor._from_gpu(buf, requires_grad=need, _parents=(x,))
    out._backward = bw_c
    return out


# ---------------------------------------------------------------------------
# PyTorch-aligned core shape/index ops (R83, numpy reference first)
# ---------------------------------------------------------------------------
def _norm_dim(dim, ndim, name="dim"):
    d = int(dim)
    if not (-ndim <= d < ndim):
        raise IndexError("%s=%d 越界（ndim=%d）" % (name, d, ndim))
    return d + ndim if d < 0 else d


def _as_np(t):
    if isinstance(t, Tensor):
        if _is_cuda(t):
            raise NotImplementedError("该索引算子暂不支持 CUDA 张量（host 参考实现）")
        return np.asarray(t.to_numpy() if hasattr(t, "to_numpy") else t.data)
    return np.asarray(t)


def _require_not_cuda(*ts):
    for t in ts:
        if isinstance(t, Tensor) and _is_cuda(t):
            raise NotImplementedError("该索引算子暂不支持 CUDA 张量（host 参考实现）")


def _int64_dtype():
    from . import int64
    return int64


def _argsort_index(a, d, descending, stable):
    """内部：给定 numpy 数组返回 int64 索引 Tensor（NaN 排序键视为 +inf/最后）。"""
    if np.issubdtype(a.dtype, np.floating):
        key = np.where(np.isnan(a), np.inf, -a if descending else a)
        order = np.argsort(key, axis=d, kind="stable")
    else:
        order = np.argsort(-a if descending else a, axis=d,
                           kind="stable" if stable or descending else "quicksort")
    return Tensor(np.ascontiguousarray(order.astype(np.int64)), dtype=_int64_dtype())


def argsort(input, dim=-1, descending=False, stable=False):
    """torch.argsort 语义（返回 int64 索引张量；不可微，沿 dim 排序；NaN 排在最后）。"""
    a = _as_np(input)
    d = _norm_dim(dim, a.ndim, "dim")
    return _argsort_index(a, d, descending, stable)


def sort(input, dim=-1, descending=False, stable=False):
    """torch.sort 语义：返回 (values Tensor, indices int64 Tensor)；values 可微。"""
    t = _as_tensor(input)
    a = _as_np(t)
    d = _norm_dim(dim, a.ndim, "dim")
    idx = _argsort_index(a, d, descending, stable)
    order = idx.data
    vals = np.take_along_axis(a, order, axis=d)
    need = bool(getattr(t, "requires_grad", False)) and np.issubdtype(a.dtype, np.floating)
    out = Tensor(np.ascontiguousarray(vals.astype(np.float32)), requires_grad=need,
                 _parents=(t,))

    def bw(g, grads):
        gg = np.asarray(g, np.float32)
        dx = np.zeros(a.shape, np.float32)
        np.put_along_axis(dx, order, gg, axis=d)
        old = grads.get(id(t))
        grads[id(t)] = dx if old is None else old + dx

    out._backward = bw
    return out, idx


def gather(input, dim, index):
    """torch.gather 语义：out 与 index 同形；非 dim 维需与 input 一致；dim 维可不同。"""
    t = _as_tensor(input)
    _require_not_cuda(t)
    a = _as_np(t)
    idx = np.asarray(_as_np(index), np.int64)
    d = _norm_dim(dim, a.ndim, "dim")
    if idx.ndim != a.ndim:
        raise ValueError("gather: index ndim %d 必须等于 input ndim %d" % (idx.ndim, a.ndim))
    for ax in range(a.ndim):
        if ax != d and idx.shape[ax] > a.shape[ax]:
            raise ValueError("gather: index 形状 %s 在非 dim 轴 %d 超过 input %s"
                             % (idx.shape, ax, a.shape))
    n = a.shape[d]
    if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= n):
        raise IndexError("gather index 越界 [0,%d)" % n)
    # 非 dim 维度允许 index 小于 input：按 index 形状截取 input 的对应前缀
    src = a
    if idx.shape != a.shape:
        sl = []
        for ax, sz in enumerate(idx.shape):
            sl.append(slice(None) if ax == d else slice(0, sz))
        src = a[tuple(sl)]
    out = np.take_along_axis(src, idx, axis=d)
    need = bool(getattr(t, "requires_grad", False)) and np.issubdtype(a.dtype, np.floating)
    ot = Tensor(np.ascontiguousarray(out.astype(np.float32)), requires_grad=need,
                _parents=(t,))

    def bw(g, grads):
        gg = np.asarray(g, np.float32)
        dx = np.zeros(a.shape, np.float32)
        outer = int(np.prod(idx.shape[:d])) if d else 1
        inner = int(np.prod(idx.shape[d + 1:])) if d + 1 < idx.ndim else 1
        lead_sizes = idx.shape[:d]
        # 需要把 dx 映射回 a 的 (outer, n, inner)，但非 dim 维可能被截断：
        # 用 same-shape 路径（idx 与 a 同形）最常见；否则用循环按索引写回。
        if idx.shape == a.shape:
            g2 = gg.reshape(outer, idx.shape[d], inner)
            i2 = idx.reshape(outer, idx.shape[d], inner)
            dx2 = dx.reshape(outer, n, inner)
            for o in range(outer):
                for k in range(inner):
                    np.add.at(dx2[o, :, k], i2[o, :, k], g2[o, :, k])
        else:
            dx2 = np.zeros(a.shape, np.float32)
            flat_idx = np.indices(idx.shape).reshape(idx.ndim, -1)   # 每个输出元素的坐标
            for col in range(flat_idx.shape[1]):
                coords = tuple(int(flat_idx[ax, col]) for ax in range(idx.ndim))
                src_coords = coords[:d] + (int(idx[coords]),) + coords[d + 1:]
                dx2[src_coords] += gg[coords]
            dx = dx2
        old = grads.get(id(t))
        grads[id(t)] = dx if old is None else old + dx

    ot._backward = bw
    return ot


def masked_select(input, mask):
    """torch.masked_select 语义：返回 1 维张量（mask 与 input 广播后 True 位置的元素）；可微。"""
    t = _as_tensor(input)
    a = _as_np(t)
    m = _as_np(mask)
    if m.dtype != np.bool_:
        m = m.astype(bool)
    mm = np.broadcast_to(m, a.shape)
    need = bool(getattr(t, "requires_grad", False)) and np.issubdtype(a.dtype, np.floating)
    out = Tensor(np.ascontiguousarray(a[mm].astype(np.float32)), requires_grad=need,
                 _parents=(t,))

    def bw(g, grads):
        gg = np.asarray(g, np.float32).reshape(-1)
        dx = np.zeros(a.shape, np.float32)
        dx[mm] = gg
        old = grads.get(id(t))
        grads[id(t)] = dx if old is None else old + dx

    out._backward = bw
    return out


def narrow(input, dim, start, length):
    t = _as_tensor(input)
    d = _norm_dim(dim, t.ndim, "dim")
    start = int(start); length = int(length)
    n = int(t.shape[d])
    if length < 0:
        raise ValueError("narrow: length 必须 >= 0")
    if start < 0 or start + length > n:
        raise IndexError("narrow: start=%d length=%d 超出维度 %d" % (start, length, n))
    sl = [slice(None)] * int(t.ndim)
    sl[d] = slice(start, start + length)
    return t[tuple(sl)]


def split(input, split_size_or_sections, dim=0):
    """torch.split 语义：int → 每块大小 split_size（最后可更小）；list → 指定每块大小。"""
    t = _as_tensor(input)
    d = _norm_dim(dim, t.ndim, "dim")
    n = int(t.shape[d])
    outs = []
    if isinstance(split_size_or_sections, (list, tuple)):
        sizes = [int(s) for s in split_size_or_sections]
        if any(s < 0 for s in sizes) or sum(sizes) != n:
            raise ValueError("split sections 之和 %d 必须等于 dim 长度 %d" % (sum(sizes), n))
    else:
        ss = int(split_size_or_sections)
        if ss < 0:
            raise ValueError("split_size 必须 > 0")
        if ss == 0:
            raise ValueError("split_size 不能为 0")
        if n == 0:
            sizes = [0] if ss > 0 else []
        else:
            sizes = []
            rem = n
            while rem > 0:
                sizes.append(min(ss, rem))
                rem -= ss
    start = 0
    for s in sizes:
        outs.append(narrow(t, d, start, s))
        start += s
    return tuple(outs)


def chunk(input, chunks, dim=0):
    """torch.chunk 语义：尽可能均分（最后一块可更小）；返回 tuple。"""
    t = _as_tensor(input)
    d = _norm_dim(dim, t.ndim, "dim")
    n = int(t.shape[d])
    chunks = int(chunks)
    if chunks <= 0:
        raise ValueError("chunk 数必须 > 0")
    if n == 0:
        return tuple(narrow(t, d, 0, 0) for _ in range(chunks))
    size = (n + chunks - 1) // chunks
    outs = []
    start = 0
    for _ in range(chunks):
        if start >= n:
            break
        outs.append(narrow(t, d, start, min(size, n - start)))
        start += size
    return tuple(outs)


def cumsum(input, dim):
    """torch.cumsum 语义（沿 dim 前缀和）；可微：反向为逆序 cumsum。"""
    t = _as_tensor(input)
    a = _as_np(t)
    d = _norm_dim(dim, a.ndim, "dim")
    data = np.cumsum(a, axis=d, dtype=np.float64).astype(np.float32) if np.issubdtype(a.dtype, np.floating) \
        else np.cumsum(a, axis=d)
    need = bool(getattr(t, "requires_grad", False)) and np.issubdtype(a.dtype, np.floating)
    out = Tensor(np.ascontiguousarray(data), requires_grad=need, _parents=(t,))

    def bw(g, grads):
        gg = np.asarray(g, np.float32)
        rev = np.flip(gg, axis=d)
        dx = np.flip(np.cumsum(rev, axis=d, dtype=np.float64).astype(np.float32), axis=d)
        old = grads.get(id(t))
        grads[id(t)] = dx if old is None else old + dx

    out._backward = bw
    return out


def argmax(input, dim=None, keepdim=False):
    """torch.argmax 语义（返回 int64；dim=None 时按扁平化后最大值的索引）。"""
    a = _as_np(input)
    if dim is None:
        flat = a.reshape(-1)
        r = np.asarray(int(np.argmax(flat)) if flat.size else 0, np.int64)
        return Tensor(np.asarray(int(r), np.int64), dtype=_int64_dtype())
    d = _norm_dim(dim, a.ndim, "dim")
    r = np.argmax(a, axis=d)
    if keepdim:
        r = np.expand_dims(r, axis=d)
    return Tensor(np.ascontiguousarray(r.astype(np.int64)), dtype=_int64_dtype())


def flip(input, dims):
    """torch.flip 语义：沿给定 dims 反转；可微（梯度同样 flip）。"""
    t = _as_tensor(input)
    a = _as_np(t)
    if isinstance(dims, int):
        dims = [dims]
    ds = sorted(set(_norm_dim(d, a.ndim, "dims") for d in dims))
    need = bool(getattr(t, "requires_grad", False)) and np.issubdtype(a.dtype, np.floating)
    out = Tensor(np.ascontiguousarray(np.flip(a, axis=tuple(ds))), requires_grad=need,
                 _parents=(t,))

    def bw(g, grads):
        dx = np.ascontiguousarray(np.flip(np.asarray(g, np.float32), axis=tuple(ds)))
        old = grads.get(id(t))
        grads[id(t)] = dx if old is None else old + dx

    out._backward = bw
    return out


def logsumexp(input, dim=None, keepdim=False):
    """torch.logsumexp 语义（沿 dim；dim=None 归约全部；数值稳定 max-shift）。可微。"""
    t = _as_tensor(input)
    _require_not_cuda(t)
    a = _np_of(t)
    if dim is None:
        axes = tuple(range(a.ndim))
    else:
        axes = (_norm_dim(dim, a.ndim, "dim"),)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mx = np.max(a, axis=axes, keepdims=True)
    # 全 -inf 时：logsumexp 应返回 -inf，并避免 (-inf) - (-inf)=nan
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        shifted = np.where(np.isfinite(mx), a - mx, a)
        s = np.sum(np.exp(shifted), axis=axes, keepdims=True)
        res = mx + np.log(s)
    if not keepdim:
        res = np.squeeze(res, axis=axes)
    need = bool(getattr(t, "requires_grad", False)) and np.issubdtype(a.dtype, np.floating)
    out = Tensor(np.ascontiguousarray(np.asarray(res, np.float32)), requires_grad=need, _parents=(t,))
    # Softmax weights for backward: exp(a - lse); all -inf rows → 0 (grad 0).
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        soft = np.exp(np.asarray(a, np.float32) - np.where(np.isfinite(mx), mx, 0.0))
        soft = np.where(np.isfinite(mx), soft / np.sum(soft, axis=axes, keepdims=True), 0.0)

    def bw(g, grads):
        gg = np.asarray(g, np.float32)
        if not keepdim and gg.ndim == a.ndim - len(axes):
            for ax in sorted(axes):
                gg = np.expand_dims(gg, ax)
        elif not keepdim:
            for ax in axes:
                gg = np.expand_dims(gg, ax) if gg.ndim < a.ndim else gg
        # For axes with zero/valid softmax, expand g to input shape and multiply
        gg = np.asarray(gg, np.float32)
        if gg.ndim != a.ndim:
            gg = np.reshape(gg, np.expand_dims(np.asarray(gg).shape, tuple(axes)) if False else gg.shape)
            for ax in sorted(axes):
                gg = np.expand_dims(gg, ax)
        dx = np.asarray(soft, np.float32) * gg
        old = grads.get(id(t))
        grads[id(t)] = dx if old is None else old + dx

    out._backward = bw
    return out


def softmax(input, dim=-1, dtype=None):
    """torch.softmax 语义（沿 dim 的归一化指数；可微）。"""
    t = _as_tensor(input)
    _require_not_cuda(t)
    a = _np_of(t)
    d = _norm_dim(dim, a.ndim, "dim")
    mx = np.max(a, axis=d, keepdims=True)
    if not np.isfinite(np.asarray(mx, np.float32)).any():
        # all -inf (or all nan) → softmax undefined; let numpy produce nan like torch
        pass
    e = np.exp(a - mx)
    s = e / np.sum(e, axis=d, keepdims=True)
    need = bool(getattr(t, "requires_grad", False)) and np.issubdtype(a.dtype, np.floating)
    out = Tensor(np.ascontiguousarray(np.asarray(s, np.float32)), requires_grad=need, _parents=(t,))

    def bw(g, grads):
        gg = np.asarray(g, np.float32)
        dot = np.sum(gg * s, axis=d, keepdims=True)
        dx = s * (gg - dot)
        old = grads.get(id(t))
        grads[id(t)] = dx if old is None else old + dx

    out._backward = bw
    return out


def log_softmax(input, dim=-1, dtype=None):
    """torch.log_softmax 语义（沿 dim；可微）。"""
    t = _as_tensor(input)
    _require_not_cuda(t)
    a = _np_of(t)
    d = _norm_dim(dim, a.ndim, "dim")
    # 数值稳定：a - max - log(sum(exp(a - max)))
    mx = np.max(a, axis=d, keepdims=True)
    shifted = a - mx
    lse = np.log(np.sum(np.exp(shifted), axis=d, keepdims=True))
    ls = shifted - lse
    need = bool(getattr(t, "requires_grad", False)) and np.issubdtype(a.dtype, np.floating)
    out = Tensor(np.ascontiguousarray(np.asarray(ls, np.float32)), requires_grad=need, _parents=(t,))
    soft = np.exp(ls)

    def bw(g, grads):
        gg = np.asarray(g, np.float32)
        # d log_softmax: g - soft * sum(g, dim)
        dx = gg - soft * np.sum(gg, axis=d, keepdims=True)
        old = grads.get(id(t))
        grads[id(t)] = dx if old is None else old + dx

    out._backward = bw
    return out


def argmin(input, dim=None, keepdim=False):
    """torch.argmin 语义（int64；dim=None 时按扁平化第一个最小值索引）。"""
    a = _as_np(input)
    if dim is None:
        flat = a.reshape(-1)
        r = int(np.argmin(flat)) if flat.size else 0
        return Tensor(np.asarray(r, np.int64), dtype=_int64_dtype())
    d = _norm_dim(dim, a.ndim, "dim")
    r = np.argmin(a, axis=d)
    if keepdim:
        r = np.expand_dims(r, axis=d)
    return Tensor(np.ascontiguousarray(r.astype(np.int64)), dtype=_int64_dtype())
