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
           "logsumexp", "softmax", "log_softmax", "argmin",
           "nonzero", "unique", "scatter_add", "scatter", "index_put",
           "prod", "amax", "amin",
           "cumprod", "triu", "tril", "diagonal", "roll",
           "linspace", "logspace", "eye"]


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
    if isinstance(index, Tensor):
        index = index.to_numpy()                 # R155: 允许 Tensor 索引（CPU 或 CUDA）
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

    if _is_cuda(x):
        # R155: CUDA outer>1 —— host numpy 值 + CUDA Tensor；梯度 h2d 回去（此前 _out_tensor 返 CPU = device drop）
        from . import _acc
        out_buf = rt.h2d(np.ascontiguousarray(gathered.astype(np.float32)))
        out = Tensor._from_gpu(out_buf, requires_grad=need, _parents=(x,))
        if need:
            def bw_hc(g, grads):
                gg = np.asarray(g.to_numpy(), np.float32).reshape(outer, out_rows, inner)
                dx = np.zeros((outer, n_src, inner), np.float32)
                np.add.at(dx, (slice(None), idx, slice(None)), gg)
                _acc(grads, x, rt.h2d(np.ascontiguousarray(dx.reshape(shape).astype(np.float32))))
            out._backward = bw_hc
        return out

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


def _cuda_int64_result(cpu_t):
    """R152: CPU int64 Tensor → CUDA int64 Tensor（h2d fp32 传输，同 R147 argwhere / R149 matrix_rank）。"""
    from . import _cuda as _cuda_fn, _wrap_dtype
    rt = _cuda_fn()
    arr = np.asarray(cpu_t.to_numpy(), np.float32)
    return Tensor._from_gpu(rt.h2d(np.ascontiguousarray(arr)), dtype=_wrap_dtype(np.dtype("int64")))


def _cuda_result_tensor(cpu_t):
    """R152: CPU 结果 Tensor → CUDA：float → .cuda()；int64/bool → _from_gpu 保 dtype。"""
    arr = np.asarray(cpu_t.to_numpy())
    if arr.dtype == np.bool_ or np.issubdtype(arr.dtype, np.integer):
        from . import _cuda as _cuda_fn, _wrap_dtype
        rt = _cuda_fn()
        dt = np.dtype("bool") if arr.dtype == np.bool_ else np.dtype("int64")
        return Tensor._from_gpu(rt.h2d(np.ascontiguousarray(arr.astype(np.float32))),
                                dtype=_wrap_dtype(dt))
    return Tensor(np.ascontiguousarray(arr.astype(np.float32))).cuda()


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
    if isinstance(input, Tensor) and _is_cuda(input):
        a = np.asarray(input.to_numpy())                       # R153 host fallback
        d = _norm_dim(dim, a.ndim, "dim")
        return _cuda_int64_result(_argsort_index(a, d, descending, stable))
    a = _as_np(input)
    d = _norm_dim(dim, a.ndim, "dim")
    return _argsort_index(a, d, descending, stable)


def _sort_cuda(t, dim, descending, stable):
    """R153: CUDA sort —— numpy 排序 + CUDA values/indices；values 梯度按 order scatter 回。"""
    from . import _cuda as _cuda_fn, _acc
    rt = _cuda_fn()
    a = np.asarray(t.to_numpy())
    d = _norm_dim(dim, a.ndim, "dim")
    idx_cpu = _argsort_index(a, d, descending, stable)
    order = np.asarray(idx_cpu.to_numpy(), np.int64)
    vals = np.take_along_axis(a, order, axis=d)
    need = bool(getattr(t, "requires_grad", False)) and np.issubdtype(a.dtype, np.floating)
    out = Tensor._from_gpu(rt.h2d(np.ascontiguousarray(vals.astype(np.float32))),
                           requires_grad=need, _parents=(t,))
    if need:
        def bw(g, grads):
            gg = np.asarray(g.to_numpy(), np.float32)
            dx = np.zeros(a.shape, np.float32)
            np.put_along_axis(dx, order, gg, axis=d)
            _acc(grads, t, rt.h2d(np.ascontiguousarray(dx)))
        out._backward = bw
    return out, _cuda_int64_result(idx_cpu)


def sort(input, dim=-1, descending=False, stable=False):
    """torch.sort 语义：返回 (values Tensor, indices int64 Tensor)；values 可微。"""
    t = _as_tensor(input)
    if _is_cuda(t):
        return _sort_cuda(t, dim, descending, stable)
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


def _gather_cuda(t, dim, index):
    """R155: CUDA gather host-fallback（numpy take_along_axis；grad scatter 回；index 可 CPU/CUDA Tensor 或 ndarray）。"""
    from . import _cuda as _cuda_fn, _acc
    rt = _cuda_fn()
    a = np.asarray(t.to_numpy(), np.float32)
    idx = np.asarray(index.to_numpy() if isinstance(index, Tensor) else index, np.int64)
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
    src = a
    if idx.shape != a.shape:
        sl = []
        for ax, sz in enumerate(idx.shape):
            sl.append(slice(None) if ax == d else slice(0, sz))
        src = a[tuple(sl)]
    out = np.take_along_axis(src, idx, axis=d)
    need = bool(getattr(t, "requires_grad", False)) and np.issubdtype(a.dtype, np.floating)
    ot = Tensor._from_gpu(rt.h2d(np.ascontiguousarray(out.astype(np.float32))),
                          requires_grad=need, _parents=(t,))
    if need:
        def bw(g, grads):
            gg = np.asarray(g.to_numpy(), np.float32)
            dx = np.zeros(a.shape, np.float32)
            outer = int(np.prod(idx.shape[:d])) if d else 1
            inner = int(np.prod(idx.shape[d + 1:])) if d + 1 < idx.ndim else 1
            if idx.shape == a.shape:
                g2 = gg.reshape(outer, idx.shape[d], inner)
                i2 = idx.reshape(outer, idx.shape[d], inner)
                dx2 = dx.reshape(outer, n, inner)
                for o in range(outer):
                    for k in range(inner):
                        np.add.at(dx2[o, :, k], i2[o, :, k], g2[o, :, k])
            else:
                dx2 = np.zeros(a.shape, np.float32)
                flat_idx = np.indices(idx.shape).reshape(idx.ndim, -1)
                for col in range(flat_idx.shape[1]):
                    coords = tuple(int(flat_idx[ax, col]) for ax in range(idx.ndim))
                    src_coords = coords[:d] + (int(idx[coords]),) + coords[d + 1:]
                    dx2[src_coords] += gg[coords]
                dx = dx2
            _acc(grads, t, rt.h2d(np.ascontiguousarray(dx.astype(np.float32))))
        ot._backward = bw
    return ot


def gather(input, dim, index):
    """torch.gather 语义：out 与 index 同形；非 dim 维需与 input 一致；dim 维可不同。"""
    t = _as_tensor(input)
    if _is_cuda(t):
        return _gather_cuda(t, dim, index)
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


def _masked_select_cuda(t, mask):
    """R155: CUDA masked_select host-fallback（numpy 广播 mask 取值；grad 放回 True 位置）。"""
    from . import _cuda as _cuda_fn, _acc
    rt = _cuda_fn()
    a = np.asarray(t.to_numpy(), np.float32)
    m = np.asarray(mask.to_numpy() if isinstance(mask, Tensor) else mask)
    if m.dtype != np.bool_:
        m = m.astype(bool)
    mm = np.broadcast_to(m, a.shape)
    need = bool(getattr(t, "requires_grad", False)) and np.issubdtype(a.dtype, np.floating)
    out = Tensor._from_gpu(rt.h2d(np.ascontiguousarray(a[mm].astype(np.float32))),
                           requires_grad=need, _parents=(t,))
    if need:
        def bw(g, grads):
            gg = np.asarray(g.to_numpy(), np.float32).reshape(-1)
            dx = np.zeros(a.shape, np.float32)
            dx[mm] = gg
            _acc(grads, t, rt.h2d(np.ascontiguousarray(dx)))
        out._backward = bw
    return out


def masked_select(input, mask):
    """torch.masked_select 语义：返回 1 维张量（mask 与 input 广播后 True 位置的元素）；可微。"""
    t = _as_tensor(input)
    if _is_cuda(t):
        return _masked_select_cuda(t, mask)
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
    """torch.cumsum 语义（沿 dim 前缀和）；可微：反向为逆序 cumsum。

    CUDA：用切片 + cat 组合「前缀和」（x[..., :i+1].sum(dim, keepdim) → cat），全程走 CUDA 原语。
    """
    t = _as_tensor(input)
    if _is_cuda(t):
        shape = tuple(int(s) for s in t.shape)
        nd = len(shape)
        if nd == 0:
            raise IndexError("cumsum: 0-d 输入没有可用的 dim" + "。修法：传入至少 1 维张量")
        d = _norm_dim(dim, nd, "dim")
        n = shape[d]
        if n == 0:
            return t
        parts = []
        for i in range(n):
            idx = [slice(None)] * nd
            idx[d] = slice(0, i + 1)
            parts.append(t[tuple(idx)].sum(axis=d, keepdims=True))
        import tgai_go.train as T
        return T.cat(parts, dim=d)
    _require_not_cuda(t)
    a = _np_of(t)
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
    """torch.flip 语义：沿给定 dims 反转；可微（梯度同样 flip）。CUDA 走负步长切片。"""
    t = _as_tensor(input)
    if isinstance(dims, int):
        dims = [dims]
    if _is_cuda(t):
        # R112: CUDA getitem 支持负步长切片且反向可微（梯度即同 dims 再 flip 一次）
        nd = len(tuple(t.shape))
        ds = sorted(set(_norm_dim(d, nd, "dims") for d in dims))
        idx = [slice(None)] * nd
        for d in ds:
            idx[d] = slice(None, None, -1)
        return t[tuple(idx)]
    a = _as_np(t)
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
    """torch.logsumexp 语义（沿 dim；dim=None 归约全部；数值稳定 max-shift）。可微。

    CUDA（R113）：组合实现 mx = x.max(axis=d, keepdim=True)（或 dim=None 的 global max），
    shifted = x - mx，lse = log(exp(shifted).sum(axis=d, keepdim)) + mx。
    """
    t = _as_tensor(input)
    if _is_cuda(t):
        import tgai_go.train as T
        shape = tuple(int(s) for s in t.shape)
        nd = len(shape)
        if dim is None:
            # 全局归约 = 展平成 (1, n) 沿末轴的归约（与已验证的 per-axis 路径同一套 max/exp/sum）
            n = int(np.prod(shape)) if nd else 1
            r = t.reshape((1, n))
            mx = r.max(axis=1, keepdims=True)
            lse = mx + (r - mx).exp().sum(axis=1, keepdims=True).log()
            if keepdim:
                return lse.reshape((1,) * nd)
            return lse.reshape(())
        d = _norm_dim(dim, nd, "dim")
        mx = t.max(axis=d, keepdims=True)
        shifted = t - mx
        s = shifted.exp().sum(axis=d, keepdims=True)
        lse = mx + s.log()
        if not keepdim:
            # drop the reduced axis: use squeeze helper via T.squeeze (CUDA-capable since R109)
            return T.squeeze(lse, d)
        return lse
    _require_not_cuda(t)
    a = _np_of(t)
    if dim is None:
        axes = tuple(range(a.ndim))
    else:
        axes = (_norm_dim(dim, a.ndim, "dim"),)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mx = np.max(a, axis=axes, keepdims=True)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        shifted = np.where(np.isfinite(mx), a - mx, a)
        s = np.sum(np.exp(shifted), axis=axes, keepdims=True)
        res = mx + np.log(s)
    if not keepdim:
        res = np.squeeze(res, axis=axes)
    need = bool(getattr(t, "requires_grad", False)) and np.issubdtype(a.dtype, np.floating)
    out = Tensor(np.ascontiguousarray(np.asarray(res, np.float32)), requires_grad=need, _parents=(t,))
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
def _cuda_softmax_core(t, d):
    """CUDA softmax 组合：mx = x.max(axis=d, keepdims) → e = exp(x - mx) → e / sum(e)。"""
    mx = t.max(axis=d, keepdims=True)
    shifted = t - mx
    e = shifted.exp()
    s = e.sum(axis=d, keepdims=True)
    return e / s, s


def softmax(input, dim=-1, dtype=None):
    """torch.softmax 语义（沿 dim 的归一化指数；可微）。CUDA 用组合实现（max-shift + exp + sum）。"""
    t = _as_tensor(input)
    if _is_cuda(t):
        nd = len(tuple(t.shape))
        if nd == 0:
            raise IndexError("softmax: 0-d 输入没有可用的 dim" + "。修法：传入至少 1 维张量")
        d = _norm_dim(dim, nd, "dim")
        return _cuda_softmax_core(t, d)[0]
    _require_not_cuda(t)
    a = _np_of(t)
    d = _norm_dim(dim, a.ndim, "dim")
    mx = np.max(a, axis=d, keepdims=True)
    if not np.isfinite(np.asarray(mx, np.float32)).any():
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
    """torch.log_softmax 语义（沿 dim；可微）。CUDA 组合：x - max - log(sum(exp(x - max)))。"""
    t = _as_tensor(input)
    if _is_cuda(t):
        nd = len(tuple(t.shape))
        if nd == 0:
            raise IndexError("log_softmax: 0-d 输入没有可用的 dim" + "。修法：传入至少 1 维张量")
        d = _norm_dim(dim, nd, "dim")
        sm = _cuda_softmax_core(t, d)[0]
        return sm.log()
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


def nonzero(input, as_tuple=False):
    """torch.nonzero 语义：[N, ndim] int64 或 as_tuple=True 时每维一个 1D int64 tensor。"""
    if isinstance(input, Tensor) and _is_cuda(input):
        r = nonzero(Tensor(np.ascontiguousarray(input.to_numpy())), as_tuple=as_tuple)  # R152 host fallback
        if as_tuple:
            return tuple(_cuda_int64_result(x) for x in r)
        return _cuda_int64_result(r)
    a = _as_np(input)
    nz = np.nonzero(a != 0)
    if as_tuple:
        return tuple(Tensor(np.ascontiguousarray(nz[d].astype(np.int64)), dtype=_int64_dtype())
                     for d in range(a.ndim))
    out = np.stack([nz[d] for d in range(a.ndim)], axis=1).astype(np.int64) if a.ndim else np.zeros((0, 0), np.int64)
    return Tensor(np.ascontiguousarray(out), dtype=_int64_dtype())


def unique(input, sorted=True, return_inverse=False, return_counts=False, dim=None):
    """torch.unique 语义（1-D 或按 dim；sorted=True 升序；返回唯一值/可选的 inverse/counts）。"""
    if isinstance(input, Tensor) and _is_cuda(input):
        r = unique(Tensor(np.ascontiguousarray(input.to_numpy())), sorted=sorted,   # R152 host fallback
                   return_inverse=return_inverse, return_counts=return_counts, dim=dim)
        if isinstance(r, tuple):
            return tuple(_cuda_result_tensor(x) for x in r)
        return _cuda_result_tensor(r)
    a = _as_np(input)
    if dim is None:
        flat = a.reshape(-1)
        vals = np.unique(flat)
        if not sorted:
            # torch sorted=False 未定义顺序；这里返回首次出现顺序
            seen = []
            for v in flat:
                if not any(v == s for s in seen):
                    seen.append(v)
            vals = np.asarray(seen, dtype=a.dtype)
        inv = np.searchsorted(vals, flat).astype(np.int64) if sorted else None
        if not sorted:
            inv = np.array([int(np.where(vals == v)[0][0]) for v in flat], np.int64)
        counts = None
        if return_counts:
            if sorted:
                counts = np.bincount(inv, minlength=len(vals)).astype(np.int64)
            else:
                counts = np.array([int(np.sum(flat == v)) for v in vals], np.int64)
        res = [Tensor(np.ascontiguousarray(vals.astype(np.float32) if np.issubdtype(vals.dtype, np.floating) else vals))]
        # keep original dtype for integer/float in ORV
        if return_inverse:
            res.append(Tensor(np.ascontiguousarray(inv), dtype=_int64_dtype()))
        if return_counts:
            res.append(Tensor(np.ascontiguousarray(counts), dtype=_int64_dtype()))
        return tuple(res) if (return_inverse or return_counts) else res[0]
    # R165: dim 指定 —— 沿 dim 取唯一 slice（把 dim 挪到最前，其余维 flatten 成行 → 唯一行）
    d = _norm_dim(dim, a.ndim, "dim")
    n = int(a.shape[d])
    am = np.moveaxis(a, d, 0)
    rows = np.ascontiguousarray(am.reshape(n, -1))
    if sorted:
        uniq_rows, inv, cnt = np.unique(rows, axis=0, return_inverse=True, return_counts=True)
        inv = np.asarray(inv).reshape(-1)
    else:
        seen = {}
        uniq_list = []
        inv = np.empty(n, np.int64)
        for i in range(n):
            key = rows[i].tobytes()
            if key not in seen:
                seen[key] = len(uniq_list)
                uniq_list.append(rows[i])
            inv[i] = seen[key]
        uniq_rows = np.stack(uniq_list) if uniq_list else rows[:0]
        cnt = np.bincount(inv, minlength=len(uniq_rows)).astype(np.int64) if n else np.zeros(0, np.int64)
    u = int(uniq_rows.shape[0])
    vals = np.moveaxis(uniq_rows.reshape((u,) + am.shape[1:]), 0, d)
    vals = np.ascontiguousarray(vals.astype(np.float32) if np.issubdtype(vals.dtype, np.floating) else vals)
    res = [Tensor(vals)]
    if return_inverse:
        res.append(Tensor(np.ascontiguousarray(inv), dtype=_int64_dtype()))
    if return_counts:
        res.append(Tensor(np.ascontiguousarray(cnt), dtype=_int64_dtype()))
    return tuple(res) if (return_inverse or return_counts) else res[0]


def _scatter_add_cuda(t, dim, index, src):
    """R156: CUDA scatter_add host-fallback（numpy 累加；grad: g→input，gather→src）。"""
    from . import _cuda as _cuda_fn, _acc
    rt = _cuda_fn()
    a = np.asarray(t.to_numpy(), np.float32).copy()
    s = _as_tensor(src)
    sv = np.asarray(s.to_numpy(), np.float32).astype(np.float32)
    d = _norm_dim(dim, a.ndim, "dim")
    idx = np.asarray(index.to_numpy() if isinstance(index, Tensor) else index, np.int64)
    if idx.ndim != a.ndim or idx.shape != sv.shape:
        raise ValueError("scatter_add: index 形状 %s 与 src %s 需为同维同形" % (idx.shape, sv.shape))
    n = a.shape[d]
    if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= n):
        raise IndexError("scatter_add index 越界 [0,%d)" % n)
    out_np = a.copy()
    for ctr in np.ndindex(idx.shape):
        coords = list(ctr)
        coords[d] = int(idx[ctr])
        out_np[tuple(coords)] += sv[ctr]
    need = bool(getattr(t, "requires_grad", False)) or bool(getattr(s, "requires_grad", False))
    out = Tensor._from_gpu(rt.h2d(np.ascontiguousarray(out_np.astype(np.float32))),
                           requires_grad=need, _parents=(t, s))

    def bw(g, grads):
        gg = np.asarray(g.to_numpy(), np.float32)
        if getattr(t, "requires_grad", False):
            _acc(grads, t, rt.h2d(np.ascontiguousarray(gg)))
        if getattr(s, "requires_grad", False):
            gs = np.zeros_like(sv)
            for ctr in np.ndindex(idx.shape):
                coords = list(ctr); coords[d] = int(idx[ctr])
                gs[ctr] += gg[tuple(coords)]
            _acc(grads, s, rt.h2d(np.ascontiguousarray(gs)))

    out._backward = bw
    return out


def _scatter_cuda(t, dim, index, src, reduce):
    """R156: CUDA scatter host-fallback（reduce None / 'add' / 'multiply'；反向同 CPU 语义）。"""
    from . import _cuda as _cuda_fn, _acc
    rt = _cuda_fn()
    a = np.asarray(t.to_numpy(), np.float32).copy()
    s = _as_tensor(src)
    sv = np.asarray(s.to_numpy(), np.float32).astype(np.float32)
    d = _norm_dim(dim, a.ndim, "dim")
    idx = np.asarray(index.to_numpy() if isinstance(index, Tensor) else index, np.int64)
    if idx.ndim != a.ndim or idx.shape != sv.shape:
        raise ValueError("scatter: index 形状 %s 与 src %s 需同维同形" % (idx.shape, sv.shape))
    n = a.shape[d]
    if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= n):
        raise IndexError("scatter index 越界 [0,%d)" % n)
    out_np = a.copy()
    if reduce is None:
        for ctr in np.ndindex(idx.shape):
            coords = list(ctr); coords[d] = int(idx[ctr])
            out_np[tuple(coords)] = sv[ctr]
    elif reduce == "add":
        for ctr in np.ndindex(idx.shape):
            coords = list(ctr); coords[d] = int(idx[ctr])
            out_np[tuple(coords)] += sv[ctr]
    elif reduce in ("multiply", "mul"):
        for ctr in np.ndindex(idx.shape):
            coords = list(ctr); coords[d] = int(idx[ctr])
            out_np[tuple(coords)] *= sv[ctr]
    else:
        raise ValueError("scatter reduce 只支持 None/'add'/'multiply'")
    need = bool(getattr(t, "requires_grad", False)) or bool(getattr(s, "requires_grad", False))
    out = Tensor._from_gpu(rt.h2d(np.ascontiguousarray(out_np.astype(np.float32))),
                           requires_grad=need, _parents=(t, s))

    def bw(g, grads):
        gg = np.asarray(g.to_numpy(), np.float32)
        if reduce in ("add",):
            if getattr(t, "requires_grad", False):
                _acc(grads, t, rt.h2d(np.ascontiguousarray(gg)))
            if getattr(s, "requires_grad", False):
                gs = np.zeros_like(sv)
                for ctr in np.ndindex(idx.shape):
                    coords = list(ctr); coords[d] = int(idx[ctr])
                    gs[ctr] += gg[tuple(coords)]
                _acc(grads, s, rt.h2d(np.ascontiguousarray(gs)))
        elif reduce is None:
            if getattr(s, "requires_grad", False):
                gs = np.zeros_like(sv)
                for ctr in np.ndindex(idx.shape):
                    coords = list(ctr); coords[d] = int(idx[ctr])
                    gs[ctr] = gg[tuple(coords)]
                _acc(grads, s, rt.h2d(np.ascontiguousarray(gs)))
            if getattr(t, "requires_grad", False):
                dt = gg.copy()
                for ctr in np.ndindex(idx.shape):
                    coords = list(ctr); coords[d] = int(idx[ctr])
                    dt[tuple(coords)] = 0.0
                _acc(grads, t, rt.h2d(np.ascontiguousarray(dt)))

    out._backward = bw
    return out


def _index_put_cuda(t, indices, values, accumulate):
    """R156: CUDA index_put host-fallback（numpy 索引写/累加；反向同 CPU：只给 input 传 gg）。"""
    from . import _cuda as _cuda_fn, _acc
    rt = _cuda_fn()
    a = np.asarray(t.to_numpy(), np.float32).copy()
    v = _as_tensor(values)
    vv = (np.asarray(v.to_numpy(), np.float32).reshape(-1).astype(np.float32)
          if not isinstance(values, (int, float, np.number)) else np.asarray(values, np.float32))
    idx_tuple = []
    for ix in indices:
        if isinstance(ix, Tensor):
            ix = ix.to_numpy()
        idx_tuple.append(np.asarray(ix, np.int64))
    if len(idx_tuple) == 0:
        raise ValueError("index_put: indices 不能为空")
    target_shape = np.broadcast_shapes(*[ix.shape for ix in idx_tuple])
    if accumulate:
        np.add.at(a, tuple(np.broadcast_to(ix, target_shape) for ix in idx_tuple), vv)
    else:
        a[tuple(np.broadcast_to(ix, target_shape) for ix in idx_tuple)] = \
            vv if vv.ndim == 0 else np.broadcast_to(vv.reshape(target_shape), target_shape)
    need = bool(getattr(t, "requires_grad", False)) or bool(getattr(v, "requires_grad", False))
    out = Tensor._from_gpu(rt.h2d(np.ascontiguousarray(a.astype(np.float32))),
                           requires_grad=need, _parents=(t, v))
    if getattr(t, "requires_grad", False):
        def bw(g, grads):
            gg = np.asarray(g.to_numpy(), np.float32).copy()
            if not accumulate:
                gg[tuple(np.broadcast_to(ix, target_shape) for ix in idx_tuple)] = 0.0
            _acc(grads, t, rt.h2d(np.ascontiguousarray(gg)))
        out._backward = bw
    return out


def scatter_add(input, dim, index, src):
    """torch.scatter_add 语义（不原地；沿 dim 把 src 加到 input 的 index 位置）。

    CPU host reference；input/src 可为 Tensor，index 为整型 Tensor/ndarray。
    返回新 Tensor；对 input/src 的梯度按 gather/scatter-add 对偶处理（浮点）。
    """
    t = _as_tensor(input)
    if _is_cuda(t) or _is_cuda(_as_tensor(src)):
        return _scatter_add_cuda(t, dim, index, src)
    _require_not_cuda(t)
    a = _np_of(t).copy()
    d = _norm_dim(dim, a.ndim, "dim")
    idx = np.asarray(_as_np(index), np.int64)
    s = _as_tensor(src)
    sv = _np_of(s).astype(np.float32)
    if idx.ndim != a.ndim or idx.shape != sv.shape:
        raise ValueError("scatter_add: index 形状 %s 与 src %s 需为同维同形" % (idx.shape, sv.shape))
    n = a.shape[d]
    if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= n):
        raise IndexError("scatter_add index 越界 [0,%d)" % n)
    out_np = a.copy()
    # 用 numpy index 写回：按输出坐标的 (ctr) 逐元素累加
    for ctr in np.ndindex(idx.shape):
        coords = list(ctr)
        coords[d] = int(idx[ctr])
        out_np[tuple(coords)] += sv[ctr]
    need = bool(getattr(t, "requires_grad", False)) or bool(getattr(s, "requires_grad", False))
    out = Tensor(np.ascontiguousarray(out_np.astype(np.float32)), requires_grad=need,
                 _parents=(t, s))

    def bw(g, grads):
        gg = np.asarray(g, np.float32)
        # d/d input = g；d/d src = gather g along index
        if getattr(t, "requires_grad", False):
            old = grads.get(id(t)); grads[id(t)] = gg if old is None else old + gg
        if getattr(s, "requires_grad", False):
            gs = np.zeros_like(sv)
            for ctr in np.ndindex(idx.shape):
                coords = list(ctr); coords[d] = int(idx[ctr])
                gs[ctr] += gg[tuple(coords)]
            old = grads.get(id(s)); grads[id(s)] = gs if old is None else old + gs

    out._backward = bw
    return out


def scatter(input, dim, index, src, reduce=None):
    """torch.scatter 语义（不原地；reduce=None 覆盖 / 'add' 累加 / 'multiply'）。"""
    t = _as_tensor(input)
    if _is_cuda(t) or _is_cuda(_as_tensor(src)):
        return _scatter_cuda(t, dim, index, src, reduce)
    _require_not_cuda(t)
    a = _np_of(t).copy()
    d = _norm_dim(dim, a.ndim, "dim")
    idx = np.asarray(_as_np(index), np.int64)
    s = _as_tensor(src)
    sv = _np_of(s).astype(np.float32)
    if idx.ndim != a.ndim or idx.shape != sv.shape:
        raise ValueError("scatter: index 形状 %s 与 src %s 需同维同形" % (idx.shape, sv.shape))
    n = a.shape[d]
    if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= n):
        raise IndexError("scatter index 越界 [0,%d)" % n)
    out_np = a.copy()
    if reduce is None:
        for ctr in np.ndindex(idx.shape):
            coords = list(ctr); coords[d] = int(idx[ctr])
            out_np[tuple(coords)] = sv[ctr]
    elif reduce == "add":
        for ctr in np.ndindex(idx.shape):
            coords = list(ctr); coords[d] = int(idx[ctr])
            out_np[tuple(coords)] += sv[ctr]
    elif reduce in ("multiply", "mul"):
        for ctr in np.ndindex(idx.shape):
            coords = list(ctr); coords[d] = int(idx[ctr])
            out_np[tuple(coords)] *= sv[ctr]
    else:
        raise ValueError("scatter reduce 只支持 None/'add'/'multiply'")
    need = bool(getattr(t, "requires_grad", False)) or bool(getattr(s, "requires_grad", False))
    out = Tensor(np.ascontiguousarray(out_np.astype(np.float32)), requires_grad=need,
                 _parents=(t, s))
    # 简化反向：validate-only for now? implement only scatter-add like above for 'add'
    def bw(g, grads):
        gg = np.asarray(g, np.float32)
        if reduce in ("add",):
            if getattr(t, "requires_grad", False):
                old = grads.get(id(t)); grads[id(t)] = gg if old is None else old + gg
            if getattr(s, "requires_grad", False):
                gs = np.zeros_like(sv)
                for ctr in np.ndindex(idx.shape):
                    coords = list(ctr); coords[d] = int(idx[ctr])
                    gs[ctr] += gg[tuple(coords)]
                old = grads.get(id(s)); grads[id(s)] = gs if old is None else old + gs
        elif reduce is None:
            if getattr(s, "requires_grad", False):
                gs = np.zeros_like(sv)
                for ctr in np.ndindex(idx.shape):
                    coords = list(ctr); coords[d] = int(idx[ctr])
                    gs[ctr] = gg[tuple(coords)]
                old = grads.get(id(s)); grads[id(s)] = gs if old is None else old + gs
            if getattr(t, "requires_grad", False):
                # 覆盖位置对 input 梯度为 0，其余为 gg
                dt = gg.copy()
                for ctr in np.ndindex(idx.shape):
                    coords = list(ctr); coords[d] = int(idx[ctr])
                    dt[tuple(coords)] = 0.0
                old = grads.get(id(t)); grads[id(t)] = dt if old is None else old + dt

    out._backward = bw
    return out


def index_put(input, indices, values, accumulate=False):
    """torch.index_put 语义（不原地；indices 为按维索引序列，从 0 开始广播）。

    CPU host reference：支持 int 索引序列；accumulate=True 为 +=。
    """
    t = _as_tensor(input)
    if _is_cuda(t):
        return _index_put_cuda(t, indices, values, accumulate)
    _require_not_cuda(t)
    a = _np_of(t).astype(np.float32).copy()
    v = _as_tensor(values)
    vv = _np_of(v).reshape(-1).astype(np.float32) if not isinstance(values, (int, float, np.number)) \
        else np.asarray(values, np.float32)
    idx_tuple = []
    for ix in indices:
        ix = ix.to_numpy() if isinstance(ix, Tensor) else np.asarray(ix)
        idx_tuple.append(np.asarray(ix, np.int64))
    if len(idx_tuple) == 0:
        raise ValueError("index_put: indices 不能为空")
    target_shape = np.broadcast_shapes(*[ix.shape for ix in idx_tuple])
    if accumulate:
        np.add.at(a, tuple(np.broadcast_to(ix, target_shape) for ix in idx_tuple), vv)
    else:
        a[tuple(np.broadcast_to(ix, target_shape) for ix in idx_tuple)] = \
            vv if vv.ndim == 0 else np.broadcast_to(vv.reshape(target_shape), target_shape)
    need = bool(getattr(t, "requires_grad", False)) or bool(getattr(v, "requires_grad", False))
    out = Tensor(np.ascontiguousarray(a), requires_grad=need, _parents=(t, v))
    if getattr(t, "requires_grad", False):
        def bw(g, grads):
            gg = np.asarray(g, np.float32).copy()
            if not accumulate:
                # R156c: torch 语义：accumulate=False 时被写位置对 input 的梯度为 0
                gg[tuple(np.broadcast_to(ix, target_shape) for ix in idx_tuple)] = 0.0
            old = grads.get(id(t)); grads[id(t)] = gg if old is None else old + gg
        out._backward = bw
    return out


def _prod_cuda(t, dim, keepdim):
    """R158: CUDA prod host-fallback（numpy 前向；grad 同 CPU 的排除自身前缀/后缀积；h2d 回 _acc）。"""
    from . import _cuda as _cuda_fn, _acc
    rt = _cuda_fn()
    a = np.asarray(t.to_numpy(), np.float64)
    need = bool(getattr(t, "requires_grad", False))
    if dim is None:
        res = float(np.prod(a))
        out = Tensor._from_gpu(rt.h2d(np.asarray(res, np.float32)), requires_grad=need,
                               _parents=(t,))
        if need:
            def bw(g, grads):
                gg = float(np.asarray(g.to_numpy(), np.float64).reshape(-1)[0])
                flat = a.reshape(-1); n = flat.size
                pre = np.ones(n); suf = np.ones(n)
                for i in range(1, n): pre[i] = pre[i - 1] * flat[i - 1]
                for i in range(n - 2, -1, -1): suf[i] = suf[i + 1] * flat[i + 1]
                dx = (pre * suf).reshape(a.shape) * gg
                _acc(grads, t, rt.h2d(np.ascontiguousarray(dx.astype(np.float32))))
            out._backward = bw
        return out
    d = _norm_dim(dim, a.ndim, "dim")
    res = np.prod(a, axis=d, keepdims=keepdim)
    out = Tensor._from_gpu(rt.h2d(np.ascontiguousarray(res.astype(np.float32))),
                           requires_grad=need, _parents=(t,))
    if need:
        def bw(g, grads):
            gg = np.asarray(g.to_numpy(), np.float64)
            ax = d
            n = a.shape[ax]
            pre = np.ones_like(a); suf = np.ones_like(a)
            for i in range(1, n):
                pre[tuple(slice(None) if x != ax else i for x in range(a.ndim))] = \
                    pre[tuple(slice(None) if x != ax else i - 1 for x in range(a.ndim))] * \
                    a[tuple(slice(None) if x != ax else i - 1 for x in range(a.ndim))]
            for i in range(n - 2, -1, -1):
                suf[tuple(slice(None) if x != ax else i for x in range(a.ndim))] = \
                    suf[tuple(slice(None) if x != ax else i + 1 for x in range(a.ndim))] * \
                    a[tuple(slice(None) if x != ax else i + 1 for x in range(a.ndim))]
            gge = np.expand_dims(gg, d) if not keepdim else gg
            dx = (pre * suf) * gge
            _acc(grads, t, rt.h2d(np.ascontiguousarray(dx.astype(np.float32))))
        out._backward = bw
    return out


def _extreme_cuda(t, dim, keepdim, is_max):
    """R158: CUDA amax/amin host-fallback（numpy 前向；grad 到第一个极值位置，同 CPU）。"""
    # R233: 原生 amax/amin 归约内核（rowwise min/max + 任意轴 axis extreme）；不可用/非 f32 回退旧 host 路径
    from . import native_kernels as _native233
    _res = _native233.extreme(t, dim=dim, keepdim=keepdim, is_max=is_max)
    if _res is not None:
        return _res
    from . import _cuda as _cuda_fn, _acc
    rt = _cuda_fn()
    a = np.asarray(t.to_numpy(), np.float32)
    need = bool(getattr(t, "requires_grad", False))
    if dim is None:
        res = np.max(a) if is_max else np.min(a)
        out = Tensor._from_gpu(rt.h2d(np.asarray(res, np.float32)), requires_grad=need,
                               _parents=(t,))
        if need:
            def bw(g, grads):
                gg = np.asarray(g.to_numpy(), np.float32)
                idx = np.unravel_index(int(np.argmax(a) if is_max else np.argmin(a)), a.shape)
                dx = np.zeros_like(a, np.float32); dx[idx] = gg.reshape(-1)[0]
                _acc(grads, t, rt.h2d(np.ascontiguousarray(dx)))
            out._backward = bw
        return out
    d = _norm_dim(dim, a.ndim, "dim")
    res = np.max(a, axis=d, keepdims=keepdim) if is_max else np.min(a, axis=d, keepdims=keepdim)
    out = Tensor._from_gpu(rt.h2d(np.ascontiguousarray(res.astype(np.float32))),
                           requires_grad=need, _parents=(t,))
    if need:
        def bw(g, grads):
            gg = np.asarray(g.to_numpy(), np.float32)
            dx = np.zeros_like(a, np.float32)
            idx = np.expand_dims(np.argmax(a, axis=d) if is_max else np.argmin(a, axis=d), d)
            gge = gg if keepdim else np.expand_dims(gg, d)
            np.put_along_axis(dx, idx, np.asarray(gge, np.float32), axis=d)
            _acc(grads, t, rt.h2d(np.ascontiguousarray(dx)))
        out._backward = bw
    return out


def _cumprod_cuda(t, dim, dtype):
    """R158: CUDA cumprod host-fallback（numpy cumprod；grad 同 CPU 零前缀计数 O(n) 公式）。"""
    from . import _cuda as _cuda_fn, _acc
    _floating_dtype_ok(dtype)
    rt = _cuda_fn()
    a = np.asarray(t.to_numpy(), np.float64)
    if a.ndim == 0:
        raise IndexError("cumprod 需要至少 1 维输入（0D 没有可用的 dim）")
    d = _norm_dim(dim, a.ndim, "dim")
    y = np.cumprod(a, axis=d)
    need = bool(getattr(t, "requires_grad", False))
    out = Tensor._from_gpu(rt.h2d(np.ascontiguousarray(y.astype(np.float32))),
                           requires_grad=need, _parents=(t,))
    if need:
        def bw(g, grads):
            gg = np.asarray(g.to_numpy(), np.float64)
            xm = np.moveaxis(a, d, -1)
            gm = np.moveaxis(gg, d, -1)
            ym = np.moveaxis(y, d, -1)
            z = np.cumsum(xm == 0.0, axis=-1)
            p = np.cumprod(np.where(xm == 0.0, 1.0, xm), axis=-1)
            c = np.where(z == 0, gm * ym, 0.0)
            rev_c = np.cumsum(c[..., ::-1], axis=-1)[..., ::-1]
            x_safe = np.where(xm != 0.0, xm, 1.0)
            dx = np.where(xm != 0.0, rev_c / x_safe, 0.0)
            b = np.where(z == 1, gm * p, 0.0)
            rev_b = np.cumsum(b[..., ::-1], axis=-1)[..., ::-1]
            dx = np.where((xm == 0.0) & (z == 1), rev_b, dx)
            dx = np.moveaxis(dx, -1, d)
            _acc(grads, t, rt.h2d(np.ascontiguousarray(dx.astype(np.float32))))
        out._backward = bw
    return out


def prod(input, dim=None, keepdim=False):
    """torch.prod 语义（沿 dim 或全部；float 可微）。x=0 处用排除自身乘积比直接公式更稳，按 torch 梯度 = prod/x（0 处按定义 0 或 1 个零的 torch 反传）。"""
    t = _as_tensor(input)
    if _is_cuda(t):
        return _prod_cuda(t, dim, keepdim)
    _require_not_cuda(t)
    a = _np_of(t).astype(np.float64)
    if dim is None:
        res = float(np.prod(a))
        need = bool(getattr(t, "requires_grad", False))
        out = Tensor(np.asarray(res, np.float32), requires_grad=need, _parents=(t,))
        if need:
            def bw(g, grads):
                gg = float(np.asarray(g, np.float64).reshape(-1)[0])
                # 逐元素乘积排除自身：用前缀/后缀累积（避免除零）
                flat = a.reshape(-1); n = flat.size
                pre = np.ones(n); suf = np.ones(n)
                for i in range(1, n): pre[i] = pre[i - 1] * flat[i - 1]
                for i in range(n - 2, -1, -1): suf[i] = suf[i + 1] * flat[i + 1]
                dx = (pre * suf).reshape(a.shape) * gg
                old = grads.get(id(t)); grads[id(t)] = dx.astype(np.float32) if old is None else old + dx.astype(np.float32)
            out._backward = bw
        return out
    d = _norm_dim(dim, a.ndim, "dim")
    res = np.prod(a, axis=d, keepdims=keepdim)
    need = bool(getattr(t, "requires_grad", False))
    out = Tensor(np.ascontiguousarray(res.astype(np.float32)), requires_grad=need, _parents=(t,))
    if need:
        def bw(g, grads):
            gg = np.asarray(g, np.float64)
            ad = np.expand_dims(a, d) if keepdim else a
            # 排除自身：逐轴前缀/后缀
            ax = d
            n = a.shape[ax]
            pre = np.ones_like(a); suf = np.ones_like(a)
            for i in range(1, n):
                pre[tuple(slice(None) if x != ax else i for x in range(a.ndim))] = \
                    pre[tuple(slice(None) if x != ax else i - 1 for x in range(a.ndim))] * \
                    a[tuple(slice(None) if x != ax else i - 1 for x in range(a.ndim))]
            for i in range(n - 2, -1, -1):
                suf[tuple(slice(None) if x != ax else i for x in range(a.ndim))] = \
                    suf[tuple(slice(None) if x != ax else i + 1 for x in range(a.ndim))] * \
                    a[tuple(slice(None) if x != ax else i + 1 for x in range(a.ndim))]
            gge = np.expand_dims(g, d) if not keepdim else g
            dx = (pre * suf) * gge
            old = grads.get(id(t)); grads[id(t)] = dx.astype(np.float32) if old is None else old + dx.astype(np.float32)
        out._backward = bw
    return out


def amax(input, dim=None, keepdim=False):
    """torch.amax 语义（沿 dim/全部；与 max 不同：不返回索引）。"""
    t = _as_tensor(input)
    if _is_cuda(t):
        return _extreme_cuda(t, dim, keepdim, True)
    _require_not_cuda(t)
    a = _np_of(t)
    if dim is None:
        res = np.max(a)
        need = bool(getattr(t, "requires_grad", False))
        out = Tensor(np.asarray(res, np.float32), requires_grad=need, _parents=(t,))
    else:
        d = _norm_dim(dim, a.ndim, "dim")
        res = np.max(a, axis=d, keepdims=keepdim)
        need = bool(getattr(t, "requires_grad", False))
        out = Tensor(np.ascontiguousarray(res.astype(np.float32)), requires_grad=need, _parents=(t,))
    if need:
        def bw(g, grads):
            gg = np.asarray(g, np.float32)
            # 梯度在第一个最大值位置（torch 语义）
            if dim is None:
                idx = np.unravel_index(int(np.argmax(a)), a.shape)
                dx = np.zeros_like(a, np.float32); dx[idx] = gg.reshape(-1)[0]
            else:
                dx = np.zeros_like(a, np.float32)
                idx = np.expand_dims(np.argmax(a, axis=d), d)
                gge = gg if keepdim else np.expand_dims(gg, d)
                np.put_along_axis(dx, idx, np.asarray(gge, np.float32), axis=d)
            old = grads.get(id(t)); grads[id(t)] = dx if old is None else old + dx
        out._backward = bw
    return out if dim is None else out


def amin(input, dim=None, keepdim=False):
    """torch.amin 语义（不返回索引）。"""
    t = _as_tensor(input)
    if _is_cuda(t):
        return _extreme_cuda(t, dim, keepdim, False)
    _require_not_cuda(t)
    a = _np_of(t)
    if dim is None:
        res = np.min(a)
        need = bool(getattr(t, "requires_grad", False))
        out = Tensor(np.asarray(res, np.float32), requires_grad=need, _parents=(t,))
    else:
        d = _norm_dim(dim, a.ndim, "dim")
        res = np.min(a, axis=d, keepdims=keepdim)
        need = bool(getattr(t, "requires_grad", False))
        out = Tensor(np.ascontiguousarray(res.astype(np.float32)), requires_grad=need, _parents=(t,))
    if need:
        def bw(g, grads):
            gg = np.asarray(g, np.float32)
            if dim is None:
                idx = np.unravel_index(int(np.argmin(a)), a.shape)
                dx = np.zeros_like(a, np.float32); dx[idx] = gg.reshape(-1)[0]
            else:
                dx = np.zeros_like(a, np.float32)
                idx = np.expand_dims(np.argmin(a, axis=d), d)
                gge = gg if keepdim else np.expand_dims(gg, d)
                np.put_along_axis(dx, idx, np.asarray(gge, np.float32), axis=d)
            old = grads.get(id(t)); grads[id(t)] = dx if old is None else old + dx
        out._backward = bw
    return out


# ===========================================================================
# M2 batch 4 (R95): cumprod / triu / tril / diagonal / roll / linspace /
# logspace / eye  — PyTorch-aligned CPU host references (CUDA: 明确 NotImplemented)
# ===========================================================================


def _accum_grad(grads, t, dx32):
    old = grads.get(id(t))
    grads[id(t)] = dx32 if old is None else old + dx32


def _floating_dtype_ok(dtype, name="cumprod"):
    """ORV 张量只有 float32；显式传别的 dtype 时明确报错而不是静默忽略。"""
    if dtype is None:
        return
    s = str(dtype).lower()
    if s in ("float32", "fp32", "f32", "torch.float32", "float"):
        return
    raise NotImplementedError("%s: ORV 张量只有 float32，不支持 dtype=%r" % (name, dtype))


def cumprod(input, dim, *, dtype=None):
    """torch.cumprod(input, dim) 语义（沿 dim 前缀积；可微，含 0 元素情形按 torch 反传）。

    梯度（沿 dim，设 y=cumprod(x)）：
      * x_i != 0：dx_i = (1/x_i) * Σ_{j>=i, x_0..x_j 无 0} g_j y_j
      * x_i == 0 且是**第一个** 0：dx_i = Σ_{j>=i, 前缀只有这一个 0} g_j · (前缀非零元素积)
      * 其余 0（第二个及以后）：dx_i = 0
    实现用「零前缀计数 + 非零前缀积 + 反向累加」，O(n)，不含除零。
    """
    t = _as_tensor(input)
    if _is_cuda(t):
        return _cumprod_cuda(t, dim, dtype)
    _require_not_cuda(t)
    _floating_dtype_ok(dtype)
    a = _np_of(t).astype(np.float64)
    if a.ndim == 0:
        raise IndexError("cumprod 需要至少 1 维输入（0D 没有可用的 dim）")
    d = _norm_dim(dim, a.ndim, "dim")
    y = np.cumprod(a, axis=d)
    need = bool(getattr(t, "requires_grad", False))
    out = Tensor(np.ascontiguousarray(y.astype(np.float32)), requires_grad=need,
                 _parents=(t,))
    if need:
        def bw(g, grads):
            gg = np.asarray(g, np.float64)
            xm = np.moveaxis(a, d, -1)
            gm = np.moveaxis(gg, d, -1)
            ym = np.moveaxis(y, d, -1)
            z = np.cumsum(xm == 0.0, axis=-1)
            p = np.cumprod(np.where(xm == 0.0, 1.0, xm), axis=-1)
            # 非零 x_i：仅 j 的前缀里没有 0 的项贡献 g_j*y_j/x_i
            c = np.where(z == 0, gm * ym, 0.0)
            rev_c = np.cumsum(c[..., ::-1], axis=-1)[..., ::-1]
            x_safe = np.where(xm != 0.0, xm, 1.0)
            dx = np.where(xm != 0.0, rev_c / x_safe, 0.0)
            # 第一个 0：前缀里只有一个 0 的 j 贡献 g_j * 非零前缀积
            b = np.where(z == 1, gm * p, 0.0)
            rev_b = np.cumsum(b[..., ::-1], axis=-1)[..., ::-1]
            dx = np.where((xm == 0.0) & (z == 1), rev_b, dx)
            dx = np.moveaxis(dx, -1, d)
            _accum_grad(grads, t, dx.astype(np.float32))
        out._backward = bw
    return out


def _triangle_mask(shape, diagonal, upper):
    r, c = int(shape[-2]), int(shape[-1])
    i = np.arange(r)[:, None]
    j = np.arange(c)[None, :]
    return (j - i >= int(diagonal)) if upper else (j - i <= int(diagonal))


def _triangle(input, diagonal, upper, name):
    t = _as_tensor(input)
    if _is_cuda(t):
        # R112: CUDA 组合 —— 生成同形 0/1 mask 的 CUDA 张量再逐元素乘（可微，梯度自动带 mask）
        import tgai_go.train as T
        shape = tuple(int(s) for s in t.shape)
        if len(shape) < 2:
            raise RuntimeError("%s: 输入至少需要 2 维，收到 %dD" % (name, len(shape)))
        m = _triangle_mask(shape, diagonal, upper).astype(np.float32)
        mt = T.tensor(np.ascontiguousarray(m)).cuda()
        return t * mt
    _require_not_cuda(t)
    a = _np_of(t)
    if a.ndim < 2:
        raise RuntimeError("%s: 输入至少需要 2 维，收到 %dD" % (name, a.ndim))
    mask = _triangle_mask(a.shape, diagonal, upper).astype(np.float32)
    need = bool(getattr(t, "requires_grad", False))
    out = Tensor(np.ascontiguousarray(a * mask), requires_grad=need, _parents=(t,))
    if need:
        def bw(g, grads):
            dx = np.asarray(g, np.float32) * mask
            _accum_grad(grads, t, dx.astype(np.float32, copy=False))
        out._backward = bw
    return out


def triu(input, diagonal=0):
    """torch.triu：对最后两维取上三角（j-i >= diagonal），前导 batch 维不变；可微。"""
    return _triangle(input, diagonal, True, "triu")


def tril(input, diagonal=0):
    """torch.tril：对最后两维取下三角（j-i <= diagonal），前导 batch 维不变；可微。"""
    return _triangle(input, diagonal, False, "tril")


def _diagonal_cuda(t, off, d1, d2):
    """CUDA diagonal: permute(d1,d2 -> last two) + 对每个前导指标做 getitem 取对角，最后 stack。

    用切片组合实现（前导维逐 index 取 (i, i+off) 位置再 cat），反向经 getitem 自动聚合。
    """
    import tgai_go.train as T
    nd = len(tuple(t.shape))
    shape = tuple(int(s) for s in t.shape)
    if d1 == d2:
        raise RuntimeError("diagonal: dim1 与 dim2 不能相同 (%d, %d)" % (d1, d2))
    # move d1,d2 to the last two axes
    rest = [i for i in range(nd) if i not in (d1, d2)]
    perm = tuple(rest + [d1, d2])
    mv = t.permute(perm)
    mshape = tuple(int(s) for s in mv.shape)
    r, c = mshape[-2], mshape[-1]
    i0, j0 = (0, off) if off >= 0 else (-off, 0)
    length = max(0, min(r - i0, c - j0))
    lead = mshape[:-2]
    # for each leading index, take diag slice then cat/stack along new last axis
    def _take_diag(block):
        # block shape (r, c)
        rr = tuple(range(i0, i0 + length))
        cc = tuple(range(j0, j0 + length))
        # take rows then per-row pick cols via getitem list not supported; do loop on rows
        rows = []
        for a_, b_ in zip(rr, cc):
            rows.append(block[a_, b_])          # scalar tensor ()
        return T.stack(rows) if rows else T.zeros(0, device="cuda")
    if not lead:
        return _take_diag(mv)
    lead_num = int(np.prod(lead)) if lead else 1
    parts = []
    for li in range(lead_num):
        idx = []
        rem = li
        for s in reversed(lead):
            idx.append(rem % s)
            rem //= s
        idx = list(reversed(idx))
        block = mv[tuple(idx)] if idx else mv
        parts.append(_take_diag(block))
    out = T.stack(parts) if parts else T.zeros(tuple(lead) + (length,), device="cuda")
    if lead:
        out = out.reshape(tuple(lead) + (length,))
    return out


def diagonal(input, offset=0, dim1=0, dim2=1):
    """torch.diagonal 语义：取 dim1/dim2 的对角线，其余维按原顺序 + diag 维放最后。

    offset>0 取上对角（j-i=offset），<0 取下对角；越界返回长度 0 的空张量（不报错）。
    反向按位置 scatter 回原形状。CUDA 路径走 permute + getitem 组合（R112）。
    """
    t = _as_tensor(input)
    if _is_cuda(t):
        nd = len(tuple(t.shape))
        if nd < 2:
            raise RuntimeError("diagonal: 输入至少需要 2 维，收到 %dD" % nd)
        d1 = _norm_dim(dim1, nd, "dim1")
        d2 = _norm_dim(dim2, nd, "dim2")
        return _diagonal_cuda(t, int(offset), d1, d2)
    _require_not_cuda(t)
    a = _np_of(t)
    nd = a.ndim
    if nd < 2:
        raise RuntimeError("diagonal: 输入至少需要 2 维，收到 %dD" % nd)
    d1 = _norm_dim(dim1, nd, "dim1")
    d2 = _norm_dim(dim2, nd, "dim2")
    if d1 == d2:
        raise RuntimeError("diagonal: dim1 与 dim2 不能相同 (%d, %d)" % (d1, d2))
    off = int(offset)
    moved = np.moveaxis(a, (d1, d2), (nd - 2, nd - 1))
    r, c = moved.shape[-2], moved.shape[-1]
    i0, j0 = (0, off) if off >= 0 else (-off, 0)
    length = max(0, min(r - i0, c - j0))
    out_arr = np.diagonal(moved, offset=off, axis1=nd - 2, axis2=nd - 1)
    out_arr = np.ascontiguousarray(np.asarray(out_arr, np.float32).reshape(
        tuple(moved.shape[:-2]) + (length,)))
    need = bool(getattr(t, "requires_grad", False))
    out = Tensor(out_arr, requires_grad=need, _parents=(t,))
    if need:
        def bw(g, grads):
            gg = np.asarray(g, np.float32).reshape(tuple(moved.shape[:-2]) + (length,))
            zs = np.zeros(moved.shape, np.float32)
            if length:
                ii = np.arange(length) + i0
                jj = np.arange(length) + j0
                zs[..., ii, jj] = gg
            dx = np.moveaxis(zs, (nd - 2, nd - 1), (d1, d2))
            _accum_grad(grads, t, dx.astype(np.float32, copy=False))
        out._backward = bw
    return out


def _roll_cuda_1d_axis(t, sh, d):
    """CUDA：沿 dim d 滚 sh（正向右），用 cat 两段切片组合；反向由 cat/slice 自动可微。"""
    import tgai_go.train as T
    nd = len(tuple(t.shape))
    n = int(tuple(t.shape)[d])
    if n == 0:
        return t
    k = int(sh) % n
    if k == 0:
        return t
    idx_a = [slice(None)] * nd
    idx_b = [slice(None)] * nd
    idx_a[d] = slice(n - k, n)
    idx_b[d] = slice(0, n - k)
    return T.cat([t[tuple(idx_a)], t[tuple(idx_b)]], dim=d)


def _roll_cuda_flat(t, sh):
    """CUDA：压平后滚 sh，再 reshape 回原形。"""
    shape = tuple(t.shape)
    flat = t.reshape(-1)
    y = _roll_cuda_1d_axis(flat, sh, 0)
    return y.reshape(shape)


def roll(input, shifts, dims=None):
    """torch.roll 语义：dims=None 时先压平再滚；shifts/dims 长度必须一致（逐维顺序 roll）。CUDA 用切片+cat 组合。"""
    t = _as_tensor(input)
    if _is_cuda(t):
        nd = len(tuple(t.shape))
        if dims is None:
            if isinstance(shifts, (tuple, list)):
                raise RuntimeError("roll: dims=None 时 shifts 必须是单个整数（shifts and dimensions must align）")
            return _roll_cuda_flat(t, int(shifts))
        shl = list(shifts) if isinstance(shifts, (tuple, list)) else [shifts]
        dl = list(dims) if isinstance(dims, (tuple, list)) else [dims]
        if len(shl) != len(dl):
            raise RuntimeError("roll: shifts 与 dims 长度必须一致（shifts: %d, dims: %d）"
                               % (len(shl), len(dl)))
        ds = [_norm_dim(x, nd, "dim") for x in dl]
        out = t
        for s, d in zip(shl, ds):
            out = _roll_cuda_1d_axis(out, int(s), d)
        return out
    _require_not_cuda(t)
    a = _np_of(t)
    if dims is None:
        if isinstance(shifts, (tuple, list)):
            raise RuntimeError("roll: dims=None 时 shifts 必须是单个整数（shifts and dimensions must align）")
        sh = int(shifts)
        out_arr = np.roll(a, sh, axis=None).reshape(a.shape)
        need = bool(getattr(t, "requires_grad", False))
        out = Tensor(np.ascontiguousarray(out_arr.astype(np.float32)), requires_grad=need,
                     _parents=(t,))
        if need:
            def bw(g, grads):
                dx = np.roll(np.asarray(g, np.float32), -sh, axis=None).reshape(a.shape)
                _accum_grad(grads, t, dx.astype(np.float32, copy=False))
            out._backward = bw
        return out
    shl = list(shifts) if isinstance(shifts, (tuple, list)) else [shifts]
    dl = list(dims) if isinstance(dims, (tuple, list)) else [dims]
    if len(shl) != len(dl):
        raise RuntimeError("roll: shifts 与 dims 长度必须一致（shifts: %d, dims: %d）"
                           % (len(shl), len(dl)))
    ds = [_norm_dim(x, a.ndim, "dim") for x in dl]
    out_arr = a
    for s, d in zip(shl, ds):
        out_arr = np.roll(out_arr, int(s), axis=d)
    need = bool(getattr(t, "requires_grad", False))
    out = Tensor(np.ascontiguousarray(out_arr.astype(np.float32)), requires_grad=need,
                 _parents=(t,))
    if need:
        def bw(g, grads):
            dx = np.asarray(g, np.float32)
            for s, d in reversed(list(zip(shl, ds))):
                dx = np.roll(dx, -int(s), axis=d)
            _accum_grad(grads, t, dx.astype(np.float32, copy=False))
        out._backward = bw
    return out


def linspace(start, end, steps, *, dtype=None, requires_grad=False):
    """torch.linspace 语义（含两端点；steps=0 → 空，steps=1 → [start]）。float32。"""
    _floating_dtype_ok(dtype, "linspace")
    n = int(steps)
    if n < 0:
        raise RuntimeError("linspace: number of steps must be non-negative (收到 %d)" % n)
    if n == 0:
        return Tensor(np.zeros((0,), np.float32), requires_grad=bool(requires_grad))
    arr = np.linspace(float(start), float(end), n, dtype=np.float32)
    return Tensor(np.ascontiguousarray(arr), requires_grad=bool(requires_grad))


def logspace(start, end, steps, *, base=10.0, dtype=None, requires_grad=False):
    """torch.logspace 语义：base ** linspace(start, end, steps)。float32。"""
    _floating_dtype_ok(dtype, "logspace")
    n = int(steps)
    if n < 0:
        raise RuntimeError("logspace: number of steps must be non-negative (收到 %d)" % n)
    if n == 0:
        return Tensor(np.zeros((0,), np.float32), requires_grad=bool(requires_grad))
    arr = np.logspace(float(start), float(end), n, base=float(base), dtype=np.float32)
    return Tensor(np.ascontiguousarray(arr), requires_grad=bool(requires_grad))


def eye(n, m=None, *, dtype=None, requires_grad=False):
    """torch.eye 语义（n×m，默认 m=n；float32）。"""
    _floating_dtype_ok(dtype, "eye")
    nn_ = int(n)
    mm = nn_ if m is None else int(m)
    if nn_ < 0 or mm < 0:
        raise RuntimeError("eye: n/m 必须非负（收到 n=%d, m=%d）" % (nn_, mm))
    arr = np.eye(nn_, mm, dtype=np.float32)
    return Tensor(arr, requires_grad=bool(requires_grad))
