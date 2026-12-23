# -*- coding: utf-8 -*-
"""M2 batch 7 (R106): shape / view / stack / diagonal / mesh utilities — PyTorch-aligned.

Ops: squeeze, unsqueeze, flatten, tile, repeat, movedim, expand, unbind, diag,
diag_embed, diagflat, meshgrid, vstack, hstack, column_stack, ravel, rot90,
fliplr, flipud.

CPU host references; most are built on ORV ops (reshape / permute / flip /
cat / stack) so autograd flows automatically; diagonal/mesh ops use custom
backward. CUDA: 明确 NotImplementedError (host reference).
"""
import numpy as np

from . import Tensor, _acc
from . import functional as _F

__all__ = ["squeeze", "unsqueeze", "flatten", "tile", "repeat", "movedim",
           "expand", "unbind", "diag", "diag_embed", "diagflat", "meshgrid",
           "vstack", "hstack", "column_stack", "ravel", "rot90", "fliplr",
           "flipud"]


def _required_cpu_msg():
    return ("该形状/视图算子目前只支持 CPU 张量（host 参考实现）"
            + "。修法：在 CPU 上算（.cpu()），或等 CUDA 内核补上")


def _require_cpu(*ts):
    for t in ts:
        if isinstance(t, Tensor) and getattr(t, "device", "cpu") == "cuda":
            raise NotImplementedError(_required_cpu_msg())


def _is_cuda(x):
    return isinstance(x, Tensor) and getattr(x, "device", "cpu") == "cuda"


def _zeros_for(x, shape):
    """同设备 float32 全 0 张量：CUDA 走 T.zeros(device='cuda')，CPU 用 numpy。"""
    if _is_cuda(x):
        import tgai_go.train as T
        return T.zeros(*tuple(int(s) for s in shape), device="cuda")
    return Tensor(np.zeros(tuple(shape), dtype=np.float32), requires_grad=False)


def _flip_dims(x, dims):
    """torch.flip 语义：CPU 用 T.flip；CUDA 用负步长切片（getitem 反向支持 CUDA）。"""
    if isinstance(dims, int):
        dims = (dims,)
    if _is_cuda(x):
        nd = len(tuple(x.shape))
        ds = sorted(set(_norm_axis(d, nd) for d in dims))
        idx = [slice(None)] * nd
        for d in ds:
            idx[d] = slice(None, None, -1)
        return x[tuple(idx)]
    import tgai_go.train as T
    return T.flip(x, dims if len(dims) != 1 else dims[0])


def _as_tensor(x):
    if isinstance(x, Tensor):
        return x
    from . import tensor as _tensor
    return _tensor(np.asarray(x, dtype=np.float32))


def _norm_axis(dim, ndim):
    d = int(dim)
    if ndim == 0:
        raise IndexError("dim 不能用于 0-d 张量" + "。修法：先 reshape(1) 或 unsqueeze(0)")
    if not (-ndim <= d < ndim):
        raise IndexError("dim=%d 越界（张量维度 ndim=%d）" % (d, ndim)
                         + "。修法：dim 取 [-ndim, ndim)")
    return d + ndim if d < 0 else d


def _t(x):
    return x if isinstance(x, Tensor) else _as_tensor(x)


# ---------------------------------------------------------------------------
# squeeze / unsqueeze / flatten / ravel / movedim / expand
# ---------------------------------------------------------------------------

def squeeze(input, dim=None):
    """torch.squeeze：去掉长度为 1 的维度（dim 指定时只在 dim 为 1 时去掉）。"""
    x = _t(input)
    shape = tuple(int(s) for s in x.shape)
    if dim is None:
        ns = [s for s in shape if s != 1]
    else:
        if isinstance(dim, (tuple, list)):
            dims = {_norm_axis(d, len(shape)) for d in dim}
        else:
            dims = {_norm_axis(dim, len(shape))}
        ns = [s for i, s in enumerate(shape) if not (i in dims and s == 1)]
    return x.reshape(tuple(ns)) if tuple(ns) != shape else x


def unsqueeze(input, dim):
    """torch.unsqueeze：在 dim 处插入长度为 1 的维度。"""
    x = _t(input)
    nd = len(tuple(x.shape))
    d = int(dim)
    if nd == 0:
        if d not in (-1, 0, 1):
            raise IndexError("unsqueeze: 0-d 张量 dim 只能 0/-1（收到 %d）" % d
                             + "。修法：用 unsqueeze(0)")
        return x.reshape((1,))
    if not (-nd - 1 <= d <= nd):
        raise IndexError("unsqueeze: dim=%d 越界（ndim=%d，范围 [%d, %d]）"
                         % (d, nd, -nd - 1, nd)
                         + "。修法：dim 取 [-ndim-1, ndim]")
    if d < 0:
        d += nd + 1
    ns = list(tuple(x.shape))
    ns.insert(d, 1)
    return x.reshape(tuple(ns))


def flatten(input, start_dim=0, end_dim=-1):
    """torch.flatten：把 [start_dim, end_dim] 合并成一维。"""
    x = _t(input)
    shape = tuple(int(s) for s in x.shape)
    nd = len(shape)
    if nd == 0:
        return x.reshape((1,))
    s = _norm_axis(start_dim, nd)
    e = _norm_axis(end_dim, nd)
    if s > e:
        raise ValueError("flatten: start_dim=%d > end_dim=%d" % (s, e)
                         + "。修法：start_dim <= end_dim")
    ns = list(shape[:s]) + [int(np.prod(shape[s:e + 1]))] + list(shape[e + 1:])
    return x.reshape(tuple(ns))


def ravel(input):
    """torch.ravel：-1 展平（与 flatten() 同）。"""
    return flatten(input)


def movedim(input, source, destination):
    """torch.movedim / moveaxis：把 source 维移动到 destination 位置。"""
    x = _t(input)
    nd = len(tuple(x.shape))

    def _to_list(v, name):
        if isinstance(v, (tuple, list)):
            vs = [int(i) for i in v]
            if len(vs) != len(v):
                raise ValueError("movedim: %s 非法" % name
                                 + "。修法：传 int 或 int 序列")
            return vs
        return [int(v)]
    src = _to_list(source, "source")
    dst = _to_list(destination, "destination")
    if len(src) != len(dst):
        raise ValueError("movedim: source/destination 长度不一致 (%d vs %d)"
                         % (len(src), len(dst)) + "。修法：两侧长度一致")
    src = [_norm_axis(d, nd) for d in src]
    dst = [_norm_axis(d, nd) for d in dst]
    if len(set(src)) != len(src):
        raise ValueError("movedim: source 有重复维" + "。修法：每个维最多移动一次")
    if len(src) == 0:
        return x
    order = [i for i in range(nd) if i not in src]
    moving = list(src)
    # torch.movedim: 剩余的维按原顺序保留，moving 维按 destination 从小到大插回
    for d, m in sorted(zip(dst, moving)):
        order.insert(d, m)
    return x.permute(tuple(order))


def expand(input, *sizes):
    """torch.expand：把 size 为 1 的维广播到目标大小（-1 表示保持不变）。"""
    x = _t(input)
    if len(sizes) == 1 and isinstance(sizes[0], (tuple, list)):
        sizes = tuple(sizes[0])
    sizes = tuple(int(s) for s in sizes)
    shape = tuple(int(s) for s in x.shape)
    if len(sizes) < len(shape):
        raise RuntimeError("expand: 目标维数 %d 少于输入维数 %d"
                           % (len(sizes), len(shape))
                           + "。修法：显式指定所有前导维（或先 unsqueeze）")
    # prepend 1s for extra leading dims (torch broadcasts new leading dims)
    lead = (1,) * (len(sizes) - len(shape)) + shape
    ns = []
    for a, b in zip(lead, sizes):
        if b == -1:
            ns.append(a)
        elif b == 1:
            ns.append(a)
        elif a == 1 or a == b:
            ns.append(b)
        else:
            raise RuntimeError("expand: 形状 %s 不能广播到 %s" % (shape, sizes)
                               + "。修法：只有 size 1 的维可扩展；-1 表示保持")
    if tuple(ns) == shape:
        return x
    xr = x.reshape(lead) if lead != shape else x
    return xr + _zeros_for(x, tuple(ns))


# ---------------------------------------------------------------------------
# tile / repeat / unbind
# ---------------------------------------------------------------------------

def tile(input, dims):
    """torch.tile：按 dims 重复整个张量（dims 长度小于 ndim 时前面补 1）。"""
    x = _t(input)
    if isinstance(dims, (int, np.integer)):
        dims = (int(dims),)
    dims = tuple(int(d) for d in dims)
    if any(d < 0 for d in dims):
        raise RuntimeError("tile: dims 不能为负" + "。修法：传非负整数")
    shape = tuple(int(s) for s in x.shape)
    if len(dims) < len(shape):
        dims = (1,) * (len(shape) - len(dims)) + dims
    nd = max(len(shape), len(dims))
    shape = (1,) * (nd - len(shape)) + shape
    x = x.reshape(shape)
    # torch.tile 的布局：x 整体沿每维重复（块重复）。把 x reshape 成
    # [1, s0, 1, s1, ...] 后广播到 [r0, s0, r1, s1, ...]（g[j,i] = x[i]），
    # 再 reshape 到 [r0*s0, r1*s1, ...] 即得 torch tile 的块重复布局。
    ins = []
    for s in shape:
        ins.extend([1, s])
    xg = x.reshape(tuple(ins))
    tgt = []
    for s, r in zip(shape, dims):
        tgt.extend([r, s])
    g = xg + _zeros_for(x, tuple(tgt))
    return g.reshape(tuple(int(s * r) for s, r in zip(shape, dims)))


def repeat(input, *repeats):
    """torch.repeat：与 tile 不同，repeats 长度必须 >= ndim（前面补 1），逐维重复。"""
    x = _t(input)
    if len(repeats) == 1 and isinstance(repeats[0], (tuple, list)):
        repeats = tuple(repeats[0])
    reps = tuple(int(r) for r in repeats)
    shape = tuple(int(s) for s in x.shape)
    if len(reps) < len(shape):
        raise RuntimeError(
            "repeat: 重复次数 %d 少于张量维数 %d（torch.repeat 要求 repeats 长度 >= ndim）"
            % (len(reps), len(shape))
            + "。修法：补 1（如 x.repeat(1,*reps)），或改用 tile")
    nd = len(reps)
    shape = (1,) * (nd - len(shape)) + shape
    x = x.reshape(shape)
    ins = []
    for s in shape:
        ins.extend([1, s])
    xg = x.reshape(tuple(ins))
    tgt = []
    for s, r in zip(shape, reps):
        tgt.extend([r, s])
    g = xg + _zeros_for(x, tuple(tgt))
    return g.reshape(tuple(int(s * r) for s, r in zip(shape, reps)))


def unbind(input, dim=0):
    """torch.unbind：沿 dim 拆成 tuple[Tensor]（去掉该维）。"""
    x = _t(input)
    shape = tuple(int(s) for s in x.shape)
    d = _norm_axis(dim, len(shape))
    n = shape[d]
    out = []
    for i in range(n):
        idx = [slice(None)] * len(shape)
        idx[d] = i
        out.append(x[tuple(idx)])
    return tuple(out)


# ---------------------------------------------------------------------------
# diag / diag_embed / diagflat（自定义 backward）
# ---------------------------------------------------------------------------

def diag(input, diagonal=0):
    """torch.diag：1-D → 对角矩阵；2-D → 取对角线（1-D）。CUDA 走 R109 内核。"""
    x = _t(input)
    if _is_cuda(x):
        from . import _cuda
        rt = _cuda()
        shape = tuple(int(s) for s in x.shape)
        k = int(diagonal)
        need = bool(x.requires_grad)
        if len(shape) == 1:
            n = shape[0]
            m = n + abs(k)
            buf = rt.diag_1d(x._gpu, k)
            out = Tensor._from_gpu(buf, requires_grad=need, _parents=(x,) if need else ())
            if need:
                def bw(g, grads):
                    _acc(grads, x, rt.diag_1d_bwd(g, n, k, m))
                out._backward = bw
            return out
        if len(shape) == 2:
            rows, cols = shape
            L = max(0, min(rows, cols - k) if k >= 0 else min(rows + k, cols))
            buf = rt.diag_2d(x._gpu, k, L, rows, cols)
            out = Tensor._from_gpu(buf, requires_grad=need, _parents=(x,) if need else ())
            if need:
                def bw2(g, grads):
                    _acc(grads, x, rt.diag_2d_bwd(g, k, rows, cols, L))
                out._backward = bw2
            return out
        raise RuntimeError("diag: 只支持 1-D 或 2-D 输入（收到 %dD）" % len(shape)
                           + "。修法：先 flatten/reshape")
    _require_cpu(x)
    a = np.asarray(x.data if isinstance(x, Tensor) else x, dtype=np.float32)
    if a.ndim == 1:
        n = a.shape[0]
        y = np.diag(a, k=int(diagonal)).astype(np.float32)
    elif a.ndim == 2:
        y = np.diag(a, k=int(diagonal)).astype(np.float32)
    else:
        raise RuntimeError("diag: 只支持 1-D 或 2-D 输入（收到 %dD）" % a.ndim
                           + "。修法：先 flatten/reshape")
    need = bool(isinstance(x, Tensor) and x.requires_grad)
    out = Tensor(np.ascontiguousarray(y), requires_grad=need, _parents=(x,) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g, np.float32)
            if a.ndim == 1:
                dx = np.diag(gg, k=int(diagonal)).astype(np.float32)
            else:
                dx = np.diag(gg, k=int(diagonal)).astype(np.float32)
                if dx.ndim == 0:
                    dx = np.array(dx, dtype=np.float32)
            _acc(grads, x, dx.reshape(a.shape).astype(np.float32))
        out._backward = bw
    return out


def diag_embed(input, offset=0, dim1=-2, dim2=-1):
    """torch.diag_embed：对最后两维生成对角嵌入（前导维保留）。CUDA 走 R109 内核。"""
    x = _t(input)
    if _is_cuda(x):
        from . import _cuda
        rt = _cuda()
        shape = tuple(int(s) for s in x.shape)
        if len(shape) < 1:
            raise RuntimeError("diag_embed: 至少 1 维输入" + "。修法：传入向量或批量向量")
        n = shape[-1]
        lead = shape[:-1]
        k = int(offset)
        m = n + abs(k)
        out_shape = lead + (m, m)
        buf = rt.diag_embed(x._gpu, n, k, m, out_shape)
        need = bool(x.requires_grad)
        out = Tensor._from_gpu(buf, requires_grad=need, _parents=(x,) if need else ())
        if need:
            def bw(g, grads):
                _acc(grads, x, rt.diag_embed_bwd(g, shape, n, k, m))
            out._backward = bw
        return out
    _require_cpu(x)
    a = np.asarray(x.data if isinstance(x, Tensor) else x, dtype=np.float32)
    nd = a.ndim
    if nd < 1:
        raise RuntimeError("diag_embed: 至少 1 维输入" + "。修法：传入向量或批量向量")
    lead = a.shape[:-1]
    n = a.shape[-1]
    off = int(offset)
    m = n + abs(off)
    y = np.zeros(lead + (m, m), dtype=np.float32)
    i = np.arange(n)
    if off >= 0:
        y[..., i, i + off] = a
    else:
        y[..., i - off, i] = a
    need = bool(isinstance(x, Tensor) and x.requires_grad)
    out = Tensor(y, requires_grad=need, _parents=(x,) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g, np.float32)
            if off >= 0:
                dx = gg[..., i, i + off].astype(np.float32)
            else:
                dx = gg[..., i - off, i].astype(np.float32)
            _acc(grads, x, dx.astype(np.float32))
        out._backward = bw
    return out


def diagflat(input, offset=0):
    """torch.diagflat：先展平成一维再生成对角矩阵（CUDA 经 flatten + diag 内核）。"""
    x = _t(input)
    return diag(flatten(x), diagonal=offset)


# ---------------------------------------------------------------------------
# meshgrid
# ---------------------------------------------------------------------------

def meshgrid(*tensors, indexing=None):
    """torch.meshgrid：返回各输入广播到同一形状的网格张量列表。"""
    if len(tensors) == 0:
        raise RuntimeError("meshgrid: 至少需要一个张量" + "。修法：传入 1-D 坐标张量序列")
    ts = [_t(t) for t in tensors]
    for t in ts:
        if len(tuple(t.shape)) != 1:
            raise RuntimeError("meshgrid: 每个输入必须是 1-D（收到 shape %s）" % (tuple(t.shape),)
                               + "。修法：先 flatten 坐标张量")
    if indexing is None:
        indexing = "ij"
    idx = str(indexing).lower()
    if idx not in ("ij", "xy"):
        raise RuntimeError("meshgrid: indexing 只能是 'ij' 或 'xy'（收到 %r）" % (indexing,)
                           + "。修法：indexing='ij' 或 'xy'")
    n = len(ts)
    shapes = [tuple(t.shape) for t in ts]
    if idx == "xy" and n >= 2:
        order = [1, 0] + list(range(2, n))
        shapes = [shapes[order[k]] for k in range(n)]
    else:
        order = list(range(n))
    # expected output shape: all dims equal for each input? torch meshgrid broadcasts
    # all to common shape (each input must have same size along overlapping dims = 1-D)
    # for pure 1-D inputs, output shape is tuple(len(t) for t in tensors) (after xy swap)
    target = tuple(int(tuple(t.shape)[0]) for t in ts)
    if idx == "xy" and n >= 2:
        target = (target[1], target[0]) + target[2:]
    outs = []
    for k, t in enumerate(ts):
        s_len = int(tuple(t.shape)[0])
        r = target[k]
        grid = t.reshape((s_len,) + (1,) * (n - 1))
        # build shape where axis position for this input holds s_len (or r after xy swap)
        pos = order.index(k) if idx == "xy" and n >= 2 else k
        # shape with 1s elsewhere
        sh = [1] * n
        sh[pos] = s_len
        grid = t.reshape(tuple(sh))
        outs.append(grid)
    # broadcast each to target via reshape+expand: use addition with zeros instead for safety
    z = None
    for g in outs:
        if z is None:
            z = g * 0.0
        else:
            z = z + g * 0.0
    z = z.reshape(target) if tuple(z.shape) != target else z
    res = []
    for g in outs:
        # broadcast g to z's shape then take z*0 + g
        g2 = g + z * 0.0
        res.append(g2)
    return tuple(res)


# ---------------------------------------------------------------------------
# vstack / hstack / column_stack
# ---------------------------------------------------------------------------

def vstack(tensors):
    """torch.vstack：1-D 各自升成 (1,N) 再 dim=0 拼。"""
    import tgai_go.train as T
    ts = [_t(t) for t in tensors]
    ts = [t.reshape(1, -1) if len(tuple(t.shape)) == 1 else t for t in ts]
    return T.cat(ts, dim=0)


def hstack(tensors):
    """torch.hstack：1-D 按 dim=0 拼，其它按 dim=1 拼。"""
    import tgai_go.train as T
    ts = [_t(t) for t in tensors]
    if any(len(tuple(t.shape)) != 1 for t in ts):
        return T.cat(ts, dim=1)
    return T.cat(ts, dim=0)


def column_stack(tensors):
    """torch.column_stack：1-D 变列向量，2-D 直接拼，-D 按 dim=1 拼。"""
    import tgai_go.train as T
    ts = [_t(t) for t in tensors]
    out = []
    for t in ts:
        nd = len(tuple(t.shape))
        if nd == 1:
            out.append(t.reshape(-1, 1))
        elif nd == 2:
            out.append(t)
        else:
            out.append(t.reshape(tuple(t.shape)[0], -1))
    return T.cat(out, dim=1)


# ---------------------------------------------------------------------------
# rot90 / fliplr / flipud
# ---------------------------------------------------------------------------

def rot90(input, k=1, dims=(0, 1)):
    """torch.rot90：在 dims 平面内逆时针旋转 k 次（k 可为负）。"""
    import tgai_go.train as T
    x = _t(input)
    d0, d1 = int(dims[0]), int(dims[1])
    nd = len(tuple(x.shape))
    d0 = _norm_axis(d0, nd)
    d1 = _norm_axis(d1, nd)
    if d0 == d1:
        raise RuntimeError("rot90: dims 不能相同（收到 %r）" % (dims,)
                           + "。修法：传两个不同的维")
    k = int(k) % 4
    if k == 0:
        return x
    if k == 2:
        return _flip_dims(x, (d0, d1))
    def _swap(t):
        order = list(range(nd))
        order[d0], order[d1] = order[d1], order[d0]
        return t.permute(tuple(order))
    if k == 1:
        y = _flip_dims(x, (d1,))
        return _swap(y)
    # k == 3
    y = _flip_dims(x, (d0,))
    return _swap(y)


def fliplr(input):
    """torch.fliplr：翻转 dim 1（要求 >=2-D，与 torch 一致：非最后维）。"""
    import tgai_go.train as T
    x = _t(input)
    if len(tuple(x.shape)) < 2:
        raise RuntimeError("fliplr: 需要至少 2-D 输入（收到 %dD）" % len(tuple(x.shape))
                           + "。修法：先 reshape 成 >=2 维")
    return _flip_dims(x, 1)


def flipud(input):
    """torch.flipud：翻转 dim 0（要求 >=2-D，与 torch 一致）。"""
    import tgai_go.train as T
    x = _t(input)
    nd = len(tuple(x.shape))
    if nd < 2:
        raise RuntimeError("flipud: 需要至少 2-D 输入（收到 %dD）" % nd
                           + "。修法：先 reshape 成 >=2 维")
    return _flip_dims(x, 0)
