# -*- coding: utf-8 -*-
"""R226 — 一批常用 PyTorch 对齐算子（组合实现 → 前向/反向都走现有 autograd）.

新增：hardsigmoid / hardswish / softsign / reciprocal / threshold / glu /
lerp / hypot / pixel_shuffle / pixel_unshuffle / channel_shuffle /
reflection_pad1d / reflection_pad2d / replication_pad1d / replication_pad2d /
adaptive_avg_pool2d。

全部用已有 Tensor 算子组合（reshape/permute/split/narrow/where/mean/clamp/pad…），
因此 CPU 与 CUDA 都有前向 + 梯度（autograd 现有语义）。
对照：torch 2.13 CPU（torch.nn.functional / torch.*）。

R249：原生快路径改为经 `ops_provider`（`native.*` cuda provider）解析；
当前后端没有对应 provider 时返回 None 走本文件的组合实现。CPU 路径不变。
"""
import numpy as np

from . import Tensor, _as_tensor

__all__ = [
    "hardsigmoid", "hardswish", "softsign", "reciprocal", "threshold", "glu",
    "lerp", "hypot", "pixel_shuffle", "pixel_unshuffle", "channel_shuffle",
    "reflection_pad1d", "reflection_pad2d", "replication_pad1d",
    "replication_pad2d", "adaptive_avg_pool2d",
]


def _native_provider_call(op_name, *args, **kwargs):
    """R249: 扩展算子 → provider（如 ``native.unary``）；无 provider 返回 None。

    原生内核不可用/不适用时 provider 自身也返回 None；两条路径都由调用方
    继续走下面的组合实现，因此 CPU/非 CUDA 行为与迁移前一致。
    """
    from . import ops_provider as _ops_provider
    fn = _ops_provider.resolve(op_name)
    if fn is None:
        return None
    return fn(*args, **kwargs)


def hardsigmoid(input):
    """F.hardsigmoid: -3<x<3 → x/6+0.5；x<=-3 → 0；x>=3 → 1。

    边界点（x=±3）的梯度按 torch：**0**（torch 的 hardsigmoid 反向只在严格内部给 1/6）。
    R230：改为 relu6(x+3)/6 —— 原生激活内核（CUDA 快 ~50×），relu6 在 0/6 边界梯度=0，
    值与边界梯度都和 torch 2.13 一致（R226 的 where 版要比较→D2H→h2d，1M 元素 21 ms）。
    """
    x = _as_tensor(input)
    if getattr(x, "device", "cpu") == "cuda":
        res = _native_provider_call("native.unary", "hardsigmoid", x)
        if res is not None:
            return res
    from . import relu6 as _relu6
    return _relu6(x + 3.0) * (1.0 / 6.0)


def hardswish(input):
    """F.hardswish: x * relu6(x+3) / 6（边界梯度同 torch 2.13：x=-3→0, x=+3→1）。"""
    x = _as_tensor(input)
    if getattr(x, "device", "cpu") == "cuda":
        res = _native_provider_call("native.unary", "hardswish", x)
        if res is not None:
            return res
    from . import relu6 as _relu6
    return x * (_relu6(x + 3.0) * (1.0 / 6.0))


def softsign(input):
    """F.softsign: x / (1 + |x|)。"""
    x = _as_tensor(input)
    if getattr(x, "device", "cpu") == "cuda":
        res = _native_provider_call("native.unary", "softsign", x)
        if res is not None:
            return res
    return x / (1.0 + x.abs())


def reciprocal(input):
    """torch.reciprocal: 1/x（用 ones_like(x)/x，避免 float/Tensor 混用 CPU+CUDA 报错）。"""
    x = _as_tensor(input)
    if getattr(x, "device", "cpu") == "cuda":
        res = _native_provider_call("native.unary", "reciprocal", x)
        if res is not None:
            return res
    from . import ones_like as _ones_like
    return _ones_like(x) / x


def threshold(input, threshold, value):
    """F.threshold: x > threshold ? x : value（严格大于；边界点取 value）。"""
    x = _as_tensor(input)
    if getattr(x, "device", "cpu") == "cuda":
        res = _native_provider_call("native.unary", "threshold", x,
                                    thr=float(threshold), value=float(value))
        if res is not None:
            return res
    return _where_scalar(x > float(threshold), x, float(value))


def _where_scalar(cond, x, value):
    from . import where as _where, full as _full
    # where(cond, x, scalar)：直接借用 T.where 的标量广播（已对拍过）。
    return _where(cond, x, value)


def glu(input, dim=-1):
    """F.glu: 沿 dim 对半切 → a * sigmoid(b)。"""
    x = _as_tensor(input)
    nd = x.ndim
    d = int(dim)
    if d < 0:
        d += nd
    if d < 0 or d >= nd:
        raise IndexError("glu: dim %r 越界（ndim=%d）" % (dim, nd))
    size = int(x.shape[d])
    if size % 2:
        raise ValueError("glu: dim %d 大小 %d 必须为偶数" % (d, size))
    if getattr(x, "device", "cpu") == "cuda":
        # R235: 原生 glu 内核（fwd+bwd 各一次发射）
        _res = _native_provider_call("native.glu", x, d)
        if _res is not None:
            return _res
    half = size // 2
    a, b = _split_half(x, d, half)
    return a * b.sigmoid()


def _split_half(x, d, half):
    from . import split as _split
    parts = _split(x, half, dim=d)
    return parts[0], parts[1]


def lerp(start, end, weight):
    """torch.lerp: start + weight*(end-start)（weight 可为标量或同形张量）。"""
    a = _as_tensor(start)
    b = _as_tensor(end)
    if isinstance(weight, (int, float, np.number)):
        return a + float(weight) * (b - a)
    w = _as_tensor(weight)
    return a + w * (b - a)


def hypot(input, other):
    """torch.hypot: sqrt(x^2 + y^2)。"""
    a = _as_tensor(input)
    b = _as_tensor(other)
    return (a * a + b * b).sqrt()


def pixel_shuffle(input, upscale_factor):
    """F.pixel_shuffle: (N, C*r^2, H, W) -> (N, C, H*r, W*r)。"""
    x = _as_tensor(input)
    r = int(upscale_factor)
    if r < 1:
        raise ValueError("pixel_shuffle: upscale_factor 必须 >= 1，收到 %r" % (upscale_factor,))
    if x.ndim != 4:
        raise ValueError("pixel_shuffle: 需要 4D (N,C,H,W)，收到 ndim=%d" % x.ndim)
    N, C, H, W = (int(s) for s in x.shape)
    if C % (r * r):
        raise ValueError("pixel_shuffle: C=%d 不能被 r^2=%d 整除" % (C, r * r))
    c2 = C // (r * r)
    return (x.reshape(N, c2, r, r, H, W)
             .permute(0, 1, 4, 2, 5, 3)
             .reshape(N, c2, H * r, W * r))


def pixel_unshuffle(input, downscale_factor):
    """F.pixel_unshuffle: (N, C, H*r, W*r) -> (N, C*r^2, H, W)。"""
    x = _as_tensor(input)
    r = int(downscale_factor)
    if r < 1:
        raise ValueError("pixel_unshuffle: downscale_factor 必须 >= 1，收到 %r"
                         % (downscale_factor,))
    if x.ndim != 4:
        raise ValueError("pixel_unshuffle: 需要 4D (N,C,H,W)，收到 ndim=%d" % x.ndim)
    N, C, H, W = (int(s) for s in x.shape)
    if H % r or W % r:
        raise ValueError("pixel_unshuffle: H=%d, W=%d 必须能被 r=%d 整除" % (H, W, r))
    return (x.reshape(N, C, H // r, r, W // r, r)
             .permute(0, 1, 3, 5, 2, 4)
             .reshape(N, C * r * r, H // r, W // r))


def channel_shuffle(input, groups):
    """F.channel_shuffle: (N, C, H, W) → 按 groups 交错通道。"""
    x = _as_tensor(input)
    g = int(groups)
    if g < 1:
        raise ValueError("channel_shuffle: groups 必须 >= 1，收到 %r" % (groups,))
    if x.ndim != 4:
        raise ValueError("channel_shuffle: 需要 4D (N,C,H,W)，收到 ndim=%d" % x.ndim)
    N, C, H, W = (int(s) for s in x.shape)
    if C % g:
        raise ValueError("channel_shuffle: C=%d 不能被 groups=%d 整除" % (C, g))
    return (x.reshape(N, g, C // g, H, W)
             .permute(0, 2, 1, 3, 4)
             .reshape(N, C, H, W))


def reflection_pad1d(input, padding):
    """F.reflection_pad1d: padding=(left, right)，输入 (N,C,L) 或 (C,L)。"""
    x = _as_tensor(input)
    if len(padding) != 2:
        raise ValueError("reflection_pad1d: padding 需要 2 元组 (left,right)，收到 %r"
                         % (padding,))
    return _pad(x, tuple(int(p) for p in padding), "reflect")


def reflection_pad2d(input, padding):
    """F.reflection_pad2d: padding=(left, right, top, bottom)，输入 (N,C,H,W)。"""
    x = _as_tensor(input)
    if len(padding) != 4:
        raise ValueError("reflection_pad2d: padding 需要 4 元组，收到 %r" % (padding,))
    return _pad(x, tuple(int(p) for p in padding), "reflect")


def replication_pad1d(input, padding):
    """F.replication_pad1d: 边缘复制 padding。"""
    x = _as_tensor(input)
    if len(padding) != 2:
        raise ValueError("replication_pad1d: padding 需要 2 元组，收到 %r" % (padding,))
    return _pad(x, tuple(int(p) for p in padding), "replicate")


def replication_pad2d(input, padding):
    """F.replication_pad2d: 边缘复制 padding。"""
    x = _as_tensor(input)
    if len(padding) != 4:
        raise ValueError("replication_pad2d: padding 需要 4 元组，收到 %r" % (padding,))
    return _pad(x, tuple(int(p) for p in padding), "replicate")


def _pad(x, padding, mode):
    """reflect / replicate 的快速实现（R230）：用 slice+flip/cat 沿各维拼接，
    避免 T.pad 的 gather_flat 大索引（CUDA 上 35× 慢 → ~2-3×）。语义对齐 torch。
    """
    from . import (cat as _cat, flip as _flip)
    x = _as_tensor(x)
    nd = x.ndim
    p = [int(v) for v in padding]
    if len(p) % 2:
        raise ValueError("pad 长度必须为偶数（每维 left,right），收到 %r" % (padding,))
    k = len(p) // 2
    if k > nd:
        raise ValueError("pad 长度 %d 超过输入维度 %d 的两倍上限" % (len(p), nd))
    by_dim = {nd - 1 - i: (p[2 * i], p[2 * i + 1]) for i in range(k)}
    if getattr(x, "device", "cpu") == "cuda" and mode in ("reflect", "replicate") \
            and k in (1, 2):
        # R235: 原生 pad 内核（1D 经 H=1 视图复用 2D；非法参数/高阶返回 None 回退旧路径）
        _res = _native_provider_call("native.pad", x, tuple(p), mode)
        if _res is not None:
            return _res
    for dim, (l, r) in by_dim.items():
        n = int(x.shape[dim])
        if l == 0 and r == 0:
            continue
        if l < 0 or r < 0:
            raise NotImplementedError("%s 模式暂不支持负 padding；收到 %r" % (mode, padding))
        if mode == "reflect":
            if l >= n or r >= n:
                raise ValueError("reflect padding 必须小于对应输入维度（dim=%d n=%d pad=%r）"
                                 % (dim, n, (l, r)))
            parts = []
            if l:
                sl = [slice(None)] * x.ndim
                sl[dim] = slice(1, l + 1)
                parts.append(_flip(x[tuple(sl)], dims=(dim,)))
            parts.append(x)
            if r:
                sl = [slice(None)] * x.ndim
                sl[dim] = slice(n - r - 1, n - 1)
                parts.append(_flip(x[tuple(sl)], dims=(dim,)))
            if len(parts) > 1:
                x = _cat(parts, dim=dim)
        elif mode == "replicate":
            parts = []
            if l:
                sl = [slice(None)] * x.ndim
                sl[dim] = slice(0, 1)
                edge = x[tuple(sl)]
                parts.extend([edge] * l)
            parts.append(x)
            if r:
                sl = [slice(None)] * x.ndim
                sl[dim] = slice(n - 1, n)
                edge = x[tuple(sl)]
                parts.extend([edge] * r)
            if len(parts) > 1:
                x = _cat(parts, dim=dim)
        else:
            from . import pad as _pad_fn
            return _pad_fn(x, padding, mode=mode)
    return x


def adaptive_avg_pool2d(input, output_size):
    """F.adaptive_avg_pool2d: 自适应平均池化（窗口 [floor(i*H/oh), ceil((i+1)*H/oh))）。"""
    x = _as_tensor(input)
    if x.ndim != 4:
        raise ValueError("adaptive_avg_pool2d: 需要 4D (N,C,H,W)，收到 ndim=%d" % x.ndim)
    H, W = int(x.shape[2]), int(x.shape[3])
    if isinstance(output_size, (tuple, list)):
        oh, ow = output_size
    else:
        oh = ow = output_size
    oh = H if oh is None else int(oh)
    ow = W if ow is None else int(ow)
    if oh <= 0 or ow <= 0:
        raise ValueError("adaptive_avg_pool2d: 输出尺寸必须为正，收到 %r" % (output_size,))
    # R230: 改为 gather 版（窗口索引/权重按 shape 缓存）；旧逐 cell narrow+mean 在
    # 28×28 输出上要 ~800 次算子调用（interpolate area 270 ms → 现 ~几 ms）。
    from .vision_video_ops import _adaptive_avg_pool_gather
    return _adaptive_avg_pool_gather(x, (oh, ow))
