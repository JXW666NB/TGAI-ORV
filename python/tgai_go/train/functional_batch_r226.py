# -*- coding: utf-8 -*-
"""R226 — 一批常用 PyTorch 对齐算子（组合实现 → 前向/反向都走现有 autograd）.

新增：hardsigmoid / hardswish / softsign / reciprocal / threshold / glu /
lerp / hypot / pixel_shuffle / pixel_unshuffle / channel_shuffle /
reflection_pad1d / reflection_pad2d / replication_pad1d / replication_pad2d /
adaptive_avg_pool2d。

全部用已有 Tensor 算子组合（reshape/permute/split/narrow/where/mean/clamp/pad…），
因此 CPU 与 CUDA 都有前向 + 梯度（autograd 现有语义）。
对照：torch 2.13 CPU（torch.nn.functional / torch.*）。
"""
import numpy as np

from . import Tensor, _as_tensor

__all__ = [
    "hardsigmoid", "hardswish", "softsign", "reciprocal", "threshold", "glu",
    "lerp", "hypot", "pixel_shuffle", "pixel_unshuffle", "channel_shuffle",
    "reflection_pad1d", "reflection_pad2d", "replication_pad1d",
    "replication_pad2d", "adaptive_avg_pool2d",
]


def hardsigmoid(input):
    """F.hardsigmoid: -3<x<3 → x/6+0.5；x<=-3 → 0；x>=3 → 1。

    边界点（x=±3）的梯度按 torch：**0**（torch 的 hardsigmoid 反向只在严格内部给 1/6）。
    用 where 分层实现（而不是 clamp），这样边界梯度与 torch 一致。
    """
    x = _as_tensor(input)
    from . import where as _where, zeros_like as _zeros_like
    inner = x * (1.0 / 6.0) + 0.5
    z = _zeros_like(x)
    return _where((x > -3.0) & (x < 3.0), inner,
                  _where(x <= -3.0, z, z + 1.0))


def hardswish(input):
    """F.hardswish: x * hardsigmoid(x)（边界梯度同 torch：x=±3 → 0 / 1）。"""
    x = _as_tensor(input)
    return x * hardsigmoid(x)


def softsign(input):
    """F.softsign: x / (1 + |x|)。"""
    x = _as_tensor(input)
    return x / (1.0 + x.abs())


def reciprocal(input):
    """torch.reciprocal: 1/x（用 ones_like(x)/x，避免 float/Tensor 混用 CPU+CUDA 报错）。"""
    x = _as_tensor(input)
    from . import ones_like as _ones_like
    return _ones_like(x) / x


def threshold(input, threshold, value):
    """F.threshold: x > threshold ? x : value（严格大于；边界点取 value）。"""
    x = _as_tensor(input)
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
    from . import pad as _pad_fn
    return _pad_fn(x, padding, mode=mode)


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
    from . import cat as _cat, narrow as _narrow
    row_blocks = []
    for i in range(oh):
        h0 = (i * H) // oh
        h1 = -((-(i + 1) * H) // oh)          # ceil((i+1)*H/oh)
        rowi = _narrow(x, 2, h0, h1 - h0)
        cells = []
        for j in range(ow):
            w0 = (j * W) // ow
            w1 = -((-(j + 1) * W) // ow)
            cell = _narrow(rowi, 3, w0, w1 - w0)
            # mean 不支持 tuple axis（CPU/CUDA 都只支持单轴）→ 两步单轴 mean
            cells.append(cell.mean(axis=3, keepdims=True).mean(axis=2, keepdims=True))
        row_blocks.append(_cat(cells, dim=3))
    return _cat(row_blocks, dim=2)
