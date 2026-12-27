# -*- coding: utf-8 -*-
"""`F.pad` (constant / reflect / replicate / circular) — R52 / M2.

Generic N-D pad over the trailing dims of an ORV tensor.  `pad` follows the
PyTorch order: (left, right) for the last dim, then second-last, ... .
Constant mode supports negative padding (cropping) and arbitrary value; the
other modes implement positive padding with PyTorch index semantics.
Differentiable via `indexing.gather_flat` (CPU + CUDA); constant pad uses a
float mask so padded positions contribute zero gradient.
"""
import numpy as np

from . import _as_tensor
from .indexing import gather_flat

__all__ = ["pad"]


def pad(input, pad, mode="constant", value=None):
    x = _as_tensor(input)
    if mode not in ("constant", "reflect", "replicate", "circular"):
        raise NotImplementedError("F.pad 支持 constant/reflect/replicate/circular，收到 mode=%r"
                                  % (mode,))
    p = [int(v) for v in pad]
    if len(p) % 2:
        raise ValueError("pad 长度必须为偶数（每维 left,right），收到 %r" % (pad,))
    k = len(p) // 2
    nd = x.ndim
    if k > nd:
        raise ValueError("pad 长度 %d 超过输入维度 %d 的两倍上限" % (len(p), nd))
    by_dim = {nd - 1 - i: (p[2 * i], p[2 * i + 1]) for i in range(k)}
    if mode != "constant" and any(l < 0 or r < 0 for l, r in by_dim.values()):
        raise NotImplementedError("%s 模式暂不支持负 padding（constant 支持裁剪）；收到 %r"
                                  % (mode, pad))
    if mode in ("reflect", "replicate") and k in (1, 2) \
            and getattr(x, "device", "cpu") == "cuda":
        # R235: 原生 pad 内核（尾 1/2 维 reflect/replicate；高阶或非法参数回退通用实现）
        from .native_kernels import pad as _native_pad
        _res = _native_pad(x, tuple(p), mode)
        if _res is not None:
            return _res
    out_shape = []
    srcs = []
    mask = None
    for d in range(nd):
        n = int(x.shape[d])
        l, r = by_dim.get(d, (0, 0))
        out_n = n + l + r
        if out_n < 0:
            raise ValueError("pad 后 dim %d 长度为负（input=%d, pad=%r）" % (d, n, (l, r)))
        j = np.arange(out_n, dtype=np.int64)
        if mode == "constant":
            orig = j - l
            valid = (orig >= 0) & (orig < n)
            src = np.clip(orig, 0, max(n - 1, 0))
        elif mode == "replicate":
            src = np.clip(j - l, 0, n - 1) if n > 0 else j
        elif mode == "circular":
            if n <= 0:
                raise ValueError("circular pad 需要非空 dim %d" % d)
            src = (j - l) % n
        else:  # reflect
            if (l >= n or r >= n) and n > 1:
                raise ValueError("reflect padding 必须小于对应输入维度（dim=%d n=%d pad=%r）"
                                 % (d, n, (l, r)))
            idx = j - l
            src = idx.copy()
            neg = idx < 0
            src[neg] = -idx[neg]
            big = src >= n
            src[big] = 2 * (n - 1) - src[big]
            src = np.clip(src, 0, n - 1)
        out_shape.append(out_n)
        srcs.append(src)
    # masks per dim need to be multiplied separately (handled below)
    if mode == "constant":
        mask = np.ones(out_shape, dtype=np.float32)
        for d in range(nd):
            n = int(x.shape[d])
            l, r = by_dim.get(d, (0, 0))
            if l or r:
                j = np.arange(out_shape[d], dtype=np.int64)
                orig = j - l
                m = ((orig >= 0) & (orig < n)).astype(np.float32)
                sh = [1] * nd
                sh[d] = out_shape[d]
                mask = mask * m.reshape(sh)
    strides = []
    acc = 1
    for s in reversed(x.shape):
        strides.append(acc)
        acc *= int(s)
    strides = list(reversed(strides))
    spatial_flat = np.zeros(out_shape, dtype=np.int64)
    for d in range(nd):
        sh = [1] * nd
        sh[d] = out_shape[d]
        spatial_flat = spatial_flat + srcs[d].reshape(sh) * int(strides[d])
    y = gather_flat(x.reshape(-1), spatial_flat.reshape(-1)).reshape(tuple(out_shape))
    if mode == "constant":
        mt = _as_tensor(mask).to(x.device)
        y = y * mt
        val = 0.0 if value is None else float(value)
        if val != 0.0:
            y = y + (_as_tensor(1.0 - mask).to(x.device)) * val
    return y
