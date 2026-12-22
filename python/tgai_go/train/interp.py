# -*- coding: utf-8 -*-
"""Nearest-neighbour `F.interpolate` for 3D/4D/5D inputs (R52 / M2).

Supported modes: ``nearest`` and ``nearest-exact`` only; unsupported modes
(bilinear/bicubic/area/trilinear) raise explicitly (no silent fallback).
Semantics follow PyTorch:

* ``size`` given: nearest uses floor(i * in/out); nearest-exact uses
  floor((i+0.5) * in/out).
* ``scale_factor`` given, recompute_scale_factor not True: output=floor(in*sf);
  nearest uses floor(i / sf); nearest-exact uses floor((i+0.5) / sf).
* ``recompute_scale_factor=True``: ratio in/out is used with the size formula.

Implementation: build a flat gather index and call the existing differentiable
``indexing.gather_flat`` (CPU and CUDA paths; backward is scatter-add).
"""
import math

import numpy as np

from . import Tensor, _as_tensor

__all__ = ["interpolate", "Upsample"]


def _as_tuple(v, n, name):
    if isinstance(v, (tuple, list)):
        if len(v) != n:
            raise ValueError("%s 需要 %d 元组，收到 %r。修法：检查维度" % (name, n, v))
        return tuple(int(a) for a in v)
    return (int(v),) * n


def _as_float_tuple(v, n, name):
    if isinstance(v, (tuple, list)):
        if len(v) != n:
            raise ValueError("%s 需要 %d 元组，收到 %r。修法：检查维度" % (name, n, v))
        return tuple(float(a) for a in v)
    return (float(v),) * n


def interpolate(input, size=None, scale_factor=None, mode="nearest",
                align_corners=None, recompute_scale_factor=None, antialias=False):
    x = _as_tensor(input)
    if x.ndim not in (3, 4, 5):
        raise NotImplementedError("interpolate 只支持 3D/4D/5D 输入（N,C,*spatial），收到 shape=%s"
                                  % (x.shape,))
    if mode not in ("nearest", "nearest-exact"):
        raise NotImplementedError("interpolate 目前只支持 nearest / nearest-exact；收到 mode=%r。"
                                  "修法：bilinear/bicubic/area 等需另行实现，不能静默回退" % (mode,))
    if align_corners is not None:
        raise ValueError("nearest 模式不能设置 align_corners（PyT 同样报错）。修法：传 None")
    if antialias:
        raise NotImplementedError("interpolate antialias=True 尚未支持。修法：传 antialias=False")
    if (size is None) == (scale_factor is None):
        raise ValueError("interpolate 必须且只能传 size 或 scale_factor 之一。修法：二选一")
    spatial_in = tuple(int(v) for v in x.shape[2:])
    nd = len(spatial_in)
    N, C = int(x.shape[0]), int(x.shape[1])

    if size is not None:
        out_spatial = _as_tuple(size, nd, "size")
        if any(s <= 0 for s in out_spatial):
            raise ValueError("interpolate size 必须全为正，收到 %r" % (out_spatial,))
        ratios = [float(i) / float(o) for i, o in zip(spatial_in, out_spatial)]
        use_exact_scale = False
    else:
        sf = _as_float_tuple(scale_factor, nd, "scale_factor")
        if any(s <= 0 for s in sf):
            raise ValueError("interpolate scale_factor 必须全为正，收到 %r" % (sf,))
        out_spatial = tuple(max(1, int(math.floor(float(i) * float(s))))
                            for i, s in zip(spatial_in, sf))
        if recompute_scale_factor is True:
            ratios = [float(i) / float(o) for i, o in zip(spatial_in, out_spatial)]
            use_exact_scale = False
        else:
            ratios = [1.0 / float(s) for s in sf]
            use_exact_scale = True

    # per-spatial-dim source index arrays
    idxs = []
    for d, (in_s, out_s, r) in enumerate(zip(spatial_in, out_spatial, ratios)):
        i = np.arange(out_s, dtype=np.float64)
        if mode == "nearest-exact":
            src = np.floor((i + 0.5) * r)
        else:
            src = np.floor(i * r)
        src = np.clip(src.astype(np.int64), 0, in_s - 1)
        idxs.append(src)

    # combine into one flat index over x.reshape(-1): plane=(n*C+c), offset=spatial flat
    spatial_flat = np.zeros(out_spatial, dtype=np.int64)
    strides = []
    acc = 1
    for s in reversed(spatial_in):
        strides.append(acc)
        acc *= s
    strides = list(reversed(strides))
    for d in range(nd):
        sh = [1] * nd
        sh[d] = out_spatial[d]
        spatial_flat = spatial_flat + idxs[d].reshape(sh) * int(strides[d])
    plane = np.arange(N * C, dtype=np.int64).reshape((N * C,) + (1,) * nd)
    flat_idx = (plane * int(acc) + spatial_flat[None, ...]).reshape(-1)

    from .indexing import gather_flat
    y = gather_flat(x.reshape(-1), flat_idx)
    return y.reshape((N, C) + tuple(out_spatial))


class Upsample(object):
    """Minimal `torch.nn.Upsample` equivalent for nearest modes (R52 / M2)."""

    def __init__(self, size=None, scale_factor=None, mode="nearest", align_corners=None,
                 recompute_scale_factor=None):
        if (size is None) == (scale_factor is None):
            raise ValueError("Upsample 必须且只能传 size 或 scale_factor 之一")
        if mode not in ("nearest", "nearest-exact"):
            raise NotImplementedError("Upsample 目前只支持 nearest / nearest-exact；收到 %r" % (mode,))
        if align_corners is not None:
            raise ValueError("nearest 模式不能设置 align_corners")
        self.size, self.scale_factor = size, scale_factor
        self.mode, self.align_corners = mode, align_corners
        self.recompute_scale_factor = recompute_scale_factor

    def __call__(self, x):
        return interpolate(x, size=self.size, scale_factor=self.scale_factor, mode=self.mode,
                           align_corners=self.align_corners,
                           recompute_scale_factor=self.recompute_scale_factor)
