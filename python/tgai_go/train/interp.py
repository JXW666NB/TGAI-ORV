# -*- coding: utf-8 -*-
"""`F.interpolate` for 3D/4D/5D inputs: nearest, nearest-exact, linear, bilinear, trilinear, bicubic (4D).

R52 / M2. Semantics follow PyTorch:
* mode ``linear`` is for 3D (N,C,L), ``bilinear`` for 4D (N,C,H,W), ``trilinear``
  for 5D (N,C,D,H,W), ``nearest`` / ``nearest-exact`` for any of 3D/4D/5D.
* ``align_corners``: only valid for linear modes (PyT errors for nearest);
  default None -> False.
* ``size`` given: coordinates use in/out scale.
* ``scale_factor`` given with recompute_scale_factor not True: uses 1/sf
  (PyT behavior); with recompute_scale_factor=True uses in/out; output size is
  floor(in*sf).
* nearest: floor(i * scale); nearest-exact: floor((i+0.5) * scale).
* linear modes (align_corners=False): src = (i+0.5)*scale - 0.5; (True):
  src = i*(in-1)/(out-1); linearly interpolate 2^n corners.

Implementation: flat gather indices + `indexing.gather_flat` (differentiable;
CPU and CUDA paths).  Non-optimal (2^nd gathers + weight multiplies); first
correctness, then optimize.  area (4D) == adaptive_avg_pool2d.  Unsupported modes
(lanczos/...) and antialias=True error.
"""
import itertools
import math

import numpy as np

from . import Tensor, _as_tensor
from . import nn as _nn

__all__ = ["interpolate", "Upsample"]

_LINEAR_ND = {"linear": 1, "bilinear": 2, "trilinear": 3}
_NEAREST = ("nearest", "nearest-exact")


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
    nd = x.ndim - 2
    if mode in _LINEAR_ND:
        if _LINEAR_ND[mode] != nd:
            raise ValueError("interpolate mode=%r 需要 %dD input（N,C,*spatial），收到 ndim=%d。"
                             "修法：3D→linear、4D→bilinear、5D→trilinear"
                             % (mode, _LINEAR_ND[mode] + 2, x.ndim))
    elif mode == "bicubic":
        if nd != 2:
            raise ValueError("interpolate mode='bicubic' 只支持 4D (N,C,H,W) 输入，收到 ndim=%d"
                             % x.ndim)
    elif mode == "area":
        if nd != 2:
            raise NotImplementedError("interpolate mode='area' 目前只支持 4D (N,C,H,W)，收到 ndim=%d"
                                      % x.ndim)
    elif mode not in _NEAREST:
        raise NotImplementedError("interpolate 只支持 nearest / nearest-exact / linear / "
                                  "bilinear / trilinear / bicubic(4D) / area(4D)；收到 mode=%r"
                                  % (mode,))
    if antialias:
        raise NotImplementedError("interpolate antialias=True 尚未支持。修法：传 antialias=False")
    if mode in _NEAREST and align_corners is not None:
        raise ValueError("nearest 模式不能设置 align_corners（PyT 同样报错）。修法：传 None")
    if mode == "area" and align_corners is not None:
        raise ValueError("area 模式不能设置 align_corners（PyT 同样报错）。修法：传 None")
    if (size is None) == (scale_factor is None):
        raise ValueError("interpolate 必须且只能传 size 或 scale_factor 之一。修法：二选一")
    spatial_in = tuple(int(v) for v in x.shape[2:])
    N, C = int(x.shape[0]), int(x.shape[1])
    sf = None

    if size is not None:
        out_spatial = _as_tuple(size, nd, "size")
        if any(s <= 0 for s in out_spatial):
            raise ValueError("interpolate size 必须全为正，收到 %r" % (out_spatial,))
        ratios = [float(i) / float(o) for i, o in zip(spatial_in, out_spatial)]
    else:
        sf = _as_float_tuple(scale_factor, nd, "scale_factor")
        if any(s <= 0 for s in sf):
            raise ValueError("interpolate scale_factor 必须全为正，收到 %r" % (sf,))
        out_spatial = tuple(max(1, int(math.floor(float(i) * float(s))))
                            for i, s in zip(spatial_in, sf))
        if recompute_scale_factor is True:
            ratios = [float(i) / float(o) for i, o in zip(spatial_in, out_spatial)]
        else:
            ratios = [1.0 / float(s) for s in sf]

    strides = []
    acc = 1
    for s in reversed(spatial_in):
        strides.append(acc)
        acc *= s
    strides = list(reversed(strides))
    plane = np.arange(N * C, dtype=np.int64).reshape((N * C,) + (1,) * nd) * int(acc)
    from .indexing import gather_flat

    if mode == "area":
        # PyTorch: area == adaptive_avg_pool{1,2,3}d（本实现只支持 4D）。
        from . import adaptive_avg_pool2d as _aap
        return _aap(x, tuple(out_spatial))

    if mode in _LINEAR_ND:
        ac = bool(align_corners) if align_corners is not None else False
        coords = []
        for d, (in_s, out_s) in enumerate(zip(spatial_in, out_spatial)):
            if ac:
                sc = (float(in_s - 1) / float(out_s - 1)) if out_s > 1 else 0.0
            else:
                sc = (1.0 / sf[d]) if (sf is not None and recompute_scale_factor is not True) \
                    else (float(in_s) / float(out_s))
            i = np.arange(out_s, dtype=np.float64)
            src = (i * sc) if ac else ((i + 0.5) * sc - 0.5)
            src = np.clip(src, 0.0, float(in_s - 1))
            i0 = np.floor(src).astype(np.int64)
            i1 = np.minimum(i0 + 1, in_s - 1)
            w1 = (src - i0).astype(np.float32)
            coords.append((i0, i1, w1))
        out = None
        for bits in itertools.product((0, 1), repeat=nd):
            spatial_flat = np.zeros(out_spatial, dtype=np.int64)
            weight = np.ones(out_spatial, dtype=np.float32)
            for d, bit in enumerate(bits):
                sh = [1] * nd
                sh[d] = out_spatial[d]
                idx = coords[d][1] if bit else coords[d][0]
                w = coords[d][2] if bit else (1.0 - coords[d][2])
                spatial_flat = spatial_flat + idx.reshape(sh) * int(strides[d])
                weight = weight * w.reshape(sh)
            flat_idx = (plane + spatial_flat[None, ...]).reshape(-1)
            yy = gather_flat(x.reshape(-1), flat_idx).reshape((N, C) + tuple(out_spatial))
            wt = _as_tensor(weight.reshape((1, 1) + tuple(out_spatial))).to(x.device)
            term = yy * wt
            out = term if out is None else out + term
        return out

    if mode == "bicubic":
        # PyTorch bicubic (4D only): 4-tap cubic convolution, A=-0.75.
        # src = (i+0.5)*sc - 0.5 (align_corners=False) — NOT clamped to >=0 for
        # cubic; negative floor() is fine because the 4 taps are clipped.
        ac = bool(align_corners) if align_corners is not None else False
        # R236: 原生可分离两趟 bicubic 内核（CUDA f32）；不适用时回退下方组合实现
        if getattr(x, "device", "cpu") == "cuda":
            from .native_kernels import bicubic2d as _native_bicubic
            _scales = []
            for d, (in_s, out_s) in enumerate(zip(spatial_in, out_spatial)):
                if ac:
                    _sc = (float(in_s - 1) / float(out_s - 1)) if out_s > 1 else 0.0
                else:
                    _sc = (1.0 / sf[d]) if (sf is not None and recompute_scale_factor is not True) \
                        else (float(in_s) / float(out_s))
                _scales.append(_sc)
            _res = _native_bicubic(x, out_spatial[0], out_spatial[1],
                                   _scales[0], _scales[1], ac)
            if _res is not None:
                return _res
        A = -0.75
        cs = []
        for d, (in_s, out_s) in enumerate(zip(spatial_in, out_spatial)):
            if ac:
                sc = (float(in_s - 1) / float(out_s - 1)) if out_s > 1 else 0.0
            else:
                sc = (1.0 / sf[d]) if (sf is not None and recompute_scale_factor is not True) \
                    else (float(in_s) / float(out_s))
            i = np.arange(out_s, dtype=np.float64)
            src = (i * sc) if ac else ((i + 0.5) * sc - 0.5)
            i0 = np.floor(src).astype(np.int64)
            frac = src - i0
            idx = [np.clip(i0 - 1, 0, in_s - 1), np.clip(i0, 0, in_s - 1),
                   np.clip(i0 + 1, 0, in_s - 1), np.clip(i0 + 2, 0, in_s - 1)]
            # PyTorch: cubic_convolution1(x)=((A+2)x-(A+3))x^2+1
            #          cubic_convolution2(x)=((Ax-5A)x+8A)x-4A
            c1 = lambda z: ((A + 2.0) * z - (A + 3.0)) * z * z + 1.0
            c2 = lambda z: ((A * z - 5.0 * A) * z + 8.0 * A) * z - 4.0 * A
            w = [c2(frac + 1.0), c1(frac), c1(1.0 - frac), c2(2.0 - frac)]
            cs.append((idx, [np.asarray(ww, np.float32) for ww in w]))
        out = None
        for dh in range(4):
            for dw in range(4):
                idx_h, w_h = cs[0][0][dh], cs[0][1][dh]
                idx_w, w_w = cs[1][0][dw], cs[1][1][dw]
                spatial_flat = (idx_h[:, None] * int(strides[0])
                                + idx_w[None, :] * int(strides[1]))
                weight = (w_h[:, None] * w_w[None, :]).astype(np.float32)
                flat_idx = (plane + spatial_flat[None, ...]).reshape(-1)
                yy = gather_flat(x.reshape(-1), flat_idx).reshape((N, C) + tuple(out_spatial))
                wt = _as_tensor(weight.reshape((1, 1) + tuple(out_spatial))).to(x.device)
                term = yy * wt
                out = term if out is None else out + term
        return out

    # nearest / nearest-exact
    idxs = []
    for d, (in_s, out_s, r) in enumerate(zip(spatial_in, out_spatial, ratios)):
        i = np.arange(out_s, dtype=np.float64)
        if mode == "nearest-exact":
            src = np.floor((i + 0.5) * r)
        else:
            src = np.floor(i * r)
        src = np.clip(src.astype(np.int64), 0, in_s - 1)
        idxs.append(src)
    spatial_flat = np.zeros(out_spatial, dtype=np.int64)
    for d in range(nd):
        sh = [1] * nd
        sh[d] = out_spatial[d]
        spatial_flat = spatial_flat + idxs[d].reshape(sh) * int(strides[d])
    flat_idx = (plane + spatial_flat[None, ...]).reshape(-1)
    y = gather_flat(x.reshape(-1), flat_idx)
    return y.reshape((N, C) + tuple(out_spatial))


class Upsample(_nn.Module):
    """Minimal `torch.nn.Upsample` equivalent (nearest/nearest-exact/linear/bilinear/trilinear)."""

    def __init__(self, size=None, scale_factor=None, mode="nearest", align_corners=None,
                 recompute_scale_factor=None):
        super().__init__()
        if (size is None) == (scale_factor is None):
            raise ValueError("Upsample 必须且只能传 size 或 scale_factor 之一")
        if mode not in _NEAREST and mode not in _LINEAR_ND and mode != "bicubic":
            raise NotImplementedError("Upsample 不支持 mode=%r" % (mode,))
        if mode in _NEAREST and align_corners is not None:
            raise ValueError("nearest 模式不能设置 align_corners")
        self.size, self.scale_factor = size, scale_factor
        self.mode, self.align_corners = mode, align_corners
        self.recompute_scale_factor = recompute_scale_factor

    def forward(self, x):
        return interpolate(x, size=self.size, scale_factor=self.scale_factor, mode=self.mode,
                           align_corners=self.align_corners,
                           recompute_scale_factor=self.recompute_scale_factor)
