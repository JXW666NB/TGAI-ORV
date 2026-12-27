# -*- coding: utf-8 -*-
"""R229 — 视觉/视频补批算子：全维池化（max/avg 1D/2D/3D）+ adaptive_avg_pool1d/3d +
instance_norm + conv_transpose1d（+ 对应 nn 模块）。

背景：TGAI V3 原生多模态要接图片/视频：
  * 视频/3D 特征：之前只有 Conv3d、MaxPool1d/2d、AvgPool1d/2d；没有 3D 池化、
    adaptive pool 1d/3d、functional 池化入口。
  * 图像/音频生成：ConvTranspose 只有 2D（DDSP/音频上采样要 ConvTranspose1d）。
  * 归一化：有 group_norm/layer_norm，缺 instance_norm（风格/图像常用）。

实现：组合已有算子（gather_flat / narrow / mean / cat / conv_transpose2d），
前向/反向走 ORV autograd（CPU/CUDA 共用）；对齐 PyTorch 2.13 CPU 语义。
"""
import numpy as np

from . import Tensor, _as_tensor, nn
from . import _acc

__all__ = [
    "max_pool1d", "max_pool2d", "max_pool3d", "avg_pool1d", "avg_pool2d", "avg_pool3d",
    "adaptive_avg_pool1d", "adaptive_avg_pool3d", "instance_norm", "conv_transpose1d",
    "MaxPool3d", "AvgPool3d", "InstanceNorm1d", "InstanceNorm2d", "InstanceNorm3d",
    "ConvTranspose1d",
]


def _single(v, name):
    if isinstance(v, (tuple, list)):
        if len(v) != 1:
            raise ValueError("%s 需要 1 元组，收到 %r" % (name, v))
        return int(v[0])
    return int(v)


def _triple(v, name):
    if isinstance(v, (tuple, list)):
        if len(v) != 3:
            raise ValueError("%s 需要 3 元组，收到 %r" % (name, v))
        return tuple(int(a) for a in v)
    return (int(v), int(v), int(v))


def _check_dilation(dilation, ndim, name):
    tup = _triple(dilation, name) if ndim == 3 else (
        (_single(dilation, name),) * ndim if ndim == 1 else
        (int(dilation[0]), int(dilation[1])) if isinstance(dilation, (tuple, list))
        else (int(dilation), int(dilation)))
    if any(d != 1 for d in tup):
        raise NotImplementedError("%s: 目前只支持 dilation=1（收到 %r）" % (name, dilation))


# ─────────────────────── 3D 池化（gather_flat 计划） ───────────────────────


_POOL3D_PLAN_CACHE = {}


def _pool_plan_3d(N, C, D, H, W, kd, kh, kw, sd, sh, sw, pd, ph, pw, ceil_mode=False):
    key = (int(N), int(C), int(D), int(H), int(W), int(kd), int(kh), int(kw),
           int(sd), int(sh), int(sw), int(pd), int(ph), int(pw), bool(ceil_mode))
    hit = _POOL3D_PLAN_CACHE.get(key)
    if hit is not None:
        return hit

    def out_size(n, k, s, p):
        if ceil_mode:
            o = -((-(n + 2 * p - k)) // s) + 1
            if o > 1 and (o - 1) * s >= n + p:
                o -= 1
            return o
        return (n + 2 * p - k) // s + 1
    od = out_size(D, kd, sd, pd)
    oh = out_size(H, kh, sh, ph)
    ow = out_size(W, kw, sw, pw)
    if od <= 0 or oh <= 0 or ow <= 0:
        raise ValueError("pool3d 输出尺寸非正（D=%d H=%d W=%d k=%d,%d,%d s=%d,%d,%d p=%d,%d,%d → %d,%d,%d）"
                         % (D, H, W, kd, kh, kw, sd, sh, sw, pd, ph, pw, od, oh, ow))
    # R230 向量化（numpy 广播）+ 计划缓存：原纯 Python 七重循环在大视频张量上不可用
    shp = (N, C, od, oh, ow, kd, kh, kw)
    n0 = np.arange(N, dtype=np.int64)[:, None, None, None, None, None, None, None]
    c0 = np.arange(C, dtype=np.int64)[None, :, None, None, None, None, None, None]
    o0 = np.arange(od, dtype=np.int64)[None, None, :, None, None, None, None, None]
    o1 = np.arange(oh, dtype=np.int64)[None, None, None, :, None, None, None, None]
    o2 = np.arange(ow, dtype=np.int64)[None, None, None, None, :, None, None, None]
    a = np.arange(kd, dtype=np.int64)[None, None, None, None, None, :, None, None]
    b = np.arange(kh, dtype=np.int64)[None, None, None, None, None, None, :, None]
    cc = np.arange(kw, dtype=np.int64)[None, None, None, None, None, None, None, :]
    idp = o0 * sd - pd + a
    ihp = o1 * sh - ph + b
    iwp = o2 * sw - pw + cc
    okd = (idp >= 0) & (idp < D)
    okh = (ihp >= 0) & (ihp < H)
    okw = (iwp >= 0) & (iwp < W)
    valid = okd & okh & okw
    inpd = (idp >= -pd) & (idp < D + pd)
    inph = (ihp >= -ph) & (ihp < H + ph)
    inpw = (iwp >= -pw) & (iwp < W + pw)
    inpad = inpd & inph & inpw
    idc = np.clip(idp, 0, max(D - 1, 0))
    ihc = np.clip(ihp, 0, max(H - 1, 0))
    iwc = np.clip(iwp, 0, max(W - 1, 0))
    base = (n0 * C + c0) * (D * H * W)
    idx = np.broadcast_to(base + (idc * H + ihc) * W + iwc, shp).reshape(-1).astype(np.int64)
    valid = np.broadcast_to(valid, shp).reshape(-1)
    inpad = np.broadcast_to(inpad, shp).reshape(-1)
    res = (od, oh, ow, idx, valid, inpad)
    if len(_POOL3D_PLAN_CACHE) >= 16:
        _POOL3D_PLAN_CACHE.clear()
    _POOL3D_PLAN_CACHE[key] = res
    return res


def _pool3d(x, kernel, stride, padding, mode, count_include_pad=True,
            divisor_override=None, ceil_mode=False):
    x = _as_tensor(x)
    if len(tuple(x.shape)) != 5:
        raise ValueError("pool3d 期望 [N,C,D,H,W]，收到 shape=%s" % (tuple(x.shape),))
    N, C, D, H, W = (int(s) for s in x.shape)
    kd, kh, kw = _triple(kernel, "kernel_size")
    sd, sh, sw = _triple(stride if stride is not None else kernel, "stride")
    pd, ph, pw = _triple(padding, "padding")

    def _osz(n, k, s, p):
        if ceil_mode:
            o = -((-(n + 2 * p - k)) // s) + 1
            if o > 1 and (o - 1) * s >= n + p:
                o -= 1
            return o
        return (n + 2 * p - k) // s + 1

    od, oh, ow = _osz(D, kd, sd, pd), _osz(H, kh, sh, ph), _osz(W, kw, sw, pw)
    if od <= 0 or oh <= 0 or ow <= 0:
        raise ValueError("pool3d 输出尺寸非正（D=%d H=%d W=%d k=%d,%d,%d s=%d,%d,%d p=%d,%d,%d → %d,%d,%d）"
                         % (D, H, W, kd, kh, kw, sd, sh, sw, pd, ph, pw, od, oh, ow))
    k = kd * kh * kw
    if getattr(x, "device", "cpu") == "cuda":
        # R233: 原生 3D 池化内核（fwd+bwd）
        from .native_kernels import pool3d as _native_pool3d
        _res = _native_pool3d(x, mode, (kd, kh, kw), (sd, sh, sw), (pd, ph, pw),
                              count_include_pad=count_include_pad,
                              divisor_override=divisor_override,
                              ceil_mode=ceil_mode)
        if _res is not None:
            return _res
    if mode == "avg" and k <= 64:
        # R230: 切片+stack+sum 快路径（3×3×3=27 个切片，原生内核；比 884k 大 gather 快）
        return _avg_pool3d_slices(x, N, C, D, H, W, kd, kh, kw, sd, sh, sw,
                                  pd, ph, pw, od, oh, ow,
                                  count_include_pad, divisor_override)
    od, oh, ow, idx, valid, inpad = _pool_plan_3d(
        N, C, D, H, W, kd, kh, kw, sd, sh, sw, pd, ph, pw, ceil_mode=ceil_mode)
    P = N * C * od * oh * ow
    from .indexing import gather_flat
    if mode == "avg":
        win = gather_flat(x, idx)
        win = win * _like_local(valid.astype(np.float32), x)
        if divisor_override is not None:
            y = win.reshape(P, k).sum(axis=1) / _like_local(np.float32(divisor_override), x)
        elif count_include_pad:
            cnt = np.maximum(inpad.reshape(P, k).sum(axis=1).astype(np.float32), 1.0)
            y = win.reshape(P, k).sum(axis=1) / _like_local(cnt, x)
        else:
            cnt = np.maximum(valid.reshape(P, k).sum(axis=1).astype(np.float32), 1.0)
            y = win.reshape(P, k).sum(axis=1) / _like_local(cnt, x)
    elif mode == "max":
        xn = np.asarray(x.to_numpy(), np.float32).reshape(-1)
        vals = np.where(valid, xn[idx], -np.inf).reshape(P, k)
        pick = vals.argmax(axis=1)
        best = idx.reshape(P, k)[np.arange(P), pick]
        y = gather_flat(x, best)
    else:
        raise ValueError("未知池化模式 %r" % (mode,))
    return y.reshape(N, C, od, oh, ow)


def _avg_pool3d_slices(x, N, C, D, H, W, kd, kh, kw, sd, sh, sw,
                       pd, ph, pw, od, oh, ow, count_include_pad=True,
                       divisor_override=None):
    from . import cat as _cat, stack as _stack, zeros as _zeros
    pb = max(0, (oh - 1) * sh + kh - (H + ph))
    pr = max(0, (ow - 1) * sw + kw - (W + pw))
    pbd = max(0, (od - 1) * sd + kd - (D + pd))
    xp = x
    if pw or pr:
        parts = []
        if pw:
            parts.append(_zeros(N, C, D, H, pw, device=x.device))
        parts.append(xp)
        if pr:
            parts.append(_zeros(N, C, D, H, pr, device=x.device))
        xp = parts[0] if len(parts) == 1 else _cat(parts, dim=4)
    if ph or pb:
        parts = []
        if ph:
            parts.append(_zeros(N, C, D, ph, int(xp.shape[4]), device=x.device))
        parts.append(xp)
        if pb:
            parts.append(_zeros(N, C, D, pb, int(xp.shape[4]), device=x.device))
        xp = parts[0] if len(parts) == 1 else _cat(parts, dim=3)
    if pd or pbd:
        parts = []
        if pd:
            parts.append(_zeros(N, C, pd, int(xp.shape[3]), int(xp.shape[4]), device=x.device))
        parts.append(xp)
        if pbd:
            parts.append(_zeros(N, C, pbd, int(xp.shape[3]), int(xp.shape[4]), device=x.device))
        xp = parts[0] if len(parts) == 1 else _cat(parts, dim=2)
    slices = []
    for a in range(kd):
        for b in range(kh):
            for c in range(kw):
                slices.append(xp[:, :, a:a + od * sd:sd, b:b + oh * sh:sh, c:c + ow * sw:sw])
    st = _stack(slices, dim=5)                       # [N,C,od,oh,ow,kd*kh*kw]
    s = st.sum(axis=5)
    if divisor_override is not None:
        return s / _like_local(np.float32(divisor_override), x)

    def _cnt(n, out, k, s_, p_):
        pos = np.arange(out, dtype=np.int64)[:, None] * s_ - p_ + np.arange(k, dtype=np.int64)[None, :]
        if count_include_pad:
            return (((pos >= -p_) & (pos < n + p_)).sum(axis=1)).astype(np.float32)
        return (((pos >= 0) & (pos < n)).sum(axis=1)).astype(np.float32)
    cd = _cnt(D, od, kd, sd, pd)
    ch = _cnt(H, oh, kh, sh, ph)
    cw = _cnt(W, ow, kw, sw, pw)
    div = np.maximum(cd[:, None, None] * ch[None, :, None] * cw[None, None, :], 1.0)
    div = div.reshape(1, 1, od, oh, ow)
    return s / _like_local(div, x)


def _like_local(arr, x):
    t = Tensor(np.ascontiguousarray(np.asarray(arr, np.float32)))
    dev = str(getattr(x, "device", "cpu"))
    if getattr(t, "device", "cpu") != dev:
        t = t.to(dev)
    return t


def max_pool3d(input, kernel_size, stride=None, padding=0, dilation=1,
               ceil_mode=False, return_indices=False):
    """3D 最大池化（对齐 F.max_pool3d；dilation=1；不返回 indices）。"""
    _check_dilation(dilation, 3, "max_pool3d")
    if return_indices:
        raise NotImplementedError("max_pool3d: return_indices=True 尚未支持")
    return _pool3d(input, kernel_size, stride, padding, "max", ceil_mode=ceil_mode)


def avg_pool3d(input, kernel_size, stride=None, padding=0, ceil_mode=False,
               count_include_pad=True, divisor_override=None):
    """3D 平均池化（对齐 F.avg_pool3d：ceil_mode / count_include_pad / divisor_override）。"""
    return _pool3d(input, kernel_size, stride, padding, "avg",
                   count_include_pad=count_include_pad,
                   divisor_override=divisor_override, ceil_mode=ceil_mode)


def max_pool1d(input, kernel_size, stride=None, padding=0, dilation=1,
               ceil_mode=False, return_indices=False):
    _check_dilation(dilation, 1, "max_pool1d")
    if return_indices:
        raise NotImplementedError("max_pool1d: return_indices=True 尚未支持")
    from .layers_extra import _pool1d
    return _pool1d(input, kernel_size, stride, padding, "max", ceil_mode=ceil_mode)


def avg_pool1d(input, kernel_size, stride=None, padding=0, ceil_mode=False,
               count_include_pad=True, divisor_override=None):
    from .layers_extra import _pool1d
    return _pool1d(input, kernel_size, stride, padding, "avg",
                   count_include_pad=count_include_pad,
                   divisor_override=divisor_override, ceil_mode=ceil_mode)


def max_pool2d(input, kernel_size, stride=None, padding=0, dilation=1,
               ceil_mode=False, return_indices=False):
    _check_dilation(dilation, 2, "max_pool2d")
    if return_indices:
        raise NotImplementedError("max_pool2d: return_indices=True 尚未支持")
    from .layers_extra import _pool2d
    return _pool2d(input, kernel_size, stride, padding, "max", ceil_mode=ceil_mode)


def avg_pool2d(input, kernel_size, stride=None, padding=0, ceil_mode=False,
               count_include_pad=True, divisor_override=None):
    from .layers_extra import _pool2d
    return _pool2d(input, kernel_size, stride, padding, "avg",
                   count_include_pad=count_include_pad,
                   divisor_override=divisor_override, ceil_mode=ceil_mode)


class MaxPool3d(nn.Module):
    def __init__(self, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False):
        super().__init__()
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding
        self.dilation, self.ceil_mode = dilation, bool(ceil_mode)

    def forward(self, x):
        return max_pool3d(x, self.kernel_size, self.stride, self.padding,
                          dilation=self.dilation, ceil_mode=self.ceil_mode)


class AvgPool3d(nn.Module):
    def __init__(self, kernel_size, stride=None, padding=0, ceil_mode=False,
                 count_include_pad=True, divisor_override=None):
        super().__init__()
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding
        self.ceil_mode, self.count_include_pad = bool(ceil_mode), bool(count_include_pad)
        self.divisor_override = divisor_override

    def forward(self, x):
        return avg_pool3d(x, self.kernel_size, self.stride, self.padding,
                          ceil_mode=self.ceil_mode,
                          count_include_pad=self.count_include_pad,
                          divisor_override=self.divisor_override)


# ─────────────────────── adaptive_avg_pool1d / 3d ───────────────────────


_ADAPTIVE_PLAN_CACHE = {}


def _adaptive_avg_pool_gather(x, out_shape):
    """gather 版 adaptive_avg_pool（任意 1D/2D/3D）：窗口索引/权重按 shape 缓存。

    旧实现逐输出位置 narrow+mean：输出 28×28 要 ~800 次算子调用（area/interpolate 270 ms）。
    这里把每个输出窗口展平成 K=max窗口元素数 的 gather 列表（越界补 index=0/权重 0），
    一次 gather_flat + 一次乘权重 + 一次 sum 得到结果（R230；CUDA 上快 1–2 个数量级）。
    """
    from .indexing import gather_flat
    x = _as_tensor(x)
    shp = tuple(int(s) for s in x.shape)
    if len(shp) < 3:
        raise ValueError("adaptive_avg_pool 需要 [N,C,*spatial]，收到 shape=%s" % (shp,))
    nd = len(shp) - 2
    in_shape = shp[2:]
    out_shape = tuple(int(o) for o in out_shape)
    if len(out_shape) != nd:
        raise ValueError("adaptive_avg_pool: out_shape %r 与 spatial 维数 %d 不符" % (out_shape, nd))
    if any(o <= 0 for o in out_shape):
        raise ValueError("adaptive_avg_pool: 输出尺寸必须为正，收到 %r" % (out_shape,))
    N, C = shp[0], shp[1]
    if getattr(x, "device", "cpu") == "cuda":
        # R233: 原生 adaptive avg pool 内核（1D 经 H=1 视图复用 2D；3D 用 3D 内核）
        from .native_kernels import (adaptive_pool2d as _nat_ap2,
                                     adaptive_pool3d as _nat_ap3)
        if nd == 1:
            _y = _nat_ap2(x.reshape(N, C, 1, in_shape[0]), 1, out_shape[0], "avg")
            if _y is not None:
                return _y.reshape(N, C, out_shape[0])
        elif nd == 2:
            _y = _nat_ap2(x, out_shape[0], out_shape[1], "avg")
            if _y is not None:
                return _y
        elif nd == 3:
            _y = _nat_ap3(x, out_shape[0], out_shape[1], out_shape[2], "avg")
            if _y is not None:
                return _y
    key = (N, C, in_shape, out_shape)
    hit = _ADAPTIVE_PLAN_CACHE.get(key)
    if hit is None:
        starts = []
        lens = []
        for i, o in zip(in_shape, out_shape):
            st = (np.arange(o, dtype=np.int64) * i) // o
            en = -((-(np.arange(1, o + 1, dtype=np.int64) * i)) // o)
            starts.append(st)
            lens.append(en - st)
        kmax = [int(l.max()) for l in lens]
        K = 1
        for k in kmax:
            K *= k
        P = 1
        for o in out_shape:
            P *= o
        plane = 1
        for s in in_shape:
            plane *= int(s)
        sins = []
        acc = 1
        for s in reversed(in_shape):
            sins.append(acc)
            acc *= int(s)
        sins = list(reversed(sins))
        idx_sp = np.zeros((P, K), dtype=np.int64)
        w_np = np.zeros((P, K), dtype=np.float32)
        for p, opos in enumerate(np.ndindex(*out_shape)):
            lens_tuple = tuple(int(lens[d][opos[d]]) for d in range(nd))
            cnt = 1
            for L in lens_tuple:
                cnt *= L
            kk = 0
            for kpos in np.ndindex(*lens_tuple):
                flat = 0
                for d in range(nd):
                    flat += (int(starts[d][opos[d]]) + kpos[d]) * sins[d]
                idx_sp[p, kk] = flat
                w_np[p, kk] = 1.0 / float(cnt)
                kk += 1
        nc = N * C
        base = (np.arange(nc, dtype=np.int64) * plane)[:, None, None]
        idx_full = (base + idx_sp[None, :, :]).reshape(-1)
        hit = (idx_full, w_np.astype(np.float32), out_shape, P, K, nc)
        if len(_ADAPTIVE_PLAN_CACHE) >= 12:
            _ADAPTIVE_PLAN_CACHE.clear()
        _ADAPTIVE_PLAN_CACHE[key] = hit
    idx_full, w_np, oshape, P, K, nc = hit
    win = gather_flat(x.reshape(-1), idx_full)
    wt = _like_local(w_np, x).reshape(1, P, K)
    y = (win.reshape(nc, P, K) * wt).sum(axis=-1)   # [nc, P]
    return y.reshape(*(shp[:2] + oshape))


def adaptive_avg_pool1d(input, output_size):
    """F.adaptive_avg_pool1d（[N,C,L] → [N,C,Lout]；out = [floor(i*L/o), ceil((i+1)*L/o))）。"""
    x = _as_tensor(input)
    if len(tuple(x.shape)) != 3:
        raise ValueError("adaptive_avg_pool1d 需要 [N,C,L]，收到 shape=%s" % (tuple(x.shape),))
    N, C, L = (int(s) for s in x.shape)
    if isinstance(output_size, (tuple, list)):
        if len(output_size) != 1:
            raise ValueError("adaptive_avg_pool1d: output_size 需要 int 或 1 元组")
        osz = output_size[0]
    else:
        osz = output_size
    O = L if osz is None else int(osz)
    if O <= 0:
        raise ValueError("adaptive_avg_pool1d: 输出长度必须 > 0，收到 %r" % (output_size,))
    return _adaptive_avg_pool_gather(x, (O,))


def adaptive_avg_pool3d(input, output_size):
    """F.adaptive_avg_pool3d（[N,C,D,H,W] → [N,C,od,oh,ow]；output_size 支持 int / 3 元组 / None 分量）。"""
    x = _as_tensor(input)
    if len(tuple(x.shape)) != 5:
        raise ValueError("adaptive_avg_pool3d 需要 [N,C,D,H,W]，收到 shape=%s" % (tuple(x.shape),))
    D, H, W = (int(x.shape[2]), int(x.shape[3]), int(x.shape[4]))
    if isinstance(output_size, (tuple, list)):
        if len(output_size) != 3:
            raise ValueError("adaptive_avg_pool3d: output_size 需要 int 或 3 元组")
        od, oh, ow = output_size
    else:
        od = oh = ow = output_size
    od = D if od is None else int(od)
    oh = H if oh is None else int(oh)
    ow = W if ow is None else int(ow)
    if od <= 0 or oh <= 0 or ow <= 0:
        raise ValueError("adaptive_avg_pool3d: 输出尺寸必须为正，收到 %r" % (output_size,))
    return _adaptive_avg_pool_gather(x, (od, oh, ow))


# ─────────────────────── adaptive_max_pool1d / 2d / 3d ───────────────────────


_ADAPTIVE_MAX_PLAN_CACHE = {}


def _adaptive_max_plan(N, C, in_shape, out_shape):
    """adaptive max pool 的 gather 计划（窗口元素 + 无效槽哨兵）。"""
    key = (N, C, in_shape, out_shape)
    hit = _ADAPTIVE_MAX_PLAN_CACHE.get(key)
    if hit is not None:
        return hit
    nd = len(in_shape)
    starts, lens = [], []
    for i, o in zip(in_shape, out_shape):
        st = (np.arange(o, dtype=np.int64) * i) // o
        en = -((-(np.arange(1, o + 1, dtype=np.int64) * i)) // o)
        starts.append(st)
        lens.append(en - st)
    K = 1
    for l in lens:
        K *= int(l.max())
    P = 1
    for o in out_shape:
        P *= int(o)
    plane = 1
    for s in in_shape:
        plane *= int(s)
    sins = []
    acc = 1
    for s in reversed(in_shape):
        sins.append(acc)
        acc *= int(s)
    sins = list(reversed(sins))
    idx_sp = np.zeros((P, K), dtype=np.int64)
    valid = np.zeros((P, K), dtype=bool)
    for p, opos in enumerate(np.ndindex(*out_shape)):
        lens_tuple = tuple(int(lens[d][opos[d]]) for d in range(nd))
        kk = 0
        for kpos in np.ndindex(*lens_tuple):
            flat = 0
            for d in range(nd):
                flat += (int(starts[d][opos[d]]) + kpos[d]) * sins[d]
            idx_sp[p, kk] = flat
            valid[p, kk] = True
            kk += 1
    nc = N * C
    base = (np.arange(nc, dtype=np.int64) * plane)[:, None, None]
    sentinel = nc * plane
    idx_full = np.where(valid[None, :, :], base + idx_sp[None, :, :], sentinel)
    hit = (idx_full.reshape(-1), K, P, nc, plane, sentinel, idx_sp, valid, out_shape)
    if len(_ADAPTIVE_MAX_PLAN_CACHE) >= 12:
        _ADAPTIVE_MAX_PLAN_CACHE.clear()
    _ADAPTIVE_MAX_PLAN_CACHE[key] = hit
    return hit


def _adaptive_max_pool_gather(x, out_shape, return_indices=False):
    from .indexing import gather_flat
    x = _as_tensor(x)
    shp = tuple(int(s) for s in x.shape)
    if len(shp) < 3:
        raise ValueError("adaptive_max_pool 需要 [N,C,*spatial]，收到 shape=%s" % (shp,))
    nd = len(shp) - 2
    in_shape = shp[2:]
    out_shape = tuple(int(o) for o in out_shape)
    if len(out_shape) != nd:
        raise ValueError("adaptive_max_pool: out_shape %r 与 spatial 维数 %d 不符" % (out_shape, nd))
    if any(o <= 0 for o in out_shape):
        raise ValueError("adaptive_max_pool: 输出尺寸必须为正，收到 %r" % (out_shape,))
    N, C = shp[0], shp[1]
    if (not return_indices) and getattr(x, "device", "cpu") == "cuda":
        # R233: 原生 adaptive max pool 内核（return_indices=True 仍走旧 gather 路径以保证 indices 语义）
        from .native_kernels import (adaptive_pool2d as _nat_ap2,
                                     adaptive_pool3d as _nat_ap3)
        if nd == 1:
            _y = _nat_ap2(x.reshape(N, C, 1, in_shape[0]), 1, out_shape[0], "max")
            if _y is not None:
                return _y.reshape(N, C, out_shape[0])
        elif nd == 2:
            _y = _nat_ap2(x, out_shape[0], out_shape[1], "max")
            if _y is not None:
                return _y
        elif nd == 3:
            _y = _nat_ap3(x, out_shape[0], out_shape[1], out_shape[2], "max")
            if _y is not None:
                return _y
    idx_full, K, P, nc, plane, sentinel, idx_sp, valid, oshape = _adaptive_max_plan(
        N, C, in_shape, out_shape)
    # 尾哨兵 = -inf，无效槽从哨兵取；梯度不会流向被选中的无效槽（至少有一个有效元素）
    xflat = x.reshape(-1)
    from . import cat as _cat, Tensor as _Tensor
    neg_inf = _Tensor(np.array([-np.inf], np.float32))
    dev = str(getattr(x, "device", "cpu"))
    if dev != "cpu":
        neg_inf = neg_inf.to(dev)
    xpad = _cat([xflat, neg_inf], dim=0)
    win = gather_flat(xpad, idx_full).reshape(nc * P, K)
    y = win.amax(dim=-1).reshape(*(shp[:2] + oshape))
    if not return_indices:
        return y
    xn = np.asarray(x.to_numpy(), np.float32).reshape(nc, plane)
    vals = xn[:, idx_sp]                                  # [nc, P, K]
    vals = np.where(valid[None, :, :], vals, -np.inf)
    arg = np.argmax(vals, axis=-1)                        # [nc, P]
    local = np.take_along_axis(idx_sp[None, :, :].repeat(nc, axis=0), arg[:, :, None], axis=2)
    local = local[:, :, 0].reshape(*(shp[:2] + oshape))
    return y, _Tensor(np.ascontiguousarray(local.astype(np.int64)), dtype=np.int64)


def adaptive_max_pool1d(input, output_size, return_indices=False):
    """F.adaptive_max_pool1d（[N,C,L]；return_indices=True 时返回 (out, indices) 与 torch 一致）。"""
    x = _as_tensor(input)
    if len(tuple(x.shape)) != 3:
        raise ValueError("adaptive_max_pool1d 需要 [N,C,L]，收到 shape=%s" % (tuple(x.shape),))
    L = int(x.shape[2])
    if isinstance(output_size, (tuple, list)):
        if len(output_size) != 1:
            raise ValueError("adaptive_max_pool1d: output_size 需要 int 或 1 元组")
        osz = output_size[0]
    else:
        osz = output_size
    O = L if osz is None else int(osz)
    if O <= 0:
        raise ValueError("adaptive_max_pool1d: 输出长度必须 > 0，收到 %r" % (output_size,))
    return _adaptive_max_pool_gather(x, (O,), return_indices=return_indices)


def adaptive_max_pool2d(input, output_size, return_indices=False):
    """F.adaptive_max_pool2d（[N,C,H,W]；output_size 支持 int / 2 元组 / None 分量）。"""
    x = _as_tensor(input)
    if len(tuple(x.shape)) != 4:
        raise ValueError("adaptive_max_pool2d 需要 [N,C,H,W]，收到 shape=%s" % (tuple(x.shape),))
    H, W = int(x.shape[2]), int(x.shape[3])
    if isinstance(output_size, (tuple, list)):
        if len(output_size) != 2:
            raise ValueError("adaptive_max_pool2d: output_size 需要 int 或 2 元组")
        oh, ow = output_size
    else:
        oh = ow = output_size
    oh = H if oh is None else int(oh)
    ow = W if ow is None else int(ow)
    if oh <= 0 or ow <= 0:
        raise ValueError("adaptive_max_pool2d: 输出尺寸必须为正，收到 %r" % (output_size,))
    return _adaptive_max_pool_gather(x, (oh, ow), return_indices=return_indices)


def adaptive_max_pool3d(input, output_size, return_indices=False):
    """F.adaptive_max_pool3d（[N,C,D,H,W]；output_size 支持 int / 3 元组 / None 分量）。"""
    x = _as_tensor(input)
    if len(tuple(x.shape)) != 5:
        raise ValueError("adaptive_max_pool3d 需要 [N,C,D,H,W]，收到 shape=%s" % (tuple(x.shape),))
    D, H, W = int(x.shape[2]), int(x.shape[3]), int(x.shape[4])
    if isinstance(output_size, (tuple, list)):
        if len(output_size) != 3:
            raise ValueError("adaptive_max_pool3d: output_size 需要 int 或 3 元组")
        od, oh, ow = output_size
    else:
        od = oh = ow = output_size
    od = D if od is None else int(od)
    oh = H if oh is None else int(oh)
    ow = W if ow is None else int(ow)
    if od <= 0 or oh <= 0 or ow <= 0:
        raise ValueError("adaptive_max_pool3d: 输出尺寸必须为正，收到 %r" % (output_size,))
    return _adaptive_max_pool_gather(x, (od, oh, ow), return_indices=return_indices)


class AdaptiveAvgPool1d(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        return adaptive_avg_pool1d(x, self.output_size)


class AdaptiveAvgPool2d(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        from .functional_batch_r226 import adaptive_avg_pool2d
        return adaptive_avg_pool2d(x, self.output_size)


class AdaptiveAvgPool3d(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        return adaptive_avg_pool3d(x, self.output_size)


class AdaptiveMaxPool1d(nn.Module):
    def __init__(self, output_size, return_indices=False):
        super().__init__()
        self.output_size, self.return_indices = output_size, return_indices

    def forward(self, x):
        return adaptive_max_pool1d(x, self.output_size, return_indices=self.return_indices)


class AdaptiveMaxPool2d(nn.Module):
    def __init__(self, output_size, return_indices=False):
        super().__init__()
        self.output_size, self.return_indices = output_size, return_indices

    def forward(self, x):
        return adaptive_max_pool2d(x, self.output_size, return_indices=self.return_indices)


class AdaptiveMaxPool3d(nn.Module):
    def __init__(self, output_size, return_indices=False):
        super().__init__()
        self.output_size, self.return_indices = output_size, return_indices

    def forward(self, x):
        return adaptive_max_pool3d(x, self.output_size, return_indices=self.return_indices)


# ─────────────────────── instance_norm ───────────────────────


def instance_norm(input, running_mean=None, running_var=None, weight=None, bias=None,
                  use_input_stats=True, momentum=0.1, eps=1e-5):
    """F.instance_norm（[N,C,...] 每个样本每个通道独立在空间维上归一化）。

    use_input_stats=True：用当前样本统计（= group_norm(num_groups=C)）。
    use_input_stats=False：用 running_mean/running_var（必须给）；与 torch 一致，不做
    running 统计更新（running_mean/var 为 numpy/Tensor 时只读；torch 的原地更新支持不在本轮范围）。
    """
    x = _as_tensor(input)
    shape = tuple(int(s) for s in x.shape)
    if len(shape) < 2:
        raise ValueError("instance_norm 需要至少 [N,C,...]，收到 shape=%s" % (shape,))
    C = shape[1]
    if use_input_stats:
        if getattr(x, "device", "cpu") == "cuda":
            # R234: 原生 instance_norm 内核（任意空间维展平；fwd/bwd 一次完成）
            from .native_kernels import instance_norm as _native_in
            _res = _native_in(x, weight, bias, eps=eps)
            if _res is not None:
                return _res
        from .norms import group_norm
        return group_norm(x, C, weight=weight, bias=bias, eps=eps)
    if running_mean is None or running_var is None:
        raise ValueError("instance_norm(use_input_stats=False) 需要 running_mean 和 running_var")
    rm = _as_tensor(running_mean).reshape(C)
    rv = _as_tensor(running_var).reshape(C)
    dev = str(getattr(x, "device", "cpu"))
    if getattr(rm, "device", "cpu") != dev:
        rm = rm.to(dev)
    if getattr(rv, "device", "cpu") != dev:
        rv = rv.to(dev)
    bshape = (1, C) + (1,) * (len(shape) - 2)
    y = (x - rm.reshape(*bshape)) / (rv + float(eps)).sqrt().reshape(*bshape)
    if weight is not None:
        w = _as_tensor(weight).reshape(C)
        if getattr(w, "device", "cpu") != dev:
            w = w.to(dev)
        y = y * w.reshape(*bshape)
    if bias is not None:
        b = _as_tensor(bias).reshape(C)
        if getattr(b, "device", "cpu") != dev:
            b = b.to(dev)
        y = y + b.reshape(*bshape)
    return y


class _InstanceNorm(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=False,
                 track_running_stats=False):
        super().__init__()
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.affine = bool(affine)
        if track_running_stats:
            raise NotImplementedError("InstanceNorm: track_running_stats=True 尚未支持")
        if self.affine:
            self.weight = nn.Parameter(np.ones(self.num_features, np.float32))
            self.bias = nn.Parameter(np.zeros(self.num_features, np.float32))

    def forward(self, x):
        x = _as_tensor(x)
        if int(x.shape[1]) != self.num_features:
            raise ValueError("InstanceNorm num_features=%d 与输入通道 %d 不一致"
                             % (self.num_features, int(x.shape[1])))
        w = self.weight if self.affine else None
        b = self.bias if self.affine else None
        return instance_norm(x, weight=w, bias=b, eps=self.eps)


class InstanceNorm1d(_InstanceNorm):
    pass


class InstanceNorm2d(_InstanceNorm):
    pass


class InstanceNorm3d(_InstanceNorm):
    pass


# ─────────────────────── conv_transpose1d ───────────────────────


_CT1D_PLAN_CACHE = {}


def _ct1d_plan(N, Cin_g, L, K, s, p, op, d):
    """conv_transpose1d 的移位计划（R230 快路径）。

    输出位置 t = i*s - p + k*d。按 t mod s 分成 s 个余数类，每个余数类里
    每个 kernel tap k 只是把 xk = x^T @ w[:,:,k] 平移 shift = (k*d-p-r)//s 位后相加。
    返回 (Lout, Jr_max, residues)，residues[r] = (r, Jr, terms)，
    terms 元素为 (k, src_lo, src_hi, dst_lo, dst_hi)。
    """
    key = (int(N), int(Cin_g), int(L), int(K), int(s), int(p), int(op), int(d))
    hit = _CT1D_PLAN_CACHE.get(key)
    if hit is not None:
        return hit
    Lout = (L - 1) * s - 2 * p + d * (K - 1) + op + 1
    if Lout <= 0:
        raise ValueError("conv_transpose1d 输出尺寸非正（Lout=%d）" % Lout)
    Jr_max = (Lout + s - 1) // s
    residues = []
    for r in range(s):
        Jr = (Lout - 1 - r) // s + 1 if r < Lout else 0
        terms = []
        for k in range(K):
            off = k * d - p
            if off % s != r:
                continue
            shift = (off - r) // s
            lo = max(0, shift)
            hi = min(Jr, L + shift)
            if hi <= lo:
                continue
            terms.append((k, lo - shift, hi - shift, lo, hi))
        residues.append((r, Jr, terms))
    hit = (Lout, Jr_max, residues)
    if len(_CT1D_PLAN_CACHE) >= 32:
        _CT1D_PLAN_CACHE.clear()
    _CT1D_PLAN_CACHE[key] = hit
    return hit


def _ct1d_zeros_like_rows(x, n):
    from . import zeros as _zeros
    return _zeros(*tuple(int(v) for v in x.shape[:-2]), n, int(x.shape[-1]),
                  device=x.device)


def conv_transpose1d(input, weight, bias=None, stride=1, padding=0, output_padding=0,
                     groups=1, dilation=1):
    """F.conv_transpose1d（[N,Cin,L]，weight [Cin,Cout/g,k]）。

    R230 快路径：按 stride 余数类分解，每个 kernel tap 一次 matmul（x^T @ w_k），
    再对移位后的切片求和（+ 按余数类交错 stack/reshape）。相比旧版（逐通道/逐 tap
    调 conv_transpose2d 的 gather+cat，CUDA [2,64,1600] fwd+bwd 103 ms）快 ~50×，
    且前向/反向都走 ORV 原生可微算子（CPU/CUDA 共用，自动求导）。
    """
    x = _as_tensor(input)
    w = _as_tensor(weight)
    if len(tuple(x.shape)) != 3 or len(tuple(w.shape)) != 3:
        raise ValueError("conv_transpose1d 期望 x=[N,Cin,L]、weight=[Cin,Cout/g,k]，收到 %s / %s"
                         % (tuple(x.shape), tuple(w.shape)))
    from . import cat as _cat, stack as _stack, narrow as _narrow, zeros as _zeros
    N, Cin, L = (int(s) for s in x.shape)
    Cin_w, Cout_g, K = (int(s) for s in w.shape)
    st = _single(stride, "stride")
    pd = _single(padding, "padding")
    op = _single(output_padding, "output_padding")
    di = _single(dilation, "dilation")
    g = int(groups)
    if g <= 0 or Cin % g or Cin_w != Cin or Cout_g <= 0:
        raise ValueError("conv_transpose1d: groups=%d 与 Cin=%d / weight.Cin=%d 不匹配"
                         % (g, Cin, Cin_w))
    if st <= 0 or di <= 0:
        raise ValueError("conv_transpose1d: stride/dilation 必须为正（收到 %d/%d）" % (st, di))
    if op < 0 or op >= max(st, di):
        raise ValueError("conv_transpose1d: output_padding 必须满足 0<=op<max(stride,dilation)"
                         "（收到 %d, stride=%d, dilation=%d）" % (op, st, di))
    Cout = Cout_g * g
    Cin_g = Cin // g
    if getattr(x, "device", "cpu") == "cuda":
        # R237: 完整原生 conv_transpose1d 内核（fwd/dx/dw/db，一次 autograd）；不适用回退旧编排
        from .native_kernels import conv_transpose1d as _native_ct1d
        _res = _native_ct1d(x, w, bias, stride=st, padding=pd, output_padding=op,
                            groups=g, dilation=di)
        if _res is not None:
            return _res
    Lout, Jr_max, residues = _ct1d_plan(N, Cin_g, L, K, st, pd, op, di)
    outs = []
    for gi in range(g):
        xg = x[:, gi * Cin_g:(gi + 1) * Cin_g, :]        # [N, Cin_g, L]
        wg = w[gi * Cin_g:(gi + 1) * Cin_g, :, :]        # [Cin_g, Cg_out, K]
        xg_t = xg.permute(0, 2, 1).reshape(N * L, Cin_g)
        xks = [(xg_t @ wg[:, :, k]).reshape(N, L, Cout_g) for k in range(K)]
        res_blocks = []
        for r, Jr, terms in residues:
            if Jr == 0:
                res_blocks.append(_zeros(N, Jr_max, Cout_g, device=x.device))
                continue
            acc = None
            for (k, src_lo, src_hi, lo, hi) in terms:
                xk = xks[k]
                parts = []
                if lo > 0:
                    parts.append(_ct1d_zeros_like_rows(xk, lo))
                parts.append(xk[:, src_lo:src_hi, :])
                if hi < Jr:
                    parts.append(_ct1d_zeros_like_rows(xk, Jr - hi))
                term = parts[0] if len(parts) == 1 else _cat(parts, dim=1)
                acc = term if acc is None else acc + term
            if acc is None:
                acc = _zeros(N, Jr, Cout_g, device=x.device)
            if Jr < Jr_max:
                acc = _cat([acc, _zeros(N, Jr_max - Jr, Cout_g, device=x.device)], dim=1)
            res_blocks.append(acc)
        if st == 1:
            y = res_blocks[0]
        else:
            stk = _stack(res_blocks, dim=2)                # [N, Jr_max, s, Cg_out]
            y = stk.reshape(N, Jr_max * st, Cout_g)
            if Jr_max * st != Lout:
                y = _narrow(y, 1, 0, Lout)
        outs.append(y)
    out = outs[0] if g == 1 else _cat(outs, dim=2)       # [N, Lout, Cout]
    out = out.permute(0, 2, 1)                           # [N, Cout, Lout]
    if bias is not None:
        out = out + _as_tensor(bias).reshape(1, Cout, 1)
    return out


class ConvTranspose1d(nn.Module):
    """最小 ConvTranspose1d 模块（weight [Cin, Cout/g, k]；复用 conv_transpose1d）。"""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 output_padding=0, groups=1, bias=True, dilation=1):
        super().__init__()
        g = int(groups)
        if int(in_channels) % g or int(out_channels) % g:
            raise ValueError("ConvTranspose1d: in/out channels 必须能被 groups 整除")
        k = _single(kernel_size, "kernel_size")
        self.in_channels, self.out_channels = int(in_channels), int(out_channels)
        self.kernel_size, self.stride, self.padding = k, stride, padding
        self.output_padding, self.groups, self.dilation = output_padding, g, dilation
        fan_in = (self.out_channels // g) * k
        bound = 1.0 / np.sqrt(float(fan_in))
        self.weight = nn.Parameter(
            (np.random.default_rng(0).uniform(-bound, bound,
                                              (self.in_channels, self.out_channels // g, k))
             ).astype(np.float32))
        self.bias = nn.Parameter((np.random.default_rng(1).uniform(-bound, bound,
                                                                 (self.out_channels,))
                                  ).astype(np.float32)) if bias else None

    def forward(self, x):
        return conv_transpose1d(x, self.weight, self.bias, stride=self.stride,
                                padding=self.padding, output_padding=self.output_padding,
                                groups=self.groups, dilation=self.dilation)
