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


def _pool_plan_3d(N, C, D, H, W, kd, kh, kw, sd, sh, sw, pd, ph, pw, ceil_mode=False):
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
    k = kd * kh * kw
    P = N * C * od * oh * ow
    total = P * k
    idx = np.zeros(total, dtype=np.int64)
    valid = np.zeros(total, dtype=bool)
    inpad = np.zeros(total, dtype=bool)
    t = 0
    for n in range(N):
        for c in range(C):
            base = (n * C + c) * (D * H * W)
            for i in range(od):
                id0 = i * sd - pd
                for j in range(oh):
                    ih0 = j * sh - ph
                    for l in range(ow):
                        iw0 = l * sw - pw
                        for a in range(kd):
                            idp = id0 + a
                            okd = 0 <= idp < D
                            inpd = -pd <= idp < D + pd
                            for b in range(kh):
                                ihp = ih0 + b
                                okh = okd and 0 <= ihp < H
                                inph = inpd and -ph <= ihp < H + ph
                                for cc in range(kw):
                                    iwp = iw0 + cc
                                    if okh and 0 <= iwp < W:
                                        idx[t] = base + (idp * H + ihp) * W + iwp
                                        valid[t] = True
                                    if inph and -pw <= iwp < W + pw:
                                        inpad[t] = True
                                    t += 1
    return od, oh, ow, idx, valid, inpad


def _pool3d(x, kernel, stride, padding, mode, count_include_pad=True,
            divisor_override=None, ceil_mode=False):
    x = _as_tensor(x)
    if len(tuple(x.shape)) != 5:
        raise ValueError("pool3d 期望 [N,C,D,H,W]，收到 shape=%s" % (tuple(x.shape),))
    N, C, D, H, W = (int(s) for s in x.shape)
    kd, kh, kw = _triple(kernel, "kernel_size")
    sd, sh, sw = _triple(stride if stride is not None else kernel, "stride")
    pd, ph, pw = _triple(padding, "padding")
    od, oh, ow, idx, valid, inpad = _pool_plan_3d(
        N, C, D, H, W, kd, kh, kw, sd, sh, sw, pd, ph, pw, ceil_mode=ceil_mode)
    k = kd * kh * kw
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
    from . import cat as _cat, narrow as _narrow
    parts = []
    for i in range(O):
        s = (i * L) // O
        e = -((-(i + 1) * L) // O)
        parts.append(_narrow(x, 2, s, e - s).mean(axis=2, keepdims=True))
    return _cat(parts, dim=2)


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
    from . import cat as _cat, narrow as _narrow
    d_blocks = []
    for i in range(od):
        d0 = (i * D) // od
        d1 = -((-(i + 1) * D) // od)
        di = _narrow(x, 2, d0, d1 - d0)
        h_blocks = []
        for j in range(oh):
            h0 = (j * H) // oh
            h1 = -((-(j + 1) * H) // oh)
            hi = _narrow(di, 3, h0, h1 - h0)
            w_cells = []
            for k in range(ow):
                w0 = (k * W) // ow
                w1 = -((-(k + 1) * W) // ow)
                cell = _narrow(hi, 4, w0, w1 - w0)
                # mean 只支持单轴 → 依次沿 W/H/D 归约
                w_cells.append(cell.mean(axis=4, keepdims=True)
                               .mean(axis=3, keepdims=True)
                               .mean(axis=2, keepdims=True))
            h_blocks.append(_cat(w_cells, dim=4))
        d_blocks.append(_cat(h_blocks, dim=3))
    return _cat(d_blocks, dim=2)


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


def conv_transpose1d(input, weight, bias=None, stride=1, padding=0, output_padding=0,
                     groups=1, dilation=1):
    """F.conv_transpose1d（[N,Cin,L]，weight [Cin,Cout/g,k]）—— 经 conv_transpose2d 实现。"""
    x = _as_tensor(input)
    w = _as_tensor(weight)
    if len(tuple(x.shape)) != 3 or len(tuple(w.shape)) != 3:
        raise ValueError("conv_transpose1d 期望 x=[N,Cin,L]、weight=[Cin,Cout/g,k]，收到 %s / %s"
                         % (tuple(x.shape), tuple(w.shape)))
    from .conv import conv_transpose2d
    N, Cin, L = (int(s) for s in x.shape)
    Cin_w, Cout_g, K = (int(s) for s in w.shape)
    st = _single(stride, "stride")
    pd = _single(padding, "padding")
    op = _single(output_padding, "output_padding")
    di = _single(dilation, "dilation")
    x2 = x.reshape(N, Cin, 1, L)
    w2 = w.reshape(Cin_w, Cout_g, 1, K)
    b2 = None if bias is None else _as_tensor(bias).reshape(1, -1, 1, 1)
    y = conv_transpose2d(x2, w2, bias=b2, stride=(1, st), padding=(0, pd),
                         output_padding=(0, op), groups=int(groups), dilation=(1, di))
    Cout = int(y.shape[1])
    return y.reshape(N, Cout, int(y.shape[3]))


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
