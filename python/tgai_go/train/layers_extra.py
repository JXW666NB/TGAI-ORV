# -*- coding: utf-8 -*-
"""用户自定义模型常用的补充层：Dropout、MaxPool/AvgPool（1d/2d）、BatchNorm（1d/2d）。

## 实现方式与已知边界（如实说明）

* **Dropout**：主机生成 mask（`>= p` 的伯努利）再与输入相乘，训练时按 `1/(1-p)` 缩放（inverted
  dropout，与 torch 一致）。CUDA 上 mask 通过 `rt.h2d` + `_from_gpu` 落到同设备，不额外占常驻显存。
  代价：每次前向一次 mask 的主机生成与拷贝（与张量同大小），大张量时比 cuDNN 的原生 dropout 慢。
* **池化**：用 `gather_flat`（阶段 B 已验证前/反向与 torch 逐位一致，反向是 scatter-add）实现，
  **CPU 与 CUDA 同一条路径**。窗口索引在主机侧按形状构造（Python 循环，大形状有主机开销）。
  - `AvgPool`：`count_include_pad=True`（torch 默认）/ False（有效元素均值，R170）；`divisor_override`（R172）；`ceil_mode`（R176）—— 均对拍 torch。
  - `MaxPool`：需要窗口内的 argmax，CUDA 上要先 `to_numpy()`（**一次主机往返**）；并列最大值取
    “第一个”（与 torch 的 CPU 实现一致，CUDA 的 cuDNN 在并列时不保证）。
* **BatchNorm**：两遍法（先均值、再中心化后算方差），只用已有 `mean/mul/add`，CPU/CUDA 通用；
  训练时更新 running_mean/running_var，推理时用它们。`track_running_stats=False`（恒 batch 统计，R171）、`momentum=None`（累积平均 + num_batches_tracked，R173）、`reset_running_stats()`（R177）已支持。
"""
import numpy as np

from . import Module, Parameter, Tensor, _as_tensor, _cuda
from .indexing import gather_flat

__all__ = ["Dropout", "MaxPool1d", "MaxPool2d", "AvgPool1d", "AvgPool2d",
           "BatchNorm1d", "BatchNorm2d"]


def _pair(v):
    if isinstance(v, (tuple, list)):
        return int(v[0]), int(v[1])
    return int(v), int(v)


def _like(np_arr, ref):
    """把 host 数组变成与 ref 同设备的张量（CUDA 走 h2d + _from_gpu，因为 Tensor 没有 .to()）。"""
    arr = np.ascontiguousarray(np_arr, np.float32)
    if getattr(ref, "device", "cpu") != "cuda":
        return _as_tensor(arr)
    rt = _cuda()
    return Tensor._from_gpu(rt.h2d(arr), requires_grad=False)


class Dropout(Module):
    """inverted dropout。`p` 是丢弃概率（与 torch 一致）。"""

    def __init__(self, p=0.5):
        super().__init__()
        p = float(p)
        if not (0.0 <= p < 1.0):
            raise ValueError("Dropout 的 p 必须在 [0, 1) 内，收到 %r" % (p,) +
                             "。修法：p=0 表示不丢弃；p=1 无意义")
        self.p = p

    def forward(self, x):
        if not getattr(self, "training", True) or self.p == 0.0:
            return x
        shape = tuple(int(s) for s in x.shape)
        keep = (np.random.random(shape) >= self.p).astype(np.float32)
        mask = keep * (1.0 / (1.0 - self.p))
        return x * _like(mask, x)


# ---------------- 池化：索引在主机按形状构造 ----------------
_POOL_PLAN_CACHE = {}


def _pool_plan(N, C, H, W, kh, kw, sh, sw, ph, pw, ceil_mode=False):
    """返回 (oh, ow, idx_full, valid_full, inpad_full)：
    idx_full 是整张量扁平索引，长度 N*C*OH*OW*kh*kw；valid=落在 input 内；inpad=落在 padded 区 [-p, H+p)。

    R230 向量化 + 缓存：原先纯 Python 四重循环在大张量（如 [8,64,56,56] k=3）要构造 3.6M
    个元素，慢到几十毫秒~秒级；改为 numpy 广播并缓存计划（同一 shape/配置只算一次）。
    """
    key = (int(N), int(C), int(H), int(W), int(kh), int(kw), int(sh), int(sw),
           int(ph), int(pw), bool(ceil_mode))
    hit = _POOL_PLAN_CACHE.get(key)
    if hit is not None:
        return hit
    if ceil_mode:
        oh = -((-(H + 2 * ph - kh)) // sh) + 1
        ow = -((-(W + 2 * pw - kw)) // sw) + 1
        # torch: 起始落在右 padding 区的窗口被忽略
        if oh > 1 and (oh - 1) * sh >= H + ph:
            oh -= 1
        if ow > 1 and (ow - 1) * sw >= W + pw:
            ow -= 1
    else:
        oh = (H + 2 * ph - kh) // sh + 1
        ow = (W + 2 * pw - kw) // sw + 1
    if oh <= 0 or ow <= 0:
        raise ValueError("池化输出尺寸非正（H=%d W=%d k=%dx%d s=%d,%d p=%d,%d → %dx%d）"
                         % (H, W, kh, kw, sh, sw, ph, pw, oh, ow) +
                         "。修法：减小 kernel 或 padding，或加大输入")
    k = kh * kw
    total = N * C * oh * ow * k
    # 位置网格 [N,C,OH,OW,KH,KW]（与其他维广播）；内存 idx 最大 8*sizeof(total)
    n0 = np.arange(N, dtype=np.int64)[:, None, None, None, None, None]
    c0 = np.arange(C, dtype=np.int64)[None, :, None, None, None, None]
    oi = np.arange(oh, dtype=np.int64)[None, None, :, None, None, None]
    oj = np.arange(ow, dtype=np.int64)[None, None, None, :, None, None]
    a = np.arange(kh, dtype=np.int64)[None, None, None, None, :, None]
    b = np.arange(kw, dtype=np.int64)[None, None, None, None, None, :]
    ih = oi * sh - ph + a
    iw = oj * sw - pw + b
    okh = (ih >= 0) & (ih < H)
    okw = (iw >= 0) & (iw < W)
    valid = okh & okw
    inph = (ih >= -ph) & (ih < H + ph)
    inpw = (iw >= -pw) & (iw < W + pw)
    inpad = inph & inpw
    ihc = np.clip(ih, 0, max(H - 1, 0))
    iwc = np.clip(iw, 0, max(W - 1, 0))
    base = (n0 * C + c0) * (H * W)
    idx = np.broadcast_to(base + ihc * W + iwc, (N, C, oh, ow, kh, kw)).reshape(-1).astype(np.int64)
    valid = np.broadcast_to(valid, (N, C, oh, ow, kh, kw)).reshape(-1)
    inpad = np.broadcast_to(inpad, (N, C, oh, ow, kh, kw)).reshape(-1)
    res = (oh, ow, idx, valid, inpad)
    if len(_POOL_PLAN_CACHE) >= 16:
        _POOL_PLAN_CACHE.clear()
    _POOL_PLAN_CACHE[key] = res
    return res


def _pool2d(x, kernel, stride, padding, mode, count_include_pad=True, divisor_override=None,
            ceil_mode=False):
    x = _as_tensor(x)
    if len(x.shape) != 4:
        raise ValueError("池化期望 NCHW，收到 shape=%s" % (tuple(x.shape),) +
                         "。修法：图像数据用 [N,C,H,W]；序列数据用 pool1d 或先 reshape")
    N, C, H, W = (int(s) for s in x.shape)
    kh, kw = _pair(kernel)
    sh, sw = _pair(stride if stride is not None else kernel)
    ph, pw = _pair(padding)
    if getattr(x, "device", "cpu") == "cuda":
        # R233: 原生池化内核（fwd+bwd），避免主机 plan/gather/argmax 往返
        from .native_kernels import pool2d as _native_pool2d
        _res = _native_pool2d(x, mode, (kh, kw), (sh, sw), (ph, pw),
                              count_include_pad=count_include_pad,
                              divisor_override=divisor_override,
                              ceil_mode=ceil_mode)
        if _res is not None:
            return _res
    oh, ow, idx, valid, inpad = _pool_plan(N, C, H, W, kh, kw, sh, sw, ph, pw, ceil_mode=ceil_mode)
    k = kh * kw
    P = N * C * oh * ow
    if mode == "avg":
        if k <= 64:
            # R230: slice+stack+sum 快路径（CUDA 上比 gather_flat 大索引快 ~10×）
            return _avg_pool2d_slices(x, N, C, H, W, kh, kw, sh, sw, ph, pw, oh, ow,
                                      count_include_pad, divisor_override)
        win = gather_flat(x, idx, n_src=N * C * H * W)
        v = _like(valid.astype(np.float32), x)
        win = win * v
        if divisor_override is not None:
            # R172: torch divisor_override —— 用指定除数取代池化窗大小
            y = win.reshape(P, k).sum(axis=1) / _like(np.float32(divisor_override), x)
        elif count_include_pad:
            # R176: 分母 = 窗口落在 padded 区 [-p,H+p) 的位置数（floor 时 = kh*kw；ceil 边缘会被裁）
            cnt = np.maximum(inpad.reshape(P, k).sum(axis=1).astype(np.float32), 1.0)
            y = win.reshape(P, k).sum(axis=1) / _like(cnt, x)
        else:
            # R170: 只对窗口内有效（非 padding）元素取平均
            cnt = np.maximum(valid.reshape(P, k).sum(axis=1).astype(np.float32), 1.0)
            y = win.reshape(P, k).sum(axis=1) / _like(cnt, x)
    elif mode == "max":
        xn = np.asarray(x.to_numpy(), np.float32).reshape(-1)
        vals = np.where(valid, xn[idx], -np.inf).reshape(P, k)
        pick = vals.argmax(axis=1)
        best = idx.reshape(P, k)[np.arange(P), pick]
        y = gather_flat(x, best, n_src=N * C * H * W)
    else:
        raise ValueError("未知池化模式 %r" % (mode,) + "。修法：用 max 或 avg")
    return y.reshape(N, C, oh, ow)


def _avg_pool2d_slices(x, N, C, H, W, kh, kw, sh, sw, ph, pw, oh, ow,
                       count_include_pad=True, divisor_override=None):
    """avg_pool2d 的切片+stack+sum 实现（用原生 slice/cat/sum 内核，避免 3.6M 大 gather）。"""
    from . import cat as _cat, stack as _stack, zeros as _zeros
    pb = max(0, (oh - 1) * sh + kh - (H + ph))
    pr = max(0, (ow - 1) * sw + kw - (W + pw))
    xp = x
    if pw or pr:
        parts = []
        if pw:
            parts.append(_zeros(N, C, H, pw, device=x.device))
        parts.append(xp)
        if pr:
            parts.append(_zeros(N, C, H, pr, device=x.device))
        xp = parts[0] if len(parts) == 1 else _cat(parts, dim=3)
    if ph or pb:
        parts = []
        if ph:
            parts.append(_zeros(N, C, ph, int(xp.shape[3]), device=x.device))
        parts.append(xp)
        if pb:
            parts.append(_zeros(N, C, pb, int(xp.shape[3]), device=x.device))
        xp = parts[0] if len(parts) == 1 else _cat(parts, dim=2)
    slices = []
    for a in range(kh):
        for b in range(kw):
            slices.append(xp[:, :, a:a + oh * sh:sh, b:b + ow * sw:sw])
    st = _stack(slices, dim=4)                       # [N,C,oh,ow,kh*kw]
    s = st.sum(axis=4)                               # [N,C,oh,ow]
    if divisor_override is not None:
        return s / _like(np.float32(divisor_override), x)
    # 每个输出位置的除数（行 × 列）：count_include_pad 时数 padded 区 [-p, n+p)，否则数有效输入
    ai = np.arange(kh, dtype=np.int64)[None, :]
    bj = np.arange(kw, dtype=np.int64)[None, :]
    ih = np.arange(oh, dtype=np.int64)[:, None] * sh - ph + ai
    iw = np.arange(ow, dtype=np.int64)[:, None] * sw - pw + bj
    if count_include_pad:
        rc = (((ih >= -ph) & (ih < H + ph)).sum(axis=1)).astype(np.float32)
        cc = (((iw >= -pw) & (iw < W + pw)).sum(axis=1)).astype(np.float32)
    else:
        rc = (((ih >= 0) & (ih < H)).sum(axis=1)).astype(np.float32)
        cc = (((iw >= 0) & (iw < W)).sum(axis=1)).astype(np.float32)
    div = np.maximum(rc[:, None] * cc[None, :], 1.0).reshape(1, 1, oh, ow)
    return s / _like(div, x)


def _pool1d(x, kernel, stride, padding, mode, count_include_pad=True, divisor_override=None,
            ceil_mode=False):
    x = _as_tensor(x)
    if len(x.shape) != 3:
        raise ValueError("pool1d 期望 [N,C,L]，收到 shape=%s" % (tuple(x.shape),) +
                         "。修法：把通道维放在第 1 维")
    N, C, L = (int(s) for s in x.shape)
    if getattr(x, "device", "cpu") == "cuda":
        # R237: 专用 1D 池化原生内核（不再经 H=1 的 2D 视图）
        from .native_kernels import pool1d as _native_pool1d
        _res = _native_pool1d(x, mode, kernel, stride, padding,
                              count_include_pad=count_include_pad,
                              divisor_override=divisor_override, ceil_mode=ceil_mode)
        if _res is not None:
            return _res
    y = _pool2d(x.reshape(N, C, 1, L), (1, _pair(kernel)[0]),
                (1, _pair(stride if stride is not None else kernel)[0]),
                (0, _pair(padding)[0]), mode, count_include_pad=count_include_pad,
                divisor_override=divisor_override, ceil_mode=ceil_mode)
    return y.reshape(N, C, int(y.shape[3]))


class MaxPool2d(Module):
    def __init__(self, kernel_size, stride=None, padding=0, ceil_mode=False):
        super().__init__()
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding
        self.ceil_mode = bool(ceil_mode)

    def forward(self, x):
        return _pool2d(x, self.kernel_size, self.stride, self.padding, "max",
                       ceil_mode=self.ceil_mode)


class AvgPool2d(Module):
    def __init__(self, kernel_size, stride=None, padding=0, count_include_pad=True,
                 divisor_override=None, ceil_mode=False):
        super().__init__()
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding
        self.count_include_pad = bool(count_include_pad)
        self.divisor_override = divisor_override
        self.ceil_mode = bool(ceil_mode)

    def forward(self, x):
        return _pool2d(x, self.kernel_size, self.stride, self.padding, "avg",
                       count_include_pad=self.count_include_pad,
                       divisor_override=self.divisor_override, ceil_mode=self.ceil_mode)


class MaxPool1d(Module):
    def __init__(self, kernel_size, stride=None, padding=0, ceil_mode=False):
        super().__init__()
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding
        self.ceil_mode = bool(ceil_mode)

    def forward(self, x):
        return _pool1d(x, self.kernel_size, self.stride, self.padding, "max",
                       ceil_mode=self.ceil_mode)


class AvgPool1d(Module):
    def __init__(self, kernel_size, stride=None, padding=0, count_include_pad=True,
                 divisor_override=None, ceil_mode=False):
        super().__init__()
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding
        self.count_include_pad = bool(count_include_pad)
        self.divisor_override = divisor_override
        self.ceil_mode = bool(ceil_mode)

    def forward(self, x):
        return _pool1d(x, self.kernel_size, self.stride, self.padding, "avg",
                       count_include_pad=self.count_include_pad,
                       divisor_override=self.divisor_override, ceil_mode=self.ceil_mode)


# ---------------- BatchNorm ----------------
class _BatchNorm(Module):
    """两遍法 BatchNorm：均值 → 中心化后求方差；训练时更新 running 统计。"""

    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.momentum = None if momentum is None else float(momentum)   # R173: None → cumulative average
        self.affine = bool(affine)
        self.track_running_stats = bool(track_running_stats)   # R171
        self.num_batches_tracked = 0                            # R173
        if affine:
            self.weight = Parameter(np.ones(self.num_features, np.float32))
            self.bias = Parameter(np.zeros(self.num_features, np.float32))
        else:
            self.weight = None
            self.bias = None
        self.running_mean = np.zeros(self.num_features, np.float32)
        self.running_var = np.ones(self.num_features, np.float32)

    def _reduce(self, x, reduce_axes):
        """沿 reduce_axes 依次做单轴 mean（CUDA 的 mean 只支持单轴）。"""
        y = x
        for ax in sorted(reduce_axes, reverse=True):
            y = y.mean(axis=ax)
        return y

    def reset_running_stats(self):
        """torch 同名方法：running_mean=0、running_var=1、num_batches_tracked=0（R177）。"""
        self.running_mean = np.zeros(self.num_features, np.float32)
        self.running_var = np.ones(self.num_features, np.float32)
        self.num_batches_tracked = 0

    def forward(self, x):
        x = _as_tensor(x)
        shape = tuple(int(s) for s in x.shape)
        if len(shape) < 2:
            raise ValueError("BatchNorm 期望至少 [N,C,...]，收到 shape=%s" % (shape,) +
                             "。修法：检查输入维度")
        C = shape[1]
        if C != self.num_features:
            raise ValueError("BatchNorm 的 num_features=%d 与输入通道 %d 不一致"
                             % (self.num_features, C) + "。修法：按输入通道数建 BatchNorm")
        reduce_axes = [0] + list(range(2, len(shape)))
        # R171: track_running_stats=False → 永远用 batch 统计（train/eval 都是），且不更新 running 统计
        if getattr(self, "training", True) or not getattr(self, "track_running_stats", True):
            m = self._reduce(x, reduce_axes)                     # [C]
            m3 = m.reshape(*([1, C] + [1] * (len(shape) - 2)))
            d = x - m3
            v = self._reduce(d * d, reduce_axes)                 # [C]（总体方差）
            if getattr(self, "track_running_stats", True):
                mn = np.asarray(m.to_numpy(), np.float32).reshape(-1)
                vn = np.asarray(v.to_numpy(), np.float32).reshape(-1)
                n = 1
                for ax in reduce_axes:
                    n *= shape[ax]
                self.num_batches_tracked = getattr(self, "num_batches_tracked", 0) + 1
                mom = self.momentum
                if mom is None:
                    mom = 1.0 / float(self.num_batches_tracked)   # R173: cumulative moving average
                self.running_mean = (1 - mom) * self.running_mean + mom * mn
                unb = vn * (n / max(n - 1, 1))
                self.running_var = (1 - mom) * self.running_var + mom * unb
        else:
            m3 = _like(self.running_mean.reshape(*([1, C] + [1] * (len(shape) - 2))), x)
            d = x - m3
            v = _like(self.running_var.reshape(-1), x)
        v3 = v.reshape(*([1, C] + [1] * (len(shape) - 2)))
        y = d / _sqrt(v3 + self.eps)
        if self.affine:
            y = y * self.weight.reshape(*([1, C] + [1] * (len(shape) - 2)))
            y = y + self.bias.reshape(*([1, C] + [1] * (len(shape) - 2)))
        return y


def _sqrt(t):
    from . import sqrt as _s
    return _s(t)


class BatchNorm1d(_BatchNorm):
    pass


class BatchNorm2d(_BatchNorm):
    pass
