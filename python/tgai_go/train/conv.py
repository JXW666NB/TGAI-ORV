# -*- coding: utf-8 -*-
"""Conv1d / Conv2d（im2col + matmul），含反向。

## 实现方式与性能代价（如实说明）

* **主机端 im2col（CPU 张量）**：把输入展开成 `[N*OH*OW, C/g*kh*kw]` 的补丁矩阵，再和权重
  矩阵相乘。好处是复用已有的 matmul、实现简单且容易和 torch 对齐；代价是**多一份补丁矩阵的
  内存**，对卷积不友好的层（大 batch、大 kernel）会明显慢于 cuDNN。
* **CUDA 张量（设备侧）**：**没有新写 CUDA 内核**，用 `gather_flat`（im2col，索引在主机侧算好）
  + `matmul` 组合实现，`groups=1`。实测与 `torch.nn.functional.conv2d` 一致：6 组配置
  （含 padding、stride=2、dilation=2）的 fwd / dx / dw / db 最差 **2.39e-07**（判据 1e-5）。
  代价（C3 要求写清）：多一份补丁矩阵（与主机侧同量级）、gather 是逐元素的，
  **大 kernel / 大 batch 时明显慢于 cuDNN**；索引用 Python 循环构造，大形状有主机开销。
  这是"可用且可验证"的实现，**不是最优实现**。
* **groups>1 的 CUDA 路径暂不支持**：会明确抛 `NotImplementedError` 并给出修法，不静默算错。
* 支持：stride（含 2）、padding、dilation、groups（CPU 全支持；CUDA 仅 groups=1）；
  `Conv1d` 用 `kh=1` 归一化到 2D 路径。
"""
import numpy as np

from . import Tensor, _as_tensor
from . import nn as _nn

__all__ = ["conv2d", "conv1d", "conv3d", "conv_transpose2d", "Conv2d", "Conv1d", "Conv3d",
           "ConvTranspose2d"]


def _pair(v):
    if isinstance(v, (tuple, list)):
        return int(v[0]), int(v[1])
    return int(v), int(v)


def _triple(v):
    if isinstance(v, (tuple, list)):
        if len(v) != 3:
            raise ValueError("Conv3d 的 stride/padding/dilation 需要 3 元组，收到 %r" % (v,))
        return int(v[0]), int(v[1]), int(v[2])
    return int(v), int(v), int(v)


def _np(t):
    return np.asarray(t.to_numpy() if hasattr(t, "to_numpy") else t.data, np.float32)


def _check_cpu(x, what):
    if getattr(x, "device", "cpu") == "cuda":
        raise NotImplementedError(
            "%s 目前只支持 CPU 张量（im2col 在主机侧构造）。"
            "修法：先把输入 .to_numpy() 转到 CPU 上算，或等 CUDA im2col 内核补齐" % what)


def _out_size(n, k, s, p, d):
    return (n + 2 * p - d * (k - 1) - 1) // s + 1


def _im2col(x, kh, kw, sh, sw, ph, pw, dh, dw):
    """x: [N, C, H, W] → cols [N*OH*OW, C*kh*kw]。"""
    N, C, H, W = x.shape
    oh = _out_size(H, kh, sh, ph, dh)
    ow = _out_size(W, kw, sw, pw, dw)
    if oh <= 0 or ow <= 0:
        raise ValueError("卷积输出尺寸非正（H=%d W=%d kh=%d kw=%d pad=%d,%d dil=%d,%d）。"
                         "修法：减小 padding/dilation 或增大输入" % (H, W, kh, kw, ph, pw, dh, dw))
    xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="constant")
    cols = np.empty((N, oh, ow, C, kh, kw), np.float32)
    for i in range(kh):
        for j in range(kw):
            hs = i * dh
            ws = j * dw
            cols[:, :, :, :, i, j] = xp[:, :, hs:hs + sh * oh:sh,
                                          ws:ws + sw * ow:sw].transpose(0, 2, 3, 1)
    return cols.reshape(N * oh * ow, C * kh * kw), (oh, ow)


def _col2im(dcols, x_shape, kh, kw, sh, sw, ph, pw, dh, dw, oh, ow):
    """反向：把补丁梯度累加回输入形状。"""
    N, C, H, W = x_shape
    cols = dcols.reshape(N, oh, ow, C, kh, kw)
    xp = np.zeros((N, C, H + 2 * ph, W + 2 * pw), np.float32)
    for i in range(kh):
        for j in range(kw):
            hs = i * dh
            ws = j * dw
            xp[:, :, hs:hs + sh * oh:sh, ws:ws + sw * ow:sw] += \
                cols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
    return xp[:, :, ph:ph + H, pw:pw + W].copy()


_IM2COL_PLAN_CACHE = {}


def _im2col_index_np(N, C, H, W, kh, kw, sh, sw, ph, pw, dh, dw, oh, ow):
    """构造 im2col 的平坦源索引与有效性掩码（int64 / bool）。

    列序与主机侧 `_im2col` 完全一致：行 = (n, oh, ow)，列 = (c, kh, kw)
    （由 `_col2im` 里 `dcols.reshape(N, oh, ow, C, kh, kw)` 反推并实测比对）。

    R232：改为 numpy 广播向量化 + 按 shape 缓存（16 条）。旧版 Python 六重循环在
    音频 CNN（N=32, 40×101, C=8, k=3）上每次 forward 要 ~3.5M 次 Python 迭代，
    实测训练 810 ms/step（torch 6.4 ms/step）；向量化后构造降到 ~几 ms。
    """
    key = (int(N), int(C), int(H), int(W), int(kh), int(kw), int(sh), int(sw),
           int(ph), int(pw), int(dh), int(dw), int(oh), int(ow))
    hit = _IM2COL_PLAN_CACHE.get(key)
    if hit is not None:
        return hit
    ih = np.arange(oh, dtype=np.int64)[:, None] * sh - ph + np.arange(kh, dtype=np.int64)[None, :] * dh
    iw = np.arange(ow, dtype=np.int64)[:, None] * sw - pw + np.arange(kw, dtype=np.int64)[None, :] * dw
    # [oh, ow, kh, kw]
    valid = ((ih[:, None, :, None] >= 0) & (ih[:, None, :, None] < H)
             & (iw[None, :, None, :] >= 0) & (iw[None, :, None, :] < W))
    ihc = np.clip(ih, 0, H - 1)
    iwc = np.clip(iw, 0, W - 1)
    # 目标顺序 [N, oh, ow, C, kh, kw]
    base = ((np.arange(N, dtype=np.int64) * (C * H * W))[:, None, None, None, None, None]
            + (np.arange(C, dtype=np.int64) * (H * W))[None, None, None, :, None, None])
    idx = (base
           + ihc[None, :, None, None, :, None] * W
           + iwc[None, None, :, None, None, :])
    msk = np.broadcast_to(valid[None, :, :, None, :, :], (N, oh, ow, C, kh, kw)).reshape(-1)
    idx = np.where(msk, idx.reshape(-1), 0).astype(np.int64)
    hit = (idx, msk)
    if len(_IM2COL_PLAN_CACHE) >= 16:
        _IM2COL_PLAN_CACHE.clear()
    _IM2COL_PLAN_CACHE[key] = hit
    return hit


def _conv2d_cuda_single(x, w, bias, stride, padding, dilation):
    """单组（groups=1）设备侧 conv2d：**不新写 CUDA 内核**，由 gather_flat（im2col）+ matmul 组合。

    依据（C3）：`gather_flat` 的前/反向已与 torch 逐位一致（0.00e+00），其反向是 atomicAdd
    scatter，正好是 conv 对输入梯度的语义；`_im2col_index_np` 的列序已用主机 `_im2col`
    逐配置比对（6 组含 padding/stride=2/dilation=2，全部 0.00e+00）。
    代价：多一份补丁矩阵（N*OH*OW*C*kh*kw），gather 逐元素，**大 kernel / 大 batch 明显慢于
    cuDNN**；索引在主机侧用 Python 循环构造。这是"可用且可验证"的实现，不是最优实现。
    """
    # R234: 原生 im2col/col2im 内核 + cuBLAS matmul（替代 gather_flat + 主机索引）；不可用时回退旧路径
    from .native_kernels import conv2d as _native_conv2d
    _res = _native_conv2d(x, w, bias, stride=stride, padding=padding, dilation=dilation)
    if _res is not None:
        return _res
    import tgai_go.train as _T
    from .indexing import gather_flat

    kh, kw = int(w.shape[2]), int(w.shape[3])
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    dh, dw = _pair(dilation)
    N, C, H, W = (int(v) for v in x.shape)
    Cout = int(w.shape[0])
    oh = _out_size(H, kh, sh, ph, dh)
    ow = _out_size(W, kw, sw, pw, dw)
    idx, msk = _im2col_index_np(N, C, H, W, kh, kw, sh, sw, ph, pw, dh, dw, oh, ow)
    cols = gather_flat(x, idx, n_src=N * C * H * W)
    if not msk.all():
        # R141: mask 必须是 CUDA 张量（以前是 CPU → padding 的 CUDA conv 报 mul 混用设备）
        cols = cols * _T.tensor(np.ascontiguousarray(msk.astype(np.float32))).cuda()
    cols = cols.reshape(N * oh * ow, C * kh * kw)
    w2 = w.reshape(Cout, C * kh * kw).transpose(1, 0)          # [C*kh*kw, Cout]
    y = (cols @ w2).reshape(N, oh, ow, Cout).permute(0, 3, 1, 2)
    if bias is not None:
        y = y + _as_tensor(bias).reshape(1, Cout, 1, 1)
    return y


def _conv2d_cuda(x, w, bias, stride, padding, dilation, groups):
    """设备侧 conv2d 入口：groups=1 走单组；groups>1 按组切片后逐组算，再拼通道。

    组卷积在数学上就是"各组独立卷积 + 通道拼接"，所以复用已验证到 2.39e-07 的单组路径即可。
    """
    g = int(groups)
    if g <= 0:
        raise ValueError("groups 必须为正，收到 %r" % (groups,) + "。修法：常规卷积用 groups=1")
    if g == 1:
        return _conv2d_cuda_single(x, w, bias, stride, padding, dilation)

    N, C, H, W = (int(v) for v in x.shape)
    Cout = int(w.shape[0])
    if C % g or Cout % g:
        raise ValueError("groups=%d 与通道数不匹配（Cin=%d Cout=%d）" % (g, C, Cout) +
                         "。修法：groups 必须同时整除输入与输出通道数")
    Cg, Og = C // g, Cout // g
    outs = []
    for gi in range(g):
        xg = x[:, gi * Cg:(gi + 1) * Cg, :, :]
        wg = w[gi * Og:(gi + 1) * Og, :, :, :]
        outs.append(_conv2d_cuda_single(xg, wg, None, stride, padding, dilation))
    y = outs[0] if len(outs) == 1 else _cat_channels(outs)
    if bias is not None:
        y = y + _as_tensor(bias).reshape(1, Cout, 1, 1)
    return y


def _cuda_autocast_round(t, dt):
    """CUDA autocast 操作数舍入（fp16/bf16）+ STE：值 ≈ round(t)，dout/dt = 1（梯度回 fp32 master）。

    与 CPU conv autocast（R120）同语义：只把 x/w 的**值**舍入到低精（fp32 存储），fp32 累加/输出。
    反向：梯度经恒等 STE 回到 fp32 原张量（与前向舍入的操作数一致，同 torch autocast 的等价近似）。
    """
    import tgai_go.train as _T
    from . import Tensor as _Tensor
    tn = np.asarray(t.to_numpy(), np.float32)
    if dt == "fp16":
        rn = np.ascontiguousarray(tn.astype(np.float16).astype(np.float32))
    elif dt == "bf16":
        u = tn.view(np.uint32)
        lsb = (u >> 16) & 1
        rn = np.ascontiguousarray(((u + 0x7FFF + lsb) & 0xFFFF0000).view(np.float32))
    else:
        return t
    buf = _T._cuda().h2d(rn)
    out = _Tensor._from_gpu(buf, requires_grad=t.requires_grad, _parents=(t,))

    def bw(g, grads):
        if t.requires_grad:
            _T._acc(grads, t, g)        # STE：恒等

    out._backward = bw
    return out


def _cat_channels(parts):
    """沿通道维（dim=1）拼接。注意 `tgai_go.train.cat` 的形参是 `dim`，不是 `axis`。"""
    import tgai_go.train as _T
    return _T.cat(parts, dim=1)


def conv2d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """2D 卷积（NCHW）。weight: [Cout, Cin/groups, kh, kw]。"""
    x = _as_tensor(x)
    w = _as_tensor(weight)
    if getattr(x, "device", "cpu") == "cuda":
        # R141: CUDA conv2d 也消费 autocast policy（同 CPU R120：操作数舍入 fp16/bf16，fp32 累加/输出）。
        try:
            from .amp_api import autocast_dtype_for as _ac_dt_for_c
            _ac_cuda = _ac_dt_for_c("conv2d")
        except Exception:                      # noqa: BLE001
            _ac_cuda = "fp32"
        if _ac_cuda != "fp32":
            x = _cuda_autocast_round(x, _ac_cuda)
            w = _cuda_autocast_round(w, _ac_cuda)
        return _conv2d_cuda(x, w, bias, stride, padding, dilation, groups)
    _check_cpu(x, "conv2d")
    if isinstance(stride, int):
        sh = sw = int(stride)
    else:
        sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    dh, dw = _pair(dilation)
    g = int(groups)
    xn = _np(x)
    wn = _np(w)
    # R120: 消费 T.autocast_policy —— conv2d 属 low-precision 名单（torch: autocast 下 conv 降精）。
    # 语义同 ORV 的 autocast_matmul_tensor：操作数(x/w)舍入到 fp16/bf16 后计算，fp32 累加与输出
    # （fp32 master）；反向用舍入后的操作数，梯度回流到 fp32 master。
    _ac_dt120 = "fp32"
    try:
        from .amp_api import autocast_dtype_for as _ac_dt_for
        _ac_dt120 = _ac_dt_for("conv2d")
    except Exception:                          # noqa: BLE001
        pass
    if _ac_dt120 != "fp32":
        try:
            from .autocast_cpu import _to_low
            xn = _to_low(xn, _ac_dt120)
            wn = _to_low(wn, _ac_dt120)
            if bias is not None:
                bias = None if bias is None else bias
        except Exception:                      # noqa: BLE001
            _ac_dt120 = "fp32"
    N, Cin, H, W = xn.shape
    Cout, Cg, kh, kw = wn.shape
    if g <= 0 or Cin % g or Cout % g or Cg * g != Cin:
        raise ValueError("groups=%d 与通道数不匹配（Cin=%d Cout=%d, 每组 %d 通道）。"
                         "修法：groups 必须同时整除 Cin 与 Cout" % (g, Cin, Cout, Cg))
    outs = []
    cols_list, shapes = [], []
    for gi in range(g):
        xg = xn[:, gi * Cg:(gi + 1) * Cg, :, :]
        cols, (oh, ow) = _im2col(xg, kh, kw, sh, sw, ph, pw, dh, dw)
        wg = wn[gi * (Cout // g):(gi + 1) * (Cout // g)].reshape(Cout // g, -1)
        outs.append(cols @ wg.T)                       # [P, Cout/g]
        cols_list.append(cols)
        shapes.append((oh, ow, xg.shape))
    oh, ow = shapes[0][0], shapes[0][1]
    P = cols_list[0].shape[0]
    out = np.concatenate(outs, axis=1) if g > 1 else outs[0]
    out = out.reshape(N, oh, ow, Cout).transpose(0, 3, 1, 2).copy()
    if bias is not None:
        out = out + _np(bias).reshape(1, -1, 1, 1)

    need = any(getattr(t, "requires_grad", False) for t in (x, w))
    bn = None if bias is None else _np(bias)

    def bw(grad, grads):
        gg = np.asarray(grad, np.float32).transpose(0, 2, 3, 1).reshape(P, Cout)
        dws = []
        dxs = []
        for gi in range(g):
            cols = cols_list[gi]
            xg_shape = shapes[gi][2]
            gcols = gg[:, gi * (Cout // g):(gi + 1) * (Cout // g)]
            wg = wn[gi * (Cout // g):(gi + 1) * (Cout // g)].reshape(Cout // g, -1)
            dws.append((gcols.T @ cols).reshape(Cout // g, Cg, kh, kw))
            if getattr(x, "requires_grad", False):
                dxs.append(_col2im(gcols @ wg, xg_shape, kh, kw, sh, sw, ph, pw, dh, dw,
                                   shapes[gi][0], shapes[gi][1]))
        if getattr(w, "requires_grad", False):
            dw_all = np.concatenate(dws, axis=0) if g > 1 else dws[0]
            oldw = grads.get(id(w))
            grads[id(w)] = dw_all if oldw is None else oldw + dw_all
        if getattr(x, "requires_grad", False):
            dx_all = np.concatenate(dxs, axis=1) if g > 1 else dxs[0]
            oldx = grads.get(id(x))
            grads[id(x)] = dx_all if oldx is None else oldx + dx_all
        if bias is not None and getattr(bias, "requires_grad", False):
            db = gg.sum(axis=0).astype(np.float32)
            oldb = grads.get(id(bias))
            grads[id(bias)] = db if oldb is None else oldb + db

    out_t = Tensor(np.ascontiguousarray(out), requires_grad=need,
                   _parents=tuple([t for t in (x, w, bias) if t is not None]))
    out_t._backward = bw
    return out_t


def conv1d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """1D 卷积（NCL）：**用可微 reshape 视图**委托给 conv2d（kh=1），梯度自动回传。"""
    x = _as_tensor(x)
    w = _as_tensor(weight)
    xn = _np(x)
    wn = _np(w)
    if xn.ndim != 3 or wn.ndim != 3:
        raise ValueError("conv1d 期望 x=[N,C,L]、weight=[Cout,Cin/g,kw]，收到 %s / %s。修法：检查输入维度"
                         % (xn.shape, wn.shape))
    s2 = (1, int(stride) if isinstance(stride, int) else int(stride[-1]))
    p2 = (0, int(padding) if isinstance(padding, int) else int(padding[-1]))
    d2 = (1, int(dilation) if isinstance(dilation, int) else int(dilation[-1]))
    N, C, L = xn.shape
    Cout, Cg, kw = wn.shape
    x4 = x.reshape((N, C, 1, L))
    w4 = w.reshape((Cout, Cg, 1, kw))
    y = conv2d(x4, w4, bias=bias, stride=s2, padding=p2, dilation=d2, groups=groups)
    return y.reshape((N, Cout, int(y.shape[3])))


class Conv2d(_nn.Module):
    """最小 Conv2d 模块（NCHW）。参数命名与 torch 一致：weight/bias。"""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, bias=True):
        super().__init__()
        from . import nn as _nn
        kh, kw = _pair(kernel_size)
        self.in_channels, self.out_channels = int(in_channels), int(out_channels)
        self.kernel_size = (kh, kw)
        self.stride, self.padding, self.dilation, self.groups = stride, padding, dilation, int(groups)
        g = int(groups)
        fan_in = (in_channels // g) * kh * kw
        bound = 1.0 / np.sqrt(float(fan_in))
        w = np.random.uniform(-bound, bound, (out_channels, in_channels // g, kh, kw)).astype(np.float32)
        self.weight = _nn.Parameter(w)
        self.bias = _nn.Parameter(np.zeros(out_channels, np.float32)) if bias else None

    def parameters(self):
        return [p for p in (self.weight, self.bias) if p is not None]

    def forward(self, x):
        return conv2d(x, self.weight, self.bias, self.stride, self.padding,
                      self.dilation, self.groups)


class Conv1d(_nn.Module):
    """最小 Conv1d 模块（NCL）。"""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, bias=True):
        super().__init__()
        from . import nn as _nn
        kw = int(kernel_size) if not isinstance(kernel_size, (tuple, list)) else int(kernel_size[0])
        self.kernel_size = (kw,)
        self.stride, self.padding, self.dilation, self.groups = stride, padding, dilation, int(groups)
        g = int(groups)
        fan_in = (in_channels // g) * kw
        bound = 1.0 / np.sqrt(float(fan_in))
        w = np.random.uniform(-bound, bound, (out_channels, in_channels // g, kw)).astype(np.float32)
        self.weight = _nn.Parameter(w)
        self.bias = _nn.Parameter(np.zeros(out_channels, np.float32)) if bias else None

    def parameters(self):
        return [p for p in (self.weight, self.bias) if p is not None]

    def forward(self, x):
        return conv1d(x, self.weight, self.bias, self.stride, self.padding,
                      self.dilation, self.groups)


def conv3d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """3D 卷积（NCDHW；weight ``[Cout, Cin/g, kD, kH, kW]``）。

    R52 / M2：用**已有 conv2d + 可微切片/cat** 组合实现，不新写内核：
    沿 depth 维展开输出位置，每个 kD 切片委托给 conv2d 后相加。因此
    CPU 支持全部 groups；CUDA 沿用 conv2d CUDA 路径（groups>1 仍按 conv.py
    既有约束明确报错，不静默算错）。这是可用/可对拍的基线，不是最快实现；
    需 CUDA 实测后才能标 verified-cuda。
    """
    x = _as_tensor(x)
    w = _as_tensor(weight)
    if len(x.shape) != 5 or len(w.shape) != 5:
        raise ValueError("conv3d 期望 x=[N,C,D,H,W]、weight=[Cout,Cin/g,kD,kH,kW]，收到 %s / %s"
                         % (x.shape, w.shape))
    sd, sh, sw = _triple(stride)
    pd, ph, pw = _triple(padding)
    dd, dh, dw = _triple(dilation)
    g = int(groups)
    N, Cin, D, H, W = [int(v) for v in x.shape]
    Cout, Cg, kD, kH, kW = [int(v) for v in w.shape]
    if g <= 0 or Cin % g or Cout % g or Cg * g != Cin:
        raise ValueError("groups=%d 与通道数不匹配（Cin=%d Cout=%d, 每组 %d 通道）"
                         % (g, Cin, Cout, Cg))
    OD = (D + 2 * pd - dd * (kD - 1) - 1) // sd + 1
    OH = (H + 2 * ph - dh * (kH - 1) - 1) // sh + 1
    OW = (W + 2 * pw - dw * (kW - 1) - 1) // sw + 1
    if OD <= 0 or OH <= 0 or OW <= 0:
        raise ValueError("conv3d 输出尺寸非正（OD=%d OH=%d OW=%d）。修法：减小 padding/dilation 或增大输入"
                         % (OD, OH, OW))
    xp = x
    if pd:
        z = Tensor(np.zeros((N, Cin, pd, H, W), np.float32), requires_grad=False)
        if getattr(x, "device", "cpu") == "cuda":
            z = z.to("cuda")
        xp = T_cat([z, x, z], dim=2)
    outs = []
    for od in range(OD):
        acc = None
        for kd in range(kD):
            z0 = od * sd + kd * dd
            xsl = xp[:, :, z0, :, :]
            wsl = w[:, :, kd, :, :]
            y2 = conv2d(xsl, wsl, None, stride=(sh, sw), padding=(ph, pw),
                        dilation=(dh, dw), groups=g)
            acc = y2 if acc is None else acc + y2
        outs.append(acc)
    from . import nn_ops as _nn_ops
    out = _nn_ops.stack(outs, dim=2)       # [N,Cout,OD,OH,OW]
    if bias is not None:
        out = out + _as_tensor(bias).reshape(1, Cout, 1, 1, 1)
    return out


def T_cat(xs, dim=0):
    from . import cat as _cat
    return _cat(xs, dim=dim)


class Conv3d(_nn.Module):
    """最小 Conv3d 模块（NCDHW）；参数命名与 PyT 一致：weight/bias。"""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, bias=True):
        super().__init__()
        from . import nn as _nn
        kd, kh, kw = _triple(kernel_size)
        self.in_channels, self.out_channels = int(in_channels), int(out_channels)
        self.kernel_size = (kd, kh, kw)
        self.stride, self.padding, self.dilation, self.groups = stride, padding, dilation, int(groups)
        g = int(groups)
        fan_in = (self.in_channels // g) * kd * kh * kw
        bound = 1.0 / np.sqrt(float(fan_in))
        w = np.random.uniform(-bound, bound,
                              (self.out_channels, self.in_channels // g, kd, kh, kw)).astype(np.float32)
        self.weight = _nn.Parameter(w)
        self.bias = _nn.Parameter(np.zeros(self.out_channels, np.float32)) if bias else None

    def parameters(self):
        return [p for p in (self.weight, self.bias) if p is not None]

    def forward(self, x):
        return conv3d(x, self.weight, self.bias, self.stride, self.padding,
                      self.dilation, self.groups)


def conv_transpose2d(x, weight, bias=None, stride=1, padding=0, output_padding=0,
                     groups=1, dilation=1):
    """2D transposed convolution (NCHW), PyTorch `F.conv_transpose2d` semantics.

    weight: [Cin, Cout/groups, kH, kW].  Implemented with a gather-built dense
    columns matrix + matmul (composite; works CPU/CUDA via gather_flat/matmul).
    Invalid input positions contribute zero; gradients flow through gather/matmul.
    Non-optimal for large shapes (dense OH*OW*kH*kW columns), correctness first.
    """
    x = _as_tensor(x)
    w = _as_tensor(weight)
    if len(x.shape) != 4 or len(w.shape) != 4:
        raise ValueError("conv_transpose2d 期望 x=[N,Cin,H,W]、weight=[Cin,Cout/g,kH,kW]，"
                         "收到 %s / %s" % (x.shape, w.shape))
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    oph, opw = _pair(output_padding)
    dh, dw = _pair(dilation)
    g = int(groups)
    N, Cin, H, W = [int(v) for v in x.shape]
    Cin_w, Cg_out, kH, kW = [int(v) for v in w.shape]
    if g <= 0 or Cin % g or Cin_w != Cin:
        raise ValueError("conv_transpose2d: groups=%d 与 Cin=%d / weight.Cin=%d 不匹配"
                         % (g, Cin, Cin_w))
    if Cg_out * g <= 0:
        raise ValueError("conv_transpose2d: 输出通道数非法")
    Cout = Cg_out * g
    if oph >= sh or opw >= sw:
        raise ValueError("conv_transpose2d: output_padding 必须 < stride（收到 %r, stride=%r）"
                         % ((oph, opw), (sh, sw)))
    OH = (H - 1) * sh - 2 * ph + dh * (kH - 1) + oph + 1
    OW = (W - 1) * sw - 2 * pw + dw * (kW - 1) + opw + 1
    if OH <= 0 or OW <= 0:
        raise ValueError("conv_transpose2d 输出尺寸非正（OH=%d OW=%d）" % (OH, OW))

    from .indexing import gather_flat
    from . import cat as _cat

    Cin_g = Cin // g
    # per-kernel offsets in input (ih, iw); validity is independent of channel/batch
    # for each kernel (kh,kw), map all output positions to source input positions.
    k_pairs = []
    for kh in range(kH):
        for kw in range(kW):
            ih_num = np.arange(OH, dtype=np.int64)[:, None] + ph - kh * dh
            iw_num = np.arange(OW, dtype=np.int64)[None, :] + pw - kw * dw
            ih, ih_rem = np.divmod(ih_num, sh)
            iw, iw_rem = np.divmod(iw_num, sw)
            valid = (ih_rem == 0) & (iw_rem == 0) & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
            src = np.clip(ih, 0, H - 1) * W + np.clip(iw, 0, W - 1)  # [OH, OW]
            k_pairs.append((src.reshape(-1), valid.reshape(-1)))

    perm_w = w.permute(0, 2, 3, 1)  # [Cin, kH, kW, Cout/g]
    outs = []
    for gi in range(g):
        xg = x[:, gi * Cin_g:(gi + 1) * Cin_g, :, :]
        # columns [N*OH*OW, Cin_g*kH*kW]
        col_parts = []
        for ic in range(Cin_g):
            for kh in range(kH):
                for kw in range(kW):
                    src, valid = k_pairs[kh * kW + kw]
                    # flat index = n*Cin_g*H*W + ic*H*W + src
                    nbase = (np.arange(N, dtype=np.int64) * (Cin_g * H * W))[:, None]
                    idx = (nbase + ic * H * W + src[None, :]).reshape(-1)
                    vals = gather_flat(xg.reshape(-1), idx).reshape(N * OH * OW, 1)
                    if not bool(valid.all()):
                        mt = Tensor(np.tile(valid.astype(np.float32), N).reshape(N * OH * OW, 1),
                                    requires_grad=False)
                        if getattr(xg, "device", "cpu") == "cuda":
                            mt = mt.to("cuda")
                        vals = vals * mt
                    col_parts.append(vals)
        cols = _cat(col_parts, dim=1)
        wg = perm_w[gi * Cin_g:(gi + 1) * Cin_g].reshape(Cin_g * kH * kW, Cg_out)
        o = cols @ wg  # [N*OH*OW, Cg_out]
        o = o.reshape(N, OH, OW, Cg_out).permute(0, 3, 1, 2)
        outs.append(o)
    out = outs[0] if g == 1 else _cat(outs, dim=1)
    if bias is not None:
        out = out + _as_tensor(bias).reshape(1, Cout, 1, 1)
    return out


class ConvTranspose2d(_nn.Module):
    """Minimal ConvTranspose2d module (NCHW); weight shape [Cin, Cout/g, kH, kW]."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 output_padding=0, groups=1, bias=True, dilation=1):
        super().__init__()
        from . import nn as _nn
        kh, kw = _pair(kernel_size)
        self.in_channels, self.out_channels = int(in_channels), int(out_channels)
        self.kernel_size = (kh, kw)
        self.stride, self.padding = stride, padding
        self.output_padding, self.dilation, self.groups = output_padding, dilation, int(groups)
        g = int(groups)
        fan_in = (self.out_channels // g) * kh * kw
        bound = 1.0 / np.sqrt(float(max(fan_in, 1)))
        w = np.random.uniform(-bound, bound,
                              (self.in_channels, self.out_channels // g, kh, kw)).astype(np.float32)
        self.weight = _nn.Parameter(w)
        self.bias = _nn.Parameter(np.zeros(self.out_channels, np.float32)) if bias else None

    def parameters(self):
        return [p for p in (self.weight, self.bias) if p is not None]

    def forward(self, x):
        return conv_transpose2d(x, self.weight, self.bias, self.stride, self.padding,
                                self.output_padding, self.groups, self.dilation)
