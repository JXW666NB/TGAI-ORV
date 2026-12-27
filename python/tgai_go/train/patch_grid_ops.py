# -*- coding: utf-8 -*-
"""R231 — 图像 patch / 空间采样算子：`F.unfold`(im2col) / `F.fold`、`grid_sample`、`affine_grid`。

补齐多模态/视觉/扩散常用但 ORV 之前缺失的 4 个 API：
  * `unfold(input, kernel_size, dilation=1, padding=0, stride=1)` —— 对齐 `torch.nn.functional.unfold`
    （**im2col**，输出 [N, C*kh*kw, L]；与 R228 的 `T.unfold` = Tensor.unfold 分帧滑窗不同）。
    实现：一次 gather_flat；无效（padding）位置从尾部的 0 哨兵取，前向 0、梯度不回流。
  * `fold(input, output_size, kernel_size, dilation=1, padding=0, stride=1)` —— gather 的转置
    （`scatter_flat` 累加重叠 patch，自动可微，CPU/CUDA 共用）。
  * `grid_sample(input, grid, mode="bilinear", padding_mode="zeros", align_corners=None)`
    —— 2D 双线性/最近邻采样；zeros / border / reflection 三种 padding；align_corners True/False/None。
    前向与反向都走 ORV autograd：gather 取 4 角点值（常数索引），权重 w(g) 是关于 grid 的可微表达式，
    因此对 input 的梯度经 gather_flat 反向 scatter，对 grid 的梯度经权重自动求导（与 torch 语义一致，
    含 zeros 越界权重置 0 / border 坐标 clamp / reflection 折返的 ±1 斜率）。
  * `affine_grid(theta, size, align_corners=None)` —— 2D 仿射采样网格（`[N,2,3]` → `[N,H,W,2]`），
    对 theta 可微。

限制：grid_sample 暂只支持 4D 输入（3D/5D 明确报 NotImplementedError）；uint8 输出未做。
"""
import numpy as np

from . import Tensor, _as_tensor

__all__ = ["unfold", "fold", "grid_sample", "affine_grid"]

_UNFOLD_PLAN_CACHE = {}


def _pair(v, name):
    if isinstance(v, (tuple, list)):
        if len(v) != 2:
            raise ValueError("%s 需要 2 元组，收到 %r" % (name, v))
        return int(v[0]), int(v[1])
    return int(v), int(v)


def _unfold_plan(N, C, H, W, kh, kw, dh, dw, ph, pw, sh, sw):
    key = (N, C, H, W, kh, kw, dh, dw, ph, pw, sh, sw)
    hit = _UNFOLD_PLAN_CACHE.get(key)
    if hit is not None:
        return hit
    if sh <= 0 or sw <= 0 or dh <= 0 or dw <= 0 or kh <= 0 or kw <= 0:
        raise ValueError("unfold/fold: kernel/stride/dilation 必须为正")
    oh = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    if oh <= 0 or ow <= 0:
        raise ValueError("unfold/fold 输出空间尺寸非正（oh=%d ow=%d）" % (oh, ow))
    hpos = (np.arange(oh, dtype=np.int64)[:, None] * sh - ph
            + np.arange(kh, dtype=np.int64)[None, :] * dh)          # [oh, kh]
    wpos = (np.arange(ow, dtype=np.int64)[:, None] * sw - pw
            + np.arange(kw, dtype=np.int64)[None, :] * dw)          # [ow, kw]
    hpos_t = hpos.T                                               # [kh, oh]
    wpos_t = wpos.T                                               # [kw, ow]
    valid = ((hpos_t[:, None, :, None] >= 0) & (hpos_t[:, None, :, None] < H)
             & (wpos_t[None, :, None, :] >= 0) & (wpos_t[None, :, None, :] < W))
    # [1,1,kh,kw,oh,ow]
    hc = np.clip(hpos_t, 0, H - 1)[None, None, :, None, :, None]
    wc = np.clip(wpos_t, 0, W - 1)[None, None, None, :, None, :]
    base = ((np.arange(N, dtype=np.int64) * (C * H * W))[:, None, None, None, None, None]
            + (np.arange(C, dtype=np.int64) * (H * W))[None, :, None, None, None, None])
    raw = base + hc * W + wc                                      # [N,C,kh,kw,oh,ow]
    plane_total = N * C * H * W
    idx = np.where(valid, raw, plane_total).reshape(-1).astype(np.int64)
    hit = (oh, ow, idx, plane_total)
    if len(_UNFOLD_PLAN_CACHE) >= 16:
        _UNFOLD_PLAN_CACHE.clear()
    _UNFOLD_PLAN_CACHE[key] = hit
    return hit


def unfold(input, kernel_size, dilation=1, padding=0, stride=1):
    """F.unfold（im2col）：[N,C,H,W] → [N, C*kh*kw, oh*ow]；与 torch.nn.functional.unfold 对齐。

    注意：不是 Tensor.unfold/滑窗（那是 `T.unfold`，R228）。
    """
    from . import cat as _cat, zeros as _zeros
    from .indexing import gather_flat
    x = _as_tensor(input)
    if len(tuple(x.shape)) != 4:
        raise ValueError("F.unfold 需要 4D [N,C,H,W]，收到 shape=%s（1D/3D 张量请先 unsqueeze）"
                         % (tuple(x.shape),))
    N, C, H, W = (int(s) for s in x.shape)
    kh, kw = _pair(kernel_size, "kernel_size")
    dh, dw = _pair(dilation, "dilation")
    ph, pw = _pair(padding, "padding")
    sh, sw = _pair(stride, "stride")
    oh, ow, idx, plane_total = _unfold_plan(N, C, H, W, kh, kw, dh, dw, ph, pw, sh, sw)
    xpad = _cat([x.reshape(-1), _zeros(1, device=x.device)], dim=0)
    cols = gather_flat(xpad, idx)
    return cols.reshape(N, C * kh * kw, oh * ow)


def fold(input, output_size, kernel_size, dilation=1, padding=0, stride=1):
    """F.fold：把 patch 列 [N, C*kh*kw, L] 折叠回 [N,C,H,W]，重叠位置累加；与 torch 对齐。"""
    from . import narrow as _narrow
    from .indexing import scatter_flat
    x = _as_tensor(input)
    if len(tuple(x.shape)) != 3:
        raise ValueError("F.fold 需要 3D [N, C*kh*kw, L]，收到 shape=%s" % (tuple(x.shape),))
    N, CK, L = (int(s) for s in x.shape)
    oh_size, ow_size = _pair(output_size, "output_size")
    kh, kw = _pair(kernel_size, "kernel_size")
    dh, dw = _pair(dilation, "dilation")
    ph, pw = _pair(padding, "padding")
    sh, sw = _pair(stride, "stride")
    if CK % (kh * kw) != 0:
        raise ValueError("F.fold: 通道维 %d 不能被 kh*kw=%d 整除" % (CK, kh * kw))
    C = CK // (kh * kw)
    oh, ow, idx, plane_total = _unfold_plan(N, C, oh_size, ow_size, kh, kw,
                                             dh, dw, ph, pw, sh, sw)
    if oh * ow != L:
        raise ValueError("F.fold: 由 output_size=%r kernel/stride/padding 推出 L=%d，"
                         "但输入 L=%d" % ((oh_size, ow_size), oh * ow, L))
    out = scatter_flat(x.reshape(-1), idx, plane_total + 1)
    out = _narrow(out, 0, 0, plane_total)
    return out.reshape(N, C, oh_size, ow_size)


# ─────────────────────── grid_sample / affine_grid ───────────────────────


def _reflect_coord(u, W, align_corners):
    """对不同坐标 u 做 reflection 折返（返回 numpy 与可微Tensor版本都需要的常量）。

    align_corners=True:  范围 [0, W-1]（span=W-1, min=0）
    align_corners=False: 范围 [-0.5, W-0.5]（span=W, min=-0.5）
    折返公式与 PyTorch grid_sampler reflect_coordinates 一致：
        in = |u - min|; extra = in - floor(in/span)*span; odd = floor(in/span) % 2
        u' = (1-2*odd)*extra + min + odd*span
    """
    if align_corners:
        min_v = 0.0
        span = float(max(W - 1, 0))
    else:
        min_v = -0.5
        span = float(W)


def grid_sample(input, grid, mode="bilinear", padding_mode="zeros", align_corners=None):
    """2D F.grid_sample（[N,C,H,W] × [N,Hout,Wout,2] → [N,C,Hout,Wout]）。

    grid[...,0] = x（水平/W 方向，归一化到 [-1,1]），grid[...,1] = y（垂直/H 方向）。
    mode: 'bilinear' | 'nearest'；padding_mode: 'zeros' | 'border' | 'reflection'；
    align_corners: None(≡False) / True / False。
    """
    from . import Tensor as _T, cat as _cat, clamp as _clamp, narrow as _narrow
    from .indexing import gather_flat
    x = _as_tensor(input)
    g = _as_tensor(grid)
    xs = tuple(int(s) for s in x.shape)
    gs = tuple(int(s) for s in g.shape)
    if len(xs) != 4:
        raise NotImplementedError("grid_sample: 目前只支持 4D 输入 [N,C,H,W]，收到 shape=%s"
                                  % (xs,))
    if len(gs) != 4 or gs[3] != 2:
        raise ValueError("grid_sample: grid 需要 [N,Hout,Wout,2]，收到 shape=%s" % (gs,))
    if xs[0] != gs[0]:
        raise ValueError("grid_sample: input batch=%d 与 grid batch=%d 不一致" % (xs[0], gs[0]))
    if mode not in ("bilinear", "nearest"):
        raise ValueError("grid_sample: mode 只支持 'bilinear'/'nearest'，收到 %r" % (mode,))
    if padding_mode not in ("zeros", "border", "reflection"):
        raise ValueError("grid_sample: padding_mode 只支持 zeros/border/reflection，收到 %r"
                         % (padding_mode,))
    if align_corners is None:
        ac = False
    else:
        ac = bool(align_corners)
    N, C, H, W = xs
    No, Ho, Wo = gs[0], gs[1], gs[2]
    # 归一化 → 未归一化坐标（可微）
    if ac:
        ax = float(W - 1) / 2.0
        bx = float(W - 1) / 2.0
        ay = float(H - 1) / 2.0
        by = float(H - 1) / 2.0
    else:
        ax = float(W) / 2.0
        bx = float(W) / 2.0 - 0.5
        ay = float(H) / 2.0
        by = float(H) / 2.0 - 0.5
    # 取 grid 分量（narrow 保持可微）
    gx = _narrow(g, 3, 0, 1).reshape(N, Ho, Wo)      # [N,Ho,Wo]
    gy = _narrow(g, 3, 1, 1).reshape(N, Ho, Wo)
    ix = gx * ax + bx                                 # 可微
    iy = gy * ay + by

    # ── 计算反射/边界前的 numpy 坐标（用于 floor/索引/掩码常量；梯度走 Tensor 分支） ──
    ix_np = ix.to_numpy().astype(np.float64)
    iy_np = iy.to_numpy().astype(np.float64)

    # helper：对坐标做 padding 变换，同时给出可微 Tensor 坐标与 numpy 常量
    def _prep(u_t, u_np, Wd, axis_name):
        if padding_mode == "zeros":
            return u_t, u_np, None, None
        if padding_mode == "border":
            lo, hi = 0.0, float(Wd - 1)
            u_c = _clamp(u_t, lo, hi)
            u_n = np.clip(u_np, lo, hi)
            return u_c, u_n, None, None
        # reflection
        if ac:
            min_v, span = 0.0, float(max(Wd - 1, 0))
        else:
            min_v, span = -0.5, float(Wd)
        if span <= 0:
            z = u_t * 0.0
            return z, np.zeros_like(u_np), None, None
        in_n = np.abs(u_np - min_v)
        flips = np.floor(in_n / span)
        extra_n = in_n - flips * span
        odd = (flips.astype(np.int64) % 2 == 1)
        u_ref_np = np.where(odd, span - extra_n + min_v, extra_n + min_v)
        sign_np = np.where(u_np >= min_v, 1.0, -1.0)
        sign_t = _const(sign_np, u_t)
        u_diff = u_t - min_v
        in_t = u_diff * sign_t                  # = |u-min|，grad = sign(u-min)
        extra_t = in_t - _const(flips, u_t) * span
        odd_t = _const(odd.astype(np.float32), u_t)
        u_ref_t = (_const(1.0, u_t) - odd_t * 2.0) * extra_t + _const(min_v, u_t) + odd_t * span
        return u_ref_t, u_ref_np, None, None

    # _const: numpy 常数 → 与 Tensor 同 device 的常量 Tensor
    def _const(arr, like):
        arr = np.asarray(arr, np.float32)
        t = Tensor(np.ascontiguousarray(arr))
        dev = str(getattr(like, "device", "cpu"))
        if dev != "cpu":
            t = t.to(dev)
        return t

    ux_t, ux_np, _, _ = _prep(ix, ix_np, W, "x")
    uy_t, uy_np, _, _ = _prep(iy, iy_np, H, "y")

    if mode == "bilinear":
        x0 = np.floor(ux_np).astype(np.int64)
        y0 = np.floor(uy_np).astype(np.int64)
        fx_t = ux_t - _const(x0, ux_t)                 # 可微（对 ux_t 导数 1）
        fy_t = uy_t - _const(y0, uy_t)
        x1 = x0 + 1
        y1 = y0 + 1
        if padding_mode == "zeros":
            mx0 = (x0 >= 0) & (x0 < W)
            mx1 = (x1 >= 0) & (x1 < W)
            my0 = (y0 >= 0) & (y0 < H)
            my1 = (y1 >= 0) & (y1 < H)
            x0c = np.clip(x0, 0, W - 1)
            x1c = np.clip(x1, 0, W - 1)
            y0c = np.clip(y0, 0, H - 1)
            y1c = np.clip(y1, 0, H - 1)
            m00 = (mx0 & my0).astype(np.float32)
            m01 = (mx0 & my1).astype(np.float32)
            m10 = (mx1 & my0).astype(np.float32)
            m11 = (mx1 & my1).astype(np.float32)
        else:
            x0c = np.clip(x0, 0, W - 1)
            x1c = np.clip(x1, 0, W - 1)
            y0c = np.clip(y0, 0, H - 1)
            y1c = np.clip(y1, 0, H - 1)
            m00 = m01 = m10 = m11 = None
        # gather 4 个角点（索引为 numpy 常数；对 input 的梯度经 gather_flat 反向 scatter）
        plane = H * W
        base = (np.arange(N, dtype=np.int64) * (C * plane))[:, None]     # [N,1]
        cbase = (np.arange(C, dtype=np.int64) * plane)[None, :]          # [1,C]
        # 形状 [N, C, Ho, Wo] → 扁平
        out_shape = (N, C, Ho, Wo)
        wshape = (N, 1, Ho, Wo)
        # 组装 flatten 索引: [N,C,Ho,Wo]
        def _gather_corner(yc, xc):
            idx = (base[:, :, None, None]
                   + cbase[:, :, None, None]
                   + (yc[:, None, :, :] * W + xc[:, None, :, :]))
            return gather_flat(x.reshape(-1), idx.reshape(-1)).reshape(out_shape)
        ox = fx_t.reshape(wshape)
        oy = fy_t.reshape(wshape)
        w00 = (1.0 - ox) * (1.0 - oy)
        w01 = (1.0 - ox) * oy
        w10 = ox * (1.0 - oy)
        w11 = ox * oy
        y = None
        for (yc, xc, wt, msk) in ((y0c, x0c, w00, m00), (y1c, x0c, w01, m01),
                                  (y0c, x1c, w10, m10), (y1c, x1c, w11, m11)):
            gc = _gather_corner(yc, xc)
            if msk is not None:
                wt = wt * _const(msk.reshape(wshape), wt)
            term = gc * wt
            y = term if y is None else y + term
        return y
    # nearest
    if padding_mode == "zeros":
        ux_r = ux_np
        uy_r = uy_np
    else:
        ux_r = ux_np
        uy_r = uy_np
    # torch grid_sampler nearest 用 nearbyint（round-half-to-even）；与 np.rint 一致
    xr = np.rint(ux_r).astype(np.int64)
    yr = np.rint(uy_r).astype(np.int64)
    if padding_mode == "zeros":
        valid = (xr >= 0) & (xr < W) & (yr >= 0) & (yr < H)
    else:
        valid = np.ones_like(xr, dtype=bool)
    xrc = np.clip(xr, 0, W - 1)
    yrc = np.clip(yr, 0, H - 1)
    plane = H * W
    base = (np.arange(N, dtype=np.int64) * (C * plane))[:, None]         # [N,1]
    cbase = (np.arange(C, dtype=np.int64) * plane)[None, :]              # [1,C]
    idx = base[:, :, None, None] + cbase[:, :, None, None] + (yrc[:, None, :, :] * W + xrc[:, None, :, :])
    vals = gather_flat(x.reshape(-1), idx.reshape(-1)).reshape(N, C, Ho, Wo)
    if padding_mode == "zeros" and not valid.all():
        mask = np.broadcast_to(valid[:, None, :, :], (N, C, Ho, Wo)).astype(np.float32)
        vals = vals * _const(mask, vals)
    # torch 在 nearest 模式下对 grid 的梯度为 0（而不是 None）；加一个零贡献项保持
    # grid 在计算图中（值不变，grid.grad = zeros）。用同形广播张量（CUDA 上避免
    # CPU 标量与 CUDA 张量相加的混用限制）。
    zshape = (N, 1, Ho, Wo)
    zero_link = (gx * 0.0).reshape(zshape) + (gy * 0.0).reshape(zshape)
    return vals + zero_link


def affine_grid(theta, size, align_corners=None):
    """F.affine_grid：theta [N,2,3] → grid [N,H,W,2]（2D；对 theta 可微）。"""
    from . import stack as _stack, narrow as _narrow
    th = _as_tensor(theta)
    ts = tuple(int(s) for s in th.shape)
    if len(ts) != 3 or ts[1] != 2 or ts[2] != 3:
        raise ValueError("affine_grid: 2D 需要 theta=[N,2,3]，收到 shape=%s（3D 暂不支持）" % (ts,))
    N = ts[0]
    if isinstance(size, (tuple, list)):
        if len(size) != 4:
            raise NotImplementedError("affine_grid: 目前只支持 4D size [N,C,H,W]，收到 %r" % (size,))
        sN, sC, H, W = (int(v) for v in size)
    else:
        raise ValueError("affine_grid: size 需为 [N,C,H,W]")
    if sN != N:
        raise ValueError("affine_grid: theta batch=%d 与 size[0]=%d 不一致" % (N, sN))
    if align_corners is None:
        ac = False
    else:
        ac = bool(align_corners)
    # 基坐标：x 沿 W（列），y 沿 H（行）；顺序与 torch 一致（y 从 -1 到 1 向下）
    if ac:
        xs = (np.arange(W, dtype=np.float32) * 2.0 / max(W - 1, 1) - 1.0) if W > 1 else np.zeros(W, np.float32)
        ys = (np.arange(H, dtype=np.float32) * 2.0 / max(H - 1, 1) - 1.0) if H > 1 else np.zeros(H, np.float32)
    else:
        xs = (np.arange(W, dtype=np.float32) * 2.0 + 1.0) / float(W) - 1.0
        ys = (np.arange(H, dtype=np.float32) * 2.0 + 1.0) / float(H) - 1.0
    gx = np.broadcast_to(xs[None, :], (H, W)).reshape(-1)
    gy = np.broadcast_to(ys[:, None], (H, W)).reshape(-1)
    one = np.ones(H * W, np.float32)
    base = Tensor(np.stack([gx, gy, one], axis=1).astype(np.float32))   # [HW,3]
    dev = str(getattr(th, "device", "cpu"))
    if dev != "cpu":
        base = base.to(dev)
    rows = []
    for n in range(N):
        tn = _narrow(th, 0, n, 1).reshape(2, 3)       # [2,3]
        # grid_n [HW,2] = base [HW,3] @ tn^T [3,2]
        grid_n = base @ tn.transpose(1, 0)
        rows.append(grid_n)
    if N == 1:
        g = rows[0]
    else:
        g = _stack(rows, dim=0)
    return g.reshape(N, H, W, 2)
