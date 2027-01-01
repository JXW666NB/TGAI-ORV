# -*- coding: utf-8 -*-
"""RMSNorm 的 CPU 参考实现（也是该算子唯一的数学来源）。

* 输入/输出 float32 ndarray（host，任意前导维，最后一维 d）；
* 内部用 float64 累加后转回 float32；
* 与设备实现的容差基准见包文档（fwd: rtol=1e-5/atol=1e-6；bwd 用中心差分对拍）。

设备后端（HIP / 国产卡）的数值必须与该实现对拍后才允许 `available()` 为真。
"""
import numpy as np

from .kernel import RmsNormKernel


def _check(x, w):
    xa = np.asarray(x, dtype=np.float32)
    wa = np.asarray(w, dtype=np.float32)
    if xa.ndim < 1 or xa.shape[-1] < 1:
        raise ValueError("RMSNorm: x 需要至少 1 维且最后一维 > 0，收到 shape=%s" % (xa.shape,))
    d = xa.shape[-1]
    if wa.shape != (d,):
        raise ValueError("RMSNorm: w 形状应为 (%d,)（x 最后一维），收到 %s" % (d, wa.shape))
    return xa, wa


def ref_fwd(x, w, eps=1e-5):
    """y_ij = x_ij * rstd_i * w_j；rstd_i = 1 / sqrt(mean_j(x_ij²) + eps)。"""
    xa, wa = _check(x, w)
    X = xa.astype(np.float64)
    W = wa.astype(np.float64)
    rstd = 1.0 / np.sqrt((X * X).mean(axis=-1, keepdims=True) + float(eps))
    return (X * rstd * W).astype(np.float32)


def ref_bwd(dy, x, w, eps=1e-5):
    """返回 (dx, dw)：dx_ij = rstd*dy_ij*w_j − (rstd³/d)*x_ij*Σ_k(dy_ik*w_k*x_ik)；dw_j = Σ_i dy_ij*x_ij*rstd。"""
    xa, wa = _check(x, w)
    dya = np.asarray(dy, dtype=np.float32)
    if dya.shape != xa.shape:
        raise ValueError("RMSNorm bwd: dy 形状 %s 与 x 形状 %s 不一致" % (dya.shape, xa.shape))
    d = xa.shape[-1]
    X = xa.astype(np.float64)
    DY = dya.astype(np.float64)
    W = wa.astype(np.float64)
    rstd = 1.0 / np.sqrt((X * X).mean(axis=-1, keepdims=True) + float(eps))
    dot = (DY * W * X).sum(axis=-1, keepdims=True)
    dx = rstd * DY * W - (rstd ** 3 / float(d)) * X * dot
    dw = (DY * X * rstd).reshape(-1, d).sum(axis=0)
    return dx.astype(np.float32), dw.astype(np.float32)


class CpuRmsNorm(RmsNormKernel):
    """CPU 参考后端：恒可用，是数值真值与容差基准。"""

    name = "cpu"

    @classmethod
    def available(cls):
        return True

    def fwd(self, x, w, eps):
        return ref_fwd(x, w, eps)

    def bwd(self, dy, x, w, eps):
        return ref_bwd(dy, x, w, eps)
