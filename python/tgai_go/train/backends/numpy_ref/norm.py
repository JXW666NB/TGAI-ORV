# -*- coding: utf-8 -*-
"""RMSNorm（参考实现）：公式对齐 `cuda.py::rmsnorm_fwd / rmsnorm_bwd` 的内核。"""
import numpy as np

from .buffer import NpBuf, arr_of


class NormMixin:
    def rmsnorm_fwd(self, x, w, seq, d, eps):
        """y = x * rsqrt(mean(x^2) + eps) * w；逐行，沿最后一维。"""
        seq, d = int(seq), int(d)
        xa = arr_of(x)
        out_shape = tuple(xa.shape)
        if not (seq and d):
            return NpBuf(np.zeros(out_shape, np.float32), np.float32)
        X = xa.reshape(seq, d).astype(np.float64)
        W = arr_of(w).reshape(d).astype(np.float64)
        rstd = 1.0 / np.sqrt((X * X).mean(axis=-1, keepdims=True) + float(eps))
        return NpBuf((X * rstd * W).reshape(out_shape).astype(np.float32), np.float32)

    def rmsnorm_bwd(self, dy, x, w, seq, d, eps):
        """返回 (dx, dw)。

        dx = rstd*dy*w - (rstd^3/d)*x*Σ_row(dy*w*x)；dw = Σ_row(dy*x*rstd)。
        """
        seq, d = int(seq), int(d)
        xa, dya, wa = arr_of(x), arr_of(dy), arr_of(w)
        if not (seq and d):
            return (NpBuf(np.zeros(xa.shape, np.float32), np.float32),
                    NpBuf(np.zeros(wa.shape, np.float32), np.float32))
        X = xa.reshape(seq, d).astype(np.float64)
        DY = dya.reshape(seq, d).astype(np.float64)
        W = wa.reshape(d).astype(np.float64)
        rstd = 1.0 / np.sqrt((X * X).mean(axis=-1, keepdims=True) + float(eps))
        dot = (DY * W * X).sum(axis=-1, keepdims=True)
        scale = (rstd ** 3) / float(d)
        dx = rstd * DY * W - scale * X * dot
        dw = (DY * X * rstd).sum(axis=0)
        return (NpBuf(dx.reshape(xa.shape).astype(np.float32), np.float32),
                NpBuf(dw.reshape(wa.shape).astype(np.float32), np.float32))
