# -*- coding: utf-8 -*-
"""RMSNorm（参考后端适配）：数学只有一份，来自 `tgai_go.train.rmsnorm.cpu`。"""
import numpy as np

from ...rmsnorm.cpu import ref_bwd, ref_fwd
from .buffer import NpBuf, arr_of


class NormMixin:
    def rmsnorm_fwd(self, x, w, seq, d, eps):
        """设备缓冲级契约：x (seq, d) / w (d,) 为 NpBuf，返回 NpBuf。"""
        seq, d = int(seq), int(d)
        xa = arr_of(x)
        out_shape = tuple(xa.shape)
        if not (seq and d):
            return NpBuf(np.zeros(out_shape, np.float32), np.float32)
        y = ref_fwd(xa.reshape(seq, d), arr_of(w).reshape(d), eps)
        return NpBuf(y.reshape(out_shape), np.float32)

    def rmsnorm_bwd(self, dy, x, w, seq, d, eps):
        """返回 (dx, dw) 两个 NpBuf。"""
        seq, d = int(seq), int(d)
        xa, dya, wa = arr_of(x), arr_of(dy), arr_of(w)
        if not (seq and d):
            return (NpBuf(np.zeros(xa.shape, np.float32), np.float32),
                    NpBuf(np.zeros(wa.shape, np.float32), np.float32))
        dx, dw = ref_bwd(dya.reshape(seq, d), xa.reshape(seq, d), wa.reshape(d), eps)
        return NpBuf(dx.reshape(xa.shape), np.float32), NpBuf(dw.reshape(wa.shape), np.float32)
