# -*- coding: utf-8 -*-
"""内存/拷贝 + 形状/布局 + 归约（参考实现）。"""
import numpy as np

from .buffer import NpBuf


class MemoryMixin:
    # ---------------- 内存 / 拷贝 ----------------
    def empty(self, shape, dtype=np.float32):
        return NpBuf(np.empty(shape, dtype=dtype), dtype)

    def zeros(self, shape, dtype=np.float32):
        return NpBuf(np.zeros(shape, dtype=dtype), dtype)

    def full(self, shape, value, dtype=np.float32):
        return NpBuf(np.full(shape, value, dtype=dtype), dtype)

    def clone(self, buf):
        return NpBuf(buf.arr.copy(), buf.dtype)

    def h2d(self, arr, dtype=np.float32, cache_slot=None):
        return NpBuf(np.asarray(arr), dtype)

    def d2h(self, buf):
        return np.array(buf.arr, copy=True)

    def sync(self):
        return None

    # ---------------- 形状 / 布局 ----------------
    def reshape(self, buf, shape):
        return NpBuf(buf.arr.reshape(shape), buf.dtype)

    def permute(self, buf, axes):
        return NpBuf(np.transpose(buf.arr, axes), buf.dtype)

    def swap_last2(self, buf):
        return NpBuf(np.swapaxes(buf.arr, -1, -2), buf.dtype)

    def transpose2d(self, buf):
        return NpBuf(buf.arr.T, buf.dtype)

    def broadcast_to(self, buf, shape):
        return NpBuf(np.broadcast_to(buf.arr, shape), buf.dtype)

    # ---------------- 归约 ----------------
    def sum_all(self, buf):
        return NpBuf(np.array(buf.arr.sum(dtype=np.float64), dtype=np.float32))

    def sum_axis(self, buf, axis, keepdims=False):
        return NpBuf(np.sum(buf.arr, axis=axis, keepdims=keepdims, dtype=np.float64)
                     .astype(np.float32), buf.dtype)

    def sumsq_sequential(self, buf):
        """sum(x^2)；用 float64 累加更稳（参考实现，不模仿归约顺序）。"""
        a = buf.arr.astype(np.float64)
        return NpBuf(np.array((a * a).sum(), dtype=np.float32))

    def read_scalar(self, buf):
        a = buf.arr
        if a.size != 1:
            raise ValueError(
                "read_scalar: 期望标量（size=1），实际 shape=%s。"
                "修法：先 sum_all 归约成标量再读" % (a.shape,))
        return float(a.reshape(()))
