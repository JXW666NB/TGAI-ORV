# -*- coding: utf-8 -*-
"""参考后端的缓冲类型：与设备侧 GpuBuf 接口对齐的最小对象。"""
import numpy as np


def arr_of(buf):
    """取底层 ndarray（NpBuf 或裸 ndarray 都接受）。"""
    return buf.arr if hasattr(buf, "arr") else np.asarray(buf)


class NpBuf:
    """shape / n / dtype / nbytes 四件套 + 连续 float32 存储。"""

    __slots__ = ("arr", "shape", "n", "dtype", "nbytes")

    def __init__(self, arr, dtype=np.float32):
        a = np.asarray(arr, dtype=dtype)
        # ascontiguousarray 会把 0 维标量升成 shape (1,)；标量缓冲（如 ce_fwd）必须保留 shape ()
        self.arr = a if a.ndim == 0 else np.ascontiguousarray(a)
        self.shape = tuple(self.arr.shape)
        self.n = int(self.arr.size)
        self.dtype = dtype
        self.nbytes = int(self.arr.nbytes)

    def __repr__(self):
        return "NpBuf(shape=%s, dtype=%s)" % (self.shape, np.dtype(self.dtype).name)
