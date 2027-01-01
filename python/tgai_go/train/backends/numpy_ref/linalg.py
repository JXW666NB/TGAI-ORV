# -*- coding: utf-8 -*-
"""GEMM 家族（参考实现）：全部落到 numpy.matmul。"""
import numpy as np

from .buffer import NpBuf


def _mm(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.shape[-1] != b.shape[-2]:
        raise ValueError(
            "matmul: 形状不匹配 —— A%s @ B%s（A 最后一维 %d ≠ B 倒数第二维 %d）。"
            "修法：检查 GEMM 的转置标志，或先 reshape/transpose"
            % (a.shape, b.shape, a.shape[-1], b.shape[-2]))
    return NpBuf(np.matmul(a, b).astype(np.float32))


class LinalgMixin:
    def sgemm(self, A, B):
        return _mm(A.arr, B.arr)

    def gemm_nt(self, A, B):
        return _mm(A.arr, B.arr.T)

    def gemm_tn(self, A, B):
        return _mm(A.arr.T, B.arr)

    def bmm(self, A, B):
        return _mm(A.arr, B.arr)

    def sgemm_mode(self, A, B, mode):
        m = str(mode).upper()
        if m in ("NN", "NT", "TN", "TT"):
            a = A.arr.T if m[0] == "T" else A.arr
            b = B.arr.T if m[1] == "T" else B.arr
            return _mm(a, b)
        raise ValueError("sgemm_mode: 不支持 mode=%r。修法：用 'NN'/'NT'/'TN'/'TT'" % (mode,))

    def matmul_general(self, A, B):
        """支持批量/广播的矩阵乘（与 torch.matmul 语义一致）。"""
        return _mm(A.arr, B.arr)

    def sgemm_strided_batched(self, A, B, batch):
        return _mm(A.arr, B.arr)

    def sgemm_nt_strided_batched(self, A, B, batch):
        return _mm(A.arr, np.swapaxes(B.arr, -1, -2))

    def sgemm_tn_strided_batched(self, A, B, batch):
        return _mm(np.swapaxes(A.arr, -1, -2), B.arr)
