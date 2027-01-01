# -*- coding: utf-8 -*-
"""逐元素算子（参考实现）。"""
import numpy as np

from .buffer import NpBuf


def _same(a, b, op, tag):
    if a.shape != b.shape:
        raise ValueError(
            "%s: 形状不一致 %s vs %s。修法：先 broadcast_to 把形状对齐"
            % (tag, a.shape, b.shape))
    return NpBuf(op(a.arr, b.arr).astype(np.float32))


class ElementwiseMixin:
    def add(self, a, b):
        return _same(a, b, np.add, "add")

    def add_(self, x, y):
        if x.shape != y.shape:
            raise ValueError("add_: 形状不一致 %s vs %s。修法：先 broadcast_to" % (x.shape, y.shape))
        x.arr += y.arr
        return x

    def mul(self, a, b):
        return _same(a, b, np.multiply, "mul")

    def scale(self, a, scalar):
        return NpBuf(a.arr * np.float32(scalar))

    def scale_inplace(self, a, scalar):
        a.arr *= np.float32(scalar)
        return a

    def div_scalar(self, a, scalar):
        if scalar == 0:
            raise ZeroDivisionError("div_scalar: 除数为 0。修法：检查分母（例如 RMSNorm 的 eps）")
        return NpBuf(a.arr / np.float32(scalar))

    def pow_scalar(self, a, p):
        return NpBuf(np.power(a.arr, np.float32(p)).astype(np.float32))

    def exp(self, a):
        return NpBuf(np.exp(a.arr).astype(np.float32))

    def sub_scale_(self, x, y, scalar):
        """x -= y * scalar（原地）。"""
        if x.shape != y.shape:
            raise ValueError("sub_scale_: 形状不一致 %s vs %s。修法：先 broadcast_to 对齐"
                             % (x.shape, y.shape))
        x.arr -= y.arr * np.float32(scalar)
        return x

    def unbroadcast(self, buf, shape):
        """把广播过的梯度按目标形状求和回去（反向必需）。"""
        a = buf.arr
        target = tuple(shape)
        while a.ndim > len(target):
            a = a.sum(axis=0)
        for i, sz in enumerate(target):
            if sz == 1 and a.shape[i] != 1:
                a = a.sum(axis=i, keepdims=True)
        return NpBuf(np.ascontiguousarray(a.astype(np.float32)))
