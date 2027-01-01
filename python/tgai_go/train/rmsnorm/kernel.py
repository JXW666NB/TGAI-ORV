# -*- coding: utf-8 -*-
"""RMSNorm 的 backend 抽象：一个算子一个协议，按名字注册 / 自动选择。

所有后端必须**同签名、同语义**（host 级 float32 ndarray）：
    fwd(x, w, eps) -> ndarray           # x (..., d)，w (d,) → y (..., d)
    bwd(dy, x, w, eps) -> (dx, dw)      # dx 同 x，dw 同 w

`available()` 的语义是「当前环境**完整可用**（能真正在这台机器上算出正确结果）」，
不是「库存在」。设备后端没在真机验证前必须返回 False（详见 hip.py 的闸门）。
"""
from __future__ import annotations

import abc


class RmsNormKernel(abc.ABC):
    """RMSNorm 后端协议。子类只做三件事：报名字、说自己可不可用、实现前/反向。"""

    name: str = ""

    @classmethod
    @abc.abstractmethod
    def available(cls) -> bool:
        """当前环境是否完整可用；不抛异常、不产生副作用。"""

    @abc.abstractmethod
    def fwd(self, x, w, eps):
        """y = x * rsqrt(mean(x^2) + eps) * w（逐行，最后一维）。"""

    @abc.abstractmethod
    def bwd(self, dy, x, w, eps):
        """返回 (dx, dw)，公式见包文档。"""


#: 自动选择顺序：HIP 实现 → 国产卡统一钩子 → CPU 参考
PREFERRED = ("hip", "vendor", "cpu")

_KERNELS: dict[str, RmsNormKernel] = {}


def register(kernel, replace=False):
    """登记一个后端实例（按 `kernel.name`）。"""
    nm = str(getattr(kernel, "name", "")).strip().lower()
    if not nm:
        raise ValueError("RMSNorm 后端必须有非空 name")
    if nm in _KERNELS and not replace:
        raise ValueError("RMSNorm 后端 %r 已登记；替换请传 replace=True" % nm)
    _KERNELS[nm] = kernel
    return kernel


def kernels():
    """已登记的后端名（按字典序）。"""
    return tuple(sorted(_KERNELS))


def resolve(backend=None):
    """取后端。

    * backend 显式给名字 → 必须已登记且 available()，否则抛清晰错误；
    * backend=None → 按 PREFERRED 取第一个 available() 为真的。
    """
    if backend is not None:
        nm = str(backend).strip().lower()
        k = _KERNELS.get(nm)
        if k is None:
            raise KeyError("未登记的 RMSNorm 后端 %r（已登记：%s）。修法：先 register(kernel)，或换名字"
                           % (nm, ", ".join(kernels()) or "(空)"))
        if not k.available():
            raise RuntimeError(
                "RMSNorm 后端 %r 在当前环境不可用。修法：用 backend='cpu'，或检查设备运行时/驱动 "
                "[NEEDS_HARDWARE_CHECK]" % nm)
        return k
    for nm in PREFERRED:
        k = _KERNELS.get(nm)
        if k is not None and k.available():
            return k
    raise RuntimeError("没有可用的 RMSNorm 后端（已登记：%s）" % (", ".join(kernels()) or "(空)"))


def fwd(x, w, eps=1e-5, *, backend=None):
    """RMSNorm 前向。backend=None 自动选择；返回与 x 同形状 float32 ndarray。"""
    return resolve(backend).fwd(x, w, eps)


def bwd(dy, x, w, eps=1e-5, *, backend=None):
    """RMSNorm 反向。返回 (dx, dw)；dx 同 x 形状，dw 同 w 形状。"""
    return resolve(backend).bwd(dy, x, w, eps)
