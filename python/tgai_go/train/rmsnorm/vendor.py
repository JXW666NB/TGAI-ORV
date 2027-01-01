# -*- coding: utf-8 -*-
"""国产加速卡**统一钩子**（只留一个接入点，不展开厂商全家桶）。

本文件不含任何具体厂商实现。各厂商后端（昇腾 CANN/Ascend C、寒武纪 Neuware、海光 DCU/DTK、
摩尔线程 MUSA、沐曦 MACA …）只需实现 `RmsNormKernel` 协议（与 cpu 同签名、同数值契约），
然后调用：

    register_vendor("ascend", MyAscendRmsNorm())     # 或任何自定义厂商名

挂载后 `VendorRmsNorm.available()` 变为 True（前提是 impl.available() 为 True），
`rmsnorm.resolve()` 在 HIP 不可用时自动选到它；未挂载时它明确不可用，不会静默落到 CPU 以外的
任何东西。各厂商的设备端实现与验证均属 [NEEDS_HARDWARE_CHECK]，本仓库不包含、不声称可用。
"""
from __future__ import annotations

from .kernel import RmsNormKernel

_IMPL = None      # 当前挂载的厂商实现（RmsNormKernel 实例）
_VENDOR = None    # 当前挂载的厂商名


def register_vendor(vendor, impl):
    """挂载一个国产卡 RMSNorm 实现（impl 必须是 RmsNormKernel 实例）。"""
    global _IMPL, _VENDOR
    if not isinstance(impl, RmsNormKernel):
        raise TypeError(
            "register_vendor: impl 必须是 RmsNormKernel 子类实例，收到 %r。"
            "修法：按 rmsnorm/kernel.py 的协议实现 fwd/bwd/available" % type(impl).__name__)
    nm = str(vendor).strip()
    if not nm:
        raise ValueError("register_vendor: vendor 名不能为空（例如 'ascend' / 'cambricon' / 'musa' / 'maca'）")
    _IMPL, _VENDOR = impl, nm
    return impl


def unregister_vendor():
    """摘掉当前挂载的实现（测试 / 热重载用）。"""
    global _IMPL, _VENDOR
    _IMPL, _VENDOR = None, None


def registered_vendor():
    """当前挂载的厂商名；未挂载返回 None。"""
    return _VENDOR


class VendorRmsNorm(RmsNormKernel):
    """统一钩子：把调用转给当前挂载的厂商实现；未挂载即不可用。"""

    name = "vendor"

    @classmethod
    def available(cls):
        return _IMPL is not None and bool(_IMPL.available())

    def _impl(self):
        if _IMPL is None:
            raise RuntimeError(
                "未挂载任何国产卡 RMSNorm 实现。修法：register_vendor('<厂商>', impl)（impl 为 "
                "RmsNormKernel 子类实例）。各厂商设备实现均未在本仓库提供，属 [NEEDS_HARDWARE_CHECK]；"
                "当前请用 backend='cpu'。")
        return _IMPL

    def fwd(self, x, w, eps):
        return self._impl().fwd(x, w, eps)

    def bwd(self, dy, x, w, eps):
        return self._impl().bwd(dy, x, w, eps)
