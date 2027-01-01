# -*- coding: utf-8 -*-
"""NumPy 参考后端（core 54/54 + fallback 8/8；optional MoE 0/17）。

它是 `tgai_go.train.backend` 接口契约的可执行说明，也是新后端（ROCm / MUSA / 昇腾 /
寒武纪 / 沐曦 …）的对照模板 —— **不是**产品后端：所有算子都是 numpy 组合，无 kernel 复用、
无显存规划，只用于语义对拍与 CPU 单测。

包内按 `backend.GROUPS` 的分组分文件，`NumpyBackend` 用 Mixin 拼装：

    buffer        NpBuf / arr_of（与 GpuBuf 接口对齐）
    memory        内存/拷贝 + 形状/布局 + 归约
    linalg        GEMM 家族
    elementwise   逐元素
    norm          RMSNorm（前向 + 反向）
    attention     softmax / log_softmax / attention nop / ensure_attn_nop
    fusion        融合核（fallback 组：silu / rope / attn_mask_softmax）
    embed_loss    嵌入 / 交叉熵 / 索引计划
    optim         AdamW / Muon 动量
    introspect    _fn / _numpy_exact_gemm

语义与 `cuda.py` 同式但**非逐位**：参考实现用 float64 中间量，对拍按 rtol/atol 断言。
真实设备上的融合核编译/发射/显存分配一律 [NEEDS_HARDWARE_CHECK]。
"""
import numpy as np  # noqa: F401  （保持包的模块面与旧单文件一致）

from .attention import AttentionMixin
from .buffer import NpBuf, arr_of
from .elementwise import ElementwiseMixin
from .embed_loss import EmbedLossMixin
from .fusion import FusionMixin
from .introspect import IntrospectMixin
from .linalg import LinalgMixin
from .memory import MemoryMixin
from .norm import NormMixin
from .optim import OptimMixin


class NumpyBackend(
    MemoryMixin,
    LinalgMixin,
    ElementwiseMixin,
    NormMixin,
    AttentionMixin,
    FusionMixin,
    EmbedLossMixin,
    OptimMixin,
    IntrospectMixin,
):
    """参考后端。方法分组与 `tgai_go.train.backend.GROUPS` 一一对应。"""

    name = "numpy_ref"

    #: 显式能力声明：这些扩展能力**没有**设备融合核（方法存在只是参考/无操作实现）。
    #: `native_attention` 必须显式收紧：core 54 要求 `ensure_attn_nop` 可调用，
    #: 但本后端没有 `tgai_attn_nop.cu` 那样的编译产物 —— 声称支持就是假话。
    CAPABILITIES = {
        "fp16_gemm": False,
        "native_kernels": False,
        "native_attention": False,
        "moe_ops": False,
    }


def make():
    """内置参考后端的工厂（`backend.BUILTIN_BACKENDS["numpy_ref"]` 指向这里）。"""
    return NumpyBackend()


__all__ = ["NumpyBackend", "NpBuf", "arr_of", "make"]
