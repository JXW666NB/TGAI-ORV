# -*- coding: utf-8 -*-
"""RMSNorm 单算子包：数学定义、backend 抽象、CPU 参考、HIP 骨架、国产卡统一钩子。

## 接口（host 级，float32 ndarray）

    fwd(x, w, eps=1e-5, *, backend=None) -> ndarray        # (..., d) -> (..., d)
    bwd(dy, x, w, eps=1e-5, *, backend=None) -> (dx, dw)   # dx: (..., d)，dw: (d,)

    x  : float32 ndarray，shape (..., d)，d >= 1；前导维任意，按行展平为 rows×d
    w  : float32 ndarray，shape (d,)
    eps: float >= 0，加在 mean(x²) 之后、rsqrt 之前
    backend=None → 按 PREFERRED = ("hip", "vendor", "cpu") 取第一个 available() 为真的实现

## 数学定义

前向（逐行 i，d = 最后一维长度）：
    rstd_i = 1 / sqrt( (1/d) * Σ_j x_ij² + eps )
    y_ij   = x_ij * rstd_i * w_j

反向（给定 dy = ∂L/∂y）：
    rstd_i = 1 / sqrt( (1/d) * Σ_j x_ij² + eps )
    dot_i  = Σ_j dy_ij * w_j * x_ij
    dx_ij  = rstd_i * dy_ij * w_j − (rstd_i³ / d) * x_ij * dot_i
    dw_j   = Σ_i dy_ij * x_ij * rstd_i

## 精度与容差

* 接口存储/输出一律 float32；CPU 参考在 float64 下累加后转 float32。
* CPU 参考 vs float64 真值（守护测试 `tests/test_rmsnorm_r253.py`）：
  fwd  rtol=1e-5, atol=1e-6；bwd 用中心差分对拍 rtol=2e-3, atol=2e-3（步长 1e-6，float64）。
* 设备 kernel vs CPU 参考的容差：fp32 归约顺序不同（block 内串行合并 vs numpy 树归约），
  预期 rtol≈1e-4 / atol≈1e-4 —— **该阈值待真机实测确认 [NEEDS_HARDWARE_CHECK]**。

## 后端矩阵

| 名字   | 文件      | 状态 |
| ------ | --------- | ---- |
| cpu    | cpu.py    | 可用；唯一数学来源（numpy_ref 的 RMSNorm 也调它） |
| hip    | hip.py    | 骨架；`VERIFIED_ON_DEVICE=False` 时 available() 恒 False [NEEDS_HARDWARE_CHECK] |
| vendor | vendor.py | 统一钩子；不挂任何厂商实现，`register_vendor()` 后才生效 |

与仓库现有设备缓冲级契约的关系：`backend.GROUPS` 里的 `rmsnorm_fwd(x, w, seq, d, eps)` /
`rmsnorm_bwd(dy, x, w, seq, d, eps)` 是设备缓冲级方法（`cuda.py`、`backends/numpy_ref/norm.py`）；
本包是**算子级 host 契约**（ndarray 进出），数学相同、缓冲表示不同。
"""
from .cpu import CpuRmsNorm
from .hip import HipRmsNorm
from .kernel import PREFERRED, RmsNormKernel, bwd, fwd, kernels, register, resolve
from .vendor import VendorRmsNorm, register_vendor, registered_vendor, unregister_vendor

register(CpuRmsNorm())
register(HipRmsNorm())
register(VendorRmsNorm())

__all__ = [
    "RmsNormKernel", "PREFERRED", "fwd", "bwd", "register", "kernels", "resolve",
    "register_vendor", "unregister_vendor", "registered_vendor",
]
