# -*- coding: utf-8 -*-
"""R253: RMSNorm 单算子 —— CPU 参考 + 容差 + HIP 骨架契约 + 国产卡统一钩子。

不触碰真机：HIP 设备路径全部 [NEEDS_HARDWARE_CHECK]。本文件只验证：
  1. 数学公式与数值容差（float64 真值 + 中心差分）；
  2. backend 抽象/分派：resolve/fwd/bwd 的规则；
  3. HIP 骨架在未验证时不会冒充可用（available 闸门 / 源码静态约束 / launch_plan 纯函数）；
  4. 国产卡统一钩子：register_vendor / unregister_vendor / 未挂载报错；
  5. numpy_ref 的缓冲级 rmsnorm 与 cpu 参考同一数学（单一来源）。
"""
import numpy as np
import pytest

from tgai_go.train import rmsnorm
from tgai_go.train.rmsnorm import RmsNormKernel
from tgai_go.train.rmsnorm import hip as hip_mod
from tgai_go.train.rmsnorm.cpu import CpuRmsNorm, ref_bwd, ref_fwd
from tgai_go.train.rmsnorm.hip import HIP_RMSNORM_SRC, HipRmsNorm, launch_plan, probe_hip

F32 = np.float32
FWD_RTOL, FWD_ATOL = 1e-5, 1e-6          # CPU 参考(float32 输出) vs float64 真值
BWD_RTOL, BWD_ATOL = 2e-3, 2e-3          # 中心差分对拍（步长 1e-6，float64）


@pytest.fixture(autouse=True)
def _clean_vendor():
    rmsnorm.unregister_vendor()
    yield
    rmsnorm.unregister_vendor()


def _truth_fwd(x, w, eps):
    """float64 真值：rstd = 1/sqrt(mean(x^2)+eps)；y = x*rstd*w。"""
    X = x.astype(np.float64)
    W = w.astype(np.float64)
    rstd = 1.0 / np.sqrt((X * X).mean(axis=-1, keepdims=True) + eps)
    return X * rstd * W


def _orv_loss(x, w, dy, eps):
    """f64 目标函数 L = Σ y(x,w) ⊙ dy，供中心差分。"""
    return float((_truth_fwd(x, w, eps) * dy.astype(np.float64)).sum())


# ─────────────── 1. 数学：前向 vs float64 真值 ───────────────

@pytest.mark.parametrize("shape", [(7, 16), (2, 3, 64), (5, 13), (33,), (4, 128)])
@pytest.mark.parametrize("eps", [1e-5, 1e-6])
def test_fwd_matches_float64_truth(shape, eps):
    rng = np.random.default_rng(253)
    x = rng.standard_normal(shape).astype(F32)
    w = rng.standard_normal(shape[-1]).astype(F32)
    got = ref_fwd(x, w, eps)
    assert got.dtype == F32 and got.shape == x.shape
    np.testing.assert_allclose(got, _truth_fwd(x, w, eps).astype(F32), rtol=FWD_RTOL, atol=FWD_ATOL)


def test_eps_semantics_and_zero_input():
    x = np.ones((2, 8), F32)
    w = np.ones(8, F32)
    small = ref_fwd(x, w, 1e-6)
    large = ref_fwd(x, w, 1.0)
    assert np.all(large < small)                          # eps 越大，rstd 越小
    np.testing.assert_allclose(small, np.ones((2, 8), F32), rtol=1e-4)   # mean(x²)=1 → eps≈0 时 y≈x
    zero = ref_fwd(np.zeros((2, 8), F32), w, 1e-5)        # x=0：有限值，不出现 NaN
    assert np.all(np.isfinite(zero)) and np.all(zero == 0)


def test_invalid_shapes_raise():
    with pytest.raises(ValueError):
        ref_fwd(np.zeros((4,), F32), np.ones(5, F32), 1e-5)       # w 形状 ≠ (d,)
    with pytest.raises(ValueError):
        ref_fwd(np.array(1.0, F32), np.ones(1, F32), 1e-5)        # 0 维 x
    with pytest.raises(ValueError):
        ref_bwd(np.zeros((2, 4), F32), np.zeros((3, 4), F32), np.ones(4, F32), 1e-5)


# ─────────────── 2. 数学：反向 vs 中心差分 ───────────────

@pytest.mark.parametrize("shape", [(3, 8), (2, 5, 12), (1, 33)])
def test_bwd_matches_finite_difference(shape):
    rng = np.random.default_rng(254)
    d = shape[-1]
    x = rng.standard_normal(shape).astype(F32)
    w = rng.standard_normal(d).astype(F32)
    dy = rng.standard_normal(shape).astype(F32)
    eps = 1e-5
    dx, dw = ref_bwd(dy, x, w, eps)
    assert dx.shape == x.shape and dx.dtype == F32
    assert dw.shape == w.shape and dw.dtype == F32

    x64 = x.astype(np.float64)
    w64 = w.astype(np.float64)
    h = 1e-6
    num_x = np.zeros_like(x64)
    for idx in np.ndindex(shape):
        xp, xm = x64.copy(), x64.copy()
        xp[idx] += h
        xm[idx] -= h
        num_x[idx] = (_orv_loss(xp, w64, dy, eps) - _orv_loss(xm, w64, dy, eps)) / (2 * h)
    num_w = np.zeros_like(w64)
    for j in range(d):
        wp, wm = w64.copy(), w64.copy()
        wp[j] += h
        wm[j] -= h
        num_w[j] = (_orv_loss(x64, wp, dy, eps) - _orv_loss(x64, wm, dy, eps)) / (2 * h)
    np.testing.assert_allclose(dx, num_x, rtol=BWD_RTOL, atol=BWD_ATOL)
    np.testing.assert_allclose(dw, num_w, rtol=BWD_RTOL, atol=BWD_ATOL)


# ─────────────── 3. backend 抽象与分派 ───────────────

def test_registry_and_default_resolve_to_cpu():
    assert rmsnorm.kernels() == ("cpu", "hip", "vendor")
    assert isinstance(rmsnorm.resolve("cpu"), CpuRmsNorm)
    # 无真机：hip 未验证、vendor 未挂载 → 自动选择落 cpu
    assert rmsnorm.resolve().name == "cpu"
    x = np.random.default_rng(0).standard_normal((4, 8)).astype(F32)
    w = np.ones(8, F32)
    np.testing.assert_allclose(rmsnorm.fwd(x, w, 1e-5), ref_fwd(x, w, 1e-5))
    dx, dw = rmsnorm.bwd(np.ones_like(x), x, w, 1e-5)
    rdx, rdw = ref_bwd(np.ones_like(x), x, w, 1e-5)
    np.testing.assert_allclose(dx, rdx)
    np.testing.assert_allclose(dw, rdw)


def test_unknown_or_unavailable_backend_fails_loudly():
    with pytest.raises(KeyError):
        rmsnorm.resolve("no_such_backend")
    with pytest.raises(RuntimeError) as ei:
        rmsnorm.resolve("hip")                               # 未验证 → 不可用
    msg = str(ei.value)
    assert "不可用" in msg and "[NEEDS_HARDWARE_CHECK]" in msg


# ─────────────── 4. HIP 骨架：静态可审、不可用不冒充 ───────────────

def test_hip_unavailable_in_unverified_env():
    assert hip_mod.VERIFIED_ON_DEVICE is False
    assert HipRmsNorm.available() is False
    x = np.ones((2, 8), F32)
    w = np.ones(8, F32)
    with pytest.raises(RuntimeError):                        # 显式指定 hip 会被闸门拦住
        rmsnorm.fwd(x, w, 1e-5, backend="hip")


def test_hip_never_pretends_even_if_gate_patched_open(monkeypatch):
    monkeypatch.setattr(hip_mod, "VERIFIED_ON_DEVICE", True)
    monkeypatch.setattr(hip_mod, "probe_hip", lambda: {"hip": "libamdhip64.so", "hiprtc": "libhiprtc.so"})
    assert HipRmsNorm.available() is True                   # 闸门开 + 库在 → 才 True
    x = np.ones((2, 8), F32)
    w = np.ones(8, F32)
    with pytest.raises(NotImplementedError) as ei:
        HipRmsNorm().fwd(x, w, 1e-5)
    assert "[NEEDS_HARDWARE_CHECK]" in str(ei.value)
    with pytest.raises(NotImplementedError) as ei2:
        HipRmsNorm().bwd(x, x, w, 1e-5)
    assert "[NEEDS_HARDWARE_CHECK]" in str(ei2.value)


def test_hip_source_static_rules_and_launch_plan():
    assert 'extern "C" __global__ void rmsnorm_fwd(' in HIP_RMSNORM_SRC
    assert 'extern "C" __global__ void rmsnorm_bwd(' in HIP_RMSNORM_SRC
    assert "atomicAdd(dw + i" in HIP_RMSNORM_SRC
    # 骨架刻意避开 CUDA-only 的 mask shuffle：AMD wavefront=64 下语义不同 [NEEDS_HARDWARE_CHECK]
    assert "__shfl_xor_sync" not in HIP_RMSNORM_SRC
    assert "warpSize" not in HIP_RMSNORM_SRC

    assert launch_plan(7, 512) == {"grid": (7, 1, 1), "block": (256, 1, 1), "shared": 1024}
    assert launch_plan(1, 8) == {"grid": (1, 1, 1), "block": (32, 1, 1), "shared": 128}
    assert launch_plan(3, 100) == {"grid": (3, 1, 1), "block": (128, 1, 1), "shared": 512}
    assert launch_plan(0, 16)["grid"] == (1, 1, 1)          # 空批次也给出合法 grid
    with pytest.raises(ValueError):
        launch_plan(2, 0)


def test_probe_hip_is_diagnostic_only():
    found = probe_hip()
    assert set(found) == {"hip", "hiprtc"}                  # 只报库名/None，不初始化设备
    assert isinstance(found["hip"], (str, type(None)))


# ─────────────── 5. 国产卡统一钩子 ───────────────

class _FakeVendorKernel(RmsNormKernel):
    name = "vendor"

    @classmethod
    def available(cls):
        return True

    def fwd(self, x, w, eps):
        return ref_fwd(x, w, eps)

    def bwd(self, dy, x, w, eps):
        return ref_bwd(dy, x, w, eps)


def test_vendor_hook_dispatch_and_errors():
    assert rmsnorm.registered_vendor() is None
    with pytest.raises(RuntimeError) as ei:                  # 未挂载 → 不可用，resolve 拒绝
        rmsnorm.resolve("vendor")
    assert "[NEEDS_HARDWARE_CHECK]" in str(ei.value)
    with pytest.raises(RuntimeError):                        # 直调也明确报「未挂载」
        rmsnorm.fwd(np.ones((2, 4), F32), np.ones(4, F32), 1e-5, backend="vendor")

    with pytest.raises(TypeError):
        rmsnorm.register_vendor("ascend", object())          # 必须实现协议
    with pytest.raises(ValueError):
        rmsnorm.register_vendor("  ", _FakeVendorKernel())

    rmsnorm.register_vendor("ascend_fake", _FakeVendorKernel())
    assert rmsnorm.registered_vendor() == "ascend_fake"
    assert rmsnorm.resolve().name == "vendor"                # hip 不可用 → vendor 优先于 cpu
    x = np.random.default_rng(7).standard_normal((3, 8)).astype(F32)
    w = np.ones(8, F32)
    np.testing.assert_allclose(rmsnorm.fwd(x, w, 1e-5), ref_fwd(x, w, 1e-5))

    rmsnorm.unregister_vendor()
    assert rmsnorm.registered_vendor() is None
    assert rmsnorm.resolve().name == "cpu"                   # 摘掉后回落 cpu


# ─────────────── 6. 与 numpy_ref 缓冲级实现同一数学 ───────────────

def test_numpy_ref_rmsnorm_delegates_to_same_math():
    from tgai_go.train.backends import numpy_ref
    from tgai_go.train.backends.numpy_ref.buffer import NpBuf

    rng = np.random.default_rng(9)
    x = rng.standard_normal((4, 8)).astype(F32)
    w = rng.standard_normal(8).astype(F32)
    dy = rng.standard_normal((4, 8)).astype(F32)
    be = numpy_ref.make()
    y_buf = be.rmsnorm_fwd(NpBuf(x), NpBuf(w), 4, 8, 1e-5)
    dx_buf, dw_buf = be.rmsnorm_bwd(NpBuf(dy), NpBuf(x), NpBuf(w), 4, 8, 1e-5)
    np.testing.assert_allclose(y_buf.arr, ref_fwd(x, w, 1e-5))
    rdx, rdw = ref_bwd(dy, x, w, 1e-5)
    np.testing.assert_allclose(dx_buf.arr, rdx)
    np.testing.assert_allclose(dw_buf.arr, rdw)
