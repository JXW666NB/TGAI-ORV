# -*- coding: utf-8 -*-
"""R243: 后端扩展能力契约（native_kernels / fp16_gemm / ...）。

守护点：
  1. 能力表由实例方法显式探测，未实现就是 False（不靠「碰巧调用 CUDA 方法」）；
  2. `require_capability` 对不支持的后端给出清晰中文错误，不静默走 CUDA/CPU；
  3. `native_kernels.native_ready()` 必须经过能力闸门：非 CUDA 后端返回 False
     （调用方走组合回退），带 native 协议且 ready 的运行时才返回 True；
  4. `backend.report()` 暴露能力表，便于新后端接入时一眼看出缺口。
"""
import numpy as np
import pytest

from tgai_go.train import backend
from tgai_go.train import native_kernels
from tgai_go.train.backends import numpy_ref


class _CudaLike:
    name = "cuda-like"

    def _fp16_state(self):
        return {"on": True}

    def _sgemm_f16(self, *a, **k):
        return None

    def _load_optional_module(self, *a, **k):
        return None

    def launch(self, *a, **k):
        return None

    def empty(self, *a, **k):
        return None

    def ensure_attn_nop(self, *a, **k):
        return None

    def moe_topk(self, *a, **k):
        return None

    def grouped_nn(self, *a, **k):
        return None

    def grouped_nt(self, *a, **k):
        return None

    def grouped_tn(self, *a, **k):
        return None

    ready = True


def test_numpy_ref_declares_no_cuda_extensions():
    caps = backend.capabilities(numpy_ref.make())
    assert caps["native_kernels"] is False
    assert caps["fp16_gemm"] is False
    assert caps["native_attention"] is False
    assert caps["moe_ops"] is False


def test_cuda_like_declares_all_probed_capabilities():
    caps = backend.capabilities(_CudaLike())
    assert all(caps.values()), caps
    assert backend.supports(_CudaLike(), "native_kernels") is True
    assert backend.supports(_CudaLike(), "does-not-exist") is False


def test_require_capability_fails_loudly_for_unsupported_backend():
    rt = numpy_ref.make()
    assert backend.require_capability(_CudaLike(), "native_kernels") is True
    with pytest.raises(RuntimeError) as ei:
        backend.require_capability(rt, "native_kernels", what="native_kernels.unary")
    msg = str(ei.value)
    assert "不支持扩展能力" in msg
    assert "native_kernels" in msg
    assert "native_kernels.unary" in msg


def test_report_exposes_capabilities():
    r = backend.report(numpy_ref.make())
    assert "capabilities" in r
    assert r["capabilities"]["native_kernels"] is False
    # R252: numpy_ref 已补齐 core 54/54 + fallback 8/8 → dense 可训练为 True（此前为 False）。
    # 注意能力键仍全是 False：core 里有 ensure_attn_nop 不等于有设备融合核（CAPABILITIES 显式收紧）。
    assert r["trainable_dense"] is True


def test_native_ready_gated_by_capability(monkeypatch):
    # 非 CUDA 后端：即便 ready/属性齐全，缺 native 协议也必须判不可用
    monkeypatch.delenv("TG_NO_NATIVE", raising=False)
    monkeypatch.setattr(native_kernels, "_cuda", lambda: numpy_ref.make())
    assert native_kernels.native_ready() is False
    # 带 native 协议且已就绪的运行时 → 可用
    monkeypatch.setattr(native_kernels, "_cuda", lambda: _CudaLike())
    assert native_kernels.native_ready() is True
    # TG_NO_NATIVE=1 永远关闭原生路径（A/B 对拍开关）
    monkeypatch.setenv("TG_NO_NATIVE", "1")
    assert native_kernels.native_ready() is False


def test_native_ready_does_not_fake_ready_without_device_probe(monkeypatch):
    monkeypatch.delenv("TG_NO_NATIVE", raising=False)

    class _NotReady(_CudaLike):
        ready = False

    monkeypatch.setattr(native_kernels, "_cuda", lambda: _NotReady())
    # 没有 free_device_bytes 时不能凭能力表就声称设备就绪；异常路径返回 False
    assert native_kernels.native_ready() is False
