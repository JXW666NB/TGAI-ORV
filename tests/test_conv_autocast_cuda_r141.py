# -*- coding: utf-8 -*-
"""R141: CUDA conv2d — padding mask device fix + autocast policy (fp16/bf16 operand rounding, STE grad).

Mirrors the CPU conv autocast test (R120): reference = torch conv2d on fp16/bf16-rounded operands
(fp32 accumulate) rather than torch.autocast (cudnn fp16 accumulation differs).
Skip when no CUDA device.
"""
import numpy as np
import pytest

import tgai_go.train as T


def _has_cuda():
    try:
        rt = T._cuda()
        return bool(rt is not None and rt.free_device_bytes() is not None)
    except Exception:
        return False


CUDA = pytest.mark.skipif(not _has_cuda(), reason="没有可用 CUDA 设备")


def _data(seed=0, shape=(2, 3, 6, 6), kshape=(4, 3, 3, 3)):
    rng = np.random.default_rng(seed)
    return (rng.normal(0, 1, shape).astype(np.float32),
            rng.normal(0, 1, kshape).astype(np.float32),
            rng.normal(0, 1, (kshape[0],)).astype(np.float32))


def _n(t):
    return np.asarray(t.to_numpy() if hasattr(t, "to_numpy") else t)


def _round_fp16(a):
    return np.asarray(a, np.float32).astype(np.float16).astype(np.float32)


@CUDA
def test_cuda_conv2d_padding_bias_and_backward():
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    x_np, w_np, b_np = _data(0)
    for pad in (0, 1):
        x = T.tensor(x_np.copy(), requires_grad=True).cuda()
        w = T.tensor(w_np.copy(), requires_grad=True).cuda()
        b = T.tensor(b_np.copy(), requires_grad=True).cuda()
        y = T.conv2d(x, w, b, padding=pad)
        assert y.device == "cuda"
        (y * y).sum().backward()
        tx = torch.tensor(x_np, requires_grad=True, device="cuda")
        tw = torch.tensor(w_np, requires_grad=True, device="cuda")
        tb = torch.tensor(b_np, requires_grad=True, device="cuda")
        ty = F.conv2d(tx, tw, tb, padding=pad)
        (ty * ty).sum().backward()
        np.testing.assert_allclose(_n(y), ty.detach().cpu().numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(_n(x.grad), tx.grad.cpu().numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(_n(w.grad), tw.grad.cpu().numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(_n(b.grad), tb.grad.cpu().numpy(), rtol=1e-5, atol=1e-5)


@CUDA
def test_cuda_conv2d_autocast_fp16_matches_rounded_reference():
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    x_np, w_np, b_np = _data(1)

    # fp32 baseline
    x0 = T.tensor(x_np.copy()).cuda()
    w0 = T.tensor(w_np.copy()).cuda()
    b0 = T.tensor(b_np.copy()).cuda()
    y32 = T.conv2d(x0, w0, b0, padding=1)

    x = T.tensor(x_np.copy(), requires_grad=True).cuda()
    w = T.tensor(w_np.copy(), requires_grad=True).cuda()
    b = T.tensor(b_np.copy(), requires_grad=True).cuda()
    with T.autocast_policy(dtype="fp16"):
        assert T.autocast_dtype_for("conv2d") == "fp16"
        y = T.conv2d(x, w, b, padding=1)
    y.sum().backward()

    xr = torch.tensor(_round_fp16(x_np), requires_grad=True, device="cuda")
    wr = torch.tensor(_round_fp16(w_np), requires_grad=True, device="cuda")
    br = torch.tensor(b_np, requires_grad=True, device="cuda")
    yr = F.conv2d(xr, wr, br, padding=1)
    yr.sum().backward()

    np.testing.assert_allclose(_n(y), yr.detach().cpu().numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(_n(x.grad), xr.grad.cpu().numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(_n(w.grad), wr.grad.cpu().numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(_n(b.grad), br.grad.cpu().numpy(), rtol=1e-4, atol=1e-5)
    # autocast 真的改变了数值（相对 fp32）
    assert np.abs(_n(y) - _n(y32)).max() > 0

    # 出作用域恢复 fp32（与 fp32 baseline 一致）
    y_after = T.conv2d(x0, w0, b0, padding=1)
    np.testing.assert_allclose(_n(y_after), _n(y32), rtol=0, atol=0)


@CUDA
def test_cuda_conv2d_autocast_bf16_matches_rounded_reference():
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    from tgai_go.train.autocast_cpu import _to_low

    x_np, w_np, b_np = _data(2)
    x = T.tensor(x_np.copy(), requires_grad=True).cuda()
    w = T.tensor(w_np.copy(), requires_grad=True).cuda()
    b = T.tensor(b_np.copy(), requires_grad=True).cuda()
    with T.autocast_policy(dtype="bf16"):
        y = T.conv2d(x, w, b, padding=1)
    y.sum().backward()

    xr = torch.tensor(_to_low(x_np, "bf16"), requires_grad=True, device="cuda")
    wr = torch.tensor(_to_low(w_np, "bf16"), requires_grad=True, device="cuda")
    br = torch.tensor(b_np, requires_grad=True, device="cuda")
    yr = F.conv2d(xr, wr, br, padding=1)
    yr.sum().backward()

    np.testing.assert_allclose(_n(y), yr.detach().cpu().numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(_n(x.grad), xr.grad.cpu().numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(_n(w.grad), wr.grad.cpu().numpy(), rtol=1e-4, atol=1e-5)


@CUDA
def test_cuda_conv2d_autocast_stride2_dilation_no_bias():
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    x_np, w_np, _ = _data(3, shape=(1, 2, 8, 8), kshape=(3, 2, 3, 3))
    x = T.tensor(x_np.copy(), requires_grad=True).cuda()
    w = T.tensor(w_np.copy(), requires_grad=True).cuda()
    with T.autocast_policy(dtype="fp16"):
        y = T.conv2d(x, w, None, stride=2, padding=1, dilation=1)
    y.sum().backward()
    xr = torch.tensor(_round_fp16(x_np), requires_grad=True, device="cuda")
    wr = torch.tensor(_round_fp16(w_np), requires_grad=True, device="cuda")
    yr = F.conv2d(xr, wr, None, stride=2, padding=1, dilation=1)
    yr.sum().backward()
    np.testing.assert_allclose(_n(y), yr.detach().cpu().numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(_n(x.grad), xr.grad.cpu().numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(_n(w.grad), wr.grad.cpu().numpy(), rtol=1e-4, atol=1e-5)
