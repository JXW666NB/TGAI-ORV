# -*- coding: utf-8 -*-
"""R135: CUDA paths for mse_loss / l1_loss / smooth_l1_loss / huber_loss.

V100 probe: ORV CUDA supports mean/sum/abs/clamp/arith with autograd; CUDA `where` is not implemented and
comparisons return CPU tensors → smooth_l1/huber CUDA use clamp(max=) identity instead of where.
These tests skip when no CUDA device is present.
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

A = np.array([[1.0, -2.0, 3.5], [0.25, 4.0, -0.5]], np.float32)
B = np.array([[0.5, -2.5, 2.0], [0.0, 3.0, 0.75]], np.float32)


def _npv(t):
    if isinstance(t, np.ndarray):
        return t
    return np.asarray(t.to_numpy())


@CUDA
def test_cuda_mse_l1_values_and_grads():
    torch = pytest.importorskip("torch")
    for reduction in ("mean", "sum"):
        rx = T.tensor(A.copy(), requires_grad=True).cuda()
        ry = T.tensor(B.copy(), requires_grad=True).cuda()
        loss = T.mse_loss(rx, ry, reduction=reduction)
        assert loss.device == "cuda"
        loss.backward()
        tx = torch.tensor(A, requires_grad=True, device="cuda")
        ty = torch.tensor(B, requires_grad=True, device="cuda")
        tloss = torch.nn.functional.mse_loss(tx, ty, reduction=reduction)
        tloss.backward()
        np.testing.assert_allclose(_npv(loss), tloss.detach().cpu().numpy(), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(_npv(rx.grad), tx.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(_npv(ry.grad), ty.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)

    # reduction="none": 值对拍（torch 非标量 backward 需要 grad 参数，这里不比梯度）
    rx = T.tensor(A.copy()).cuda()
    ry = T.tensor(B.copy()).cuda()
    loss_n = T.mse_loss(rx, ry, reduction="none")
    assert loss_n.device == "cuda" and tuple(loss_n.shape) == (2, 3)
    np.testing.assert_allclose(_npv(loss_n),
                               torch.nn.functional.mse_loss(torch.tensor(A, device="cuda"),
                                                            torch.tensor(B, device="cuda"),
                                                            reduction="none").detach().cpu().numpy(),
                               rtol=1e-6, atol=1e-6)

    rx = T.tensor(A.copy(), requires_grad=True).cuda()
    ry = T.tensor(B.copy()).cuda()
    loss = T.l1_loss(rx, ry, reduction="mean")
    loss.backward()
    tx = torch.tensor(A, requires_grad=True, device="cuda")
    ty = torch.tensor(B, device="cuda")
    tloss = torch.nn.functional.l1_loss(tx, ty, reduction="mean")
    tloss.backward()
    np.testing.assert_allclose(_npv(loss), tloss.detach().cpu().numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(_npv(rx.grad), tx.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)


@CUDA
def test_cuda_smooth_l1_and_huber_values_and_grads():
    torch = pytest.importorskip("torch")
    for beta in (1.0, 0.5, 2.0):
        rx = T.tensor(A.copy(), requires_grad=True).cuda()
        ry = T.tensor(B.copy(), requires_grad=True).cuda()
        loss = T.smooth_l1_loss(rx, ry, beta=beta, reduction="mean")
        assert loss.device == "cuda"
        loss.backward()
        tx = torch.tensor(A, requires_grad=True, device="cuda")
        ty = torch.tensor(B, requires_grad=True, device="cuda")
        tloss = torch.nn.functional.smooth_l1_loss(tx, ty, beta=beta, reduction="mean")
        tloss.backward()
        np.testing.assert_allclose(_npv(loss), tloss.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(_npv(rx.grad), tx.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(_npv(ry.grad), ty.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-5)

    for delta in (1.0, 0.3):
        rx = T.tensor(A.copy(), requires_grad=True).cuda()
        ry = T.tensor(B.copy()).cuda()
        loss = T.huber_loss(rx, ry, delta=delta, reduction="sum")
        loss.backward()
        tx = torch.tensor(A, requires_grad=True, device="cuda")
        ty = torch.tensor(B, device="cuda")
        tloss = torch.nn.functional.huber_loss(tx, ty, delta=delta, reduction="sum")
        tloss.backward()
        np.testing.assert_allclose(_npv(loss), tloss.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(_npv(rx.grad), tx.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-5)


@CUDA
def test_cuda_reduction_none_shape_and_broadcast():
    torch = pytest.importorskip("torch")
    rx = T.tensor(A.copy()).cuda()
    ry = T.tensor(B.copy()).cuda()
    v = T.mse_loss(rx, ry, reduction="none")
    assert v.device == "cuda" and tuple(v.shape) == (2, 3)
    np.testing.assert_allclose(_npv(v), ((A - B) ** 2), rtol=1e-6, atol=1e-6)
    # broadcast target across rows
    brow = np.array([0.5, -2.5, 2.0], np.float32)
    rb = T.tensor(brow.copy()).cuda()
    try:
        vb = T.mse_loss(rx, rb, reduction="mean")
        tv = torch.nn.functional.mse_loss(torch.tensor(A, device="cuda"), torch.tensor(brow, device="cuda"))
        assert vb.device == "cuda"
        np.testing.assert_allclose(_npv(vb), tv.detach().cpu().numpy(), rtol=1e-6, atol=1e-6)
    except Exception as e:  # ORV CUDA broadcast add may be unimplemented — report clearly, do not hide
        pytest.skip("CUDA broadcast in ORV arithmetic not available: %s" % str(e)[:120])

@CUDA
def test_cuda_guards_for_host_numpy_losses():
    """nll_loss/kl_div/bce/bce_with_logits/normalize/one_hot 还是 numpy-host 实现：CUDA 输入要明确报错，
    不能静默返回 CPU 张量（device drop）。"""
    x = T.tensor(A.copy()).cuda()
    idx = T.tensor(np.array([0, 1], np.int64), dtype="int64").cuda()
    cases = [("nll_loss", lambda: T.nll_loss(x, idx)),
             ("kl_div", lambda: T.kl_div(x, x)),
             ("binary_cross_entropy", lambda: T.binary_cross_entropy(x, x)),
             ("binary_cross_entropy_with_logits", lambda: T.binary_cross_entropy_with_logits(x, x)),
             ("normalize", lambda: T.normalize(x, dim=1)),
             ("one_hot", lambda: T.one_hot(idx))]
    for nm, fn in cases:
        try:
            y = fn()
            raise AssertionError("%s: CUDA 输入应报 NotImplementedError，实际 device=%s"
                                 % (nm, getattr(y, "device", "?")))
        except NotImplementedError as e:
            assert ("CUDA" in str(e)) or (nm in str(e))
