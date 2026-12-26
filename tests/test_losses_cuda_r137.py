# -*- coding: utf-8 -*-
"""R137: CUDA paths for binary_cross_entropy_with_logits / binary_cross_entropy / kl_div.

Composed with CUDA tensor ops (R133 scalar add/sub, R136 CUDA where); autograd flows automatically.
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

LOGITS = np.array([[0.7, -1.2, 2.3], [-0.4, 0.3, 1.1]], np.float32)
TARGET = np.array([[1.0, 0.0, 1.0], [0.0, 0.5, 0.25]], np.float32)
PROBS = np.array([[0.2, 0.7, 0.5], [0.9, 0.3, 0.1]], np.float32)


def _n(t):
    return np.asarray(t.to_numpy() if hasattr(t, "to_numpy") else t)


@CUDA
def test_cuda_bce_with_logits_values_and_grads():
    torch = pytest.importorskip("torch")
    for reduction in ("mean", "sum"):
        x = T.tensor(LOGITS.copy(), requires_grad=True).cuda()
        t = T.tensor(TARGET.copy()).cuda()
        loss = T.binary_cross_entropy_with_logits(x, t, reduction=reduction)
        assert loss.device == "cuda"
        loss.backward()
        tx = torch.tensor(LOGITS, requires_grad=True, device="cuda")
        tt = torch.tensor(TARGET, device="cuda")
        tl = torch.nn.functional.binary_cross_entropy_with_logits(tx, tt, reduction=reduction)
        tl.backward()
        np.testing.assert_allclose(_n(loss), tl.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(_n(x.grad), tx.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-5)
    # none: value only
    x = T.tensor(LOGITS.copy()).cuda()
    t = T.tensor(TARGET.copy()).cuda()
    v = T.binary_cross_entropy_with_logits(x, t, reduction="none")
    tv = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.tensor(LOGITS, device="cuda"), torch.tensor(TARGET, device="cuda"), reduction="none")
    assert tuple(v.shape) == (2, 3)
    np.testing.assert_allclose(_n(v), tv.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)


@CUDA
def test_cuda_bce_with_logits_weight_pos_weight():
    torch = pytest.importorskip("torch")
    w = np.array([1.0, 2.0, 0.5], np.float32)
    pw = np.array([2.0, 1.0, 3.0], np.float32)
    x = T.tensor(LOGITS.copy(), requires_grad=True).cuda()
    t = T.tensor(TARGET.copy()).cuda()
    loss = T.binary_cross_entropy_with_logits(x, t, weight=T.tensor(w.copy()).cuda(),
                                             pos_weight=T.tensor(pw.copy()).cuda(), reduction="mean")
    loss.backward()
    tx = torch.tensor(LOGITS, requires_grad=True, device="cuda")
    tt = torch.tensor(TARGET, device="cuda")
    tl = torch.nn.functional.binary_cross_entropy_with_logits(
        tx, tt, weight=torch.tensor(w, device="cuda"), pos_weight=torch.tensor(pw, device="cuda"),
        reduction="mean")
    tl.backward()
    np.testing.assert_allclose(_n(loss), tl.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(_n(x.grad), tx.grad.detach().cpu().numpy(), rtol=1e-4, atol=1e-5)


@CUDA
def test_cuda_binary_cross_entropy_values_and_grads():
    torch = pytest.importorskip("torch")
    x = T.tensor(PROBS.copy(), requires_grad=True).cuda()
    t = T.tensor(TARGET.copy()).cuda()
    loss = T.binary_cross_entropy(x, t, reduction="mean")
    assert loss.device == "cuda"
    loss.backward()
    tx = torch.tensor(PROBS, requires_grad=True, device="cuda")
    tt = torch.tensor(TARGET, device="cuda")
    tl = torch.nn.functional.binary_cross_entropy(tx, tt, reduction="mean")
    tl.backward()
    np.testing.assert_allclose(_n(loss), tl.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(_n(x.grad), tx.grad.detach().cpu().numpy(), rtol=1e-4, atol=1e-5)
    # weight
    w = np.array([1.0, 2.0, 0.5], np.float32)
    x2 = T.tensor(PROBS.copy(), requires_grad=True).cuda()
    l2 = T.binary_cross_entropy(x2, t, weight=T.tensor(w.copy()).cuda(), reduction="sum")
    l2.backward()
    tx2 = torch.tensor(PROBS, requires_grad=True, device="cuda")
    tl2 = torch.nn.functional.binary_cross_entropy(tx2, tt, weight=torch.tensor(w, device="cuda"),
                                                   reduction="sum")
    tl2.backward()
    np.testing.assert_allclose(_n(l2), tl2.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(_n(x2.grad), tx2.grad.detach().cpu().numpy(), rtol=1e-4, atol=1e-5)


@CUDA
def test_cuda_kl_div_reductions_and_grads():
    torch = pytest.importorskip("torch")
    inp = np.log(PROBS).astype(np.float32)          # log-probs input (torch convention)
    targ = PROBS.copy()
    for reduction in ("batchmean", "sum", "mean", "none"):
        x = T.tensor(inp.copy(), requires_grad=True).cuda()
        t = T.tensor(targ.copy()).cuda()
        loss = T.kl_div(x, t, reduction=reduction)
        assert loss.device == "cuda"
        tx = torch.tensor(inp, requires_grad=True, device="cuda")
        tt = torch.tensor(targ, device="cuda")
        tl = torch.nn.functional.kl_div(tx, tt, reduction=reduction)
        np.testing.assert_allclose(_n(loss), tl.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
        if reduction != "none":
            loss.backward()
            tl.backward()
            np.testing.assert_allclose(_n(x.grad), tx.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)


@CUDA
def test_cuda_kl_div_zero_target_and_log_target():
    torch = pytest.importorskip("torch")
    inp = np.log(PROBS).astype(np.float32)
    targ = PROBS.copy()
    targ[0, 0] = 0.0                                 # target=0 → 该项应为 0（不是 nan）
    x = T.tensor(inp.copy(), requires_grad=True).cuda()
    t = T.tensor(targ.copy()).cuda()
    loss = T.kl_div(x, t, reduction="sum")
    loss.backward()
    tx = torch.tensor(inp, requires_grad=True, device="cuda")
    tt = torch.tensor(targ, device="cuda")
    tl = torch.nn.functional.kl_div(tx, tt, reduction="sum")
    tl.backward()
    np.testing.assert_allclose(_n(loss), tl.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(_n(x.grad), tx.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)

    # log_target=True: both are log-probs
    lt = np.log(PROBS).astype(np.float32) + 0.05
    x2 = T.tensor(inp.copy(), requires_grad=True).cuda()
    t2 = T.tensor(lt.copy()).cuda()
    l2 = T.kl_div(x2, t2, reduction="batchmean", log_target=True)
    l2.backward()
    tx2 = torch.tensor(inp, requires_grad=True, device="cuda")
    tt2 = torch.tensor(lt, device="cuda")
    tl2 = torch.nn.functional.kl_div(tx2, tt2, reduction="batchmean", log_target=True)
    tl2.backward()
    np.testing.assert_allclose(_n(l2), tl2.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(_n(x2.grad), tx2.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)

def test_cpu_bce_with_logits_pos_weight_soft_targets():
    """R137b: CPU bce_with_logits 的 pos_weight 对 soft target (0<t<1) 也要与 torch 一致。

    （旧公式 loss=base*lw 只对 0/1 target 成立；R128 测试只覆盖了 0/1。）
    """
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    w = np.array([1.0, 2.0, 0.5], np.float32)
    pw = np.array([2.0, 1.0, 3.0], np.float32)
    x = T.tensor(LOGITS.copy(), requires_grad=True)
    loss = T.binary_cross_entropy_with_logits(x, T.tensor(TARGET.copy()),
                                              weight=T.tensor(w.copy()), pos_weight=T.tensor(pw.copy()),
                                              reduction="mean")
    loss.backward()
    tx = torch.tensor(LOGITS, requires_grad=True)
    tl = F.binary_cross_entropy_with_logits(tx, torch.tensor(TARGET), weight=torch.tensor(w),
                                            pos_weight=torch.tensor(pw), reduction="mean")
    tl.backward()
    np.testing.assert_allclose(_n(loss), tl.detach().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(_n(x.grad), tx.grad.numpy(), rtol=1e-5, atol=1e-5)
