# -*- coding: utf-8 -*-
"""R108: CUDA-first elementwise math kernels (erf/sigmoid/log1p/... + gelu_exact)
vs torch CUDA oracle. Skips when no CUDA device is available.

V100 verification (R108) is recorded in docs/measurements/ROUND108_CUDA_FIRST_
ELEMENTWISE_MATH_20261223.md; this test is the in-repo regression guard.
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

NAMES = ["erf", "erfc", "sigmoid", "log1p", "expm1", "log2", "log10", "rsqrt",
         "square", "sign", "trunc", "round", "sinh", "cosh", "leaky_relu",
         "gelu_exact"]
POS = ("log1p", "log2", "log10", "rsqrt")


def _ref(nm, xt, slope=0.01):
    import torch
    if nm == "leaky_relu":
        return torch.nn.functional.leaky_relu(xt, negative_slope=slope)
    if nm == "gelu_exact":
        return torch.nn.functional.gelu(xt)
    return getattr(torch, nm)(xt)


@CUDA
@pytest.mark.parametrize("nm", NAMES)
def test_cuda_elementwise_matches_torch(nm):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch 没有 CUDA")
    rng = np.random.default_rng(7)
    for shape in ((37,), (4, 5), (2, 3, 4)):
        arr = ((rng.random(shape) * 3.0 + 0.01) if nm in POS
               else rng.normal(0, 1.0, shape) * 1.5).astype(np.float32)
        if nm == "log1p":
            arr = np.where(arr <= -1, -0.9, arr).astype(np.float32)
        g_np = rng.normal(0, 1.0, shape).astype(np.float32)
        tx = torch.tensor(arr.copy(), requires_grad=True, device="cuda")
        to = _ref(nm, tx)
        to.backward(torch.tensor(g_np.copy(), device="cuda"))
        ot = T.tensor(arr.copy()).cuda()
        ot.requires_grad = True
        fn = getattr(T, nm)
        oo = fn(ot)
        oo.backward(T.tensor(g_np.copy()).cuda())
        ref_y = to.detach().cpu().numpy()
        ref_g = tx.grad.detach().cpu().numpy()
        np.testing.assert_allclose(oo.to_numpy(), ref_y, rtol=1e-5, atol=1e-6,
                                   err_msg="%s %s fwd" % (nm, shape))
        gn = ot.grad.numpy() if hasattr(ot.grad, "numpy") else np.asarray(ot.grad)
        np.testing.assert_allclose(gn, ref_g, rtol=1e-4, atol=1e-5,
                                   err_msg="%s %s grad" % (nm, shape))


@CUDA
def test_cuda_gelu_default_and_chain_and_nograd():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch 没有 CUDA")
    rng = np.random.default_rng(11)
    arr = rng.normal(0, 1.5, (3, 4)).astype(np.float32)
    tx = torch.tensor(arr.copy(), requires_grad=True, device="cuda")
    to = torch.nn.functional.gelu(tx)
    to.backward(torch.ones_like(to))
    ot = T.tensor(arr.copy()).cuda(); ot.requires_grad = True
    oo = ot.gelu(); oo.backward(T.tensor(np.ones_like(arr)).cuda())
    np.testing.assert_allclose(oo.to_numpy(), to.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(ot.grad.numpy(), tx.grad.detach().cpu().numpy(), rtol=1e-4, atol=1e-5)

    # leaky_relu slope=0.2
    x2 = np.array([-2.0, -0.0, 0.0, 0.5, 1.0], np.float32)
    txx = torch.tensor(x2.copy(), requires_grad=True, device="cuda")
    tt = torch.nn.functional.leaky_relu(txx, 0.2); tt.backward(torch.ones_like(tt))
    otx = T.tensor(x2.copy()).cuda(); otx.requires_grad = True
    oo = T.leaky_relu(otx, negative_slope=0.2); oo.backward(T.tensor(np.ones_like(x2)).cuda())
    np.testing.assert_allclose(otx.grad.numpy(), txx.grad.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    # x=0 goes negative branch in both
    assert np.allclose(otx.grad.numpy()[2], 0.2 * 1.0)

    # chained autograd: erf*x sigmoid + gelu
    xt = T.tensor(arr.copy()).cuda(); xt.requires_grad = True
    y = T.erf(xt) * T.sigmoid(xt) + T.functional.gelu(xt)
    y.sum().backward()
    xt2 = torch.tensor(arr.copy(), requires_grad=True, device="cuda")
    yt = torch.erf(xt2) * torch.sigmoid(xt2) + torch.nn.functional.gelu(xt2)
    yt.sum().backward()
    np.testing.assert_allclose(y.to_numpy(), yt.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(xt.grad.numpy(), xt2.grad.detach().cpu().numpy(), rtol=1e-4, atol=1e-5)

    # no_grad path does not build graph
    with torch.no_grad():
        a = T.tensor(arr.copy()).cuda()
        o = T.erf(a)
        assert o.requires_grad is False
        np.testing.assert_allclose(o.to_numpy(), torch.erf(torch.tensor(arr, device="cuda")).cpu().numpy(),
                                   rtol=1e-5, atol=1e-6)
