# -*- coding: utf-8 -*-
"""R161: functional_extra CUDA — elu/selu/mish/softplus/logaddexp host-fallback; copysign mixed fix; heaviside device drop fix.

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

X = np.array([[-2.0, -0.5, 0.0], [0.5, 2.0, 3.0]], np.float32)
W = np.array([[0.3, -0.7, 1.1], [2.0, 0.5, -1.5]], np.float32)


@CUDA
def test_cuda_unary_activations_values_and_grads():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    cases = [
        ("elu", lambda t: T.elu(t, alpha=1.3), lambda t: F.elu(t, alpha=1.3)),
        ("selu", T.selu, F.selu),
        ("mish", T.mish, F.mish),
        ("softplus", lambda t: T.softplus(t, beta=2.0), lambda t: F.softplus(t, beta=2.0)),
        ("logaddexp", lambda t: T.logaddexp(t, t * 0.5), lambda t: torch.logaddexp(t, t * 0.5)),
    ]
    for nm, ours_fn, ref_fn in cases:
        x = T.tensor(X.copy(), requires_grad=True).cuda()
        y = ours_fn(x)
        assert y.device == "cuda", nm
        tx = torch.tensor(X, requires_grad=True, device="cuda")
        ty = ref_fn(tx)
        np.testing.assert_allclose(y.to_numpy(), ty.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
        (y * T.tensor(W).cuda()).sum().backward()
        (ty * torch.from_numpy(W).cuda()).sum().backward()
        np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-4, atol=1e-5, err_msg=nm)


@CUDA
def test_cuda_copysign_and_heaviside():
    torch = pytest.importorskip("torch")
    y_np = np.array([[-1.0, 2.0, -0.5], [0.0, -3.0, 1.0]], np.float32)
    x = T.tensor(X.copy(), requires_grad=True).cuda()
    y = T.tensor(y_np.copy()).cuda()
    out = T.copysign(x, y)
    assert out.device == "cuda"
    tx = torch.tensor(X, requires_grad=True, device="cuda")
    tout = torch.copysign(tx, torch.from_numpy(y_np).cuda())
    np.testing.assert_allclose(out.to_numpy(), tout.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)
    (out * T.tensor(W).cuda()).sum().backward()
    (tout * torch.from_numpy(W).cuda()).sum().backward()
    np.testing.assert_allclose(x.grad.to_numpy(), tx.grad.cpu().numpy(), rtol=1e-5, atol=1e-6)

    h = T.heaviside(T.tensor(X.copy()).cuda(), 0.5)
    assert h.device == "cuda"
    th = torch.heaviside(torch.tensor(X, device="cuda"), torch.tensor(0.5, device="cuda"))
    np.testing.assert_allclose(h.to_numpy(), th.cpu().numpy(), rtol=1e-5, atol=1e-6)
