# -*- coding: utf-8 -*-
"""Round 43: RMSNorm vector_norm backward on zero rows must be finite (pad embedding row=0).

Real packed data has trailing pad id=256 (embedding row zero) -> RMSNorm input row 0.
Old vecnorm bwd kernel computed x/n = 0/0 -> NaN gradient propagated to all layers.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import tgai_go.train as T
from tgai_go.train import v3_ops as V


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shape", [(5, 64), (4, 256), (2, 3, 128)])
def test_rmsnorm_zero_rows_backward_finite_and_matches_torch(shape):
    T.set_default_device("cuda")
    try:
        rng = np.random.default_rng(43)
        x = rng.normal(0, 1, shape).astype(np.float32)
        x.reshape(-1, shape[-1])[1] = 0.0          # one all-zero row (pad token)
        x.reshape(-1, shape[-1])[-1] = 0.0
        w = rng.normal(1, 0.1, (shape[-1],)).astype(np.float32)
        gy = rng.normal(0, 1, shape).astype(np.float32)
        xt = torch.tensor(x.copy(), device="cuda", requires_grad=True)
        wt = torch.tensor(w.copy(), device="cuda", requires_grad=True)
        yt = xt * torch.rsqrt((xt * xt).mean(dim=-1, keepdim=True) + 1e-6) * wt
        gt = torch.tensor(gy, device="cuda")
        lxt, lwt = torch.autograd.grad((yt * gt).sum(), [xt, wt])

        xo = T.tensor(x.copy(), requires_grad=True)
        wo = T.tensor(w.copy(), requires_grad=True)
        yo = V.rmsnorm_orv(xo, wo)
        (yo * T.tensor(gy.copy(), requires_grad=False)).sum().backward()
        def _g(a):
            if hasattr(a, "to_numpy"):
                return np.asarray(a.to_numpy(), np.float32)
            if hasattr(a, "data") and getattr(a, "data", None) is not None:
                return np.asarray(a.data, np.float32)
            return np.asarray(T.Tensor._from_gpu(a, requires_grad=False).to_numpy(), np.float32)
        gx = _g(xo.grad)
        gw = _g(wo.grad)
        assert np.isfinite(gx).all(), "zero-row RMSNorm bwd produced NaN/Inf"
        assert np.isfinite(gw).all()
        assert np.isfinite(np.asarray(yo.to_numpy(), np.float32)).all()
        # zero rows: forward is 0, gradient must be finite and close to torch
        zr = x.reshape(-1, shape[-1]).sum(axis=1) == 0
        assert float(np.abs(gx.reshape(-1, shape[-1])[zr]).max()) > 0
        gx_t = lxt.detach().cpu().numpy()
        gw_t = lwt.detach().cpu().numpy()
        assert np.abs(gx - gx_t).max() / max(float(np.abs(gx_t).max()), 1e-12) < 2e-5
        assert np.abs(gw - gw_t).max() / max(float(np.abs(gw_t).max()), 1e-12) < 2e-5
    finally:
        T.set_default_device("cpu")
