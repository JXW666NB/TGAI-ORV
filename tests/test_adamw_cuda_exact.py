# -*- coding: utf-8 -*-
"""Round 33: CUDA AdamW must be bitwise identical to torch.optim.AdamW default (foreach)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import tgai_go.train as T


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("wd", [0.1, 0.0])
def test_adamw_cuda_matches_torch_foreach_bitwise(wd):
    T.set_default_device("cuda")
    try:
        rng = np.random.default_rng(31)
        shapes = [(1000,), (33, 7)]
        p0 = [rng.normal(0, 0.1, s).astype(np.float32) for s in shapes]
        gs = [[rng.normal(0, 0.01, s).astype(np.float32) for s in shapes] for _ in range(2)]
        ours = [T.tensor(a.copy(), requires_grad=True) for a in p0]
        ref = [torch.tensor(a.copy(), device="cuda", requires_grad=True) for a in p0]
        lr, betas, eps = 5.2e-4, (0.9, 0.95), 1e-8
        opt_o = T.optim.AdamW(ours, lr=lr, betas=betas, eps=eps, weight_decay=wd)
        opt_r = torch.optim.AdamW(ref, lr=lr, betas=betas, eps=eps, weight_decay=wd)
        for st in range(2):
            for i in range(len(ours)):
                ours[i].grad = T.tensor(gs[st][i].copy(), requires_grad=False)
                ref[i].grad = torch.tensor(gs[st][i].copy(), device="cuda")
            opt_o.step(); opt_r.step()
            opt_o.zero_grad(); opt_r.zero_grad()
            for i in range(len(ours)):
                got = np.asarray(ours[i].to_numpy(), np.float32)
                want = ref[i].detach().float().cpu().numpy()
                np.testing.assert_array_equal(got, want)
                mo = T.Tensor._from_gpu(opt_o.m[i], requires_grad=False).to_numpy()
                vo = T.Tensor._from_gpu(opt_o.v[i], requires_grad=False).to_numpy()
                np.testing.assert_array_equal(mo, opt_r.state[ref[i]]["exp_avg"].detach().cpu().numpy())
                np.testing.assert_array_equal(vo, opt_r.state[ref[i]]["exp_avg_sq"].detach().cpu().numpy())
    finally:
        T.set_default_device("cpu")
