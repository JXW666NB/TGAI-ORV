# -*- coding: utf-8 -*-
"""Round 51 speed fixes regression tests (CUDA-only; skipped without GPU).

1. Tensor.detach() on CUDA must be zero-copy (share GpuBuf) -- previously it did
   to_numpy().copy() then re-uploaded via Tensor(...), costing 304 D2H+H2D copies
   per 2 micro steps in AttnRes checkpointing (cProfile: 3.3 s).
2. TG_CE_FAST must handle chunks with ignore_index rows (vs exact numpy path);
   previously it was only used when nvalid == n, so real packed batches with
   ignore rows fell back to the slow exact path for those chunks.
"""
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import tgai_go.train as T


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="CUDA required")


def _cuda_on():
    T.set_default_device("cuda")


def _off():
    T.set_default_device("cpu")


def test_cuda_detach_is_zero_copy():
    _cuda_on()
    try:
        x = T.randn((4, 8))
        x.requires_grad = True
        y = x.detach()
        assert y.device == "cuda"
        assert y.requires_grad is False
        # zero-copy: the detached tensor shares the same GpuBuf
        assert y._gpu is x._gpu
        # normal backward through the original tensor is unaffected
        w = T.randn((4, 8))
        z = (x * w).sum()
        z.backward()
        assert x.grad is not None
        np.testing.assert_allclose(x.grad.to_numpy(), w.to_numpy(), rtol=1e-5, atol=1e-6)
    finally:
        _off()


def test_ce_fast_ignore_matches_exact(monkeypatch):
    _cuda_on()
    try:
        rng = np.random.default_rng(7)
        for n, v in ((32, 64), (64, 300), (130, 1000)):
            for n_ign in (0, 1, 3, 10):
                for red in ("mean", "sum"):
                    x0 = (rng.standard_normal((n, v)) * 0.3).astype(np.float32)
                    tgt = rng.integers(0, v, n).astype(np.int64)
                    if n_ign:
                        tgt[rng.choice(n, n_ign, replace=False)] = -100
                    w = (rng.standard_normal((n, v)) * 0.1).astype(np.float32)
                    out = {}
                    for fast in ("0", "1"):
                        monkeypatch.setenv("TG_CE_FAST", fast)
                        x = T.tensor(x0)
                        x.requires_grad = True
                        wt = T.tensor(w)
                        loss = T.functional.cross_entropy(
                            x, tgt, ignore_index=-100, reduction=red)
                        (loss * wt.sum()).backward()
                        out[fast] = (
                            float(np.asarray(loss.to_numpy()).reshape(-1)[0]),
                            x.grad.to_numpy().copy(),
                        )
                    l0, g0 = out["0"]
                    l1, g1 = out["1"]
                    rel = abs(l1 - l0) / max(abs(l0), 1e-12)
                    grel = float(np.abs(g1 - g0).max() /
                                 max(float(np.abs(g0).max()), 1e-12))
                    assert rel < 1e-5, (n, v, n_ign, red, rel)
                    assert grel < 1e-5, (n, v, n_ign, red, grel)
    finally:
        _off()
