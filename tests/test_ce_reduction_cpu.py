# -*- coding: utf-8 -*-
"""Round 40: CPU cross_entropy reduction='mean'|'sum' (PyTorch functional API style) regression."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import tgai_go.train as T


@pytest.mark.parametrize("N,V", [(16, 37), (33, 64), (64, 128)])
@pytest.mark.parametrize("ignore", [False, True])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_cpu_cross_entropy_reduction(N, V, ignore, reduction):
    T.set_default_device("cpu")
    rng = np.random.default_rng(40 + N)
    lg = rng.normal(0, 0.7, (N, V)).astype(np.float32)
    tg = rng.integers(0, V, (N,)).astype(np.int64)
    if ignore:
        tg[rng.random(N) < 0.25] = -100
    lt = torch.tensor(lg, requires_grad=True)
    tt = torch.tensor(tg)
    want = torch.nn.functional.cross_entropy(lt, tt, ignore_index=-100, reduction=reduction)
    lo = T.tensor(lg, requires_grad=True)
    got = T.functional.cross_entropy(lo, tg, ignore_index=-100, reduction=reduction)
    gv = float(np.asarray(got.to_numpy()).reshape(-1)[0])
    wv = float(want.detach().cpu())
    assert abs(gv - wv) / max(abs(wv), 1e-12) < 2e-5
    got.backward()
    gt = torch.autograd.grad(want, [lt])[0]
    go = np.asarray(lo.grad.to_numpy() if hasattr(lo.grad, "to_numpy") else lo.grad, np.float32)
    assert np.abs(go - gt.detach().cpu().numpy()).max() / max(float(np.abs(gt).max()), 1e-12) < 5e-5


def test_cpu_cross_entropy_bad_reduction():
    T.set_default_device("cpu")
    lg = T.tensor(np.zeros((4, 7), np.float32), requires_grad=True)
    with pytest.raises(ValueError):
        T.functional.cross_entropy(lg, np.zeros(4, np.int64), reduction="none")
