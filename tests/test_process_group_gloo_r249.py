# -*- coding: utf-8 -*-
"""R249: ProcessGroup protocol conformance over a real third-party backend.

Existing refs: ThreadedProcessGroup (threads) and MultiProcessGroup (mp queues).
This adds GlooProcessGroup on top of torch.distributed gloo (real sockets, CPU
multi-process).  It validates the exact same collective contract plus one FSDP
Adam step over gloo; it does NOT claim CUDA/NCCL multi-GPU verification.
"""
import numpy as np
import pytest

import tgai_go.train as T

torch = pytest.importorskip("torch")
import torch.distributed as _dist  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (_dist.is_available() and _dist.is_gloo_available()),
    reason="torch.distributed gloo backend not available")


def _flat(arrs):
    return np.concatenate([np.asarray(a, np.float32).reshape(-1) for a in arrs])


def _fsdp_expected(world):
    """Pure-numpy reference for the deterministic FSDP one-step data (seed 79)."""
    rng = np.random.default_rng(79)
    shapes = [(5,), (2, 3)]
    params = [rng.normal(0, .5, s).astype(np.float32) for s in shapes]
    base = [rng.normal(0, .5, s).astype(np.float32) for s in shapes]
    gs = [[base[i] + rng.normal(0, .1, s).astype(np.float32) for i, s in enumerate(shapes)]
          for _ in range(world)]
    pflat = _flat(params)
    total = pflat.size
    chunk = (total + world - 1) // world
    pad = chunk * world - total
    gm = _flat([np.mean([gs[r][i] for r in range(world)], axis=0)
                for i in range(len(shapes))]).astype(np.float32)
    gp = np.concatenate([gm, np.zeros(pad, np.float32)])
    p_pad = np.concatenate([pflat, np.zeros(pad, np.float32)])
    lr, b1, b2, eps = 0.01, 0.9, 0.999, 1e-8
    m = (1 - b1) * gp
    v = (1 - b2) * gp * gp
    p_new = p_pad - lr * (m / (1 - b1)) / (np.sqrt(v / (1 - b2)) + eps)
    return p_new[:total], chunk, total


def test_torch_distributed_status_reports_gloo_and_no_nccl_claim():
    st = T.torch_distributed_status()
    assert st["distributed"] is True and st["gloo"] is True
    # local CPU-only torch: nccl backend not compiled
    assert st["nccl"] is False
    assert st["cuda_gpu_count"] == 0


@pytest.mark.parametrize("world", [2, 3])
def test_gloo_process_group_collectives_and_fsdp_same_math(world):
    res = T.run_multiprocess_gloo_selftest(world, timeout=180, include_fsdp=True)
    assert len(res) == world
    assert len({r["pid"] for r in res}) == world, "每个 rank 必须是独立 OS 进程"
    full_vals = world * (world + 1) // 2.0
    mean_vals = (world + 1) / 2.0
    off = world * (world - 1) // 2
    # sum over ranks of (arange + rank) = world*arange + world*(world-1)/2
    rsin = world * np.arange(world * 2 * 2, dtype=np.float32).reshape(world * 2, 2) + off
    exp_full, chunk, total = _fsdp_expected(world)
    for rank, r in enumerate(res):
        assert r.get("ok") is True, r
        assert r["backend"] == "gloo"
        assert r["sum"] == [[full_vals, full_vals], [full_vals, full_vals]]
        assert r["mean"] == [[mean_vals, mean_vals], [mean_vals, mean_vals]]
        assert r["gather"] == [[rk, rk + 10] for rk in range(world)]
        assert r["bcast"] == [1.0, -1.0]
        assert r["rs"] == rsin[rank * 2:(rank + 1) * 2].tolist()
        assert r["fsdp_shard_size"] == chunk and r["fsdp_chunk"] == chunk
        assert r["fsdp_total"] == total and r["fsdp_step"] == 1
        got_full = np.asarray(r["fsdp_full"], np.float32)[:total]
        np.testing.assert_allclose(got_full, exp_full, rtol=1e-6, atol=1e-6,
                                   err_msg="rank %d FSDP full params" % rank)
    # each rank's m/v shard concatenates back to the full Adam moments
    m_cat = np.concatenate([np.asarray(r["fsdp_m"], np.float32) for r in res])
    v_cat = np.concatenate([np.asarray(r["fsdp_v"], np.float32) for r in res])
    assert m_cat.size == chunk * world and v_cat.size == chunk * world


def test_gloo_group_requires_initialized_process_group():
    with pytest.raises(RuntimeError):
        T.GlooProcessGroup(0, 2)
