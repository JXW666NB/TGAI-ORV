# -*- coding: utf-8 -*-
"""R190: minimal DiT (diffusion transformer) image-generation infra — shape/gradient/train/sample tests."""
import numpy as np

import tgai_go.train as T
from tgai_go.train import diffusion_dit as DD
from tgai_go.train.diffusion import NoiseSchedule
from tgai_go.train.multimodal import patchify


def _toy_dit():
    return DD.DiT(in_ch=1, img_size=8, patch_size=4, d_model=32, depth=1, n_heads=4)


def test_unpatchify_is_inverse_of_patchify():
    rng = np.random.default_rng(0)
    img = rng.normal(size=(2, 1, 8, 8)).astype(np.float32)
    tok = patchify(T.tensor(img), 4)
    rec = DD.unpatchify(tok, 4, 8, 1)
    np.testing.assert_allclose(np.asarray(rec.to_numpy()), img, rtol=0, atol=0)


def test_timestep_embedder_shape():
    te = DD.TimestepEmbedder(32)
    e = te(np.array([0, 7, 19]))
    assert tuple(int(s) for s in e.shape) == (3, 32)
    assert np.isfinite(np.asarray(e.to_numpy())).all()


def test_dit_forward_shape_and_grads():
    rng = np.random.default_rng(1)
    dit = _toy_dit()
    x_t = T.tensor(rng.normal(size=(2, 1, 8, 8)).astype(np.float32))
    t = np.array([3, 11])
    out = dit(x_t, t)
    assert tuple(int(s) for s in out.shape) == (2, 1, 8, 8)
    loss = (out * out).mean()
    loss.backward()
    ps = dit.parameters()
    assert all(p.grad is not None for p in ps)
    assert any(float(np.abs(np.asarray(p.grad)).max()) > 0 for p in ps)


def test_make_diffusion_batch_matches_formula():
    sched = NoiseSchedule(20, "linear")
    rng = np.random.default_rng(2)
    x0 = rng.normal(size=(4, 1, 8, 8)).astype(np.float32)
    xt, t, eps = DD.make_diffusion_batch(sched, x0, rng)
    assert xt.shape == x0.shape and t.shape == (4,) and eps.shape == x0.shape
    assert (t >= 0).all() and (t < 20).all() and t.dtype == np.int64
    ab = np.asarray(sched.alphas_cumprod, np.float32)[t].reshape(4, 1, 1, 1)
    ref = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * eps
    np.testing.assert_allclose(xt, ref, rtol=1e-5, atol=1e-6)
    # 指定 timesteps 时原样使用
    xt2, t2, _ = DD.make_diffusion_batch(sched, x0, rng, timesteps=[0, 1, 2, 3])
    assert t2.tolist() == [0, 1, 2, 3]


def test_dit_trains_on_fixed_batch():
    sched = NoiseSchedule(20, "linear")
    rng = np.random.default_rng(3)
    x0 = rng.normal(size=(2, 1, 8, 8)).astype(np.float32)
    xt, t, eps = DD.make_diffusion_batch(sched, x0, rng)
    xt_t = T.tensor(xt)
    eps_t = T.tensor(eps)
    dit = _toy_dit()
    opt = T.optim.AdamW(dit.parameters(), lr=3e-3)
    losses = []
    for _ in range(20):
        opt.zero_grad()
        out = dit(xt_t, t)
        d = out - eps_t
        loss = (d * d).mean()
        loss.backward()
        opt.step()
        losses.append(float(np.asarray(loss.to_numpy()).reshape(-1)[0]))
    assert losses[-1] < losses[0] * 0.7, losses


def test_ddim_sample_shape_deterministic():
    sched = NoiseSchedule(20, "linear")
    dit = _toy_dit()
    s1, h1 = DD.ddim_sample(dit, sched, (1, 1, 8, 8), steps=4, seed=7)
    s2, _ = DD.ddim_sample(dit, sched, (1, 1, 8, 8), steps=4, seed=7)
    assert s1.shape == (1, 1, 8, 8) and len(h1) == 5
    assert np.isfinite(s1).all()
    np.testing.assert_allclose(s1, s2, rtol=0, atol=0)      # 同 seed 确定性
    s3, _ = DD.ddim_sample(dit, sched, (1, 1, 8, 8), steps=4, seed=8)
    assert not np.allclose(s1, s3)
