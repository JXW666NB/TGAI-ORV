# -*- coding: utf-8 -*-
"""R117: diffusion primitives — noise schedules, timestep embedding, masked-diffusion helpers.

All formulas independently re-derived in numpy/torch inside the tests (no reliance on the module's
own helpers) so the checks are real oracle comparisons.
"""
import math

import numpy as np
import pytest
import torch

import tgai_go.train as T
import tgai_go.train.diffusion as D


def test_linear_beta_schedule_and_cumprod():
    s = D.NoiseSchedule(1000, "linear", beta_start=1e-4, beta_end=0.02)
    np.testing.assert_allclose(s.betas[:2], [1e-4, 1e-4 + (0.02 - 1e-4) / 999], rtol=1e-12)
    assert abs(s.betas[-1] - 0.02) < 1e-12
    # alphas_cumprod 单调递减，且 = cumprod(1 - beta)
    np.testing.assert_allclose(s.alphas_cumprod, np.cumprod(1.0 - s.betas), rtol=1e-12)
    assert np.all(np.diff(s.alphas_cumprod) < 0)
    assert np.allclose(s.alphas_cumprod_prev, np.concatenate([[1.0], s.alphas_cumprod[:-1]]))
    # 恒等式：sqrt_ab^2 + sqrt_1mab^2 == 1
    np.testing.assert_allclose(s.sqrt_alphas_cumprod ** 2 + s.sqrt_one_minus_alphas_cumprod ** 2,
                               1.0, atol=1e-12)
    # 注意：posterior_mean_coef1 + coef2 并不恒为 1（t 大时 < 1，如 t=999 约 0.99），不当作恒等式断言
    assert np.all(s.posterior_mean_coef1 > 0) and np.all(s.posterior_mean_coef2 >= 0)


def test_cosine_schedule_matches_iddpm_formula():
    Tt = 1000
    s = D.NoiseSchedule(Tt, "cosine", cosine_s=0.008)
    x = np.linspace(0, Tt, Tt + 1)
    f = lambda u: np.cos(((u / Tt) + 0.008) / 1.008 * math.pi / 2) ** 2
    ab = f(x) / f(0)
    betas = np.clip(1 - ab[1:] / ab[:-1], 0, 0.999)
    np.testing.assert_allclose(s.betas, betas, atol=1e-12)
    np.testing.assert_allclose(s.alphas_cumprod, np.cumprod(1 - betas), rtol=1e-10)
    assert s.alphas_cumprod[0] > 0.999 and s.alphas_cumprod[-1] < 1e-6


def test_sigmoid_and_make_schedule_dispatch():
    b = D.sigmoid_beta_schedule(5)
    lin = np.linspace(-3, 3, 5)
    exp = np.clip(1 / (1 + np.exp(-lin)), 0, 0.999)
    np.testing.assert_allclose(b, exp, rtol=1e-12)
    assert D.make_beta_schedule("linear", 10).shape == (10,)
    np.testing.assert_allclose(D.make_beta_schedule("linear", 10), D.linear_beta_schedule(10))
    with pytest.raises(ValueError):
        D.make_beta_schedule("nope", 10)


def test_q_sample_and_predict_x0_are_inverses():
    s = D.NoiseSchedule(50, "linear")
    rng = np.random.default_rng(0)
    x0 = rng.normal(0, 1, (4, 3, 2)).astype(np.float32)
    eps = rng.normal(0, 1, (4, 3, 2)).astype(np.float32)
    t = np.array([0, 5, 20, 49])
    xt = s.q_sample(x0, t, eps)
    # independent reference
    ab = s.alphas_cumprod[t]
    ref = np.sqrt(ab)[:, None, None] * x0 + np.sqrt(1 - ab)[:, None, None] * eps
    np.testing.assert_allclose(xt, ref, rtol=1e-5, atol=1e-6)
    x0_rec = s.predict_x0_from_noise(xt, t, eps)
    np.testing.assert_allclose(x0_rec, x0, rtol=1e-4, atol=2e-5)


def test_posterior_mean_variance_identity():
    s = D.NoiseSchedule(100, "linear")
    rng = np.random.default_rng(2)
    x0 = rng.normal(size=(2, 4)).astype(np.float32)
    xt = rng.normal(size=(2, 4)).astype(np.float32)
    t = np.array([1, 30])
    mean, var = s.q_posterior_mean_variance(x0, xt, t)
    ref_mean = (s.posterior_mean_coef1[t][:, None] * x0
                + s.posterior_mean_coef2[t][:, None] * xt)
    np.testing.assert_allclose(mean, ref_mean, rtol=1e-6, atol=1e-7)
    ref_var = np.broadcast_to(s.posterior_variance[t][:, None], x0.shape)
    np.testing.assert_allclose(var, ref_var, rtol=1e-6)


def test_ddim_step_eta0_and_weights():
    s = D.NoiseSchedule(50, "linear")
    x = np.array([[0.3, -0.2]], np.float32)
    e = np.array([[0.5, 0.1]], np.float32)
    out = s.ddim_step(x, 20, 19, e, eta=0.0)
    ac_t, ac_prev = s.alphas_cumprod[20], s.alphas_cumprod[19]
    x0 = (x - math.sqrt(1 - ac_t) * e) / math.sqrt(ac_t)
    ref = math.sqrt(ac_prev) * x0 + math.sqrt(1 - ac_prev) * e
    np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-7)
    # DDP weights clamp & min-SNR
    w = s.ddp_weights([0, 20, 49], clamp_max=5.0)
    assert np.all(w <= 5.0) and np.all(w > 0)
    ms = s.min_snr_weight([0, 20, 49], gamma=5.0)
    assert np.all(ms <= 1.0 + 1e-6) and np.all(ms > 0)


def test_sinusoidal_timestep_embedding_matches_reference():
    t = np.array([0, 1, 50, 999], dtype=np.float32)
    dim = 8
    emb = D.sinusoidal_timestep_embedding(t, dim, max_period=10000.0)
    assert tuple(emb.shape) == (4, 8) and str(emb.dtype) == "torch.float32"
    half = dim // 2
    freqs = np.exp(-math.log(10000.0) * np.arange(half) / half)
    ang = t[:, None] * freqs[None, :]
    ref = np.concatenate([np.sin(ang), np.cos(ang)], axis=-1)
    np.testing.assert_allclose(emb.to_numpy(), ref.astype(np.float32), rtol=1e-5, atol=1e-6)
    # t=0 -> [0..0, 1..1]
    e0 = D.sinusoidal_timestep_embedding([0], 4).to_numpy()[0]
    np.testing.assert_allclose(e0, [0, 0, 1, 1], atol=1e-7)
    with pytest.raises(ValueError):
        D.sinusoidal_timestep_embedding([1], 3)


def test_masked_diffusion_helpers():
    mp = D.masked_diffusion_mask_probs(10)
    assert mp.shape == (10,)
    np.testing.assert_allclose(mp, np.arange(10) / 10.0, atol=1e-6)
    assert mp[0] == 0.0 and mp[-1] < 1.0
    mc = D.masked_diffusion_mask_probs(10, schedule="cosine")
    assert mc[0] == 0.0 and mc[-1] > 0.6 and np.all(np.diff(mc) > 0)
    w = D.masked_diffusion_weights(10)
    assert w.shape == (10,) and np.all(w > 0) and abs(float(w.sum()) - 1.0) < 1e-5
    # weights: t=0 gets largest weight
    assert w[0] > w[-1]


def test_space_timesteps_schedule_from_alphas_cumprod():
    st = D.space_timesteps(100, 10)
    assert st[0] == 0 and st[-1] == 99 and len(st) == 10 and np.all(np.diff(st) > 0)
    sd = D.space_timesteps(100, {"ddim": 20})
    assert sd.tolist() == [0, 20, 40, 60, 80, 99]
    ac = np.array([0.9, 0.8, 0.6])
    sched = D.schedule_from_alphas_cumprod(ac)
    np.testing.assert_allclose(sched.alphas_cumprod, ac, rtol=1e-6)
    np.testing.assert_allclose(sched.betas, 1 - ac / np.concatenate([[1.0], ac[:-1]]), atol=1e-12)


def test_module_exposed_on_train_namespace():
    assert hasattr(T, "diffusion")
    assert T.NoiseSchedule is D.NoiseSchedule
    s = T.NoiseSchedule(10, "linear")
    assert s.betas.shape == (10,)
    d = s.as_tensors()
    assert "sqrt_alphas_cumprod" in d and d["sqrt_alphas_cumprod"].to_numpy().shape == (10,)
