# -*- coding: utf-8 -*-
"""R249: single-file full training-state `.TG` resume loop (CPU, ORV model).

R248 audit gap: state_dict/optimizer/scheduler/resume pieces existed separately,
but a single `.TG` holding model + optimizer + scheduler + RNG had not been
round-tripped through 2 real training steps and compared with an uninterrupted run.
"""
import numpy as np
import pytest

import tgai_go.train as T


def _make(init_seed=0):
    T.set_default_device("cpu")
    model = T.nn.Linear(8, 4)
    init = np.random.default_rng(init_seed)
    model.weight.data[...] = init.normal(0.0, 0.3, tuple(model.weight.data.shape))
    model.bias.data[...] = init.normal(0.0, 0.1, tuple(model.bias.data.shape))
    opt = T.optim.AdamW(model.parameters(), lr=0.01, betas=(0.9, 0.95),
                        eps=1e-8, weight_decay=0.0)
    sched = T.optim.lr_scheduler.CosineLR(opt, T_max=10, warmup_steps=1)
    return model, opt, sched


def _step(model, opt, sched, x, target, rng):
    opt.zero_grad()
    y = model(x)
    diff = y - target
    loss = (diff * diff).sum()
    raw = float(np.asarray(loss.to_numpy()).reshape(-1)[0])
    w = 0.9 + 0.2 * float(rng.random())      # RNG must resume identically
    (loss * float(w)).backward()
    gn = float(T.clip_grad_norm_(model.parameters(), 1.0))
    opt.step()
    sched.step()
    return raw, gn


def _state(model, opt, sched, rng, step):
    return {
        "format": "orv_full_train_state/1",
        "step": int(step),
        "model": {k: np.array(v, copy=True) for k, v in model.state_dict().items()},
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "rng": rng.bit_generator.state,
    }


def test_tg_single_file_full_state_resume_matches_uninterrupted(tmp_path):
    fx = np.random.default_rng(7)
    x_np = fx.normal(0, 1, (2, 8)).astype(np.float32)
    t_np = fx.normal(0, 1, (2, 4)).astype(np.float32)
    x = T.tensor(x_np)
    target = T.tensor(t_np)

    # A) uninterrupted 5 steps
    m_a, o_a, s_a = _make(42)
    rng_a = np.random.default_rng(123)
    hist_a = [_step(m_a, o_a, s_a, x, target, rng_a) for _ in range(5)]

    # B) 3 steps -> one .TG (model+opt+sched+RNG) -> fresh objects -> 2 steps
    m_b, o_b, s_b = _make(42)
    rng_b = np.random.default_rng(123)
    hist_b = [_step(m_b, o_b, s_b, x, target, rng_b) for _ in range(3)]
    tgp = str(tmp_path / "full_state_step3.tg")
    T.tg_save(tgp, _state(m_b, o_b, s_b, rng_b, 3))
    insp = T.tg_inspect(tgp)
    assert insp["mode"] == "safe" and insp["requires_objects"] is False

    st = T.tg_load(tgp)
    assert st["format"] == "orv_full_train_state/1" and st["step"] == 3
    assert st["rng"] == rng_b.bit_generator.state
    m_c, o_c, s_c = _make(42)                # same init seed as B, then overwritten
    m_c.load_state_dict(st["model"])
    o_c.load_state_dict(st["optimizer"])
    s_c.load_state_dict(st["scheduler"])
    rng_c = np.random.default_rng()
    rng_c.bit_generator.state = st["rng"]
    assert o_c.t == 3

    for _ in range(2):
        hist_b.append(_step(m_c, o_c, s_c, x, target, rng_c))

    tail_a = np.asarray(hist_a[3:], np.float64)
    tail_b = np.asarray(hist_b[3:], np.float64)
    assert np.allclose(tail_b[:, 0], tail_a[:, 0], rtol=1e-6, atol=1e-6), (tail_a, tail_b)
    assert np.allclose(tail_b[:, 1], tail_a[:, 1], rtol=1e-5, atol=1e-6), (tail_a, tail_b)
    assert rng_c.bit_generator.state == rng_a.bit_generator.state
    assert o_c.t == o_a.t == 5
    assert s_c.state_dict() == s_a.state_dict()
    for k, va in m_a.state_dict().items():
        np.testing.assert_allclose(m_c.state_dict()[k], va, rtol=1e-6, atol=1e-7, err_msg=k)


def test_tg_save_optimizer_section_roundtrip_with_torch_interop(tmp_path):
    """Optimizer state can ride in SEC_OPT and also convert to torch.optim.AdamW."""
    torch = pytest.importorskip("torch")
    m, o, s = _make()
    x = T.tensor(np.random.default_rng(11).normal(0, 1, (2, 8)).astype(np.float32))
    tgt = T.tensor(np.random.default_rng(12).normal(0, 1, (2, 4)).astype(np.float32))
    for _ in range(2):
        _step(m, o, s, x, tgt, np.random.default_rng(1))
    p = str(tmp_path / "opt_section.tg")
    T.tg_save(p, {"w": m.state_dict()["weight"]}, optimizer=o.state_dict())
    obj, opt_sd = T.tg_load(p, with_optimizer=True)
    assert opt_sd["format"] == "orv_optim_state_dict/1" and opt_sd["state"][0]["step"] == 2
    tsd = T.optim_state_to_torch(opt_sd)
    # ORV Linear has 2 parameters (weight 4x8, bias 4) -> torch side needs the same count/order
    tw = torch.nn.Parameter(torch.zeros(4, 8, dtype=torch.float32))
    tb = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
    topt = torch.optim.AdamW([tw, tb], lr=0.5)
    topt.load_state_dict(tsd)
    assert abs(topt.param_groups[0]["lr"] - 0.01) < 1e-12
    assert float(topt.state_dict()["state"][0]["step"]) == 2.0
    assert float(topt.state_dict()["state"][1]["step"]) == 2.0
