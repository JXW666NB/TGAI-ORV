# -*- coding: utf-8 -*-
"""R132: torch-style optimizer state_dict()/load_state_dict() + .TG archive round-trip.

Audit finding: ORV optimizers (AdamW/LAMB/Muon/Adafactor/Lion/SGD) had no state_dict() → optimizer state could
not be saved with tg_save nor resumed.  These tests pin the contract:
  * torch-compatible envelope {"state", "param_groups"} + ORV format tag;
  * AdamW uses torch key names (exp_avg/exp_avg_sq/step, betas/eps/weight_decay);
  * tg_save(state_dict) → safe TG archive → tg_load → load_state_dict → continue training == uninterrupted.
"""
import os
import tempfile

import numpy as np
import pytest

import tgai_go.train as T


def _step_adamw(p, opt, steps):
    for _ in range(steps):
        p.grad = np.ones(tuple(p.shape), np.float32) * 0.5
        opt.step()
        opt.zero_grad()


def test_adamw_state_dict_torch_shape():
    p = T.Parameter(np.linspace(-1, 1, 6).astype(np.float32))
    opt = T.AdamW([p], lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.02)
    _step_adamw(p, opt, 3)
    sd = opt.state_dict()
    assert sd["format"] == "orv_optim_state_dict/1"
    assert sd["optimizer"] == "AdamW"
    assert set(sd["state"][0]) == {"step", "exp_avg", "exp_avg_sq"}
    assert sd["state"][0]["step"] == 3
    pg = sd["param_groups"][0]
    assert pg["lr"] == 0.01 and pg["betas"] == (0.9, 0.999) and pg["eps"] == 1e-8 and pg["weight_decay"] == 0.02
    assert isinstance(sd["state"][0]["exp_avg"], np.ndarray)
    assert sd["state"][0]["exp_avg"].shape == tuple(p.shape)


def test_adamw_tg_roundtrip_resume_matches_uninterrupted():
    torch = pytest.importorskip("torch")
    # uninterrupted run: 5 steps
    p_ref = T.Parameter(np.linspace(-1, 1, 6).astype(np.float32))
    o_ref = T.AdamW([p_ref], lr=0.01)
    _step_adamw(p_ref, o_ref, 5)

    # interrupted run: 3 steps → save via .TG → reload into fresh model/optimizer → 2 more steps
    p = T.Parameter(np.linspace(-1, 1, 6).astype(np.float32))
    o = T.AdamW([p], lr=0.01)
    _step_adamw(p, o, 3)

    d = tempfile.mkdtemp(prefix="tg_opt_")
    path = os.path.join(d, "opt_state.tg")
    T.tg_save(path, o.state_dict())
    insp = T.tg_inspect(path)
    assert insp["mode"] == "safe" and insp["requires_objects"] is False

    sd2 = T.tg_load(path)
    assert isinstance(sd2, dict) and sd2["optimizer"] == "AdamW"
    assert isinstance(sd2["state"][0]["exp_avg"], np.ndarray)

    start3 = p.to_numpy().copy()          # state after 3 steps (same starting point for ORV-resume and torch cross-check)
    p2 = T.Parameter(start3.copy())
    o2 = T.AdamW([p2], lr=0.123)               # deliberately wrong hyperparams: load_state_dict must restore them
    o2.load_state_dict(sd2)
    assert abs(o2.lr - 0.01) < 1e-12 and o2.t == 3
    _step_adamw(p2, o2, 2)

    np.testing.assert_allclose(p2.to_numpy(), p_ref.to_numpy(), rtol=0, atol=1e-7)
    assert o2.t == 5

    # cross-check against torch AdamW from the same saved state (torch state_dict interop by key names)
    tp = torch.tensor(start3.copy(), requires_grad=True)
    topt = torch.optim.AdamW([tp], lr=0.01)
    topt.load_state_dict({
        "state": {0: {"step": torch.tensor(float(sd2["state"][0]["step"])),
                      "exp_avg": torch.tensor(sd2["state"][0]["exp_avg"]),
                      "exp_avg_sq": torch.tensor(sd2["state"][0]["exp_avg_sq"])}},
        "param_groups": sd2["param_groups"],
    })
    for _ in range(2):
        tp.grad = torch.full_like(tp, 0.5)
        topt.step()
        topt.zero_grad()
    # torch AdamW has weight_decay default 0.01; ORV default 0.01 too -> compare
    np.testing.assert_allclose(p2.to_numpy(), tp.detach().numpy(), rtol=1e-5, atol=1e-6)


def test_optimizer_state_dict_survives_tg_save_safe_mode_all_scalars():
    """state_dict 的标量/元组/numpy 都应走 safe 模式（不触发 pickle）。"""
    p = T.Parameter(np.ones(4, np.float32))
    opt = T.LAMB([p], lr=0.001)
    p.grad = np.ones(4, np.float32); opt.step(); opt.zero_grad()
    sd = opt.state_dict()
    d = tempfile.mkdtemp(prefix="tg_opt2_")
    path = os.path.join(d, "lamb.tg")
    T.tg_save(path, sd)
    assert T.tg_inspect(path)["mode"] == "safe"
    sd2 = T.tg_load(path)
    opt2 = T.LAMB([T.Parameter(np.ones(4, np.float32))], lr=0.5)
    opt2.load_state_dict(sd2)
    assert opt2.t == 1 and abs(opt2.lr - 0.001) < 1e-12


def test_other_optimizers_state_dict_roundtrip():
    rng = np.random.default_rng(0)
    from tgai_go.train import opt_extra
    cases = [("Muon", T.Muon, {}), ("Lion", opt_extra.Lion, {}), ("SGD", opt_extra.SGD, {"momentum": 0.9}),
             ("Adafactor", opt_extra.Adafactor, {})]
    for nm, cls, kw in cases:
        # Muon needs 2-D + 1-D params to exercise both buffers
        ps = [T.Parameter(rng.normal(size=(4, 3)).astype(np.float32)),
              T.Parameter(rng.normal(size=(3,)).astype(np.float32))]
        o = cls(ps, **kw)
        for p in ps:
            p.grad = np.ones(tuple(p.shape), np.float32) * 0.1
        o.step()
        o.zero_grad()
        sd = o.state_dict()
        assert sd["format"] == "orv_optim_state_dict/1" and sd["optimizer"] == nm
        d = tempfile.mkdtemp(prefix="tg_opt3_")
        path = os.path.join(d, nm + ".tg")
        T.tg_save(path, sd)
        assert T.tg_inspect(path)["mode"] == "safe", nm
        sd2 = T.tg_load(path)
        ps2 = [T.Parameter(p.to_numpy().copy()) for p in ps]
        o2 = cls(ps2, **kw)
        o2.load_state_dict(sd2)
        # step both one more time from the restored states -> same params
        for p, q in zip(ps, ps2):
            p.grad = np.ones(tuple(p.shape), np.float32) * 0.1
            q.grad = np.ones(tuple(q.shape), np.float32) * 0.1
        o.step(); o.zero_grad()
        o2.step(); o2.zero_grad()
        for p, q in zip(ps, ps2):
            np.testing.assert_allclose(q.to_numpy(), p.to_numpy(), rtol=0, atol=1e-6, err_msg=nm)


def test_load_state_dict_rejects_bad_input():
    p = T.Parameter(np.ones(3, np.float32))
    o = T.AdamW([p], lr=0.01)
    with pytest.raises(ValueError):
        o.load_state_dict({"state": {}, "param_groups": [{}]})
    with pytest.raises(ValueError):
        o.load_state_dict(T.LAMB([p]).state_dict())
