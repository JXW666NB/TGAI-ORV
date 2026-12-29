# -*- coding: utf-8 -*-
"""R249: torch.optim AdamW <-> ORV optimizer state_dict bidirectional interop.

R248 audit: ORV state_dict() is torch-shaped but `step` is int / buffers are numpy /
has an extra `format` key, so torch.optim.load_state_dict could not consume it
directly (and vice versa).  These tests pin the two explicit helpers + resume parity.
"""
import numpy as np
import pytest

import tgai_go.train as T

torch = pytest.importorskip("torch")


def _orv_step(p, opt, steps):
    for _ in range(steps):
        p.grad = np.full(tuple(p.shape), 0.5, np.float32)
        opt.step()
        opt.zero_grad()


def _torch_step(p, opt, steps):
    for _ in range(steps):
        p.grad = torch.full_like(p, 0.5)
        opt.step()
        opt.zero_grad()


def test_orv_to_torch_state_dict_and_resume():
    init = np.linspace(-1, 1, 12).astype(np.float32)
    p = T.Parameter(init.copy())
    o = T.AdamW([p], lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.02)
    _orv_step(p, o, 3)
    sd = o.state_dict()

    tsd = T.optim_state_to_torch(sd)
    assert set(tsd.keys()) == {"state", "param_groups"}
    st = tsd["state"][0]
    assert torch.is_tensor(st["step"]) and st["step"].dtype == torch.float32
    assert st["step"].shape == () and float(st["step"]) == 3.0
    assert torch.is_tensor(st["exp_avg"]) and torch.is_tensor(st["exp_avg_sq"])
    np.testing.assert_allclose(st["exp_avg"].numpy(), sd["state"][0]["exp_avg"], rtol=0, atol=0)
    np.testing.assert_allclose(st["exp_avg_sq"].numpy(), sd["state"][0]["exp_avg_sq"], rtol=0, atol=0)
    assert tsd["param_groups"][0]["lr"] == 0.01
    assert tsd["param_groups"][0]["weight_decay"] == 0.02

    # torch must accept the converted dict and restore hyperparams/state
    tp = torch.tensor(p.to_numpy().copy(), requires_grad=True)
    topt = torch.optim.AdamW([tp], lr=0.5, weight_decay=0.5)
    topt.load_state_dict(tsd)
    assert topt.param_groups[0]["lr"] == 0.01
    assert abs(topt.param_groups[0]["weight_decay"] - 0.02) < 1e-12
    assert float(topt.state_dict()["state"][0]["step"]) == 3.0

    # continue 2 steps from the same point: ORV vs torch must match
    _orv_step(p, o, 2)
    _torch_step(tp, topt, 2)
    np.testing.assert_allclose(p.to_numpy(), tp.detach().numpy(), rtol=1e-5, atol=1e-6)


def test_torch_to_orv_state_dict_and_resume(tmp_path):
    init = np.linspace(-2, 2, 20).astype(np.float32)
    tp = torch.tensor(init.copy(), requires_grad=True)
    topt = torch.optim.AdamW([tp], lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.02)
    _torch_step(tp, topt, 3)
    tsd = topt.state_dict()
    assert torch.is_tensor(tsd["state"][0]["step"])

    osd = T.optim_state_from_torch(tsd)
    assert osd["format"] == "orv_optim_state_dict/1"
    assert osd["optimizer"] == "AdamW"
    assert osd["state"][0]["step"] == 3 and isinstance(osd["state"][0]["step"], int)
    assert isinstance(osd["state"][0]["exp_avg"], np.ndarray)
    np.testing.assert_allclose(osd["state"][0]["exp_avg"], tsd["state"][0]["exp_avg"].numpy(), rtol=0, atol=0)
    np.testing.assert_allclose(osd["state"][0]["exp_avg_sq"], tsd["state"][0]["exp_avg_sq"].numpy(), rtol=0, atol=0)

    # ORV must accept it (wrong hyperparams on purpose: load must restore)
    p = T.Parameter(tp.detach().numpy().copy())
    o = T.AdamW([p], lr=0.5, weight_decay=0.5)
    o.load_state_dict(osd)
    assert o.t == 3 and abs(o.lr - 0.01) < 1e-12
    assert abs(o.wd - 0.02) < 1e-12
    np.testing.assert_allclose(o.m[0], tsd["state"][0]["exp_avg"].numpy(), rtol=0, atol=0)

    # .TG safe round-trip of the converted state, then resume vs torch
    tgp = str(tmp_path / "torch_opt_state.tg")
    T.tg_save(tgp, osd)
    assert T.tg_inspect(tgp)["mode"] == "safe"
    osd2 = T.tg_load(tgp)
    o2 = T.AdamW([T.Parameter(tp.detach().numpy().copy())], lr=0.123)
    o2.load_state_dict(osd2)
    p2 = o2.params[0]
    _orv_step(p2, o2, 2)
    _torch_step(tp, topt, 2)
    np.testing.assert_allclose(p2.to_numpy(), tp.detach().numpy(), rtol=1e-5, atol=1e-6)


def test_roundtrip_orv_torch_orv_preserves_state():
    p = T.Parameter(np.linspace(-1, 1, 8).astype(np.float32))
    o = T.AdamW([p], lr=0.01)
    _orv_step(p, o, 2)
    sd = o.state_dict()
    back = T.optim_state_from_torch(T.optim_state_to_torch(sd))
    assert back["format"] == "orv_optim_state_dict/1" and back["optimizer"] == "AdamW"
    assert back["state"][0]["step"] == 2
    np.testing.assert_allclose(back["state"][0]["exp_avg"], sd["state"][0]["exp_avg"], rtol=0, atol=0)
    np.testing.assert_allclose(back["state"][0]["exp_avg_sq"], sd["state"][0]["exp_avg_sq"], rtol=0, atol=0)
    assert back["param_groups"][0]["lr"] == 0.01 and back["param_groups"][0]["betas"] == (0.9, 0.999)


def test_errors():
    with pytest.raises(ValueError):
        T.optim_state_to_torch({"state": {}})
    with pytest.raises(ValueError):
        T.optim_state_to_torch({"state": {}, "param_groups": [], "format": "wrong"})
    with pytest.raises(ValueError):
        T.optim_state_from_torch({"state": {}})
    bad = {"state": {0: {"step": torch.ones(2), "exp_avg": torch.ones(2),
                         "exp_avg_sq": torch.ones(2)}},
           "param_groups": [{"lr": 0.01, "params": [0]}]}
    with pytest.raises(ValueError):
        T.optim_state_from_torch(bad)
    bad_orv = {"state": {0: {"step": 2, "exp_avg": np.zeros(2)}},
               "param_groups": [{"params": [0]}], "format": "orv_optim_state_dict/1"}
    bad_orv["state"][0]["step"] = torch.ones(2)
    with pytest.raises(ValueError):
        T.optim_state_to_torch(bad_orv)
