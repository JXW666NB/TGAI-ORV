# -*- coding: utf-8 -*-
"""R215: whole-model wrapper (tg_save_model/tg_load_model), pickle whole-module path,
and SEC_OPT optimizer-state formal path (tg_save(optimizer=...) / tg_load(with_optimizer=True))."""
import numpy as np

import tgai_go.train as T


def test_tg_save_model_roundtrip_and_forward_equal(tmp_path):
    m = T.nn.Linear(4, 3)
    p = str(tmp_path / "m.tg")
    T.tg_save_model(p, m, config={"in": 4, "out": 3})
    insp = T.tg_inspect(p)
    assert insp["mode"] == "safe" and not insp["requires_objects"]

    d = T.tg_load_model(p)
    assert d["format"] == "orv_model/1" and d["config"] == {"in": 4, "out": 3}
    for k, v in m.state_dict().items():
        np.testing.assert_array_equal(d["state_dict"][k], v)

    m2 = T.nn.Linear(4, 3)
    T.tg_load_model(p, model=m2)
    for k, v in m.state_dict().items():
        np.testing.assert_array_equal(m2.state_dict()[k], v)
    x = T.tensor(np.random.default_rng(0).normal(size=(2, 4)).astype(np.float32))
    np.testing.assert_array_equal(m(x).to_numpy(), m2(x).to_numpy())


def test_tg_save_whole_module_pickle_path(tmp_path):
    m = T.nn.Linear(4, 3)
    p = str(tmp_path / "whole.tg")
    T.tg_save(p, m)                      # Module not safe-encodable -> auto PKL
    insp = T.tg_inspect(p)
    assert insp["requires_objects"] and insp["has_pickle"]
    try:
        T.tg_load(p)
        raise AssertionError("safe load should refuse a pickled module")
    except TypeError:
        pass
    m2 = T.tg_load(p, allow_objects=True)
    assert isinstance(m2, T.nn.Linear)
    for k, v in m.state_dict().items():
        np.testing.assert_array_equal(m2.state_dict()[k], v)


def test_tg_save_with_optimizer_sec_opt_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    p0 = T.Parameter(rng.normal(size=6).astype(np.float32))
    opt = T.AdamW([p0], lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.02)
    for _ in range(3):
        p0.grad = np.ones(6, np.float32) * 0.5
        opt.step()
        opt.zero_grad()
    sd0 = opt.state_dict()

    path = str(tmp_path / "ckpt_obj.tg")
    T.tg_save(path, {"step": 3}, optimizer=sd0)
    insp = T.tg_inspect(path)
    assert insp["has_optimizer"] is True
    obj, opt_sd = T.tg_load(path, with_optimizer=True)
    assert obj == {"step": 3}
    assert opt_sd["format"] == "orv_optim_state_dict/1"
    np.testing.assert_array_equal(opt_sd["state"][0]["exp_avg"], sd0["state"][0]["exp_avg"])
    assert opt_sd["state"][0]["step"] == 3

    # load into a fresh optimizer and check state equality
    p1 = T.Parameter(p0.data.copy())
    opt2 = T.AdamW([p1], lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.02)
    opt2.load_state_dict(opt_sd)
    sd2 = opt2.state_dict()
    np.testing.assert_array_equal(sd2["state"][0]["exp_avg_sq"], sd0["state"][0]["exp_avg_sq"])

    # default tg_load (no with_optimizer) still returns only the object
    assert T.tg_load(path) == {"step": 3}
    # an archive without optimizer -> (obj, None)
    p2 = str(tmp_path / "noopt.tg")
    T.tg_save(p2, {"a": 1})
    assert T.tg_load(p2, with_optimizer=True) == ({"a": 1}, None)
