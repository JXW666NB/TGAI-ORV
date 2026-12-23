# -*- coding: utf-8 -*-
"""R118: GradScaler torch.amp.GradScaler-compatible API (scaler.scale(loss), is_enabled, getters,
update(new_scale=), enabled=False passthrough, unscale_(opt), state_dict parity with torch keys)."""
import numpy as np
import pytest

import tgai_go.train as T


class _P(object):
    def __init__(self, g):
        self.grad = np.asarray(g, np.float32)
        self.requires_grad = True


class _Opt(object):
    def __init__(self, params, lr=0.1):
        self.params = list(params)
        self.param_groups = [{"params": self.params, "lr": lr}]
        self.done = 0

    def step(self):
        self.done += 1

    def zero_grad(self):
        for p in self.params:
            p.grad = None


def _loss(v=2.0):
    return T.tensor(np.array(v, np.float32), requires_grad=True)


def test_scale_is_callable_float_and_scale_loss_alias():
    s = T.GradScaler(init_scale=1024.0)
    assert isinstance(s.scale, float) and s.scale == 1024.0
    assert callable(s.scale)
    assert float(s.scale(_loss(2.0)).to_numpy()) == 2048.0
    assert float(s.scale_loss(_loss(2.0)).to_numpy()) == 2048.0
    assert float(s.scale(_loss(0.5)).to_numpy()) == 512.0
    # torch accepts list/tuple of outputs
    ys = s.scale([_loss(1.0), _loss(2.0)])
    assert [float(y.to_numpy()) for y in ys] == [1024.0, 2048.0]
    # still usable as a float in arithmetic and mutation
    assert s.scale * 2.0 == 2048.0
    s.scale *= 0.5
    assert s.get_scale() == 512.0


def test_is_enabled_getters_setters():
    s = T.GradScaler(init_scale=8.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=4)
    assert s.is_enabled() is True
    assert s.get_scale() == 8.0
    assert s.get_growth_factor() == 2.0 and s.get_backoff_factor() == 0.5 and s.get_growth_interval() == 4
    s.set_growth_factor(3.0); s.set_backoff_factor(0.25); s.set_growth_interval(2)
    assert s.get_growth_factor() == 3.0 and s.get_backoff_factor() == 0.25 and s.get_growth_interval() == 2


def test_enabled_false_passthrough():
    s = T.GradScaler(init_scale=8.0, enabled=False)
    assert s.is_enabled() is False
    l = _loss(3.0)
    assert float(s.scale(l).to_numpy()) == 3.0           # unchanged
    assert s.state_dict() == {}                          # torch: disabled -> {}
    assert s.get_scale() == 1.0                          # torch: disabled get_scale -> 1.0
    p = _P([1.0]); o = _Opt([p])
    s.step(o); assert o.done == 1                        # direct opt.step
    s.update()                                           # no-op
    s.unscale_(o)                                        # no-op
    assert np.allclose(np.asarray(p.grad), [1.0])


def test_torch_style_lifecycle_step_update_no_double_count():
    s = T.GradScaler(init_scale=8.0, growth_factor=2.0, growth_interval=2, backoff_factor=0.5)
    # bad gradient -> skip opt.step, backoff once (not twice even though update() is called)
    p = _P([np.nan, 1.0]); o = _Opt([p])
    assert s.step(o) is False and o.done == 0 and s.skipped == 1
    assert s.get_scale() == 4.0
    s.update()
    assert s.get_scale() == 4.0                     # no double backoff
    # two good steps -> growth after growth_interval=2
    for i in range(2):
        p = _P([2.0 * s.get_scale()]); o = _Opt([p])
        assert s.step(o) is True and o.done == 1 and s.steps == i + 1
        s.update()
    assert s.get_scale() == 8.0 and s.steps == 2


def test_unscale_for_optimizer_then_step():
    s = T.GradScaler(init_scale=8.0)
    p = _P([3.0 * 8.0, 4.0 * 8.0]); o = _Opt([p])
    assert s.unscale_(o) is None                     # torch returns None
    np.testing.assert_allclose(np.asarray(p.grad), [3.0, 4.0], rtol=1e-6)
    assert s.step(o) is True and o.done == 1          # does not unscale twice
    np.testing.assert_allclose(np.asarray(p.grad), [3.0, 4.0], rtol=1e-6)


def test_update_new_scale_and_state_dict_torch_keys():
    s = T.GradScaler(init_scale=8.0)
    s.update(new_scale=128.0)
    assert s.get_scale() == 128.0
    sd = s.state_dict()
    for k in ("scale", "growth_factor", "backoff_factor", "growth_interval", "_growth_tracker"):
        assert k in sd, k
    # torch also exposes a 5-key state dict; ORV adds counters but keys remain compatible
    torch = pytest.importorskip("torch")
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        ts = torch.amp.GradScaler("cpu", init_scale=128.0, enabled=True).state_dict()
        for k in ts:
            assert k in sd, "torch state_dict key %r 缺失" % (k,)
    # invalid new_scale rejected
    with pytest.raises(ValueError):
        s.update(new_scale=0.0)


def test_step_forwards_args_kwargs():
    s = T.GradScaler(init_scale=1.0)
    seen = {}

    class _OptKir(object):
        params = [_P([1.0])]
        param_groups = [{"params": params}]

        def step(self, *a, **kw):
            seen["a"] = a; seen["kw"] = kw
            return 42

    o = _OptKir()
    assert s.step(o, None, 7, lr=0.1) is True
    assert seen["kw"] == {"lr": 0.1} and seen["a"] == (7,)
