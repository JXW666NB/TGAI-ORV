# -*- coding: utf-8 -*-
"""T.amp() 可编程 AMP 的契约（CPU 可跑部分）。

判据：
1. `amp_state()` 在没有 CUDA 时不能炸（要给出 on=False）；
2. `amp()` 的入参校验（dtype 只支持 fp16）；
3. `GradScaler` 的算术：scale_loss / unscale_ / 非有限值跳过 step / 增长；
4. PyT 迁移代码里 `scaler.step(opt); scaler.update()` 的调用形状要能照抄。
"""
import numpy as np
import pytest

import tgai_go.train as T


@pytest.fixture(autouse=True)
def _force_cpu_default_device():
    """别的用例可能把默认设备留在 cuda；这里强制回 cpu 并复原，避免相互污染。"""
    try:
        T.set_default_device("cpu")
    except Exception:
        pass
    yield
    try:
        T.set_default_device("cpu")
    except Exception:
        pass


def test_amp_state_does_not_crash_without_cuda():
    st = T.amp_state()
    assert isinstance(st, dict) and "on" in st


def test_amp_accepts_bf16_and_rejects_garbage():
    """bf16 现在是合法 dtype（V100 上运行期会回退 fp32 并警告，不是报错）。"""
    assert T.amp(dtype="bf16").dtype == "bf16"
    with pytest.raises(NotImplementedError):
        T.amp(dtype="int4")


def test_amp_context_is_a_context_manager():
    a = T.amp()
    assert hasattr(a, "__enter__") and hasattr(a, "__exit__")


# ---------------- GradScaler（纯 numpy 可测） ----------------
class _P(object):
    def __init__(self, g):
        self.grad = np.asarray(g, np.float32)
        self.requires_grad = True


class _Opt(object):
    def __init__(self, params, lr=0.1):
        self.params = params
        self.lr = lr
        self.done = 0

    def step(self):
        self.done += 1
        for p in self.params:
            p.grad = None

    def zero_grad(self):
        for p in self.params:
            p.grad = None


def test_scaler_scale_and_unscale_roundtrip():
    """存的是**已缩放**的梯度（真实流程就是这样），unscale 后应回到原值。"""
    s = T.GradScaler(init_scale=1024.0)
    p = _P(np.array([2.0 * 1024.0, -4.0 * 1024.0]))
    scaled = s.scale_loss(T.tensor(np.array(2.0, np.float32)))
    assert abs(float(scaled.to_numpy() if hasattr(scaled, "to_numpy") else scaled) - 2048.0) < 1e-3
    bad = s.unscale_([p])
    assert bad is False
    assert np.allclose(np.asarray(p.grad, np.float32), [2.0, -4.0], rtol=1e-6), p.grad


def test_scaler_skips_step_on_nonfinite():
    s = T.GradScaler(init_scale=8.0, backoff_factor=0.5)
    p = _P(np.array([np.inf, 1.0]))
    opt = _Opt([p])
    ok = s.step(opt)
    assert ok is False
    assert opt.done == 0, "有非有限梯度时不能调用 opt.step()"
    assert s.scale == 4.0, "跳过后 scale 应减半"
    assert s.skipped == 1


def test_scaler_grows_after_interval():
    s = T.GradScaler(init_scale=1.0, growth_factor=2.0, growth_interval=2)
    for _ in range(2):
        p = _P(np.array([1.0]))
        opt = _Opt([p])
        assert s.step(opt) is True
    assert s.scale == 2.0
    assert s.steps == 2


def test_scaler_pytorch_style_calls_work():
    """PyT 迁移代码的调用形状：scale_loss → backward → step(opt) → update()。"""
    s = T.GradScaler()
    p = _P(np.array([0.5]))
    opt = _Opt([p])
    loss = s.scale_loss(T.tensor(np.array(1.0, np.float32)))
    assert loss is not None
    assert s.step(opt) is True
    assert s.update() > 0


def test_scaler_state_dict_resume_continues_growth_counter():
    s = T.GradScaler(init_scale=1.0, growth_factor=2.0, growth_interval=3,
                     backoff_factor=0.5)
    for _ in range(2):
        assert s.step(_Opt([_P(np.array([1.0]))])) is True
    assert s.get_scale() == 1.0 and s._good == 2 and s.steps == 2
    sd = s.state_dict()
    assert sd["_growth_tracker"] == 2 and sd["steps"] == 2 and sd["skipped"] == 0
    s2 = T.GradScaler()  # different defaults; load_state_dict must replace them
    s2.load_state_dict(sd)
    assert s2.get_scale() == 1.0 and s2._good == 2 and s2.steps == 2
    assert s2.step(_Opt([_P(np.array([1.0]))])) is True
    assert s2.get_scale() == 2.0, "resumed scaler 应在第 3 个 good step 后增长"
    assert s2.steps == 3 and s2._good == 0


def test_scaler_state_dict_skipped_and_json_roundtrip(tmp_path):
    import json
    s = T.GradScaler(init_scale=8.0, backoff_factor=0.5)
    assert s.step(_Opt([_P(np.array([np.inf, 1.0]))])) is False
    assert s.skipped == 1 and s.scale == 4.0
    sd = json.loads(json.dumps(s.state_dict()))  # plain JSON-able
    s2 = T.GradScaler()
    s2.load_state_dict(sd)
    assert s2.scale == 4.0 and s2.skipped == 1 and s2.steps == 0
    # integrates with TGArchive (M1) safe object graph
    p = str(tmp_path / "scaler_state.tg")
    T.tg_save(p, sd, metadata={"kind": "grad_scaler_state"})
    sd2 = T.tg_load(p)
    s3 = T.GradScaler().load_state_dict(sd2)
    assert s3.scale == 4.0 and s3.skipped == 1
    assert T.tg_inspect(p)["mode"] == "safe"


def test_scaler_load_state_dict_validates():
    s = T.GradScaler()
    good = s.state_dict()
    import copy
    for bad, exc in [
        (dict(good, scale=0.0), ValueError),
        (dict(good, growth_factor=1.0), ValueError),
        (dict(good, backoff_factor=0.0), ValueError),
        (dict(good, growth_interval=0), ValueError),
        (dict(good, _growth_tracker=-1), ValueError),
        ({k: v for k, v in good.items() if k != "scale"}, KeyError),
        ("not a dict", TypeError),
    ]:
        with pytest.raises(exc):
            T.GradScaler().load_state_dict(copy.deepcopy(bad))
    # failed loads must not mutate the target
    assert T.GradScaler().scale == 2.0 ** 16


def test_scaler_nan_neginf_and_overflow_all_skip():
    for bad_val in (np.nan, -np.inf, np.inf):
        s = T.GradScaler(init_scale=16.0, backoff_factor=0.5)
        p = _P(np.array([bad_val, 1.0], np.float32))
        opt = _Opt([p])
        assert s.step(opt) is False
        assert opt.done == 0 and s.skipped == 1
        assert s.scale == 8.0 and s._good == 0
        # 跳过后梯度被清零，下一步正常梯度可以继续
        assert p.grad is None


def test_scaler_repeated_skips_back_off_and_recover():
    s = T.GradScaler(init_scale=8.0, backoff_factor=0.5, growth_factor=2.0, growth_interval=2)
    for k in range(3):
        opt = _Opt([_P(np.array([np.inf, 1.0], np.float32))])
        assert s.step(opt) is False
        assert s.scale == 8.0 * (0.5 ** (k + 1))
    assert s.skipped == 3 and s.steps == 0
    for _ in range(2):
        opt = _Opt([_P(np.array([2.0], np.float32))])
        assert s.step(opt) is True
    assert s.scale == 8.0 * (0.5 ** 3) * 2.0 and s.steps == 2 and s._good == 0


def test_clip_grad_norm_amp_unscales_and_clips():
    s = T.GradScaler(init_scale=8.0)
    p = _P(np.array([3.0 * 8.0, 4.0 * 8.0], np.float32))
    ok, norm = T.clip_grad_norm_amp([p], 2.0, s)
    assert ok is True
    assert abs(norm - 5.0) < 1e-5, norm          # unscaled grads norm = sqrt(3^2+4^2)
    g = np.asarray(p.grad, np.float32)
    assert abs(float(np.linalg.norm(g)) - 2.0) < 1e-5
    np.testing.assert_allclose(g, np.array([3.0, 4.0], np.float32) * (2.0 / 5.0), rtol=1e-5)
    # no clip when norm <= max_norm
    p2 = _P(np.array([3.0 * 8.0, 4.0 * 8.0], np.float32))
    ok2, norm2 = T.clip_grad_norm_amp([p2], 10.0, T.GradScaler(init_scale=8.0))
    assert ok2 is True and abs(norm2 - 5.0) < 1e-5
    np.testing.assert_allclose(np.asarray(p2.grad), [3.0, 4.0], rtol=1e-5)


def test_clip_grad_norm_amp_nonfinite_skips_clip_and_backs_off():
    s = T.GradScaler(init_scale=16.0, backoff_factor=0.5)
    p = _P(np.array([np.nan, 2.0], np.float32))
    ok, norm = T.clip_grad_norm_amp([p], 1.0, s)
    assert ok is False and np.isnan(norm)
    assert s.scale == 8.0 and s.skipped == 1 and s._good == 0
