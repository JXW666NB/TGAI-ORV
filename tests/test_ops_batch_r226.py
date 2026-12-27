# -*- coding: utf-8 -*-
"""R226: 一批常用 PyTorch 对齐算子 (hardsigmoid/hardswish/softsign/reciprocal/threshold/glu/
lerp/hypot/pixel_shuffle/pixel_unshuffle/channel_shuffle/reflection_pad*/replication_pad*/
adaptive_avg_pool2d) — forward + gradient parity vs torch 2.13 CPU."""
import numpy as np
import pytest

import tgai_go.train as T

torch = pytest.importorskip("torch")
import torch.nn.functional as TF  # noqa: E402


def _rel(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return float(np.abs(a - b).max()) / max(1e-9, float(np.abs(b).max()))


def _chk(fn_orv, fn_torch, arrays, tol=2e-6, param=False):
    """Compare fwd+grad; arrays = list of np arrays (all get requires_grad)."""
    ts = [T.tensor(a.copy(), requires_grad=True) for a in arrays]
    o = fn_orv(*ts)
    (o * o).sum().backward()
    rs = [torch.from_numpy(a.copy()).requires_grad_(True) for a in arrays]
    r = fn_torch(*rs)
    (r * r).sum().backward()
    assert tuple(o.shape) == tuple(r.shape), (tuple(o.shape), tuple(r.shape))
    assert _rel(o.to_numpy(), r.detach().numpy()) < tol
    for i, (t, rr) in enumerate(zip(ts, rs)):
        if t.requires_grad and t.grad is not None and rr.grad is not None:
            assert _rel(t.grad, rr.grad.numpy()) < tol, "grad%d" % i


def test_unary_activations():
    # 内部点（严格 -3<x<3 与 |x|>3）与 torch 对拍；边界 x=±3 单独断言：
    # 本仓库以 torch 2.13 为基准（hardsigmoid' 在 ±3 为 0；hardswish = x*hardsigmoid → -3:0, +3:1）。
    # 注意 V100 上的 torch 2.6 对 hardswish 边界给 -0.5/1.5（版本差异），所以 ±3 不放进通用对拍。
    x = np.array([-8., -6., -2.5, -0.5, 0., 0.5, 2.5, 6., 8.], np.float32)
    _chk(lambda a: T.hardsigmoid(a), TF.hardsigmoid, [x])
    _chk(lambda a: T.hardswish(a), TF.hardswish, [x])
    _chk(lambda a: T.softsign(a), TF.softsign, [x])
    _chk(lambda a: T.reciprocal(a), torch.reciprocal, [np.array([1., 2., -4., 0.5], np.float32)])

    xb = T.tensor(np.array([-3., 3.], np.float32), requires_grad=True)
    T.hardsigmoid(xb).sum().backward()
    np.testing.assert_array_equal(np.asarray(xb.grad, np.float32), np.array([0., 0.], np.float32))
    xb2 = T.tensor(np.array([-3., 3.], np.float32), requires_grad=True)
    T.hardswish(xb2).sum().backward()
    np.testing.assert_array_equal(np.asarray(xb2.grad, np.float32), np.array([0., 1.], np.float32))


def test_threshold():
    x = np.array([-2., -0.5, 0., 0.5, 1., 2., 3.], np.float32)
    _chk(lambda a: T.threshold(a, 0.5, -1.0), lambda a: TF.threshold(a, 0.5, -1.0), [x])
    _chk(lambda a: T.threshold(a, 0.0, 7.0), lambda a: TF.threshold(a, 0.0, 7.0), [x])


def test_glu():
    rng = np.random.default_rng(0)
    for shape, dim in [((2, 6), -1), ((2, 4, 8), 1), ((4, 8, 2), 0)]:
        x = rng.normal(size=shape).astype(np.float32)
        _chk(lambda a, d=dim: T.glu(a, dim=d), lambda a, d=dim: TF.glu(a, dim=d), [x])
    bad = T.tensor(np.zeros((2, 5), np.float32))
    try:
        T.glu(bad)
        raise AssertionError("expected ValueError for odd dim")
    except ValueError:
        pass


def test_lerp_and_hypot():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(3, 4)).astype(np.float32)
    b = rng.normal(size=(3, 4)).astype(np.float32)
    _chk(lambda x, y: T.lerp(x, y, 0.3), lambda x, y: torch.lerp(x, y, 0.3), [a, b])
    w = rng.uniform(0, 1, size=(3, 4)).astype(np.float32)
    _chk(lambda x, y, z: T.lerp(x, y, z), lambda x, y, z: torch.lerp(x, y, z), [a, b, w])
    _chk(lambda x, y: T.hypot(x, y), torch.hypot, [a, b])


def test_pixel_shuffle_unshuffle_channel_shuffle():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(2, 12, 3, 5)).astype(np.float32)   # r=2 -> C*r^2=12
    _chk(lambda a: T.pixel_shuffle(a, 2), lambda a: TF.pixel_shuffle(a, 2), [x])
    y = rng.normal(size=(2, 3, 6, 10)).astype(np.float32)
    _chk(lambda a: T.pixel_unshuffle(a, 2), lambda a: TF.pixel_unshuffle(a, 2), [y])
    # roundtrip
    back = T.pixel_unshuffle(T.pixel_shuffle(T.tensor(x), 2), 2)
    np.testing.assert_array_equal(back.to_numpy(), x)
    z = rng.normal(size=(2, 8, 3, 3)).astype(np.float32)
    _chk(lambda a: T.channel_shuffle(a, 4), lambda a: TF.channel_shuffle(a, 4), [z])


def test_reflection_and_replication_pad():
    rng = np.random.default_rng(3)
    x1 = rng.normal(size=(2, 3, 6)).astype(np.float32)
    _chk(lambda a: T.reflection_pad1d(a, (2, 1)),
         lambda a: TF.pad(a, (2, 1), mode="reflect"), [x1])
    _chk(lambda a: T.replication_pad1d(a, (2, 1)),
         lambda a: TF.pad(a, (2, 1), mode="replicate"), [x1])
    x2 = rng.normal(size=(2, 3, 4, 5)).astype(np.float32)
    _chk(lambda a: T.reflection_pad2d(a, (1, 2, 2, 1)),
         lambda a: TF.pad(a, (1, 2, 2, 1), mode="reflect"), [x2])
    _chk(lambda a: T.replication_pad2d(a, (1, 2, 2, 1)),
         lambda a: TF.pad(a, (1, 2, 2, 1), mode="replicate"), [x2])


def test_adaptive_avg_pool2d():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(2, 3, 7, 5)).astype(np.float32)
    for osz in [(2, 3), (1, 1), (4, 4), (7, 5), (None, 3), 2]:
        _chk(lambda a, o=osz: T.adaptive_avg_pool2d(a, o),
             lambda a, o=osz: TF.adaptive_avg_pool2d(a, o), [x])

def test_interpolate_area_matches_adaptive_avg_pool():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(2, 3, 7, 5)).astype(np.float32)
    for osz in [(3, 3), (2, 4), (7, 5)]:
        _chk(lambda a, o=osz: T.functional.interpolate(a, size=o, mode="area"),
             lambda a, o=osz: TF.interpolate(a, size=o, mode="area"), [x])
    _chk(lambda a: T.functional.interpolate(a, scale_factor=0.5, mode="area"),
         lambda a: TF.interpolate(a, scale_factor=0.5, mode="area"), [x])
    try:
        T.functional.interpolate(T.tensor(x), size=(3, 3), mode="area", align_corners=False)
        raise AssertionError("expected ValueError for area + align_corners")
    except ValueError:
        pass
