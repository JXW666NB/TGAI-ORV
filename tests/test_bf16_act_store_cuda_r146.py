# -*- coding: utf-8 -*-
"""R146: validate CUDA bf16 activation storage (`T.bf16_act_store`) on V100.

Before this round the switch existed (R94-era prototype; `_maybe_compact` only on add/mul CUDA outputs)
but had no tests / measurements (R140 noted "激活低精存储尚未实现").
Measured on V100 (N=1<<20, same data on/off):
  mul  (z=x*y, loss=z.sum()):  peak 25.17 MB -> 23.07 MB (-8.3%); loss rel diff 0.5%; grads bit-equal
  chain (z=x*y; u=z+x; v=u*y): peak 41.94 MB -> 35.65 MB (-15.0%); loss rel diff 0.02%; gx equal, gy 0.15%
Skip when no CUDA device.
"""
import numpy as np
import pytest

import tgai_go.train as T


def _has_cuda():
    try:
        rt = T._cuda()
        return bool(rt is not None and rt.free_device_bytes() is not None)
    except Exception:
        return False


CUDA = pytest.mark.skipif(not _has_cuda(), reason="没有可用 CUDA 设备")

N = 1 << 20
XV = np.random.default_rng(0).normal(0, 1, N).astype(np.float32)
YV = np.random.default_rng(1).normal(0, 1, N).astype(np.float32)


def _run(on, body):
    rt = T._cuda()
    T.bf16_act_store(on, 100000)
    try:
        rt.empty_cache()
        rt.reset_peak()
        out = body()
        peak = int(rt.pool_stats()["peak_live_bytes"])
        return out, peak
    finally:
        T.bf16_act_store(False, 262144)


def _body_mul():
    x = T.tensor(XV.copy(), requires_grad=True).cuda()
    y = T.tensor(YV.copy(), requires_grad=True).cuda()
    z = x * y
    stored = z.is_bf16_stored()
    loss = z.sum()
    lv = float(loss.to_numpy())
    loss.backward()
    return lv, stored, float(x.grad.sum().to_numpy()), float(y.grad.sum().to_numpy())


def _body_chain():
    x = T.tensor(XV.copy(), requires_grad=True).cuda()
    y = T.tensor(YV.copy(), requires_grad=True).cuda()
    z = x * y
    u = z + x
    v = u * y
    loss = v.sum()
    lv = float(loss.to_numpy())
    loss.backward()
    return lv, float(x.grad.sum().to_numpy()), float(y.grad.sum().to_numpy())


@CUDA
def test_bf16_act_store_mul_saves_memory_and_is_close():
    off, p_off = _run(False, _body_mul)
    on, p_on = _run(True, _body_mul)
    assert off[1] is False
    assert on[1] is True                      # mul 输出被压成 bf16 存储
    assert p_on < p_off * 0.95                # 实测 V100: 25.17MB -> 23.07MB
    rel = abs(on[0] - off[0]) / abs(off[0])
    assert rel < 0.02, rel                    # bf16 roundtrip noise (实测 0.5%)
    # z=x*y 的梯度不依赖 z 本身 → 应逐位相同
    assert on[2] == off[2] and on[3] == off[3]


@CUDA
def test_bf16_act_store_chain_saves_memory_and_grads_close():
    off, p_off = _run(False, _body_chain)
    on, p_on = _run(True, _body_chain)
    assert p_on < p_off * 0.9                 # 实测 V100: 41.94MB -> 35.65MB (-15%)
    assert abs(on[0] - off[0]) / abs(off[0]) < 0.01
    assert abs(on[1] - off[1]) / abs(off[1]) < 1e-4      # gx 实测逐位相同
    assert abs(on[2] - off[2]) / abs(off[2]) < 0.01      # gy 实测 0.15%


@CUDA
def test_bf16_act_store_min_elems_and_off():
    rt = T._cuda()
    T.bf16_act_store(True, 100000)
    try:
        s = T.tensor(np.ones((100, 100), np.float32)).cuda()
        b = T.tensor(np.ones((500, 500), np.float32)).cuda()
        zs = s * s
        zb = b * b
        assert zs.is_bf16_stored() is False      # 10000 < min_elems 100000
        assert zb.is_bf16_stored() is True
    finally:
        T.bf16_act_store(False, 262144)
    x = T.tensor(np.ones((500, 500), np.float32)).cuda()
    assert (x * x).is_bf16_stored() is False       # off → 不压
