# -*- coding: utf-8 -*-
"""V3 训练 LR 计划对齐 PyTorch `optim_v3.cosine_schedule`。

PyTorch 参考（`D:\\TGAI-V3-1.5B\\03_src\\optim_v3.py`）：
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return base_lr * min_lr_ratio
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cos = 0.5 * (1.0 + math.cos(math.pi * prog))
    return base_lr * (min_lr_ratio + (1 - min_lr_ratio) * cos)

注意：`step` 是 0-based 优化器步号（PyT 日志的 step 1 对应 step=0，lr=base/warmup）。
"""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

import tgai_go.train as T  # noqa: E402
from tgai_go.train import v3_pretrain as VP  # noqa: E402


def _pyt_cosine_schedule(step, total_steps, warmup_steps, base_lr, min_lr_ratio=0.1):
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return base_lr * min_lr_ratio
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cos = 0.5 * (1.0 + math.cos(math.pi * prog))
    return base_lr * (min_lr_ratio + (1 - min_lr_ratio) * cos)


class _FakeOpt:
    def __init__(self, lr):
        self.lr = lr


def _check_seq(total, warmup, base, ratio, steps):
    opt = _FakeOpt(base)
    s = T.optim.lr_scheduler.CosineDecayLR(
        opt, total_steps=total, warmup_steps=warmup, min_lr_ratio=ratio)
    got = []
    for _ in range(steps):
        got.append(s.step())
    want = [_pyt_cosine_schedule(n, total, warmup, base, ratio) for n in range(steps)]
    # 同一 Python float 表达式 → 逐位相同（不是近似）
    assert got == want, [(i, a, b) for i, (a, b) in enumerate(zip(got, want)) if a != b][:8]
    return got


@pytest.mark.parametrize("total,warmup,base,ratio,steps", [
    (27669, 2000, 5.2e-4, 0.02, 3000),     # V3 1.5B 生产配方前 3000 步（覆盖 warmup 与余弦初段）
    (27669, 2000, 5.2e-4, 0.02, 27680),    # 全量 + 越过 total 的钳制段
    (60, 5, 3e-4, 0.1, 70),
    (10, 0, 1e-3, 0.1, 15),                # 无 warmup：第 0 步 = base
    (5, 20, 1e-3, 0.1, 25),                # warmup > total：全程线性 warmup，不进入余弦
    (1, 0, 2e-3, 0.1, 3),
])
def test_cosine_decay_lr_matches_pytorch_cosine_schedule(total, warmup, base, ratio, steps):
    _check_seq(total, warmup, base, ratio, steps)


def test_v3_production_lr_first_steps_match_pytorch_log():
    """生产日志：step1 lr=2.60e-07（base 5.2e-4 / warmup 2000）；step2=5.20e-07。"""
    opt = _FakeOpt(5.2e-4)
    s = T.optim.lr_scheduler.CosineDecayLR(opt, total_steps=27669,
                                           warmup_steps=2000, min_lr_ratio=0.02)
    lrs = [s.step() for _ in range(3)]
    assert [n for n in lrs[:2]] == [pytest.approx(2.6e-7, abs=1e-15),
                                    pytest.approx(5.2e-7, abs=1e-15)]
    # 与 PyT 日志 step1..3 的显示值一致（日志打印 %.3e）
    assert ["%.3e" % x for x in lrs] == ["2.600e-07", "5.200e-07", "7.800e-07"]


def test_sched_cfg_then_scheduler_matches_pytorch():
    class A:
        lr = 5.2e-4
        min_lr_ratio = 0.02
        warmup_steps = 2000
        warmup_ratio = 0.0
    sc = VP._sched_cfg(A(), 27669)
    assert sc["total_steps"] == 27669
    assert sc["warmup_steps"] == 2000
    assert sc["min_lr_ratio"] == 0.02
    opt = _FakeOpt(sc["base_lr"])
    s = T.optim.lr_scheduler.CosineDecayLR(
        opt, total_steps=sc["total_steps"], warmup_steps=sc["warmup_steps"],
        min_lr_ratio=sc["min_lr_ratio"])
    for n in (0, 1, 1999, 2000, 2001, 13834, 27668, 27669, 30000):
        want = _pyt_cosine_schedule(n, 27669, 2000, 5.2e-4, 0.02)
        assert s.lr_at(n) == want


def test_cosine_decay_lr_errors_and_smoke():
    opt = _FakeOpt(1e-3)
    with pytest.raises(ValueError):
        T.optim.lr_scheduler.CosineDecayLR(opt, total_steps=0)
    with pytest.raises(ValueError):
        T.optim.lr_scheduler.CosineDecayLR(opt, total_steps=10, min_lr_ratio=-0.1)
    # 与旧 CosineLR 的关键差别：旧类第 0 步=0；新类第 0 步=base/warmup
    old = T.optim.lr_scheduler.CosineLR(_FakeOpt(1e-3), T_max=10, warmup_steps=4)
    assert old.lr_at(0) == 0.0
    new = T.optim.lr_scheduler.CosineDecayLR(
        _FakeOpt(1e-3), total_steps=10, warmup_steps=4, min_lr_ratio=0.1)
    assert new.lr_at(0) == pytest.approx(2.5e-4, rel=0, abs=1e-15)


def test_cosine_decay_lr_state_roundtrip_matches():
    opt = _FakeOpt(5.2e-4)
    s0 = T.optim.lr_scheduler.CosineDecayLR(
        opt, total_steps=50, warmup_steps=7, min_lr_ratio=0.02)
    seq = [s0.step() for _ in range(50)]
    s1 = T.optim.lr_scheduler.CosineDecayLR(
        _FakeOpt(5.2e-4), total_steps=50, warmup_steps=7, min_lr_ratio=0.02)
    for _ in range(40):
        s1.step()
    s2 = T.optim.lr_scheduler.CosineDecayLR(
        _FakeOpt(5.2e-4), total_steps=50, warmup_steps=7, min_lr_ratio=0.02)
    s2.load_state_dict(s1.state_dict())
    tail = [s2.step() for _ in range(10)]
    assert tail == seq[40:], "调度器状态恢复后 lr 序列必须逐位一致"
