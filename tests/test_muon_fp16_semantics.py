# -*- coding: utf-8 -*-
"""Muon fp16 动量/权重衰减的 CPU 语义测试（对齐 PyTorch optim_v3.Muon.step）。

PyTorch `optim_v3.Muon.step`（state_dtype='fp16'）：
    if wd: p.mul_(1.0 - lr*wd)                    # fp32 乘法，标量 1-lr*wd 按 float32
    buf.mul_(mom).add_(g.to(torch.float16))       # half 域两次舍入
    upd = g.add(buf.to(torch.float32), alpha=mom) # fp32：g + mom*float(buf)
    ...
    p.add_(o, alpha=-lr*scale)
CPU 上 ORV 按同一 half 舍入公式实现（`_step_cpu`）；fp16 NS 迭代只在 CUDA 启用，
CPU 上退回 fp32 NS（同 PyTorch `if X.is_cuda`）。
"""
import numpy as np
import pytest

import tgai_go.train as T


class _FakeOpt:
    def __init__(self, lr):
        self.lr = lr


def _pyt_half_mom_step(buf16, g32, mom):
    """PyTorch half buffer 更新：mul_(mom) 舍入 → add_(g.to(fp16)) 舍入。"""
    t = (buf16.astype(np.float32) * np.float32(mom)).astype(np.float16)
    g16 = g32.astype(np.float16)
    bn = (t.astype(np.float32) + g16.astype(np.float32)).astype(np.float16)
    return bn


def _muon_scale(rows, cols, mode="match_rms_adamw"):
    if mode == "match_rms_adamw":
        return 0.2 * float(np.sqrt(float(max(rows, cols))))
    if mode == "none":
        return 1.0
    return float(np.sqrt(max(1.0, rows / float(cols))))


def test_muon_cpu_fp16_momentum_and_wd_match_pytorch_formula():
    rng = np.random.default_rng(11)
    shape = (8, 12)
    w0 = rng.normal(0, 0.1, shape).astype(np.float32)
    g1 = rng.normal(0, 0.05, shape).astype(np.float32)
    g2 = rng.normal(0, 0.05, shape).astype(np.float32)
    lr, mom, wd = 0.02, 0.95, 0.1
    p = T.nn.Parameter(w0.copy())
    opt = T.optim.Muon([p], lr=lr, momentum=mom, nesterov=True,
                       weight_decay=wd, fp16_mom=True, ns_dtype="fp32",
                       adjust_mode="match_rms_adamw")
    # 记录初始 buffer 类型（fp16）
    assert opt.buf[0].dtype == np.float16
    w = w0.copy()
    buf = np.zeros(shape, np.float16)
    for g in (g1, g2):
        p.grad = g.copy()
        opt.step()
        # 参考 PyTorch 公式
        fac = np.float32(1.0 - lr * wd)
        w = (w * fac).astype(np.float32)
        buf = _pyt_half_mom_step(buf, g, mom)
        bf = buf.astype(np.float32)
        upd = (g + np.float32(mom) * bf).astype(np.float32)
        o = T._newton_schulz5(upd)
        scale = np.float32(lr * _muon_scale(shape[0], shape[1]))
        w = (w - scale * o).astype(np.float32)
    assert np.array_equal(opt.buf[0], buf), "fp16 动量缓冲必须与 PyTorch half 舍入公式逐位一致"
    assert np.array_equal(np.asarray(p.to_numpy(), np.float32), w)


def test_muon_cpu_fp32_momentum_and_wd_match_pytorch_formula():
    rng = np.random.default_rng(12)
    shape = (8, 12)
    w0 = rng.normal(0, 0.1, shape).astype(np.float32)
    g = rng.normal(0, 0.05, shape).astype(np.float32)
    lr, mom, wd = 0.02, 0.95, 0.1
    p = T.nn.Parameter(w0.copy())
    opt = T.optim.Muon([p], lr=lr, momentum=mom, nesterov=True,
                       weight_decay=wd, fp16_mom=False, ns_dtype="fp32",
                       adjust_mode="match_rms_adamw")
    p.grad = g.copy()
    opt.step()
    w = (w0 * np.float32(1.0 - lr * wd)).astype(np.float32)
    buf = (np.float32(mom) * np.zeros(shape, np.float32) + g).astype(np.float32)
    upd = (g + np.float32(mom) * buf).astype(np.float32)
    o = T._newton_schulz5(upd)
    scale = np.float32(lr * _muon_scale(shape[0], shape[1]))
    w = (w - scale * o).astype(np.float32)
    assert np.array_equal(opt.buf[0], buf)
    assert np.array_equal(np.asarray(p.to_numpy(), np.float32), w)


def test_muon_wd_uses_one_minus_lr_wd_not_sub():
    """PyTorch 是 p*(1-lr*wd)；对容易暴露 1 ulp 差的值检查与旧公式不同。"""
    rng = np.random.default_rng(13)
    w0 = rng.normal(0, 1.0, (4, 4)).astype(np.float32)
    lr, wd = 0.042, 0.1
    p = T.nn.Parameter(w0.copy())
    opt = T.optim.Muon([p], lr=lr, momentum=0.95, nesterov=True,
                       weight_decay=wd, fp16_mom=True)
    p.grad = np.zeros((4, 4), np.float32)
    opt.step()
    want = (w0 * np.float32(1.0 - lr * wd)).astype(np.float32)
    got = np.asarray(p.to_numpy(), np.float32)
    assert np.array_equal(got, want)
