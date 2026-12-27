# -*- coding: utf-8 -*-
"""R242: SDPA 掩码语义对齐 PyTorch。

修复两个真实缺口：
  1. 布尔 attn_mask（True=可见/False=屏蔽）此前被直接当 0/1 加到 scores 上，
     与 PyTorch 语义不符（实测 rel≈0.84）；现转成加性 0/-inf。
  2. 4D 输入 [B,H,S,Dh] 搭配 4D 掩码 [B,H,S,S] / [B,1,S,S] 时未展平到
     [B*H,S,S]，与 scores 维度不兼容；现按 PyTorch 广播规则展开。
覆盖：CPU（numpy bool、ORV bool Tensor、4D/2D 掩码、加性浮点掩码、前向+梯度）；
CUDA（numpy bool、T.gt 产生的 CUDA bool Tensor、4D 掩码、前向+梯度）。
"""
import numpy as np
import pytest

import tgai_go.train as T
from tgai_go.train import functional as Fn


def _has_cuda():
    try:
        rt = T._cuda()
        return bool(rt is not None and rt.free_device_bytes() is not None)
    except Exception:                                      # noqa: BLE001
        return False


CUDA = pytest.mark.skipif(not _has_cuda(), reason="没有可用 CUDA 设备")


def _rel(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(1e-9, float(np.abs(b).max())))


def _make_mask(shape, seed=3, keep_p=0.6):
    """随机布尔掩码，并保证最后两维每行至少一个 True（避免全 -inf 行）。"""
    rng = np.random.default_rng(seed)
    m = rng.random(shape) < keep_p
    n = shape[-1]
    idx = np.arange(n)
    m[..., idx, idx] = True
    return m.astype(bool)


def _orv_fwd_bwd(q, k, v, mask, *, causal=False, g=None):
    q_t = T.tensor(q.copy(), requires_grad=True)
    k_t = T.tensor(k.copy(), requires_grad=True)
    v_t = T.tensor(v.copy(), requires_grad=True)
    y = Fn.scaled_dot_product_attention(q_t, k_t, v_t, causal=causal, attn_mask=mask)
    y_np = np.asarray(y.to_numpy(), np.float32)
    (y * T.tensor(g.copy())).sum().backward()
    return y_np, np.asarray(q_t.grad, np.float32), np.asarray(k_t.grad, np.float32), \
        np.asarray(v_t.grad, np.float32)


def _torch_fwd_bwd(q, k, v, mask, *, causal=False, g=None, device="cpu"):
    import torch
    import torch.nn.functional as TF
    q_t = torch.tensor(q.copy(), device=device, requires_grad=True)
    k_t = torch.tensor(k.copy(), device=device, requires_grad=True)
    v_t = torch.tensor(v.copy(), device=device, requires_grad=True)
    if isinstance(mask, np.ndarray):
        if mask.dtype == np.bool_:
            m = torch.tensor(mask.copy(), device=device, dtype=torch.bool)
        else:
            m = torch.tensor(mask.copy(), device=device, dtype=torch.float32)
    else:
        m = mask
    y = TF.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=causal, attn_mask=m)
    y_np = y.detach().cpu().numpy()
    (y * torch.tensor(g.copy(), device=device)).sum().backward()
    return y_np, q_t.grad.detach().cpu().numpy(), k_t.grad.detach().cpu().numpy(), \
        v_t.grad.detach().cpu().numpy()


def _check_case(q, k, v, mask, *, causal=False, seed=11, attn_mask=None):
    rng = np.random.default_rng(seed)
    out_shape = (2, 2, 4, 8) if q.ndim == 4 else (4, 4, 8)
    g = rng.normal(size=out_shape).astype(np.float32)
    m_orv = mask if attn_mask is None else attn_mask
    yo, dqo, dko, dvo = _orv_fwd_bwd(q, k, v, m_orv, causal=causal, g=g)
    yt, dqt, dkt, dvt = _torch_fwd_bwd(q, k, v, mask, causal=causal, g=g)
    assert _rel(yo, yt) < 2e-5, "fwd rel=%.3e" % _rel(yo, yt)
    assert _rel(dqo, dqt) < 5e-4, "dq rel=%.3e" % _rel(dqo, dqt)
    assert _rel(dko, dkt) < 5e-4, "dk rel=%.3e" % _rel(dko, dkt)
    assert _rel(dvo, dvt) < 5e-4, "dv rel=%.3e" % _rel(dvo, dvt)


def _inputs(seed=0):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(2, 2, 4, 8)).astype(np.float32)
    k = rng.normal(size=(2, 2, 4, 8)).astype(np.float32)
    v = rng.normal(size=(2, 2, 4, 8)).astype(np.float32)
    return q, k, v


def test_sdpa_bool_mask_4d_cpu():
    q, k, v = _inputs(1)
    m2 = _make_mask((4, 4), seed=2)
    _check_case(q, k, v, m2)
    m4 = _make_mask((2, 2, 4, 4), seed=3)
    _check_case(q, k, v, m4)
    m_bcast = _make_mask((2, 1, 4, 4), seed=4)
    _check_case(q, k, v, m_bcast)


def test_sdpa_bool_mask_tensor_cpu():
    q, k, v = _inputs(2)
    m2 = _make_mask((4, 4), seed=5)
    m_t = T.tensor(m2, dtype="bool")
    assert str(m_t.dtype) in ("torch.bool", "bool")
    _check_case(q, k, v, m2, attn_mask=m_t)
    # 3D 展平输入 × 2D bool 掩码（历史写法）
    qf = q.reshape(4, 4, 8); kf = k.reshape(4, 4, 8); vf = v.reshape(4, 4, 8)
    _check_case(qf, kf, vf, m2, attn_mask=m_t)


def test_sdpa_additive_mask_still_works():
    q, k, v = _inputs(3)
    m = np.zeros((2, 2, 4, 4), dtype=np.float32)
    m[..., 0, 3] = -np.inf
    m[..., 1, 2] = -np.inf
    _check_case(q, k, v, m)
    # 布尔掩码转加性后与“0/-inf 加性掩码”数值一致
    bm = _make_mask((4, 4), seed=6)
    add = np.where(bm, np.float32(0.0), np.float32(-np.inf)).astype(np.float32)
    g = np.random.default_rng(7).normal(size=(2, 2, 4, 8)).astype(np.float32)
    y_b = _orv_fwd_bwd(q, k, v, bm, g=g)[0]
    y_a = _orv_fwd_bwd(q, k, v, add, g=g)[0]
    assert _rel(y_b, y_a) < 1e-6


@CUDA
def test_sdpa_bool_mask_cuda():
    import torch
    q, k, v = _inputs(4)
    for shape in ((4, 4), (2, 1, 4, 4), (2, 2, 4, 4)):
        m_np = _make_mask(shape, seed=8)
        # numpy bool 直接传入（内部在 CUDA 上构造加性常量）
        qc = T.tensor(q.copy(), device="cuda", requires_grad=True)
        kc = T.tensor(k.copy(), device="cuda", requires_grad=True)
        vc = T.tensor(v.copy(), device="cuda", requires_grad=True)
        yc = Fn.scaled_dot_product_attention(qc, kc, vc, attn_mask=m_np)
        yc_np = np.asarray(yc.to_numpy(), np.float32)
        g = np.random.default_rng(9).normal(size=(2, 2, 4, 8)).astype(np.float32)
        (yc * T.tensor(g, device="cuda")).sum().backward()
        yt, dqt, dkt, dvt = _torch_fwd_bwd(q, k, v, m_np, g=g, device="cuda")
        assert _rel(yc_np, yt) < 2e-5, "shape=%r fwd rel=%.3e" % (shape, _rel(yc_np, yt))
        assert _rel(np.asarray(qc.grad.to_numpy()), dqt) < 5e-4
        assert _rel(np.asarray(kc.grad.to_numpy()), dkt) < 5e-4
        assert _rel(np.asarray(vc.grad.to_numpy()), dvt) < 5e-4


@CUDA
def test_sdpa_cuda_bool_tensor_mask():
    q, k, v = _inputs(5)
    m_np = _make_mask((2, 1, 4, 4), seed=10).astype(np.float32)
    m_cuda = T.gt(T.tensor(m_np, device="cuda"), 0.5)
    assert str(m_cuda.dtype) in ("torch.bool", "bool")
    assert m_cuda.device == "cuda"
    qc = T.tensor(q.copy(), device="cuda", requires_grad=True)
    kc = T.tensor(k.copy(), device="cuda", requires_grad=True)
    vc = T.tensor(v.copy(), device="cuda", requires_grad=True)
    yc = Fn.scaled_dot_product_attention(qc, kc, vc, attn_mask=m_cuda)
    yc_np = np.asarray(yc.to_numpy(), np.float32)
    g = np.random.default_rng(12).normal(size=(2, 2, 4, 8)).astype(np.float32)
    (yc * T.tensor(g, device="cuda")).sum().backward()
    yt, dqt, dkt, dvt = _torch_fwd_bwd(q, k, v, m_np.astype(bool), g=g, device="cuda")
    assert _rel(yc_np, yt) < 2e-5
    assert _rel(np.asarray(qc.grad.to_numpy()), dqt) < 5e-4
    assert _rel(np.asarray(kc.grad.to_numpy()), dkt) < 5e-4
    assert _rel(np.asarray(vc.grad.to_numpy()), dvt) < 5e-4
