# -*- coding: utf-8 -*-
"""R139: V100 end-to-end AMP — autocast fp16 GEMM + GradScaler + AdamW, overflow skip, state_dict.

Shapes chosen so ORV's CUDA autocast 2D non-transposed GEMM threshold (M*K*N >= 2^28) is met:
B=1024, D=512, H=512, V=512  ->  1024*512*512 = 2^28.
Skip when no CUDA device.
"""
import os
import tempfile

import numpy as np
import pytest

import tgai_go.train as T

B, D, H, V = 1024, 512, 512, 512
_rng = np.random.default_rng(1)
X = _rng.normal(0, 0.2, (B, D)).astype(np.float32)
W1_INIT = _rng.normal(0, 0.02, (D, H)).astype(np.float32)
W2_INIT = _rng.normal(0, 0.02, (H, V)).astype(np.float32)
Y = _rng.integers(0, V, size=B).astype(np.int64)


def _has_cuda():
    try:
        rt = T._cuda()
        return bool(rt is not None and rt.free_device_bytes() is not None)
    except Exception:
        return False


CUDA = pytest.mark.skipif(not _has_cuda(), reason="没有可用 CUDA 设备")


def _params():
    return (T.tensor(W1_INIT.copy(), requires_grad=True).cuda(),
            T.tensor(W2_INIT.copy(), requires_grad=True).cuda())


def _forward(x, w1, w2):
    h = (x @ w1).relu()
    return h @ w2


@CUDA
def test_cuda_autocast_fp16_gemm_engages():
    """autocast_policy(dtype="fp16")：非转置 2D 大 matmul（M*K*N>=2^28）数值上确实走 fp16；
    lazy_T 路径 `x @ W.T`（K,N>=512）走 fp16 并打 _FP16_HITS 计数器（非转置路径不打计数器）。"""
    x = T.tensor(X.copy()).cuda()
    w1, w2 = _params()
    with T.autocast_policy(enabled=False):
        l32 = _forward(x, w1, w2)
    with T.autocast_policy(dtype="fp16"):
        l16 = _forward(x, w1, w2)

    a32 = np.asarray(l32.to_numpy(), np.float32)
    a16 = np.asarray(l16.to_numpy(), np.float32)
    diff = np.abs(a16 - a32)
    rel = float(diff.max() / (np.abs(a32).max() + 1e-9))
    assert diff.max() > 0, "fp16 GEMM 与 fp32 完全相同（autocast 未改变计算）"
    assert rel < 5e-3, "autocast 与 fp32 偏差过大 rel=%.3g" % rel

    # lazy_T (transposed) path: x @ W.T where W is [H, D] -> K=D=512 >=512, N=H=512 >=512 -> fp16 + hits counter
    w1t = T.tensor(np.ascontiguousarray(W1_INIT.T).copy(), requires_grad=True).cuda()   # [H, D]
    T._FP16_HITS[0] = 0
    with T.autocast_policy(dtype="fp16"):
        hh = x @ w1t.T
    assert T._FP16_HITS[0] > 0, "lazy_T 路径 autocast 没触发 fp16 GEMM"
    with T.autocast_policy(enabled=False):
        hh32 = x @ w1t.T
    d2 = float(np.abs(np.asarray(hh.to_numpy()) - np.asarray(hh32.to_numpy())).max())
    assert d2 > 0


@CUDA
def test_cuda_gradscaler_autocast_steps_and_loss_decreases():
    torch = pytest.importorskip("torch")
    x = T.tensor(X.copy()).cuda()
    w1, w2 = _params()
    opt = T.AdamW([w1, w2], lr=1e-3)
    sc = T.GradScaler()
    losses = []
    for i in range(3):
        opt.zero_grad()
        with T.autocast_policy(dtype="fp16"):
            logits = _forward(x, w1, w2)
        loss = T.nn.functional.cross_entropy(logits, T.tensor(Y.copy(), dtype="int64"))
        sc.scale(loss).backward()
        ok = sc.step(opt)
        sc.update()
        assert ok is True
        losses.append(float(loss.to_numpy()))
    assert sc.steps == 3 and sc.skipped == 0
    assert sc.get_scale() == 65536.0
    assert losses[2] < losses[0], "3 步后 loss 未下降: %r" % (losses,)
    # 数值稳定性：一切参数有限
    for w in (w1, w2):
        assert np.all(np.isfinite(np.asarray(w.to_numpy(), np.float32)))


@CUDA
def test_cuda_gradscaler_overflow_skips_step_and_backs_off():
    x = T.tensor(X.copy()).cuda()
    w1, w2 = _params()
    w1_before = np.asarray(w1.to_numpy(), np.float32).copy()
    w2_before = np.asarray(w2.to_numpy(), np.float32).copy()
    opt = T.AdamW([w1, w2], lr=1e-3)
    sc = T.GradScaler()

    opt.zero_grad()
    with T.autocast_policy(dtype="fp16"):
        logits = _forward(x, w1, w2)
    loss = T.nn.functional.cross_entropy(logits, T.tensor(Y.copy(), dtype="int64"))
    sc.scale(loss).backward()
    # 注入 inf 梯度 → 模拟 overflow
    w1.grad = T.tensor(np.full(tuple(w1.shape), np.inf, np.float32)).cuda()
    ok = sc.step(opt)
    assert ok is False
    assert sc.skipped == 1 and sc.steps == 0
    assert sc.get_scale() == 32768.0            # 65536 * 0.5
    np.testing.assert_array_equal(np.asarray(w1.to_numpy()), w1_before)   # 权重没被改
    np.testing.assert_array_equal(np.asarray(w2.to_numpy()), w2_before)
    sc.update()
    assert sc.get_scale() == 32768.0           # update 不重复 backoff

    # 之后正常的 step 仍然 work，scale 保持 32768（growth_interval 默认 2000 → 不增长）
    opt.zero_grad()
    with T.autocast_policy(dtype="fp16"):
        logits = _forward(x, w1, w2)
    loss = T.nn.functional.cross_entropy(logits, T.tensor(Y.copy(), dtype="int64"))
    sc.scale(loss).backward()
    assert sc.step(opt) is True
    sc.update()
    assert sc.steps == 1 and sc.get_scale() == 32768.0


@CUDA
def test_cuda_gradscaler_state_dict_tg_roundtrip():
    x = T.tensor(X.copy()).cuda()
    w1, w2 = _params()
    opt = T.AdamW([w1, w2], lr=1e-3)
    sc = T.GradScaler(growth_interval=2)
    for i in range(2):
        opt.zero_grad()
        with T.autocast_policy(dtype="fp16"):
            logits = _forward(x, w1, w2)
        loss = T.nn.functional.cross_entropy(logits, T.tensor(Y.copy(), dtype="int64"))
        sc.scale(loss).backward()
        sc.step(opt)
        sc.update()
    # 2 步成功，growth_interval=2 → scale 翻倍到 131072
    assert sc.get_scale() == 131072.0 and sc.steps == 2

    sd = sc.state_dict()
    d = tempfile.mkdtemp(prefix="tg_amp_")
    path = os.path.join(d, "scaler.tg")
    T.tg_save(path, sd)
    assert T.tg_inspect(path)["mode"] == "safe"
    sd2 = T.tg_load(path)
    sc2 = T.GradScaler(growth_interval=5)
    sc2.load_state_dict(sd2)
    assert sc2.get_scale() == sc.get_scale()
    assert sc2.steps == 2 and sc2.skipped == 0
    assert sc2.growth_interval == 2
