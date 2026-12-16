# -*- coding: utf-8 -*-
"""qk_clip 通用工具 + attention_head_max 的 CPU 单测。"""
import numpy as np
import pytest

import tgai_go.train as T
from tgai_go.train import qk_clip as QK
from tgai_go.train import v3_ops as V


@pytest.fixture(autouse=True)
def _cpu():
    T.set_default_device("cpu")
    yield
    T.set_default_device("cpu")


def test_compute_gammas_and_kv_gammas():
    row = np.array([50.0, 100.0, 200.0, 0.0], np.float32)
    g = QK.compute_gammas(row, tau=100.0)
    assert g.dtype == np.float32
    assert np.allclose(g, [1.0, 1.0, 0.5, 1.0], atol=0)
    # GQA：每个 KV 头取其覆盖 Q 头里最小的 γ
    gq = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2], np.float32)
    gk = QK.kv_gammas(gq, 8, 2)
    assert np.allclose(gk, [0.6, 0.2], atol=1e-7)
    assert QK.kv_gammas(gq, 8, 8).shape == (8,)


def test_apply_qk_clip_rows_gqa_and_stats():
    rng = np.random.default_rng(0)
    q0 = rng.normal(0, 1, (32, 10)).astype(np.float32)   # n_q=8, d_k=4
    k0 = rng.normal(0, 1, (8, 6)).astype(np.float32)     # n_kv=2, d_k=4
    q_orig, k_orig = q0.copy(), k0.copy()   # CPU Tensor 可能共享 ndarray 内存，先留原值
    q_t, k_t = T.tensor(q0), T.tensor(k0)
    qk = np.zeros((1, 8), np.float32)
    qk[0] = [50, 100, 200, 0, 150, 80, 120, 300]
    st = QK.apply_qk_clip([{"q": q_t, "k": k_t, "n_q": 8, "n_kv": 2, "d_k": 4}],
                          qk, tau=100.0, alpha=0.5)
    gq = np.minimum(np.float32(1.0), np.float32(100.0) /
                    np.maximum(qk[0], np.float32(1e-6))).astype(np.float32)
    gk = QK.kv_gammas(gq, 8, 2)
    qexp, kexp = q_orig.copy(), k_orig.copy()
    for h in range(8):
        if gq[h] < 1.0:
            s = np.float32(float(gq[h]) ** 0.5)
            qexp[h * 4:(h + 1) * 4] = (q_orig[h * 4:(h + 1) * 4] * s).astype(np.float32)
    for h in range(2):
        if gk[h] < 1.0:
            s = np.float32(float(gk[h]) ** 0.5)
            kexp[h * 4:(h + 1) * 4] = (k_orig[h * 4:(h + 1) * 4] * s).astype(np.float32)
    assert np.array_equal(q_t.to_numpy(), qexp)
    assert np.array_equal(k_t.to_numpy(), kexp)
    assert st["clipped_layers"] == 1
    assert st["clipped_heads"] == int((gq < 1.0).sum())
    assert st["max_seen"] == 300.0
    assert st["per_layer"][0]["q"] == int((gq < 1.0).sum())
    assert st["per_layer"][0]["k"] == int((gk < 1.0).sum())

    # tau<=0 / None：不改变任何权重
    q_old = q_t.to_numpy().copy()
    s0 = QK.apply_qk_clip([{"q": q_t, "k": k_t, "n_q": 8, "n_kv": 2, "d_k": 4}],
                          qk, tau=0.0)
    assert s0["clipped_heads"] == 0
    assert np.array_equal(q_t.to_numpy(), q_old)
    assert np.array_equal(QK.apply_qk_clip([], None, tau=100.0)["gammas"], [])


def test_attention_head_max_matches_numpy_causal_and_mask():
    rng = np.random.default_rng(1)
    q = rng.normal(0, 1, (1, 2, 3, 2)).astype(np.float32)
    k = rng.normal(0, 1, (1, 2, 3, 2)).astype(np.float32)
    sc = np.einsum("bhqd,bhkd->bhqk", q, k)
    # causal 参考：按 PyTorch _sdpa_with_max 的 raw（不乘 scale）scores + 掩码取 max
    ref = np.zeros((2,), np.float32)
    for h in range(2):
        vals = []
        for i in range(3):
            for j in range(i + 1):
                vals.append(sc[0, h, i, j])
        ref[h] = max(vals)
    got = V.attention_head_max(T.tensor(q), T.tensor(k), None, causal=True, chunk=0)
    got_chunk = V.attention_head_max(T.tensor(q), T.tensor(k), None, causal=True, chunk=2)
    assert np.allclose(got, ref, atol=1e-6)
    assert np.allclose(got_chunk, ref, atol=1e-6)
    # 显式 4D 加性掩码（mask 位置 -1e30）
    mask = np.where(np.triu(np.ones((1, 1, 3, 3), bool), 1), np.float32(-1e30),
                    np.float32(0.0))
    got2 = V.attention_head_max(T.tensor(q), T.tensor(k), mask, causal=False, chunk=0)
    assert np.allclose(got2, ref, atol=1e-6)
