# -*- coding: utf-8 -*-
"""moe_balance 通用工具单测（CPU）：偏置更新 / aux 公式 / 系数解析。"""
import numpy as np
import pytest

from tgai_go.train import moe_balance as MB


def test_resolve_coef_precedence_and_validation(monkeypatch):
    monkeypatch.setenv("ORV_TEST_COEF", "0.5")
    assert MB.resolve_coef({}, "moe_router_z_loss", "ORV_TEST_COEF", 0.0) == 0.5
    # 配置优先于环境变量
    assert MB.resolve_coef({"moe_router_z_loss": 0.0001}, "moe_router_z_loss",
                           "ORV_TEST_COEF") == 0.0001
    monkeypatch.delenv("ORV_TEST_COEF")
    assert MB.resolve_coef({}, "moe_router_z_loss", "ORV_TEST_COEF", 0.0) == 0.0
    assert MB.resolve_coef({"k": None}, "k", None, 0.0) == 0.0

    class C:
        k = 0.25

    assert MB.resolve_coef(C(), "k") == 0.25
    for bad in (-1.0, "abc", float("nan"), float("inf")):
        with pytest.raises(ValueError):
            MB.resolve_coef({"k": bad}, "k")


def test_usage_from_eids():
    eids = np.array([[0, 1], [0, 0], [2, 3], [0, 1]])
    u = MB.usage_from_eids(eids, n_tokens=4, n_experts=4)
    # 8 个槽：专家 0 被选 4 次 → 4/4=1.0；专家 1 两次 → 0.5；专家 2/3 各 1 次 → 0.25
    assert np.allclose(u, [1.0, 0.5, 0.25, 0.25], atol=1e-7)


def test_sign_bias_update_direction_equal_and_clamp():
    top_k, E, gamma = 2, 4, 0.1
    b0 = np.zeros(E, np.float32)
    # usage 和 = k = 2；target = 0.5。专家 0 正好负载 → sign(0)=0 不动；
    # 专家 1/2 欠载 → +gamma；专家 3 过载 → -gamma
    usage = np.array([0.5, 0.1, 0.1, 1.3], np.float32)
    b1 = MB.sign_bias_update(b0, usage, top_k, E, gamma=gamma, clamp=1.0)
    assert np.allclose(b1, [0.0, 0.1, 0.1, -0.1], atol=1e-7)
    # 方向：专家 0 正好负载不动；1/2 欠载 +gamma；3 过载 -gamma
    b2 = MB.sign_bias_update(np.array([0.95, -0.95, 0.0, 0.0], np.float32),
                             usage, top_k, E, gamma=0.5, clamp=1.0)
    assert np.allclose(b2, [0.95, -0.45, 0.5, -0.5], atol=1e-6)
    # clamp ±1：gamma 够大时被截到边界
    b3 = MB.sign_bias_update(np.array([0.95, -0.95, 0.0, 0.0], np.float32),
                             usage, top_k, E, gamma=2.0, clamp=1.0)
    assert b3[0] == 0.95 and b3[1] == 1.0 and b3[2] == 1.0 and b3[3] == -1.0
    # b1 是 copy，不应修改原数组
    assert np.abs(b0).max() == 0.0
    # 长度不一致必须报错
    with pytest.raises(ValueError):
        MB.sign_bias_update(b0, np.zeros(3, np.float32), top_k, E)


def test_quantile_bias_update_matches_reference():
    rng = np.random.default_rng(0)
    N, E, k = 50, 4, 2
    scores = rng.random((N, E)).astype(np.float32)
    bias = np.array([0.02, -0.03, 0.01, -0.01], np.float32)
    got = MB.quantile_bias_update(scores, bias, k, E)
    # 手写参考（与 PyT update_bias quantile 分支同式）
    sel = scores + bias.reshape(1, E)
    kk = min(k + 1, E)
    alpha = -np.partition(-sel, kk - 1, axis=1)[:, kk - 1]
    r = alpha[:, None] - scores
    b_hat = -np.quantile(r, 1.0 - k / E, axis=0)
    ref = (b_hat - b_hat.mean()).astype(np.float32)
    assert np.allclose(got, ref, atol=1e-7)
    assert abs(float(got.mean())) < 1e-6


def test_update_bias_dispatch():
    # sign：读 usage，不读 scores
    st = {"bias": {}, "usage": {0: np.array([0.5, 0.1, 0.1, 1.3], np.float32)},
          "scores": {0: np.zeros((2, 4), np.float32)}}
    n = MB.update_bias(st, "sign", top_k=2, n_experts=4, bias_lr=0.1)
    assert n == 1 and np.allclose(st["bias"][0], [0, 0.1, 0.1, -0.1], atol=1e-7)
    # quantile：读 scores
    st2 = {"bias": {}, "scores": {0: np.full((8, 4), 0.25, np.float32)}}
    n = MB.update_bias(st2, "quantile", top_k=2, n_experts=4)
    assert n == 1 and st2["bias"][0].shape == (4,)
    # 空 state / 未知 balance
    assert MB.update_bias({}, "sign") == 0
    with pytest.raises(ValueError):
        MB.update_bias(st, "bogus", top_k=2, n_experts=4)


def test_aux_terms_matches_numpy():
    import tgai_go.train as T
    T.set_default_device("cpu")
    rng = np.random.default_rng(1)
    N, E, k = 6, 4, 2
    lg = rng.normal(0, 1, (N, E)).astype(np.float32)
    aff = np.exp(lg - lg.max(-1, keepdims=True))
    aff = (aff / aff.sum(-1, keepdims=True)).astype(np.float32)
    eids = rng.integers(0, E, (N, k))
    zc, ac = 1e-4, 2e-4
    terms = MB.aux_terms(T.tensor(lg), T.tensor(aff), eids, E, k, N,
                         z_coef=zc, aux_coef=ac)
    assert len(terms) == 2
    z_got = float(np.asarray(terms[0].to_numpy()).reshape(-1)[0])
    lse = np.log(np.exp(lg).sum(-1))
    z_ref = float(np.mean(lse ** 2) * zc)
    assert abs(z_got - z_ref) <= 1e-8 * max(1.0, abs(z_ref))
    a_got = float(np.asarray(terms[1].to_numpy()).reshape(-1)[0])
    cnt = np.bincount(eids.reshape(-1), minlength=E)
    f = (E / (k * N)) * cnt
    P = aff.mean(0)
    a_ref = float((f * P).sum() * ac)
    assert abs(a_got - a_ref) <= 1e-8 * max(1.0, abs(a_ref))
    # 系数为 0 时不计算
    assert MB.aux_terms(None, T.tensor(aff), eids, E, k, N) == []
    with pytest.raises(ValueError):
        MB.aux_terms(None, T.tensor(aff), eids, E, k, N, z_coef=1e-4)


def test_v3_pretrain_aux_coefs_precedence(monkeypatch):
    from tgai_go.train import v3_pretrain as VP
    monkeypatch.delenv("ORV_Z_LOSS", raising=False)
    monkeypatch.delenv("ORV_AUX_BAL", raising=False)
    assert VP._aux_coefs({}) == (0.0, 0.0)
    assert VP._aux_coefs({"moe_router_z_loss": 1e-4,
                          "moe_aux_alpha": 2e-4}) == (1e-4, 2e-4)
    monkeypatch.setenv("ORV_Z_LOSS", "3e-4")
    monkeypatch.setenv("ORV_AUX_BAL", "4e-4")
    assert VP._aux_coefs({}) == (3e-4, 4e-4)
    # cfg 覆盖环境变量
    assert VP._aux_coefs({"moe_router_z_loss": 5e-5})[0] == 5e-5
    with pytest.raises(ValueError):
        VP._aux_coefs({"moe_aux_alpha": -1.0})
