# -*- coding: utf-8 -*-
"""Hetero RoPE / partial rotary / SWA / V3 1.5B 预设 的 CPU 单测。"""
import numpy as np
import pytest

import tgai_go.train as T
from tgai_go.train import v3_ops as V
from tgai_go.train import v3_pretrain as VP


@pytest.fixture(autouse=True)
def _cpu():
    T.set_default_device("cpu")
    yield
    T.set_default_device("cpu")


def test_rope_rot_dim_rules():
    assert V.rope_rot_dim(64, 0.25) == 16
    assert V.rope_rot_dim(64, 0.5) == 32
    assert V.rope_rot_dim(64, 1.0) == 64
    # 奇数取偶、至少 2
    assert V.rope_rot_dim(10, 0.5) == 4          # round(5)=5 -> 4
    assert V.rope_rot_dim(6, 0.01) == 2
    assert V.rope_rot_dim(1, 1.0) == 2


def test_v3_rope_partial_matches_numpy():
    rng = np.random.default_rng(0)
    B, H, L, D, rd = 1, 2, 5, 8, 4
    x = rng.normal(0, 1, (B, H, L, D)).astype(np.float32)
    cos, sin = V.rope_cos_sin(L, rd, 10000.0)
    c = cos.reshape(1, 1, L, rd)
    s = sin.reshape(1, 1, L, rd)
    got = V.v3_rope_partial(T.tensor(x), T.tensor(c), T.tensor(s), rd).to_numpy()
    xr, xp = x[..., :rd], x[..., rd:]
    rh = np.empty_like(xr)
    rh[..., ::2] = -xr[..., 1::2]
    rh[..., 1::2] = xr[..., ::2]
    ref = np.concatenate([xr * c + rh * s, xp], axis=-1)
    assert np.allclose(got, ref, atol=1e-6)
    # 直通段逐位等于原值
    assert np.array_equal(got[..., rd:], x[..., rd:])
    # rot_dim == D 时与 v3_rope 等价
    cos2, sin2 = V.rope_cos_sin(L, D, 10000.0)
    c2 = cos2.reshape(1, 1, L, D)
    s2 = sin2.reshape(1, 1, L, D)
    a = V.v3_rope(T.tensor(x), T.tensor(c2), T.tensor(s2)).to_numpy()
    b = V.v3_rope_partial(T.tensor(x), T.tensor(c2), T.tensor(s2), D).to_numpy()
    assert np.array_equal(a, b)


def test_causal_window_mask_and_head_max():
    m = V._causal_mask_np(4, 4, window=2)
    # 允许 j == i 与 j == i-1，其余被掩码
    for i in range(4):
        for j in range(4):
            ok = (j == i) or (j == i - 1)
            assert (m[i, j] == 0.0) == ok
    rng = np.random.default_rng(1)
    q = rng.normal(0, 1, (1, 2, 4, 3)).astype(np.float32)
    k = rng.normal(0, 1, (1, 2, 4, 3)).astype(np.float32)
    sc = np.einsum("bhqd,bhkd->bhqk", q, k)
    ref = np.zeros((2,), np.float32)
    for h in range(2):
        vals = []
        for i in range(4):
            for j in range(max(0, i - 1), i + 1):
                vals.append(sc[0, h, i, j])
        ref[h] = max(vals)
    got = V.attention_head_max(T.tensor(q), T.tensor(k), None, causal=True,
                               window=2, chunk=0)
    got2 = V.attention_head_max(T.tensor(q), T.tensor(k), None, causal=True,
                                window=2, chunk=2)
    assert np.allclose(got, ref, atol=1e-6)
    assert np.allclose(got2, ref, atol=1e-6)


def test_v3_1_5b_preset_wiring():
    ap = VP.build_arg_parser()
    a = ap.parse_args(["--data", "x"])
    VP.apply_preset(a, "save_v3_1_5b")
    cfg = VP._expand_cfg(a)
    assert (cfg["d"], cfg["layers"], cfg["E"], cfg["n_q"], cfg["d_ff"],
            cfg["vocab"]) == (1024, 16, 16, 16, 1664, 96000)
    assert cfg["csa"] == 4
    assert cfg["n_kv_attn"] == 1              # MQA
    assert cfg["csa_compress"] == 4
    assert cfg["csa_latent"] == 256
    assert cfg["csa_local_window"] == 128
    assert cfg["sliding_window"] == 128
    assert cfg["hetero_rope"] is True
    assert cfg["rope_theta"] == 10000.0
    assert cfg["rope_theta_local"] == 10000.0
    assert cfg["rope_theta_global"] == 160000.0
    assert cfg["partial_rotary_local"] == 1.0
    assert cfg["partial_rotary_global"] == 0.25
    assert cfg["rope_partial"] == 1.0
    assert cfg["max_seq"] == 2048
    assert cfg["qk_clip_tau"] == 100.0
    assert cfg["qk_clip_alpha"] == 0.5
    assert cfg["qk_telemetry_every"] == 4
    assert cfg.get("attn_res") is True and cfg["attn_res_block"] == 2
    assert cfg.get("moe_post_norm") is True and cfg.get("qk_norm") is True
    assert cfg.get("tie") is True
    assert cfg["moe_balance"] == "quantile"
    assert cfg["pad_id"] == 256
    assert cfg["moe_router_z_loss"] == 1e-4 and cfg["moe_aux_alpha"] == 1e-4
    assert cfg["moe_bias_lr"] == 1e-3

    # 旧默认路径保持逐字兼容（不引入新键 / n_kv_attn=n_q / θ=500000 / local_window=0）
    a0 = ap.parse_args(["--data", "x", "--csa", "4", "--d", "512", "--n_q", "8",
                        "--layers", "4"])
    c0 = VP._expand_cfg(a0)
    assert c0["n_kv_attn"] == 8
    assert c0["rope_theta"] == 500000.0
    assert c0["csa_local_window"] == 0
    assert "hetero_rope" not in c0 and "sliding_window" not in c0
    assert "csa_latent" not in c0
    # 显式新参数生效
    a1 = ap.parse_args(["--data", "x", "--csa", "4", "--d", "512", "--n_q", "8",
                        "--layers", "4", "--n-kv-heads", "1", "--csa-compress", "4",
                        "--csa-latent", "128", "--csa-local-window", "32",
                        "--sliding-window", "32", "--rope-theta", "10000",
                        "--hetero-rope", "--rope-theta-global", "160000",
                        "--partial-rotary-global", "0.25"])
    c1 = VP._expand_cfg(a1)
    assert c1["n_kv_attn"] == 1 and c1["csa_latent"] == 128
    assert c1["csa_local_window"] == 32 and c1["sliding_window"] == 32
    assert c1["hetero_rope"] and c1["rope_theta_global"] == 160000.0
    assert c1["partial_rotary_global"] == 0.25

    # RoPE 表形状：d_k=64，global partial 0.25 => rot_dim 16；local 全维 64
    tb = VP.make_rope_tables(cfg, 32)
    assert tuple(tb["local"][0].shape) == (32, 64)
    assert tuple(tb["global"][0].shape) == (32, 16)

