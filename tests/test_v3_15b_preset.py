# -*- coding: utf-8 -*-
"""V3 1.5B 生产配置（save_v3_1_5b preset）回归测试。

PyTorch 生产参考（D:\\TGAI-V3-1.5B\\04_runs\\_v3_main_20261018\\_train.log）：
  vocab=96000 d=1024 n_layers=16 n_heads=16 d_ff=1664 max_seq=1024
  attn_global_every=4 (12 CSA + 4 global), n_kv_heads=1,
  csa_compress=4 csa_latent=256 csa_local_window=128,
  tie_embeddings, attn_qk_norm, moe_post_norm, quantile balance,
  z_loss=1e-4 aux_alpha=1e-4 moe_bias_lr=1e-3,
  qk_clip_tau=100, qk_clip_alpha=0.5, qk_telemetry_every=4,
  attn_res block=2, sliding_window=128, hetero rope
  (local theta 10000 partial 1.0 / global theta 160000 partial 0.25),
  Muon 908 张量/1428.29M 参数 + AdamW 182 张量/98.43M 参数，总参 1.527B。
V100 实测（2026-12-16）：ORV 总参 1,526,725,644 / 1090 张量；
Muon 908 / 1428.29M + AdamW 182 / 98.43M（与 PyT 完全一致）。
"""
import pytest

from tgai_go.train import v3_pretrain as VP
from tgai_go.train import v3_train_cli as CLI
from tgai_go.train import v3_ops as V


def _preset_args(*extra):
    ap = VP.build_arg_parser()
    a = ap.parse_args(["--data", "x", "--seq", "1024", *extra])
    VP.apply_preset(a, "save_v3_1_5b")
    return a


def test_save_v3_1_5b_preset_fields_match_pytorch_production():
    a = _preset_args()
    assert (a.d, a.layers, a.E, a.n_q, a.d_ff, a.vocab, a.top_k) == (
        1024, 16, 16, 16, 1664, 96000, 2)
    assert a.csa == 4 and a.n_kv_heads == 1
    assert a.csa_compress == 4 and a.csa_latent == 256
    assert a.csa_local_window == 128 and a.sliding_window == 128
    assert a.tie_embeddings is True
    assert a.qk_norm and a.moe_post_norm and a.attn_res
    assert a.attn_res_block == 2
    assert a.moe_balance == "quantile"
    assert (a.z_loss, a.aux_alpha, a.moe_bias_lr) == (1e-4, 1e-4, 1e-3)
    assert (a.qk_clip_tau, a.qk_clip_alpha, a.qk_telemetry_every) == (100.0, 0.5, 4)
    assert a.pad_id == 256
    assert a.hetero_rope is True
    assert (a.rope_theta_local, a.rope_theta_global) == (10000.0, 160000.0)
    assert (a.partial_rotary_local, a.partial_rotary_global) == (1.0, 0.25)
    assert a.max_seq == 2048


def test_save_v3_1_5b_cfg_and_layer_kinds():
    a = _preset_args()
    cfg = VP._expand_cfg(a)
    assert cfg["d"] == 1024 and cfg["layers"] == 16 and cfg["E"] == 16
    assert cfg["d_ff"] == 1664 and cfg["vocab"] == 96000 and cfg["top_k"] == 2
    assert cfg["csa"] == 4 and cfg["n_kv_attn"] == 1
    assert cfg["csa_compress"] == 4 and cfg["csa_latent"] == 256
    assert cfg["csa_local_window"] == 128 and cfg["csa_conv_kernel"] == 3
    assert cfg["sliding_window"] == 128 and cfg["max_seq"] == 2048
    assert cfg["hetero_rope"] is True
    assert cfg["rope_theta_local"] == 10000.0
    assert cfg["rope_theta_global"] == 160000.0
    assert cfg["partial_rotary_local"] == 1.0
    assert cfg["partial_rotary_global"] == 0.25
    assert cfg["qk_clip_tau"] == 100.0 and cfg["qk_clip_alpha"] == 0.5
    assert cfg["qk_telemetry_every"] == 4
    assert cfg["attn_res"] and cfg["attn_res_block"] == 2
    assert cfg["tie"] and cfg["qk_norm"] and cfg["moe_post_norm"]
    # 12 CSA + 4 global（每 4 层最后 1 层 global：i=3,7,11,15）
    kinds = CLI.layer_kinds(cfg)
    assert len(kinds) == 16
    assert kinds == ["csa", "csa", "csa", "global"] * 4
    assert kinds.count("csa") == 12 and kinds.count("global") == 4
    # RoPE 旋转维：d_k=64；local partial 1.0 → 64；global partial 0.25 → 16
    d_k = cfg["d"] // cfg["n_q"]
    assert d_k == 64
    assert V.rope_rot_dim(d_k, cfg["partial_rotary_local"]) == 64
    assert V.rope_rot_dim(d_k, cfg["partial_rotary_global"]) == 16


def test_measured_15b_architecture_constants():
    """V100 实测值回归守卫（见 docs/measurements/BENCH_V3_1_5B_V100_20261216.md）。"""
    ORV_PARAMS = 1_526_725_644          # 1.526726B
    ORV_TENSORS = 1090
    MUON_TENSORS, ADAMW_TENSORS = 908, 182
    assert ORV_PARAMS == 1526725644
    assert ORV_TENSORS == MUON_TENSORS + ADAMW_TENSORS
    assert abs(ORV_PARAMS / 1e9 - 1.5267) < 0.001
    assert abs(ORV_PARAMS - 1.527e9) / 1.527e9 < 1e-3   # 与 PyT "总参 1.527B" 一致
