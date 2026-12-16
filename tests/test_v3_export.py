# -*- coding: utf-8 -*-
"""ORV V3 checkpoint → PyTorch inference_v3 `.pt` 导出映射测试（CPU）。"""
import json

import numpy as np
import pytest

import tgai_go.train as T
from tgai_go.train import v3_pretrain as VP
from tgai_go.train import v3_train_cli as CLI
from tgai_go.train import export_v3 as EX


PYT_FIELDS = {
    "vocab_size", "d_model", "n_layers", "n_heads", "d_ff", "max_seq_len",
    "dropout", "pad_token_id", "tie_embeddings", "norm_eps",
    "attn_global_every", "n_kv_heads", "csa_compress", "csa_latent",
    "csa_conv_kernel", "csa_local_window", "attn_qk_norm", "csa_seg_isolate",
    "csa_causal_conv", "qk_telemetry_every", "ce_chunk", "qk_clip_tau",
    "qk_clip_alpha", "n_experts", "n_activated", "n_shared_experts",
    "moe_bias_lr", "moe_router_z_loss", "moe_aux_alpha", "moe_balance",
    "moe_impl", "dense_ffn", "moe_use_situ", "moe_post_norm",
    "attn_res_block", "attn_res_enabled", "dense_attn_res_free",
    "layer_share_group", "rope_theta", "rope_scaling", "self_extend",
    "hard_max_seq", "hetero_rope", "rope_theta_global", "rope_theta_local",
    "partial_rotary_global", "partial_rotary_local", "sliding_window",
}


def _tiny_args():
    return [
        "--data", "x", "--csa", "4", "--d", "64", "--layers", "4", "--E", "2",
        "--n_q", "4", "--d_ff", "128", "--vocab", "128", "--top_k", "2",
        "--tie-embeddings", "--moe-balance", "quantile", "--pad-id", "8",
        "--z-loss", "1e-4", "--aux-alpha", "1e-4", "--moe-bias-lr", "1e-3",
        "--attn-res", "--attn-res-block", "2", "--moe-post-norm", "--qk-norm",
        "--n-kv-heads", "1", "--csa-compress", "4", "--csa-latent", "16",
        "--csa-local-window", "8", "--sliding-window", "8",
        "--rope-theta", "10000", "--hetero-rope", "--rope-theta-global", "160000",
        "--rope-theta-local", "10000", "--partial-rotary-global", "0.25",
        "--partial-rotary-local", "1.0", "--max-seq", "32",
    ]


def _tiny_orv():
    ap = VP.build_arg_parser()
    a = ap.parse_args(_tiny_args())
    cfg = VP._expand_cfg(a)
    return cfg, CLI.layer_kinds(cfg), CLI.build(cfg, np.random.default_rng(7))


def test_pytorch_cfg_from_orv_preset_save_v3_1_5b():
    ap = VP.build_arg_parser()
    a = ap.parse_args(["--data", "x"])
    VP.apply_preset(a, "save_v3_1_5b")
    cfg = VP._expand_cfg(a)
    c = EX.pytorch_cfg_from_orv(cfg)
    assert set(c) == PYT_FIELDS
    assert json.loads(json.dumps(c)) == c          # 可 JSON 序列化（写 checkpoint config）
    expect = {
        "vocab_size": 96000, "d_model": 1024, "n_layers": 16, "n_heads": 16,
        "n_kv_heads": 1, "d_ff": 1664, "max_seq_len": 2048,
        "attn_global_every": 4, "csa_compress": 4, "csa_latent": 256,
        "csa_conv_kernel": 3, "csa_local_window": 128, "sliding_window": 128,
        "attn_qk_norm": True, "tie_embeddings": True, "moe_post_norm": True,
        "attn_res_enabled": True, "attn_res_block": 2, "n_experts": 16,
        "n_activated": 2, "n_shared_experts": 1, "moe_balance": "quantile",
        "moe_bias_lr": 1e-3, "moe_router_z_loss": 1e-4, "moe_aux_alpha": 1e-4,
        "qk_clip_tau": 100.0, "qk_clip_alpha": 0.5, "qk_telemetry_every": 4,
        "hetero_rope": True, "rope_theta_local": 10000.0,
        "rope_theta_global": 160000.0, "partial_rotary_local": 1.0,
        "partial_rotary_global": 0.25, "pad_token_id": 256,
        "norm_eps": 1e-6, "moe_use_situ": True, "dense_attn_res_free": True,
        "dropout": 0.0, "dense_ffn": False,
    }
    for k, v in expect.items():
        assert c[k] == v, (k, c[k], v)


def test_pytorch_cfg_from_orv_defaults_and_global_only():
    ap = VP.build_arg_parser()
    a = ap.parse_args(["--data", "x", "--d", "64", "--layers", "2", "--E", "2",
                       "--n_q", "2", "--vocab", "128"])
    cfg = VP._expand_cfg(a)
    c = EX.pytorch_cfg_from_orv(cfg)
    assert set(c) == PYT_FIELDS
    # ORV layer_kinds 在 csa=0 时全部 global；PyT every=1 也是全部 global
    assert c["attn_global_every"] == 1
    # ORV 有效 KV 头 = n_kv_attn（缺省回退 n_kv）；PyT 0 表示 n_heads
    effective_kv = cfg.get("n_kv_attn")
    if effective_kv is None:
        effective_kv = cfg.get("n_kv", 0)
    assert c["n_kv_heads"] == int(effective_kv or 0)
    # 非 hetero 默认 θ：csa<=0 ⇒ 10000；partial=1
    assert c["rope_theta"] == 10000.0
    assert c["partial_rotary_local"] == 1.0
    assert c["hetero_rope"] is False
    assert c["tie_embeddings"] is False
    assert c["attn_res_enabled"] is False
    assert c["moe_balance"] == "sign"


def test_v3_to_pytorch_state_full_features():
    cfg, kinds, P = _tiny_orv()
    assert kinds == ["csa", "csa", "csa", "global"]
    pyt_cfg = EX.pytorch_cfg_from_orv(cfg)
    biases = {"0": [0.25, -0.5], "2": [-0.125, 0.75]}
    train_state = {"moe_bias": biases, "step": 3}
    sd = EX.v3_to_pytorch_state(P, cfg, kinds, train_state=train_state,
                                pyt_cfg=pyt_cfg)
    # 3 全局 + 4 层×(ln1,ln2,router,expert_bias,post_norm,shared×3,expert×6=14)
    # + 4 层×AttnRes 4 + 3 CSA×14 + 1 global×8 = 125
    assert len(sd) == 125, len(sd)
    # 全局/共享
    assert sd["embed.weight"].shape == (128, 64)
    assert sd["lm_head.weight"].shape == (128, 64)
    assert np.array_equal(sd["lm_head.weight"], sd["embed.weight"])   # tie
    assert sd["final_norm.weight"].shape == (64,)
    # 每层基础结构
    for i in range(4):
        p = "blocks.%d." % i
        for k in ("ln1.weight", "ln2.weight", "ffn.router.weight",
                  "ffn.expert_bias", "ffn.post_norm.weight",
                  "ffn.shared_experts.0.w1.weight",
                  "ffn.shared_experts.0.w2.weight",
                  "ffn.shared_experts.0.w3.weight"):
            assert p + k in sd, p + k
        assert sd[p + "ffn.expert_bias"].shape == (2,)
        exp_bias = biases.get(str(i), [0.0, 0.0])
        assert np.allclose(sd[p + "ffn.expert_bias"], exp_bias)
        for e in range(2):
            for w in ("w1", "w2", "w3"):
                assert ("%sffn.experts.%d.%s.weight" % (p, e, w)) in sd
        assert sd["attn_res_proj.%d.proj.weight" % i].shape == (1, 64)
        assert sd["mlp_res_proj.%d.norm.weight" % i].shape == (64,)
    # CSA 层：l_rope 与 g_rope 都用 local 表（d_k=16, partial=1 → rot 16）
    for i in range(3):
        p = "blocks.%d.attn." % i
        for k, shp in (
            ("gate", (1,)), ("conv.weight", (16, 1, 3)),
            ("latent_norm.weight", (16,)), ("q_norm.weight", (16,)),
            ("k_norm.weight", (16,)),
            ("l_rope.cos", (1, 1, 32, 16)), ("l_rope.sin", (1, 1, 32, 16)),
            ("g_rope.cos", (1, 1, 32, 16)), ("g_rope.sin", (1, 1, 32, 16)),
        ):
            assert (p + k) in sd, p + k
            assert sd[p + k].shape == shp, (p + k, sd[p + k].shape, shp)
        for k in ("q_proj", "kv_down", "k_down", "v_down", "o_proj"):
            assert (p + k + ".weight") in sd
    # global 层（MQA: n_kv=1 ⇒ k/v 投影 16×64）
    p = "blocks.3.attn."
    assert sd[p + "q_proj.weight"].shape == (64, 64)
    assert sd[p + "k_proj.weight"].shape == (16, 64)
    assert sd[p + "v_proj.weight"].shape == (16, 64)
    assert sd[p + "o_proj.weight"].shape == (64, 64)
    assert sd[p + "rope.cos"].shape == (1, 1, 32, 4)
    assert sd[p + "rope.sin"].shape == (1, 1, 32, 4)
    # CSA conv 方向：PyT (latent,1,k) → ORV 需 flip(axis=-1)；反向必须还原
    orv_conv = np.asarray(P["layers"][0]["csa"]["conv"].to_numpy(), np.float32)
    py_conv = sd["blocks.0.attn.conv.weight"]
    assert np.array_equal(py_conv.reshape(16, 3), np.flip(orv_conv, axis=1))
    # RoPE 表与非 hetero 默认（local θ=10000）一致；global 层用 θ=160000
    c_expected, s_expected = EX.rope_tables(32, 4, 160000.0)
    assert np.array_equal(sd["blocks.3.attn.rope.cos"][0, 0], c_expected)
    assert np.array_equal(sd["blocks.3.attn.rope.sin"][0, 0], s_expected)
    c_l, s_l = EX.rope_tables(32, 16, 10000.0)
    assert np.array_equal(sd["blocks.0.attn.l_rope.cos"][0, 0], c_l)
    assert np.array_equal(sd["blocks.0.attn.g_rope.cos"][0, 0], c_l)
    # 所有导出数组 fp32、连续、有限
    for k, a in sd.items():
        assert a.dtype == np.float32, k
        assert a.flags["C_CONTIGUOUS"], k
        assert np.isfinite(a).all(), k


def test_pytorch_cfg_non_hetero_rope_theta_and_partial():
    ap = VP.build_arg_parser()
    a = ap.parse_args([
        "--data", "x", "--csa", "4", "--d", "64", "--layers", "2", "--E", "2",
        "--n_q", "4", "--d_ff", "128", "--vocab", "128", "--max-seq", "32",
        "--rope-theta", "12345"])
    cfg = VP._expand_cfg(a)
    cfg["rope_partial"] = 0.5      # 内部 cfg 键（无 CLI，供旧配置/预设透传）
    c = EX.pytorch_cfg_from_orv(cfg)
    assert c["hetero_rope"] is False
    assert c["rope_theta"] == 12345.0
    assert c["rope_theta_local"] == c["rope_theta_global"] == 12345.0
    assert c["partial_rotary_local"] == c["partial_rotary_global"] == 0.5


def test_export_checkpoint_dict_and_torch_save(tmp_path):
    cfg, kinds, P = _tiny_orv()
    ckpt = EX.export_checkpoint_dict(
        P, cfg, kinds, step=5, tokens=1234, best_val=1.25,
        train_state={"moe_bias": {"0": [0.5, -0.5]}})
    assert ckpt["step"] == 5 and ckpt["tokens"] == 1234
    assert ckpt["best_val"] == 1.25
    assert set(ckpt["config"]) == PYT_FIELDS
    assert ckpt["model"]["embed.weight"].shape == (128, 64)
    torch = pytest.importorskip("torch")
    path = tmp_path / "model.pt"
    EX.save_pytorch_checkpoint(str(path), ckpt, dtype="fp32")
    assert path.exists() and path.stat().st_size > 0
    loaded = torch.load(str(path), map_location="cpu", weights_only=False)
    assert loaded["config"]["d_model"] == 64
    assert loaded["step"] == 5 and loaded["tokens"] == 1234
    assert set(loaded["model"].keys()) == set(ckpt["model"].keys())
    for k, a in ckpt["model"].items():
        assert tuple(loaded["model"][k].shape) == a.shape
        assert np.array_equal(loaded["model"][k].numpy(), a), k
    # tie：embed 与 lm_head 共享同一存储（避免 1.5B 词表重复落盘）
    assert (loaded["model"]["embed.weight"].data_ptr()
            == loaded["model"]["lm_head.weight"].data_ptr())
