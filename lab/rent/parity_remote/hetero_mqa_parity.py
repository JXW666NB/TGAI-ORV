# -*- coding: utf-8 -*-
"""Hetero RoPE/partial + MQA + CSA local window + SWA + V3 1.5B 预设 对拍（V100）。

输出一行 `HETERO:{json}`。
"""
import json
import os
import sys

sys.path.insert(0, os.environ.get("ORV_OVERLAY", r"D:\orv_work\orv_1036\python"))
sys.path.insert(0, os.environ.get("PYT_DIR", r"D:\TGAI-V3-1.5B\03_src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch

import tgai_go.train as T
from tgai_go.train import v3_csa as C
from tgai_go.train import v3_ops as V
from tgai_go.train import v3_pretrain as VP
from tgai_go.train import v3_train_cli as CLI
import model_v3 as M
import faithful_parity as FP


def _np(t):
    if isinstance(t, torch.Tensor):
        return t.detach().float().cpu().numpy()
    if hasattr(t, "to_numpy"):
        return np.asarray(t.to_numpy(), np.float32)
    return np.asarray(t, np.float32)


def main():
    T.set_default_device("cuda")
    out = {}
    ap = VP.build_arg_parser()

    # ---------- 1) 预设字段对拍 ----------
    a = ap.parse_args(["--data", "x"])
    VP.apply_preset(a, "save_v3_1_5b")
    cfg = VP._expand_cfg(a)
    pc = M.preset("save_v3_1_5b")
    checks = {
        "d": (cfg["d"], pc.d_model), "layers": (cfg["layers"], pc.n_layers),
        "E": (cfg["E"], pc.n_experts), "n_q": (cfg["n_q"], pc.n_heads),
        "d_ff": (cfg["d_ff"], pc.d_ff), "vocab": (cfg["vocab"], pc.vocab_size),
        "top_k": (cfg["top_k"], pc.n_activated),
        "global_every": (cfg["csa"], pc.attn_global_every),
        "n_kv": (cfg["n_kv_attn"], pc.kv_heads),
        "csa_compress": (cfg["csa_compress"], pc.csa_compress),
        "csa_latent": (cfg["csa_latent"], pc.latent),
        "csa_local_window": (cfg["csa_local_window"], pc.csa_local_window),
        "sliding_window": (cfg["sliding_window"], pc.sliding_window),
        "hetero_rope": (bool(cfg["hetero_rope"]), bool(pc.hetero_rope)),
        "rope_theta": (cfg["rope_theta"], pc.rope_theta),
        "rope_theta_local": (cfg["rope_theta_local"], pc.rope_theta_local),
        "rope_theta_global": (cfg["rope_theta_global"], pc.rope_theta_global),
        "partial_local": (cfg["partial_rotary_local"], pc.partial_rotary_local),
        "partial_global": (cfg["partial_rotary_global"], pc.partial_rotary_global),
        "max_seq": (cfg["max_seq"], pc.max_seq_len),
        "attn_res_block": (cfg["attn_res_block"], pc.attn_res_block),
        "qk_clip_tau": (cfg["qk_clip_tau"], pc.qk_clip_tau),
        "qk_clip_alpha": (cfg["qk_clip_alpha"], pc.qk_clip_alpha),
        "qk_telemetry_every": (cfg["qk_telemetry_every"], pc.qk_telemetry_every),
        "moe_balance": (cfg["moe_balance"], pc.moe_balance),
        "moe_bias_lr": (cfg["moe_bias_lr"], pc.moe_bias_lr),
        "z_loss": (cfg["moe_router_z_loss"], pc.moe_router_z_loss),
        "aux_alpha": (cfg["moe_aux_alpha"], pc.moe_aux_alpha),
        "tie": (bool(cfg.get("tie")), bool(pc.tie_embeddings)),
        "post_norm": (bool(cfg.get("moe_post_norm")), bool(pc.moe_post_norm)),
        "qk_norm": (bool(cfg.get("qk_norm")), bool(pc.attn_qk_norm)),
        "pad_id": (cfg["pad_id"], pc.pad_token_id),
        "attn_res": (bool(cfg.get("attn_res")), bool(pc.attn_res_enabled)),
    }
    mism = {k: {"orv": v[0], "pyt": v[1]} for k, v in checks.items() if v[0] != v[1]}
    d_k = pc.d_k
    out["preset"] = {
        "mismatches": mism, "d_k": d_k,
        "global_rot_dim": V.rope_rot_dim(d_k, pc.partial_rotary_global),
        "local_rot_dim": V.rope_rot_dim(d_k, pc.partial_rotary_local),
    }

    # ---------- 2) 中尺寸全特性 forward / QKmax / 梯度 对拍 ----------
    tcfg = M.TGAIV3Config(
        vocab_size=4096, d_model=512, n_layers=4, n_heads=8, n_kv_heads=1,
        d_ff=512, max_seq_len=2048, n_experts=4, n_activated=2,
        n_shared_experts=1, attn_global_every=4, csa_compress=4,
        csa_latent=128, csa_conv_kernel=3, csa_local_window=32,
        attn_qk_norm=True, tie_embeddings=True, moe_post_norm=True,
        moe_balance="quantile", attn_res_enabled=True, attn_res_block=2,
        pad_token_id=256, hetero_rope=True, rope_theta=10000.0,
        rope_theta_local=10000.0, rope_theta_global=160000.0,
        partial_rotary_global=0.25, partial_rotary_local=1.0,
        sliding_window=128, qk_clip_tau=0.0, qk_telemetry_every=1,
        moe_router_z_loss=1e-4, moe_aux_alpha=1e-4)
    torch.manual_seed(1234)
    mod = M.TGAIV3Model(tcfg).cuda()
    mod.train()             # MoEv3 只在 training 时记录 z-loss/aux（与 trainer 一致）
    a2 = ap.parse_args([
        "--data", "x", "--csa", "4", "--d", "512", "--layers", "4", "--E", "4",
        "--n_q", "8", "--d_ff", "512", "--vocab", "4096", "--top_k", "2",
        "--tie-embeddings", "--moe-balance", "quantile", "--pad-id", "256",
        "--z-loss", "1e-4", "--aux-alpha", "1e-4", "--moe-bias-lr", "1e-3",
        "--attn-res", "--attn-res-block", "2", "--moe-post-norm", "--qk-norm",
        "--n-kv-heads", "1", "--csa-compress", "4", "--csa-latent", "128",
        "--csa-local-window", "32", "--sliding-window", "128",
        "--rope-theta", "10000", "--hetero-rope", "--rope-theta-global", "160000",
        "--rope-theta-local", "10000", "--partial-rotary-global", "0.25",
        "--partial-rotary-local", "1.0", "--max-seq", "2048"])
    cfg2 = VP._expand_cfg(a2)
    cfg2["_csa_mod"] = C
    kinds = CLI.layer_kinds(cfg2)
    rng = np.random.default_rng(1234)
    P = CLI.build(cfg2, rng)
    w = FP.map_weights(mod, cfg2, kinds)
    P = FP.set_orv(P, w)
    shapes = {
        "csa_wk": list(P["layers"][0]["csa"]["wk"].shape),
        "pyt_csa_k_down": list(mod.blocks[0].attn.k_down.weight.shape),
        "global_wk": list(P["layers"][3]["wk"].shape),
        "pyt_global_k_proj": list(mod.blocks[3].attn.k_proj.weight.shape),
        "tie_preserved": bool(P["head"] is P["emb"]),
    }
    seq, B = 128, 2
    ids = rng.integers(0, 4096, (B, seq)).astype(np.int32)
    tables = VP.make_rope_tables(cfg2, seq)
    loss_o, meta = VP.forward_loss(
        P, cfg2, kinds, tables, tables["local"][1], ids, ids, None,
        top_k=2, shared=True, use_seg=False, return_qk_max=True)
    lo = float(loss_o.to_numpy().reshape(-1)[0])
    ids_t = torch.tensor(ids.astype(np.int64), device="cuda")
    res = mod(ids_t, return_qk_max=True)
    logits_t = res[0] if isinstance(res, tuple) else res
    ce_t = torch.nn.functional.cross_entropy(
        logits_t[:, :-1].reshape(-1, logits_t.shape[-1]).float(),
        ids_t[:, 1:].reshape(-1), ignore_index=-100)
    aux_t = mod.aux_loss() if hasattr(mod, "aux_loss") else 0.0
    loss_t = ce_t + aux_t
    lt = float(loss_t.detach().cpu())
    qk_o = np.asarray(meta["qk_max"], np.float32)
    qk_t = _np(mod._qk_max)
    loss_o.backward()
    loss_t.backward()

    def g_orv(t):
        return _np(t.grad) if t.grad is not None else None

    L0, L3 = P["layers"][0], P["layers"][3]
    g_i = {
        "global_wq": (g_orv(L3["wq"]), _np(mod.blocks[3].attn.q_proj.weight.grad)),
        "global_wk": (g_orv(L3["wk"]), _np(mod.blocks[3].attn.k_proj.weight.grad)),
        "csa_wq": (g_orv(L0["csa"]["wq"]), _np(mod.blocks[0].attn.q_proj.weight.grad)),
        "csa_wk": (g_orv(L0["csa"]["wk"]), _np(mod.blocks[0].attn.k_down.weight.grad)),
        "csa_wkv": (g_orv(L0["csa"]["wkv"]), _np(mod.blocks[0].attn.kv_down.weight.grad)),
        "emb": (g_orv(P["emb"]), _np(mod.embed.weight.grad)),
    }
    gstats = {}
    for k, (go, gt) in g_i.items():
        if go is None or gt is None:
            gstats[k] = {"missing": True}
        else:
            gstats[k] = {
                "max_abs": float(np.abs(go - gt).max()),
                "max_rel": float((np.abs(go - gt) / np.maximum(np.abs(gt), 1e-6)).max()),
                "max_abs_over_refmax": float(np.abs(go - gt).max() /
                                             max(float(np.abs(gt).max()), 1e-12)),
                "ref_max": float(np.abs(gt).max()),
            }
    out["full_feature"] = {
        "kinds": kinds, "shapes": shapes, "loss_orv": lo, "loss_pyt": lt,
        "loss_rel": abs(lo - lt) / max(abs(lt), 1e-12),
        "qk_max_abs": float(np.abs(qk_o - qk_t).max()),
        "qk_max_rel": float((np.abs(qk_o - qk_t) /
                             np.maximum(np.abs(qk_t), 1e-6)).max()),
        "qk_shapes": [list(qk_o.shape), list(qk_t.shape)],
        "grads": gstats,
    }

    # ---------- 3) SWA（GlobalAttention is_global=False, sliding_window=8） ----------
    swcfg = M.TGAIV3Config(
        vocab_size=512, d_model=128, n_layers=1, n_heads=4, n_kv_heads=1,
        d_ff=256, max_seq_len=64, attn_global_every=4, csa_compress=1,
        attn_qk_norm=True, hetero_rope=False, rope_theta=10000.0,
        sliding_window=8, dense_ffn=True, n_experts=1, n_activated=1,
        n_shared_experts=0, attn_res_enabled=False, tie_embeddings=False,
        moe_post_norm=False, pad_token_id=0)
    torch.manual_seed(7)
    att = M.GlobalAttention(swcfg, is_global=False).cuda().eval()
    rr = np.random.default_rng(7)
    Lw = 16
    x_np = rr.normal(0, 0.5, (1, Lw, 128)).astype(np.float32)
    with torch.no_grad():
        y_t, hm_t = att(torch.tensor(x_np, device="cuda"), return_attn_max=True)
    sd = {k: _np(v) for k, v in att.named_parameters()}
    cw, sw = V.rope_cos_sin(Lw, 128 // 4, 10000.0)
    y_o, hm_o = CLI._attention_qk_norm(
        T.tensor(x_np), T.tensor(sd["q_proj.weight"]), T.tensor(sd["k_proj.weight"]),
        T.tensor(sd["v_proj.weight"]), T.tensor(sd["o_proj.weight"]),
        T.tensor(sd["q_norm.weight"]), T.tensor(sd["k_norm.weight"]),
        T.tensor(cw), T.tensor(sw), 32, 4, 1, causal=True,
        sliding_window=8, return_attn_max=True)
    out["swa"] = {
        "out_max_abs": float(np.abs(_np(y_o) - _np(y_t)).max()),
        "head_max_max_abs": float(np.abs(np.asarray(hm_o, np.float32) -
                                        _np(hm_t).reshape(-1)).max()),
    }
    print("HETERO:" + json.dumps(out, ensure_ascii=True))


if __name__ == "__main__":
    main()
