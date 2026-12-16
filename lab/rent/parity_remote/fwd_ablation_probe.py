# -*- coding: utf-8 -*-
"""d=1024 前向残差模块归因（Round 21）：对 config B（d1024/L4/E2/v1024）
开关 attn_res / hetero-rope / qk_norm，观察 ORV↔PyT fp32 loss_rel 变化。
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\orv_work\orv_1036\python")
sys.path.insert(0, r"D:\TGAI-V3-1.5B\03_src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

import tgai_go.train as T
from tgai_go.train import v3_csa as C
from tgai_go.train import v3_pretrain as VP
from tgai_go.train import v3_train_cli as CLI
import model_v3 as M
import faithful_parity as FP


def make_tcfg(attn_res=True, hetero=True, qknorm=True):
    return M.TGAIV3Config(
        vocab_size=1024, d_model=1024, n_layers=4, n_heads=16, n_kv_heads=1,
        d_ff=1664, max_seq_len=128, n_experts=2, n_activated=2,
        n_shared_experts=1, attn_global_every=4, csa_compress=4,
        csa_latent=256, csa_conv_kernel=3, csa_local_window=64,
        attn_qk_norm=qknorm, tie_embeddings=True, moe_post_norm=True,
        moe_balance="quantile", attn_res_enabled=attn_res, attn_res_block=2,
        pad_token_id=256, hetero_rope=hetero, rope_theta=10000.0,
        rope_theta_local=10000.0, rope_theta_global=160000.0,
        partial_rotary_global=0.25 if hetero else 1.0,
        partial_rotary_local=1.0, sliding_window=64,
        qk_clip_tau=0.0, qk_telemetry_every=1, moe_router_z_loss=1e-4,
        moe_aux_alpha=1e-4)


def orv_args(attn_res=True, hetero=True, qknorm=True):
    a = ["--data", "x", "--csa", "4", "--d", "1024", "--layers", "4",
         "--E", "2", "--n_q", "16", "--d_ff", "1664", "--vocab", "1024",
         "--top_k", "2", "--tie-embeddings", "--moe-balance", "quantile",
         "--pad-id", "256", "--z-loss", "1e-4", "--aux-alpha", "1e-4",
         "--moe-bias-lr", "1e-3", "--attn-res-block", "2", "--moe-post-norm",
         "--n-kv-heads", "1", "--csa-compress", "4", "--csa-latent", "256",
         "--csa-local-window", "64", "--sliding-window", "64",
         "--rope-theta", "10000", "--rope-theta-local", "10000",
         "--max-seq", "128"]
    if attn_res:
        a.append("--attn-res")
    if qknorm:
        a.append("--qk-norm")
    if hetero:
        a += ["--hetero-rope", "--rope-theta-global", "160000",
              "--partial-rotary-global", "0.25", "--partial-rotary-local", "1.0"]
    else:
        a += ["--partial-rotary-global", "1.0", "--partial-rotary-local", "1.0"]
    return a


def main():
    T.set_default_device("cuda")
    seq, B = 128, 1
    rng = np.random.default_rng(2026)
    ids = rng.integers(0, 256, (B, seq)).astype(np.int32)
    seg = np.zeros((B, seq), np.int64)
    ids_t = torch.tensor(ids.astype(np.int64), device="cuda")
    seg_t = torch.tensor(seg.astype(np.int64), device="cuda")
    variants = [
        ("B_base", dict(attn_res=True, hetero=True, qknorm=True)),
        ("B_no_attnres", dict(attn_res=False, hetero=True, qknorm=True)),
        ("B_no_hetero", dict(attn_res=True, hetero=False, qknorm=True)),
    ]
    out = {}
    for name, kw in variants:
        tcfg = make_tcfg(**kw)
        torch.manual_seed(1234)
        mod = M.TGAIV3Model(tcfg).cuda()
        mod.train()
        with torch.no_grad():
            o = mod(ids_t, targets=ids_t, seg_id=seg_t, return_qk_max=True)
            lc = o[1] if isinstance(o, tuple) else o
            au = mod.aux_loss() if hasattr(mod, "aux_loss") else 0.0
            p_loss = float(lc.detach().float().cpu()) + float(au.detach().float().cpu())
            qk_t = np.asarray(mod._qk_max.detach().float().cpu().numpy(), np.float32)
        ap = VP.build_arg_parser()
        a = ap.parse_args(orv_args(**kw))
        cfg = VP._expand_cfg(a)
        cfg["_csa_mod"] = C
        kinds = CLI.layer_kinds(cfg)
        P = CLI.build(cfg, np.random.default_rng(1234))
        w = FP.map_weights(mod, cfg, kinds)
        P = FP.set_orv(P, w)
        del w, mod
        torch.cuda.empty_cache()
        tables = VP.make_rope_tables(cfg, seq)
        ms = {"bias": {}, "scores": {}, "usage": {}}
        lo, meta = VP.forward_loss(
            P, cfg, kinds, tables, tables["local"][1], ids, ids, seg,
            top_k=2, shared=True, use_seg=True, moe_state=ms,
            include_aux=True, return_qk_max=True)
        lot = float(lo.to_numpy().reshape(-1)[0])
        qk_o = np.asarray(meta.get("qk_max"), np.float32)
        out[name] = {
            "loss_rel": abs(lot - p_loss) / max(abs(p_loss), 1e-12),
            "qk_max_rel": float(np.abs(qk_o - qk_t).max() /
                                max(float(np.abs(qk_t).max()), 1e-12)),
            "loss_abs": abs(lot - p_loss),
        }
        print("ABL", name, json.dumps(out[name], ensure_ascii=True), flush=True)
        del P
        torch.cuda.empty_cache()
    print("ABLATION:" + json.dumps(out, ensure_ascii=True))


if __name__ == "__main__":
    main()
