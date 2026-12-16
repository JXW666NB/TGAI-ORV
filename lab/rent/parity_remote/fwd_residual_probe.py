# -*- coding: utf-8 -*-
"""1.5B 前向残差来源定位（Round 19）：改变 d / vocab / E / L，观察 ORV↔PyT fp32
前向 loss_rel 如何变化，判断 1.6e-6 残差主要来自大词表 CE、大 d GEMM/归约、
MoE 专家数还是层数累积。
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


def _np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x, np.float32)


def make_tcfg(d, layers, E, nq, dff, vocab):
    return M.TGAIV3Config(
        vocab_size=vocab, d_model=d, n_layers=layers, n_heads=nq, n_kv_heads=1,
        d_ff=dff, max_seq_len=128, n_experts=E, n_activated=2,
        n_shared_experts=1, attn_global_every=4, csa_compress=4,
        csa_latent=min(256, d // 4), csa_conv_kernel=3,
        csa_local_window=min(128, 64), attn_qk_norm=True, tie_embeddings=True,
        moe_post_norm=True, moe_balance="quantile", attn_res_enabled=True,
        attn_res_block=2, pad_token_id=256, hetero_rope=True,
        rope_theta=10000.0, rope_theta_local=10000.0,
        rope_theta_global=160000.0, partial_rotary_global=0.25,
        partial_rotary_local=1.0, sliding_window=min(128, 64),
        qk_clip_tau=0.0, qk_telemetry_every=1, moe_router_z_loss=1e-4,
        moe_aux_alpha=1e-4)


def orv_args(d, layers, E, nq, dff, vocab):
    return ["--data", "x", "--csa", "4", "--d", str(d), "--layers", str(layers),
            "--E", str(E), "--n_q", str(nq), "--d_ff", str(dff),
            "--vocab", str(vocab), "--top_k", "2", "--tie-embeddings",
            "--moe-balance", "quantile", "--pad-id", "256", "--z-loss", "1e-4",
            "--aux-alpha", "1e-4", "--moe-bias-lr", "1e-3", "--attn-res",
            "--attn-res-block", "2", "--moe-post-norm", "--qk-norm",
            "--n-kv-heads", "1", "--csa-compress", "4", "--csa-latent",
            str(min(256, d // 4)), "--csa-local-window", str(min(128, 64)),
            "--sliding-window", str(min(128, 64)), "--rope-theta", "10000",
            "--hetero-rope", "--rope-theta-global", "160000",
            "--rope-theta-local", "10000", "--partial-rotary-global", "0.25",
            "--partial-rotary-local", "1.0", "--max-seq", "128"]


def main():
    T.set_default_device("cuda")
    seq, B = 128, 1
    rng = np.random.default_rng(2026)
    ids = rng.integers(0, 256, (B, seq)).astype(np.int32)
    seg = np.zeros((B, seq), np.int64)
    ids_t = torch.tensor(ids.astype(np.int64), device="cuda")
    seg_t = torch.tensor(seg.astype(np.int64), device="cuda")
    configs = [
        ("A_base_d128_v1024", 128, 4, 2, 4, 256, 1024),
        ("B_d1024_v1024", 1024, 4, 2, 16, 1664, 1024),
        ("C_d128_v96000", 128, 4, 2, 4, 256, 96000),
        ("D_d128_E16", 128, 4, 16, 4, 256, 1024),
        ("E_d1024_E16_v1024", 1024, 4, 16, 16, 1664, 1024),
    ]
    out = {}
    for name, d, layers, E, nq, dff, vocab in configs:
        tcfg = make_tcfg(d, layers, E, nq, dff, vocab)
        torch.manual_seed(1234)
        mod = M.TGAIV3Model(tcfg).cuda()
        mod.train()
        with torch.no_grad():
            o = mod(ids_t, targets=ids_t, seg_id=seg_t, return_qk_max=True)
            lc = o[1] if isinstance(o, tuple) else o
            au = mod.aux_loss() if hasattr(mod, "aux_loss") else 0.0
            qk_t = _np(mod._qk_max)
            p_loss = float(lc.detach().float().cpu()) + float(au.detach().float().cpu())
            qk_t = np.asarray(qk_t, np.float32)
        # ORV
        ap = VP.build_arg_parser()
        a = ap.parse_args(orv_args(d, layers, E, nq, dff, vocab))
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
        e = {
            "pyt_total": p_loss, "orv_total": lot,
            "loss_rel": abs(lot - p_loss) / max(abs(p_loss), 1e-12),
            "aux_rel": abs(float(meta.get("aux", 0.0)) - float(au.detach().float().cpu()))
            / max(abs(float(au.detach().float().cpu())), 1e-12),
            "qk_max_rel": float(np.abs(qk_o - qk_t).max() /
                                max(float(np.abs(qk_t).max()), 1e-12)),
        }
        out[name] = e
        print("CONF", name, json.dumps(e, ensure_ascii=True), flush=True)
        del P
        torch.cuda.empty_cache()
    print("FWDSCALE:" + json.dumps(out, ensure_ascii=True))


if __name__ == "__main__":
    main()
