# -*- coding: utf-8 -*-
"""V100 Round 22: 直接对拍 GlobalAttention 模块输出（ORV vs PyTorch SDPA/manual softmax）

目标（接 Round 21）：把 d=1024 前向残差 ~1.5e-6 定位到 attention 模块：
  1) RoPE 表：PyTorch RotaryPositionEmbedding cos/sin vs ORV make_rope_tables(global)
  2) attention 模块输出（o_proj 后）：
       - PyTorch 模块实际输出（SDPA：_sdpa_with_max）
       - PyTorch 手工 softmax + matmul（隔离 SDPA 后端）
       - ORV CLI._attention_qk_norm（训练路径同款）
  3) head_max（QKmax）
全部 fp32、无 dropout、seq=128/B=1、d=1024/L4/E2 全特性（attn_res+hetero+qknorm）。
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
from tgai_go.train import v3_ops as V
from tgai_go.train import v3_pretrain as VP
from tgai_go.train import v3_train_cli as CLI
import model_v3 as M
import faithful_parity as FP
from fwd_ablation_probe import make_tcfg, orv_args


def _np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    if hasattr(x, "to_numpy"):
        x = x.to_numpy()
    return np.asarray(x, np.float32)


def _st(o, r):
    d = np.abs(np.asarray(o, np.float32) - np.asarray(r, np.float32))
    den = max(float(np.abs(r).max()), 1e-12)
    return {
        "max_abs": float(d.max()),
        "max_rel": float(d.max() / den),
        "mean_abs": float(d.mean()),
        "eq_frac": float((np.asarray(o) == np.asarray(r)).mean()),
        "shape": list(np.asarray(o).shape),
    }


def main():
    T.set_default_device("cuda")
    seq, B = 128, 1
    LID = 3  # config: attn_global_every=4 -> layer 3 is global
    rng = np.random.default_rng(2026)
    ids = rng.integers(0, 256, (B, seq)).astype(np.int32)
    seg = np.zeros((B, seq), np.int64)

    # ---- PyTorch model (same as Round 21 config B) ----
    tcfg = make_tcfg(attn_res=True, hetero=True, qknorm=True)
    torch.manual_seed(1234)
    mod = M.TGAIV3Model(tcfg).cuda()
    mod.train()
    ids_t = torch.tensor(ids.astype(np.int64), device="cuda")
    seg_t = torch.tensor(seg.astype(np.int64), device="cuda")

    cap = {}

    def hook(m, inp, out):
        cap["x"] = inp[0].detach().clone()
        if isinstance(out, tuple):
            cap["o"] = out[0].detach().clone()
            if len(out) > 1 and out[1] is not None:
                cap["hm"] = (out[1].detach().clone()
                             if isinstance(out[1], torch.Tensor)
                             else out[1])
        else:
            cap["o"] = out.detach().clone()

    blk = mod.blocks[LID]
    attn = blk.attn
    h = attn.register_forward_hook(hook)
    with torch.no_grad():
        mod(ids_t, targets=ids_t, seg_id=seg_t, return_qk_max=True)
    h.remove()

    x_att = cap["x"]
    o_pyt = _np(cap["o"])
    hm_pyt = _np(cap["hm"]) if "hm" in cap else None
    x_np = _np(x_att)

    # ---- PyTorch manual attention (same weights/rope/qk-norm, explicit softmax) ----
    with torch.no_grad():
        q = attn.q_proj(x_att).view(B, seq, attn.n_q, attn.d_k).transpose(1, 2)
        k = attn.k_proj(x_att).view(B, seq, attn.n_kv, attn.d_k).transpose(1, 2)
        v = attn.v_proj(x_att).view(B, seq, attn.n_kv, attn.d_k).transpose(1, 2)
        if getattr(attn.cfg, "attn_qk_norm", False):
            q = attn.q_norm(q)
            k = attn.k_norm(k)
        q = attn.rope(q)
        k = attn.rope(k)
        if attn.n_kv != attn.n_q:
            rep = attn.n_q // attn.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q, k.transpose(-2, -1)) * attn.scale
        mask = torch.full((seq, seq), float("-inf"), device=x_att.device)
        mask = torch.triu(mask, diagonal=1)
        probs = torch.softmax(scores + mask, dim=-1)
        ctx = torch.matmul(probs, v)
        man = ctx.transpose(1, 2).reshape(B, seq, attn.n_q * attn.d_k)
        man = attn.o_proj(man)
    o_man = _np(man)

    # ---- ORV same weights / same input ----
    ap = VP.build_arg_parser()
    a = ap.parse_args(orv_args(attn_res=True, hetero=True, qknorm=True))
    cfg = VP._expand_cfg(a)
    cfg["_csa_mod"] = C
    kinds = CLI.layer_kinds(cfg)
    P = CLI.build(cfg, np.random.default_rng(1234))
    w = FP.map_weights(mod, cfg, kinds)
    P = FP.set_orv(P, w)
    del w
    tables = VP.make_rope_tables(cfg, seq)
    cos_g, sin_g = tables["global"]
    L = P["layers"][LID]
    n_q = int(cfg["n_q"])
    d = int(cfg["d"])
    n_kv_attn = int(cfg.get("n_kv_attn", cfg["n_kv"]))
    g_rd = V.rope_rot_dim_cfg(cfg, d // n_q, is_global=True)
    x_orv = T.tensor(np.ascontiguousarray(x_np))
    o_orv, hm_orv = CLI._attention_qk_norm(
        x_orv, L["wq"], L["wk"], L["wv"], L["wo"], L["qn"], L["kn"],
        cos_g, sin_g, g_rd, n_q, n_kv_attn,
        causal=True, lowmem=False, flash=False, return_attn_max=True)
    if isinstance(o_orv, torch.Tensor):
        o_orv_np = o_orv.detach().float().cpu().numpy()
    elif hasattr(o_orv, "to_numpy"):
        o_orv_np = o_orv.to_numpy()
    else:
        o_orv_np = np.asarray(o_orv, np.float32)
    o_orv_np = np.asarray(o_orv_np, np.float32)
    if hm_orv is not None and hasattr(hm_orv, "to_numpy"):
        hm_orv = hm_orv.to_numpy()

    # ---- RoPE table dtype/shape & PyTorch vs ORV ----
    pyt_cos = _np(attn.rope.cos)[0, 0]  # (max_seq, rot_dim)
    pyt_sin = _np(attn.rope.sin)[0, 0]
    orv_cos = _np(cos_g)
    orv_sin = _np(sin_g)
    rope_meta = {
        "pyt_cos_shape": list(pyt_cos.shape), "pyt_sin_shape": list(pyt_sin.shape),
        "orv_cos_shape": list(orv_cos.shape), "orv_sin_shape": list(orv_sin.shape),
        "rot_dim_global": int(g_rd),
        "cos": _st(orv_cos[:seq], pyt_cos[:seq]),
        "sin": _st(orv_sin[:seq], pyt_sin[:seq]),
    }

    out = {
        "round": 22, "config": "d1024/L4/E2/v1024/seq128 B1, attn_res+hetero+qknorm",
        "layer": LID, "layer_kind": kinds[LID],
        "rope_table": rope_meta,
        "attention_out": {
            "orv_vs_pyt_sdpa": _st(o_orv_np, o_pyt),
            "orv_vs_pyt_manual_softmax": _st(o_orv_np, o_man),
            "pyt_manual_vs_pyt_sdpa": _st(o_man, o_pyt),
        },
        "head_max": {
            "pyt": (hm_pyt.tolist() if hm_pyt is not None else None),
            "orv": (np.asarray(hm_orv, np.float32).tolist()
                    if hm_orv is not None else None),
            "rel": (float(np.abs(np.asarray(hm_orv, np.float32) - hm_pyt).max()
                          / max(float(np.abs(hm_pyt).max()), 1e-12))
                    if (hm_pyt is not None and hm_orv is not None) else None),
        },
        "abs_scale": {
            "o_pyt_absmax": float(np.abs(o_pyt).max()),
            "x_absmax": float(np.abs(x_np).max()),
            "scores_absmax": float(np.abs(scores.detach().float().cpu().numpy()).max()),
        },
    }
    print("R22ATTN:" + json.dumps(out, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
