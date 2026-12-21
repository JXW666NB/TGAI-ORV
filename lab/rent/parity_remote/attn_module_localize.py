# -*- coding: utf-8 -*-
"""V100 Round 22b: attention 模块内部逐段归因 + CSA 模块对拍（2026-12-21）

在 Round 22（GlobalAttention 模块输出 ORV vs PyT rel~6e-7）基础上：
  A. 全局层：
     - 用 PyTorch RoPE 表跑 ORV，隔离 RoPE 表 1-ulp 贡献
     - ORV → q_proj / q_norm / RoPE / v / SDPA / context / o_proj 分段对拍
     - 同一组 q/k/v 下：ORV SDPA vs PyTorch SDPA vs PyTorch manual softmax
  B. CSA 层（layer 0）：ORV csa_forward vs PyTorch CompressedSparseAttention 模块输出
全部 fp32、seq=128/B=1、d=1024/L4/E2、attn_res+hetero+qknorm。
"""
import json
import os
import sys
import math

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\orv_work\orv_1036\python")
sys.path.insert(0, r"D:\TGAI-V3-1.5B\03_src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn.functional as F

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
    o = np.asarray(o, np.float32)
    r = np.asarray(r, np.float32)
    d = np.abs(o - r)
    den = max(float(np.abs(r).max()), 1e-12)
    return {"max_abs": float(d.max()), "max_rel": float(d.max() / den),
            "mean_abs": float(d.mean()), "eq_frac": float((o == r).mean()),
            "shape": list(o.shape)}


def _rope_apply(x, cos, sin, rd):
    """PyTorch-style partial RoPE（交错配对，同 RotaryPositionEmbedding._rotate_half）."""
    xr = x[..., :rd]
    rest = x[..., rd:]
    rot = torch.empty_like(xr)
    rot[..., ::2] = -xr[..., 1::2]
    rot[..., 1::2] = xr[..., ::2]
    out = torch.cat([xr * cos + rot * sin, rest], dim=-1)
    return out


def main():
    T.set_default_device("cuda")
    seq, B = 128, 1
    rng = np.random.default_rng(2026)
    ids = rng.integers(0, 256, (B, seq)).astype(np.int32)
    seg = np.zeros((B, seq), np.int64)

    tcfg = make_tcfg(attn_res=True, hetero=True, qknorm=True)
    torch.manual_seed(1234)
    mod = M.TGAIV3Model(tcfg).cuda()
    mod.train()
    ids_t = torch.tensor(ids.astype(np.int64), device="cuda")
    seg_t = torch.tensor(seg.astype(np.int64), device="cuda")

    cap = {}

    def mk_hook(name, lid):
        def hook(m, inp, out):
            cap[name] = {"x": inp[0].detach().clone()}
            if isinstance(out, tuple):
                cap[name]["o"] = out[0].detach().clone()
            else:
                cap[name]["o"] = out.detach().clone()
        return hook

    h0 = mod.blocks[0].attn.register_forward_hook(mk_hook("csa0", 0))
    h3 = mod.blocks[3].attn.register_forward_hook(mk_hook("g3", 3))
    with torch.no_grad():
        mod(ids_t, targets=ids_t, seg_id=seg_t, return_qk_max=True)
    h0.remove(); h3.remove()

    attn = mod.blocks[3].attn
    x_att = cap["g3"]["x"]
    o_pyt = _np(cap["g3"]["o"])
    x_np = _np(x_att)

    # ---- ORV objects ----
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
    cos_l, sin_l = tables["local"]
    L = P["layers"][3]
    n_q = int(cfg["n_q"]); d = int(cfg["d"])
    n_kv = int(cfg.get("n_kv_attn", cfg["n_kv"]))
    g_rd = V.rope_rot_dim_cfg(cfg, d // n_q, is_global=True)

    # ---- A1: ORV with PyTorch RoPE tables ----
    x_orv = T.tensor(np.ascontiguousarray(x_np))
    o_orv, _ = CLI._attention_qk_norm(
        x_orv, L["wq"], L["wk"], L["wv"], L["wo"], L["qn"], L["kn"],
        cos_g, sin_g, g_rd, n_q, n_kv, causal=True, lowmem=False, flash=False,
        return_attn_max=True)
    o_orv_pytrope, _ = CLI._attention_qk_norm(
        T.tensor(np.ascontiguousarray(x_np)),
        L["wq"], L["wk"], L["wv"], L["wo"], L["qn"], L["kn"],
        T.tensor(_np(attn.rope.cos)[0, 0, :seq].copy()),
        T.tensor(_np(attn.rope.sin)[0, 0, :seq].copy()),
        g_rd, n_q, n_kv, causal=True, lowmem=False, flash=False, return_attn_max=True)
    o_orv = _np(o_orv); o_orv_pytrope = _np(o_orv_pytrope)

    # ---- PyTorch q/k/v + manual attention (PyT rope) ----
    with torch.no_grad():
        q0 = attn.q_proj(x_att).view(B, seq, attn.n_q, attn.d_k).transpose(1, 2)
        k0 = attn.k_proj(x_att).view(B, seq, attn.n_kv, attn.d_k).transpose(1, 2)
        v0 = attn.v_proj(x_att).view(B, seq, attn.n_kv, attn.d_k).transpose(1, 2)
        qn = attn.q_norm(q0); kn = attn.k_norm(k0)
        qr = attn.rope(qn); kr = attn.rope(kn)
        # ORV rope tables applied in PyTorch
        orv_cos_t = torch.from_numpy(_np(cos_g)[:seq].copy()).cuda().view(1, 1, seq, g_rd)
        orv_sin_t = torch.from_numpy(_np(sin_g)[:seq].copy()).cuda().view(1, 1, seq, g_rd)
        qr_orv = _rope_apply(qn, orv_cos_t, orv_sin_t, g_rd)
        kr_orv = _rope_apply(kn, orv_cos_t, orv_sin_t, g_rd)
        rep = attn.n_q // attn.n_kv
        kri = kr.repeat_interleave(rep, dim=1); vi = v0.repeat_interleave(rep, dim=1)
        scores = torch.matmul(qr, kri.transpose(-2, -1)) * attn.scale
        mask = torch.triu(torch.full((seq, seq), float("-inf"), device=x_att.device), diagonal=1)
        probs = torch.softmax(scores + mask, dim=-1)
        ctx_man = torch.matmul(probs, vi)  # [B,H,T,Dh]
        o_man = _np(attn.o_proj(ctx_man.transpose(1, 2).reshape(B, seq, attn.n_q * attn.d_k)))
        # SDPA on the same PyT qr/ kri/ vi
        ctx_sdpa = F.scaled_dot_product_attention(qr, kri, vi, is_causal=True)
        o_sdpa = _np(attn.o_proj(ctx_sdpa.transpose(1, 2).reshape(B, seq, attn.n_q * attn.d_k)))
        # PyTorch q_proj via explicit mm (compare nn.Linear/F.linear path)
        q_mm = (x_att @ attn.q_proj.weight.T).view(B, seq, attn.n_q, attn.d_k).transpose(1, 2)
        # PyTorch manual attention with ORV RoPE tables
        kri_o = kr_orv.repeat_interleave(rep, dim=1)
        sc_o2 = torch.matmul(qr_orv, kri_o.transpose(-2, -1)) * attn.scale
        pr_o2 = torch.softmax(sc_o2 + mask, dim=-1)
        ctx_o2 = torch.matmul(pr_o2, vi)
        o_man_orvrope = _np(attn.o_proj(
            ctx_o2.transpose(1, 2).reshape(B, seq, attn.n_q * attn.d_k)))

    # ---- ORV intermediates (same ops as _attention_qk_norm) ----
    x_orv_cmp = _np(x_orv)
    # 与修后的 _attention_qk_norm 一致：先扁平 2D 再投影（3D×2D 会走 sgemm 差 ~5e-7）
    _qx2 = x_orv.reshape(B * seq, int(L["wq"].shape[1]))
    wq_fresh = T.tensor(np.ascontiguousarray(_np(L["wq"])))
    q_fresh = _qx2 @ wq_fresh.transpose(0, 1)
    q_fresh_np = np.asarray(_np(q_fresh)).reshape(B, seq, n_q, d // n_q).transpose(0, 2, 1, 3)
    q_o = (_qx2 @ L["wq"].transpose(0, 1)).reshape(B, seq, n_q, d // n_q).transpose(1, 2)
    k_o = (_qx2 @ L["wk"].transpose(0, 1)).reshape(B, seq, n_kv, d // n_q).transpose(1, 2)
    v_o = (_qx2 @ L["wv"].transpose(0, 1)).reshape(B, seq, n_kv, d // n_q).transpose(1, 2)
    qn_o = V.rmsnorm_orv(q_o, L["qn"])
    kn_o = V.rmsnorm_orv(k_o, L["kn"])
    c_g = cos_g.reshape(1, 1, seq, g_rd); s_g = sin_g.reshape(1, 1, seq, g_rd)
    qr_o4 = V.v3_rope_partial(qn_o, c_g, s_g, g_rd)
    kr_o4 = V.v3_rope_partial(kn_o, c_g, s_g, g_rd)
    # GQA interleaved repeat for ORV
    krep = T.cat([kr_o4[:, h:h + 1] for h in range(n_kv) for _ in range(n_q // n_kv)], dim=1)
    vrep = T.cat([v_o[:, h:h + 1] for h in range(n_kv) for _ in range(n_q // n_kv)], dim=1)
    # ORV SDPA on ORV q/k/v
    ctx_orv_sdpa = T.functional.scaled_dot_product_attention(qr_o4, krep, vrep, causal=True)
    # PyTorch SDPA / manual on ORV q/k/v (same values)
    def to_torch(x):
        return torch.from_numpy(np.ascontiguousarray(_np(x))).cuda()
    q_o_t = to_torch(qr_o4); krep_t = to_torch(krep); vrep_t = to_torch(vrep)
    ctx_pt_sdpa_on_orv = F.scaled_dot_product_attention(q_o_t, krep_t, vrep_t, is_causal=True)
    sc_o = torch.matmul(q_o_t, krep_t.transpose(-2, -1)) * float(1.0 / math.sqrt(d // n_q))
    pr_o = torch.softmax(sc_o + mask, dim=-1)
    ctx_pt_man_on_orv = torch.matmul(pr_o, vrep_t)

    def _ctx_np(x): return _np(x)
    inter = {
        "x_orv_vs_pt": _st(x_orv_cmp, x_np),
        "q_proj_orv_fresh_vs_pt_mm": _st(q_fresh_np, _np(q_mm)),
        "q_proj_orv_fresh_vs_orv": _st(q_fresh_np, _np(q_o)),
        "wq_weight": _st(_np(L["wq"]), _np(attn.q_proj.weight)),
        "q_proj_pt_mm_vs_linear": _st(_np(q_mm), _np(q0)),
        "q_proj_orv_vs_pt_mm": _st(_np(q_o), _np(q_mm)),
        "q_proj": _st(_np(q_o), _np(q0)),
        "k_proj": _st(_np(k_o), _np(k0)),
        "v_proj": _st(_np(v_o), _np(v0)),
        "q_norm": _st(_np(qn_o), _np(qn)),
        "k_norm": _st(_np(kn_o), _np(kn)),
        "q_rope_orvtable_vs_pyt": _st(_np(qr_o4), _np(qr)),
        "k_rope_orvtable_vs_pyt": _st(_np(kr_o4), _np(kr)),
        "q_rope_pyt_vs_pyt_orvtable": _st(_np(qr_orv), _np(qr)),
    }
    # context / SDPA comparisons (same q,k,v values on both sides)
    inter.update({
        "ctx_orv_sdpa_vs_pt_sdpa_same_orv_qkv": _st(_np(ctx_orv_sdpa), _ctx_np(ctx_pt_sdpa_on_orv)),
        "ctx_orv_sdpa_vs_pt_manual_same_orv_qkv": _st(_np(ctx_orv_sdpa), _ctx_np(ctx_pt_man_on_orv)),
        "ctx_pt_sdpa_vs_pt_manual_same_orv_qkv": _st(_ctx_np(ctx_pt_sdpa_on_orv), _ctx_np(ctx_pt_man_on_orv)),
        "ctx_orv_vs_pt_softmax_using_pytrope": _st(_np(ctx_orv_sdpa), _np(ctx_sdpa)),
    })

    # ---- B: CSA layer 0 module output ----
    csa_orv = None
    try:
        csac = cfg.get("csa_cfg")
        plan = C.make_plan(csac, B, seq, seg=seg)
        Lc = P["layers"][0]
        x_csa = T.tensor(np.ascontiguousarray(_np(cap["csa0"]["x"])))
        csa_orv = C.csa_forward(x_csa, Lc["csa"], plan, cos_l, sin_l)
        csa_orv_np = _np(csa_orv)
        csa_pyt = _np(cap["csa0"]["o"])
        csa_cmp = _st(csa_orv_np, csa_pyt)
    except Exception as e:
        csa_cmp = {"error": repr(e)[:500]}

    out = {
        "round": "22b",
        "config": "d1024/L4/E2/v1024/seq128 B1, attn_res+hetero+qknorm",
        "global_attn": {
            "orv_vs_pyt_sdpa": _st(o_orv, o_pyt),
            "orv_pytrope_vs_pyt_sdpa": _st(o_orv_pytrope, o_pyt),
            "orv_pytrope_vs_orv": _st(o_orv_pytrope, o_orv),
            "pyt_manual_vs_pyt_sdpa": _st(o_man, o_pyt),
            "pyt_sdpa_on_pyt_qkv_vs_pyt_module": _st(o_sdpa, o_pyt),
            "pyt_manual_orvrope_vs_pyt_manual": _st(o_man_orvrope, o_man),
            "pyt_manual_orvrope_vs_pyt_sdpa": _st(o_man_orvrope, o_pyt),
        },
        "intermediates": inter,
        "csa_layer0": csa_cmp,
    }
    print("DBG_WQ:", type(L["wq"]).__name__, "shape", tuple(L["wq"].shape),
          "lazyT", getattr(L["wq"], "_lazy_T", None) is not None,
          "repr", repr(L["wq"])[:160], flush=True)
    print("R22LOC:" + json.dumps(out, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
