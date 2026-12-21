# -*- coding: utf-8 -*-
"""V100 Round 23: 逐层 hidden residual 增长探针（config B d1024/L4/E2，AttnRes）

目的：Round 22 修完 attention 3D×2D GEMM 后模块误差 5e-7→2e-7，但全模型 loss_rel
仍 ~1.52e-6。这里对拍每层的 h_attn / attn 输出 a / new_partial / h_mlp / mlp 输出 m /
partial，定位残差从哪层、哪半段开始放大。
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
from tgai_go.train import v3_attnres as AR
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
    o = np.asarray(o, np.float32); r = np.asarray(r, np.float32)
    d = np.abs(o - r); den = max(float(np.abs(r).max()), 1e-12)
    return {"max_abs": float(d.max()), "max_rel": float(d.max() / den),
            "mean_abs": float(d.mean()), "eq_frac": float((o == r).mean()),
            "rms": float(np.sqrt(np.mean(r * r))),
            "rel_rms": float(np.sqrt(np.mean((o - r) ** 2)) / max(float(np.sqrt(np.mean(r * r))), 1e-12))}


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

    cap = {"x0": None, "layers": [{} for _ in range(len(mod.blocks))]}
    h0 = mod.embed.register_forward_hook(lambda m, i, o: cap.__setitem__("x0", o.detach().clone()))
    hooks = []
    nL = len(mod.blocks)
    for i in range(nL):
        def ha(m, inp, out, i=i):
            cap["layers"][i]["attn_in"] = inp[0].detach().clone()
            cap["layers"][i]["attn_o"] = (out[0].detach().clone() if isinstance(out, tuple)
                                          else out.detach().clone())
        def hf(m, inp, out, i=i):
            cap["layers"][i]["ffn_o"] = out.detach().clone()
        def har(m, inp, out, i=i):
            cap["layers"][i]["h_attn"] = out.detach().clone()
        def hmr(m, inp, out, i=i):
            cap["layers"][i]["h_mlp"] = out.detach().clone()
        hooks.append(mod.blocks[i].attn.register_forward_hook(ha))
        hooks.append(mod.blocks[i].ffn.register_forward_hook(hf))
        hooks.append(mod.attn_res_proj[i].register_forward_hook(har))
        hooks.append(mod.mlp_res_proj[i].register_forward_hook(hmr))
    with torch.no_grad():
        mod(ids_t, targets=ids_t, seg_id=seg_t, return_qk_max=True)
    h0.remove()
    for h in hooks:
        h.remove()

    # ---- PyTorch partial 重建（严格同 TGAIV3Model.forward AttnRes 循环） ----
    bs = max(1, tcfg.attn_res_block)
    x0p = _np(cap["x0"])
    partial = cap["x0"].clone()
    blocks = []
    pre = {"x0": x0p, "layers": []}
    for i in range(nL):
        c = cap["layers"][i]
        h_attn = c["h_attn"]; a = c["attn_o"]
        newp = partial + a
        if (i + 1) % bs == 0:
            blocks.append(newp)
        h_mlp = c["h_mlp"]; m = c["ffn_o"]
        xnew = newp + m
        pre["layers"].append({
            "h_attn": _np(h_attn), "a": _np(a), "newp": _np(newp),
            "h_mlp": _np(h_mlp), "m": _np(m), "xnew": _np(xnew)})
        partial = xnew

    # ---- ORV：monkeypatch run_attn_res_layers 记录同样 6 个量 ----
    orig_run = AR.run_attn_res_layers
    rec = {}

    def run_capture(x, layers, attn_res, mlp_res, block_size=2):
        partial_o = x
        blocks_o = []
        out = []
        for i, (ap, mp) in enumerate(layers):
            w, gw = attn_res[i]
            h = AR.block_attn_res(blocks_o, partial_o, w, gw)
            a = ap(h)
            newp = partial_o + a
            if (i + 1) % int(block_size) == 0:
                blocks_o.append(newp)
            h2 = AR.block_attn_res(blocks_o, newp, *mlp_res[i])
            m = mp(h2)
            xnew = newp + m
            out.append({"h_attn": _np(h), "a": _np(a), "newp": _np(newp),
                        "h_mlp": _np(h2), "m": _np(m), "xnew": _np(xnew)})
            partial_o = xnew
        rec["layers"] = out
        rec["x0"] = _np(x)
        return partial_o

    AR.run_attn_res_layers = run_capture
    try:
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
        ms = {"bias": {}, "scores": {}, "usage": {}}
        loss_o, meta = VP.forward_loss(
            P, cfg, kinds, tables, tables["local"][1], ids, ids, seg,
            top_k=2, shared=True, use_seg=True, moe_state=ms,
            include_aux=True, return_qk_max=True)
        loss_val = float(loss_o.to_numpy().reshape(-1)[0])
    finally:
        AR.run_attn_res_layers = orig_run

    out = {"round": 23, "config": "d1024/L4/E2/seq128 B1 attn_res(bs2)+hetero+qknorm",
           "orv_loss_total": loss_val, "x0": _st(rec["x0"], pre["x0"]), "layers": []}
    for i in range(nL):
        o = rec["layers"][i]; p = pre["layers"][i]
        row = {}
        for k in ("h_attn", "a", "newp", "h_mlp", "m", "xnew"):
            row[k] = {kk: _st(o[k], p[k])[kk] for kk in ("max_abs", "max_rel", "rel_rms", "eq_frac")}
        out["layers"].append(row)
        print("LAYER", i, json.dumps(row, ensure_ascii=True), flush=True)
    print("R23LAYERS:" + json.dumps(out, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
