# -*- coding: utf-8 -*-
"""Round 36: 1.5B save_v3_1_5b **seq1024** 2-step parity: grad_ckpt=1, ce_chunk=512, PyT sorted, strict fp32 NS/state.

B=1, seq=128, two different batches (rng default_rng(2026)); same seed/init.
PyT: forward(loss_ce+aux) -> backward -> clip_grad_norm_(1.0) -> step -> update_moe_bias.
ORV: same with MixedMuonAdamW (ns_dtype=fp32, state_dtype=fp32), lr=O.cosine_schedule.
Records per-step loss_ce/aux/loss_total/gnorm/lr and final per-param weights diff.
"""
import gc
import json
import os
import sys
import time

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
from tgai_go.train import optim_muon as OM
import model_v3 as M
import optim_v3 as O
import faithful_parity as FP
import muon_parity as MP


def _np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x.to_numpy() if hasattr(x, "to_numpy") else x, np.float32)


def _wstats(vo, vt):
    d = np.abs(np.asarray(vo, np.float32) - np.asarray(vt, np.float32))
    return {"max_abs": float(d.max()),
            "max_rel": float(d.max() / max(float(np.abs(vt).max()), 1e-12)),
            "eq_frac": float((d == 0).mean())}


def main():
    T.set_default_device("cuda")
    steps = 2
    seq, B = 1024, 1
    base_muon, base_adamw = 0.042, 5.2e-4
    ns_dtype = state_dtype = "fp32"
    tcfg = M.preset("save_v3_1_5b")
    tcfg.max_seq_len = 1024
    tcfg.moe_impl = "sorted"          # production _train.log setting
    tcfg.ce_chunk = 512               # production _train.log setting
    rng = np.random.default_rng(2026)
    ids_all = rng.integers(0, 256, (steps, B, seq)).astype(np.int32)
    seg_all = np.zeros((steps, B, seq), np.int64)

    # ---------------- PyTorch: 2 steps ----------------
    torch.manual_seed(1234)
    t0 = time.time()
    mod = M.TGAIV3Model(tcfg).cuda()
    mod.train()
    mod.gradient_checkpointing = True   # production grad_ckpt=1
    t_build = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    opts_t, _ = O.build_optimizers(
        mod, lr_muon=base_muon, lr_adamw=base_adamw, weight_decay=0.1,
        betas=(0.9, 0.95), momentum=0.95, ns_steps=5, use_muon=True,
        adjust_mode="match_rms_adamw", ns_dtype=ns_dtype, state_dtype=state_dtype)
    pyt_steps = []
    for st in range(steps):
        lr = O.cosine_schedule(st, steps, 1, base_adamw, 0.02)
        for i, o in enumerate(opts_t):
            base = base_muon if i == 0 else base_adamw
            for g in o.param_groups:
                g["lr"] = lr * (base / base_adamw)
        for o in opts_t:
            o.zero_grad(set_to_none=True)
        ids_t = torch.tensor(ids_all[st].astype(np.int64), device="cuda")
        seg_t = torch.tensor(seg_all[st].astype(np.int64), device="cuda")
        t0 = time.time()
        out = mod(ids_t, targets=ids_t, seg_id=seg_t, return_qk_max=False)
        loss_ce = out[1] if isinstance(out, tuple) else out
        aux = mod.aux_loss() if hasattr(mod, "aux_loss") else 0.0
        total = loss_ce + aux
        lce = float(loss_ce.detach().float().cpu())
        laux = float(aux.detach().float().cpu())
        ltot = float(total.detach().float().cpu())
        total.backward()
        t_fb = time.time() - t0
        gnt = float(torch.nn.utils.clip_grad_norm_(list(mod.parameters()), 1.0))
        t0 = time.time()
        for o in opts_t:
            o.step()
        mod.update_moe_bias()
        t_opt = time.time() - t0
        pyt_steps.append({"step": st, "lr": lr, "loss_ce": lce, "aux": laux,
                          "loss_total": ltot, "gnorm": gnt,
                          "t_fb": t_fb, "t_opt": t_opt})
        print("PYT", pyt_steps[-1], flush=True)

    t0 = time.time()
    final_w = {n: p.detach().float().cpu().clone() for n, p in mod.named_parameters()}
    t_savew = time.time() - t0
    peak_pyt = float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2)
    # drop loop refs (out/total/optimizer) before freeing PyTorch GPU memory
    del mod, opts_t, out, loss_ce, aux, total, ids_t, seg_t, o, g
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    print("FREED_AFTER_PYT", round(torch.cuda.memory_allocated() / 2**30, 2),
          round(torch.cuda.memory_reserved() / 2**30, 2), flush=True)

    # ---------------- ORV: fresh init weights (same seed), 2 steps ----------------
    ap = VP.build_arg_parser()
    a = ap.parse_args(["--data", "x", "--preset", "save_v3_1_5b",
                       "--seq", str(seq), "--max-seq", "1024"])
    VP.apply_preset(a, "save_v3_1_5b")
    a.max_seq = 1024
    cfg = VP._expand_cfg(a)
    cfg["_csa_mod"] = C
    cfg["grad_ckpt"] = True
    cfg["grad_ckpt_layers"] = 0
    kinds = CLI.layer_kinds(cfg)
    torch.manual_seed(1234)
    mod2 = M.TGAIV3Model(tcfg).cuda()
    t0 = time.time()
    P = CLI.build(cfg, np.random.default_rng(1234))
    w = FP.map_weights(mod2, cfg, kinds)
    P = FP.set_orv(P, w)
    t_map = time.time() - t0
    del w, mod2
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    named = VP._named_params_pyt(P)
    mu_o, ad_o, st_o = OM.split_params_for_muon(named)
    opt_o = OM.MixedMuonAdamW(
        mu_o, ad_o, lr_muon=base_muon, lr_adamw=base_adamw, weight_decay=0.1,
        betas=(0.9, 0.95), eps=1e-8, momentum=0.95, ns_steps=5,
        adjust_mode="match_rms_adamw", ns_dtype=ns_dtype, state_dtype=state_dtype)
    params = CLI.params_of(P)
    tables = VP.make_rope_tables(cfg, seq)
    moe_state = {"bias": {}, "scores": {}, "usage": {}}
    orv_steps = []
    for st in range(steps):
        lr = O.cosine_schedule(st, steps, 1, base_adamw, 0.02)
        opt_o.lr = lr
        opt_o.zero_grad()
        moe_state["scores"].clear()
        moe_state["usage"].clear()
        t0 = time.time()
        loss_o, meta = VP.forward_loss(
            P, cfg, kinds, tables, tables["local"][1], ids_all[st], ids_all[st],
            seg_all[st], top_k=2, shared=True, use_seg=True, moe_state=moe_state,
            include_aux=True, return_qk_max=False, ce_chunk=512)
        lo = float(loss_o.to_numpy().reshape(-1)[0])
        laux = float(meta.get("aux", 0.0))
        loss_o.backward()
        t_fb = time.time() - t0
        gno = float(T.clip_grad_norm_(params, 1.0))
        t0 = time.time()
        opt_o.step()
        CLI.update_moe_bias(P, cfg, moe_state)
        t_opt = time.time() - t0
        orv_steps.append({"step": st, "lr": lr, "loss_total": lo,
                          "aux": laux, "loss_ce": lo - laux, "gnorm": gno,
                          "t_fb": t_fb, "t_opt": t_opt})
        print("ORV", orv_steps[-1], flush=True)
    peak_orv = float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2)

    # ---------------- weight diff ----------------
    wstats, missing = {}, []
    for n, p in named:
        pn = MP._map_orv_to_pyt_name(n)
        if pn is None or pn not in final_w:
            missing.append(n)
            continue
        vo = _np(p); vt = final_w[pn].numpy()
        if n.endswith(".attn.csa_conv.weight"):
            vt = np.flip(vt.reshape(vo.shape[0], -1), axis=1).astype(np.float32)
        elif n.endswith(".attn.csa_gate") or ".attn_res." in n:
            vt = vt.reshape(vo.shape)
        if vo.shape != vt.shape:
            missing.append(n + "(shape)")
            continue
        wstats[n] = _wstats(vo, vt)
    worst = sorted(wstats.items(), key=lambda kv: -kv[1]["max_rel"])[:12]
    cats = {}
    for k, v in wstats.items():
        cat = ("embed" if ("embed" in k or "lm_head" in k) else
               "attn_res" if ".attn_res." in k else
               "attn" if ".attn." in k else
               "ffn" if ".ffn." in k else "norm")
        c = cats.setdefault(cat, {"n": 0, "max_abs": 0.0, "max_rel": 0.0, "eq_sum": 0.0})
        c["n"] += 1; c["eq_sum"] += v["eq_frac"]
        c["max_abs"] = max(c["max_abs"], v["max_abs"])
        c["max_rel"] = max(c["max_rel"], v["max_rel"])
    for c in cats.values():
        c["mean_eq_frac"] = c.pop("eq_sum") / max(1, c["n"])
    emb_info = None
    for n, p in named:
        if n == "embed.weight":
            vo = _np(p); vt = final_w.get("embed.weight")
            if vt is not None:
                vt = vt.numpy()
                d = np.abs(vo - vt).max(axis=1)
                top = np.argsort(-d)[:8]
                touched = np.unique(ids_all)
                emb_info = {"shape": list(vo.shape),
                            "rows_diff": int((d > 0).sum()),
                            "top_rows": [int(x) for x in top],
                            "top_row_maxabs": [float(d[x]) for x in top],
                            "touched_rows": int(len(touched)),
                            "touched_row_maxabs": float(d[touched].max()),
                            "pad_row_maxabs": float(d[256]) if d.shape[0] > 256 else None}

    outj = {"steps": steps, "seq": seq, "batch": B,
            "ns_dtype": ns_dtype, "state_dtype": state_dtype, "grad_ckpt": True, "ce_chunk": 512,
            "pyt_steps": pyt_steps, "orv_steps": orv_steps,
            "weights": {"n": len(wstats), "missing": missing[:12],
                        "max_abs": max([v["max_abs"] for v in wstats.values()] or [0.0]),
                        "max_rel": max([v["max_rel"] for v in wstats.values()] or [0.0]),
                        "mean_eq_frac": float(np.mean([v["eq_frac"] for v in wstats.values()] or [0.0])),
                        "worst": [{"name": k, **v} for k, v in worst],
                        "cats": cats, "embed_info": emb_info},
            "peak_mb": {"pyt": peak_pyt, "orv": peak_orv},
            "timing": {"build_pyt": t_build, "map_orv": t_map, "save_final_w": t_savew}}
    print("PARITY15BMS_SEQ1024:" + json.dumps(outj, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()

