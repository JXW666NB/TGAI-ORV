# -*- coding: utf-8 -*-
"""Round 31: ORV MoE top-k dispatch vs PyTorch `moe_impl='sorted'` step0 grad parity.

PyTorch sorted = flatten (token,slot) -> one stable argsort by expert -> contiguous
expert slices -> index_copy(sorter) -> view(N,k,D).sum(1).  ORV old moe_topk_orv
dispatched per slot separately; here we compare ORV to PyT sorted on the small
CSA model used by prod_recipe_audit (d128/L4/E2/seq64 B2)."""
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
import muon_parity as MP
from prod_recipe_audit import make_tcfg, data, build_orv


def _np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x.to_numpy() if hasattr(x, "to_numpy") else x, np.float32)


def _st(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    d = np.abs(a - b)
    return {"max_abs": float(d.max()),
            "max_rel": float(d.max() / max(float(np.abs(b).max()), 1e-12)),
            "eq_frac": float((d == 0).mean()),
            "ref_max": float(np.abs(b).max())}


def main():
    T.set_default_device("cuda")
    ids, seg = data()
    ids_t = torch.tensor(ids.astype(np.int64), device="cuda")
    seg_t = torch.tensor(seg.astype(np.int64), device="cuda")

    # PyTorch sorted
    torch.manual_seed(1234)
    mod = M.TGAIV3Model(make_tcfg("sorted", 0)).cuda()
    mod.train()
    out = mod(ids_t, targets=ids_t, seg_id=seg_t, return_qk_max=False)
    loss_ce = out[1] if isinstance(out, tuple) else out
    aux = mod.aux_loss() if hasattr(mod, "aux_loss") else 0.0
    total = loss_ce + aux
    ptotal = float(total.detach().float().cpu())
    total.backward()
    gnt = float(torch.nn.utils.clip_grad_norm_(list(mod.parameters()), 1e30))
    grad_t = {n: None if p.grad is None else p.grad.detach().float().cpu().numpy().copy()
              for n, p in mod.named_parameters()}
    del mod
    torch.cuda.empty_cache()

    # ORV
    cfg, kinds, P = build_orv()
    tables = VP.make_rope_tables(cfg, 64)
    ms = {"bias": {}, "scores": {}, "usage": {}}
    loss_o, meta = VP.forward_loss(
        P, cfg, kinds, tables, tables["local"][1], ids, ids, seg,
        top_k=2, shared=True, use_seg=True, moe_state=ms,
        include_aux=True, return_qk_max=False)
    ototal = float(loss_o.to_numpy().reshape(-1)[0])
    loss_o.backward()
    gno = float(T.clip_grad_norm_(CLI.params_of(P), 1e30))

    named = VP._named_params_pyt(P)
    stats, missing = {}, []
    for n, p in named:
        pn = MP._map_orv_to_pyt_name(n)
        if pn is None or pn not in grad_t or grad_t[pn] is None:
            missing.append(n)
            continue
        g = getattr(p, "grad", None)
        if g is None:
            missing.append(n + "(nograd)")
            continue
        vo = _np(g); vt = grad_t[pn]
        if n.endswith(".attn.csa_conv.weight"):
            vt = np.flip(vt.reshape(vo.shape[0], -1), axis=1).astype(np.float32)
        elif n.endswith(".attn.csa_gate") or ".attn_res." in n:
            vt = vt.reshape(vo.shape)
        if vo.shape != vt.shape:
            missing.append(n + "(shape)")
            continue
        stats[n] = _st(vo, vt)
    worst = sorted(stats.items(), key=lambda kv: -kv[1]["max_rel"])[:10]
    cats = {}
    for k, v in stats.items():
        cat = ("ffn" if ".ffn." in k else
               "router" if "router" in k else
               "attn_res" if ".attn_res." in k else "attn")
        c = cats.setdefault(cat, {"n": 0, "max_abs": 0.0, "max_rel": 0.0, "eq_sum": 0.0})
        c["n"] += 1; c["eq_sum"] += v["eq_frac"]
        c["max_abs"] = max(c["max_abs"], v["max_abs"])
        c["max_rel"] = max(c["max_rel"], v["max_rel"])
    for c in cats.values():
        c["mean_eq_frac"] = c.pop("eq_sum") / max(1, c["n"])
    outj = {
        "loss_total": {"pyt": ptotal, "orv": ototal,
                       "rel": abs(ototal - ptotal) / max(abs(ptotal), 1e-12)},
        "gnorm": {"pyt": gnt, "orv": gno,
                  "rel": abs(gno - gnt) / max(abs(gnt), 1e-12)},
        "grads": {"n": len(stats), "missing": missing[:15],
                  "max_abs": max([v["max_abs"] for v in stats.values()] or [0.0]),
                  "max_rel": max([v["max_rel"] for v in stats.values()] or [0.0]),
                  "mean_eq_frac": float(np.mean([v["eq_frac"] for v in stats.values()] or [0.0])),
                  "worst": [{"name": k, **v} for k, v in worst],
                  "cats": cats},
    }
    print("R31MOESORTED:" + json.dumps(outj, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
