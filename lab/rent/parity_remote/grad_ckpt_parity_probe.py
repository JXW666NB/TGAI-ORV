# -*- coding: utf-8 -*-
"""Round 34b: gradient checkpoint parity (small CSA prod model, PyT sorted, fp32).

PyT: model.gradient_checkpointing=True (same forward/backward recompute).
ORV: cfg["grad_ckpt"]=True. Compare loss_total, gnorm, per-param grads vs no-ckpt."""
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


def st(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    d = np.abs(a - b)
    return {"max_abs": float(d.max()), "max_rel": float(d.max() / max(float(np.abs(b).max()), 1e-12)),
            "eq_frac": float((d == 0).mean())}


def run_pyt(ckpt):
    torch.manual_seed(1234)
    mod = M.TGAIV3Model(make_tcfg("sorted", 0)).cuda()
    mod.train()
    mod.gradient_checkpointing = bool(ckpt)
    ids, seg = data()
    it = torch.tensor(ids.astype(np.int64), device="cuda"); sg = torch.tensor(seg.astype(np.int64), device="cuda")
    out = mod(it, targets=it, seg_id=sg, return_qk_max=False)
    lce = out[1] if isinstance(out, tuple) else out
    aux = mod.aux_loss() if hasattr(mod, "aux_loss") else 0.0
    total = lce + aux
    total.backward()
    gnt = float(torch.nn.utils.clip_grad_norm_(list(mod.parameters()), 1e30))
    g = {n: (None if p.grad is None else p.grad.detach().float().cpu().numpy().copy())
         for n, p in mod.named_parameters()}
    outj = {"loss_total": float(total.detach().float().cpu()), "gnorm": gnt,
            "grads": {k: v for k, v in g.items() if v is not None}}
    del mod; torch.cuda.empty_cache()
    return outj


def run_orv(ckpt):
    T.set_default_device("cuda")
    cfg, kinds, P = build_orv()
    if ckpt:
        cfg["grad_ckpt"] = True
        cfg["grad_ckpt_layers"] = 0
    ids, seg = data()
    tables = VP.make_rope_tables(cfg, 64)
    ms = {"bias": {}, "scores": {}, "usage": {}}
    loss, _ = VP.forward_loss(P, cfg, kinds, tables, tables["local"][1], ids, ids, seg,
                             top_k=2, shared=True, use_seg=True, moe_state=ms,
                             include_aux=True, return_qk_max=False)
    lt = float(loss.to_numpy().reshape(-1)[0])
    loss.backward()
    gn = float(T.clip_grad_norm_(CLI.params_of(P), 1e30))
    named = VP._named_params_pyt(P)
    g = {}
    for n, p in named:
        pn = MP._map_orv_to_pyt_name(n)
        if pn is None or getattr(p, "grad", None) is None:
            continue
        vo = _np(p.grad); vt = g[pn] if pn in g else None
        g[pn] = vo
    outj = {"loss_total": lt, "gnorm": gn, "grads": g}
    return outj


def cmp_grads(a, b):
    stt = {}
    for k in a:
        if k in b and a[k].shape == b[k].shape:
            stt[k] = st(a[k], b[k])
    worst = sorted(stt.items(), key=lambda kv: -kv[1]["max_abs"])[:8]
    return {"n": len(stt), "max_abs": max([v["max_abs"] for v in stt.values()] or [0.0]),
            "max_rel": max([v["max_rel"] for v in stt.values()] or [0.0]),
            "mean_eq": float(np.mean([v["eq_frac"] for v in stt.values()] or [0.0])),
            "worst": [{"name": k, **v} for k, v in worst]}


def main():
    T.set_default_device("cuda")
    p0 = run_pyt(False); p1 = run_pyt(True)
    o0 = run_orv(False); o1 = run_orv(True)
    out = {"pyt_nockpt": {"loss": p0["loss_total"], "gnorm": p0["gnorm"]},
           "pyt_ckpt": {"loss": p1["loss_total"], "gnorm": p1["gnorm"]},
           "orv_nockpt": {"loss": o0["loss_total"], "gnorm": o0["gnorm"]},
           "orv_ckpt": {"loss": o1["loss_total"], "gnorm": o1["gnorm"]},
           "pyt_ckpt_vs_nockpt": {"loss_rel": abs(p1["loss_total"] - p0["loss_total"]) / abs(p0["loss_total"]),
                                  "gnorm_rel": abs(p1["gnorm"] - p0["gnorm"]) / p0["gnorm"],
                                  "grads": cmp_grads(p1["grads"], p0["grads"])},
           "orv_ckpt_vs_nockpt": {"loss_rel": abs(o1["loss_total"] - o0["loss_total"]) / abs(o0["loss_total"]),
                                   "gnorm_rel": abs(o1["gnorm"] - o0["gnorm"]) / o0["gnorm"],
                                   "grads": cmp_grads(o1["grads"], o0["grads"])},
           "orv_ckpt_vs_pyt_ckpt": {"loss_rel": abs(o1["loss_total"] - p1["loss_total"]) / abs(p1["loss_total"]),
                                     "gnorm_rel": abs(o1["gnorm"] - p1["gnorm"]) / p1["gnorm"],
                                     "grads": cmp_grads(o1["grads"], p1["grads"])},
           "orv_nockpt_vs_pyt_nockpt": {"loss_rel": abs(o0["loss_total"] - p0["loss_total"]) / abs(p0["loss_total"]),
                                         "gnorm_rel": abs(o0["gnorm"] - p0["gnorm"]) / p0["gnorm"],
                                         "grads": cmp_grads(o0["grads"], p0["grads"])}}
    print("R34CKPT:" + json.dumps(out, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
