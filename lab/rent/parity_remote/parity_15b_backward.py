# -*- coding: utf-8 -*-
"""Round 29: 1.5B 生产预设（save_v3_1_5b）低负载 step0 **forward+backward** 对拍。
PyT fp32: loss_ce + aux -> total.backward(); gnorm; per-param grads.
ORV fp32: forward_loss(include_aux=True) -> backward(); gnorm; per-param grads.
内存策略：PyT 先前向+反向；先映射 ORV 权重；把 PyT 梯度搬到 CPU 后删 PyT 模型，
再跑 ORV 前向+反向并逐参数比较。"""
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
import model_v3 as M
import faithful_parity as FP
import muon_parity as MP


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
    seq = 128
    tcfg = M.preset("save_v3_1_5b")
    tcfg.max_seq_len = 1024
    torch.manual_seed(1234)
    t0 = time.time()
    mod = M.TGAIV3Model(tcfg).cuda()
    mod.train()
    t_build_pyt = time.time() - t0
    rng = np.random.default_rng(2026)
    ids = rng.integers(0, 256, (1, seq)).astype(np.int32)
    seg = np.zeros((1, seq), np.int64)
    ids_t = torch.tensor(ids.astype(np.int64), device="cuda")
    seg_t = torch.tensor(seg.astype(np.int64), device="cuda")

    # ---- PyTorch fp32 forward + backward ----
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    out = mod(ids_t, targets=ids_t, seg_id=seg_t, return_qk_max=False)
    loss_ce = out[1] if isinstance(out, tuple) else out
    aux = mod.aux_loss() if hasattr(mod, "aux_loss") else 0.0
    total = loss_ce + aux
    p_ce = float(loss_ce.detach().float().cpu())
    p_aux = float(aux.detach().float().cpu())
    p_total = float(total.detach().float().cpu())
    t_pyt_fwd = time.time() - t0
    t0 = time.time()
    total.backward()
    t_pyt_bwd = time.time() - t0
    gnt = float(torch.nn.utils.clip_grad_norm_(list(mod.parameters()), 1e30))
    peak_pyt_bwd = float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2)
    t0 = time.time()
    grad_t = {}
    for n, p in mod.named_parameters():
        grad_t[n] = None if p.grad is None else p.grad.detach().float().cpu().numpy().copy()
    t_grad_cpu = time.time() - t0

    # ---- build ORV P / map weights while PyT model still exists ----
    ap = VP.build_arg_parser()
    a = ap.parse_args(["--data", "x", "--preset", "save_v3_1_5b",
                       "--seq", str(seq), "--max-seq", "1024"])
    VP.apply_preset(a, "save_v3_1_5b")
    a.max_seq = 1024
    cfg = VP._expand_cfg(a)
    cfg["_csa_mod"] = C
    kinds = CLI.layer_kinds(cfg)
    t0 = time.time()
    P = CLI.build(cfg, np.random.default_rng(1234))
    w = FP.map_weights(mod, cfg, kinds)
    P = FP.set_orv(P, w)
    t_map = time.time() - t0
    del w
    del mod
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    # ---- ORV fp32 forward + backward ----
    tables = VP.make_rope_tables(cfg, seq)
    moe_state = {"bias": {}, "scores": {}, "usage": {}}
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    loss_o, meta = VP.forward_loss(
        P, cfg, kinds, tables, tables["local"][1], ids, ids, seg,
        top_k=2, shared=True, use_seg=True, moe_state=moe_state,
        include_aux=True, return_qk_max=False)
    t_orv_fwd = time.time() - t0
    o_total = float(loss_o.to_numpy().reshape(-1)[0])
    o_aux = float(meta.get("aux", 0.0))
    t0 = time.time()
    loss_o.backward()
    t_orv_bwd = time.time() - t0
    params = CLI.params_of(P)
    gno = float(T.clip_grad_norm_(params, 1e30))
    peak_orv_bwd = float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2)

    named = VP._named_params_pyt(P)
    gstats, missing = {}, []
    miss_kind = {"map": 0, "pyt_none": 0, "orv_none": 0, "shape": 0}
    orv_nonzero_when_pyt_none = 0
    pyt_none_examples = []
    for n, p in named:
        pn = MP._map_orv_to_pyt_name(n)
        if pn is None or pn not in grad_t:
            miss_kind["map"] += 1
            missing.append(n + "(map)")
            continue
        if grad_t[pn] is None:
            miss_kind["pyt_none"] += 1
            g = getattr(p, "grad", None)
            if g is not None:
                gnz = int(np.count_nonzero(_np(g)))
                if gnz:
                    orv_nonzero_when_pyt_none += 1
            if len(pyt_none_examples) < 12:
                pyt_none_examples.append(n)
            continue
        g = getattr(p, "grad", None)
        if g is None:
            miss_kind["orv_none"] += 1
            missing.append(n + "(orv_none)")
            continue
        vo = _np(g)
        vt = grad_t[pn]
        if n.endswith(".attn.csa_conv.weight"):
            vt = np.flip(vt.reshape(vo.shape[0], -1), axis=1).astype(np.float32)
        elif n.endswith(".attn.csa_gate") or ".attn_res." in n:
            vt = vt.reshape(vo.shape)
        if vo.shape != vt.shape:
            miss_kind["shape"] += 1
            missing.append(n + "(shape)")
            continue
        stt = _st(vo, vt)
        stt["rel_to_gnorm"] = stt["max_abs"] / max(abs(gnt), 1e-12)
        gstats[n] = stt
    worst = sorted(gstats.items(), key=lambda kv: -kv[1]["max_rel"])[:12]
    significant = {k: v for k, v in gstats.items() if v["ref_max"] >= 1e-6}
    worst_sig = sorted(significant.items(), key=lambda kv: -kv[1]["max_rel"])[:12]
    worst_abs = sorted(gstats.items(), key=lambda kv: -kv[1]["max_abs"])[:8]

    def rel(a_, b_):
        return abs(a_ - b_) / max(abs(b_), 1e-12)

    outj = {
        "seq": seq, "batch": 1, "mode": "fp32",
        "loss_ce": {"pyt": p_ce, "orv": o_total - o_aux},
        "loss_total": {"pyt": p_total, "orv": o_total, "rel": rel(o_total, p_total)},
        "aux": {"pyt": p_aux, "orv": o_aux, "rel": rel(o_aux, p_aux)},
        "gnorm": {"pyt": gnt, "orv": gno, "rel": rel(gno, gnt)},
        "grads": {"n": len(gstats), "missing_count": len(missing),
                  "miss_kind": miss_kind, "pyt_none_examples": pyt_none_examples,
                  "orv_nonzero_when_pyt_none": orv_nonzero_when_pyt_none,
                  "missing": missing[:20],
                  "max_abs": max([v["max_abs"] for v in gstats.values()] or [0.0]),
                  "max_rel": max([v["max_rel"] for v in gstats.values()] or [0.0]),
                  "max_abs_over_gnorm": max([v["max_abs"] for v in gstats.values()] or [0.0]) / max(abs(gnt), 1e-12),
                  "mean_eq_frac": float(np.mean([v["eq_frac"] for v in gstats.values()] or [0.0])),
                  "n_significant_refmax_ge_1e-6": len(significant),
                  "worst": [{"name": k, **v} for k, v in worst],
                  "worst_significant": [{"name": k, **v} for k, v in worst_sig],
                  "worst_abs": [{"name": k, **v} for k, v in worst_abs]},
        "timing": {"build_pyt_s": t_build_pyt, "pyt_fwd_s": t_pyt_fwd, "pyt_bwd_s": t_pyt_bwd,
                   "grad_cpu_s": t_grad_cpu, "map_orv_s": t_map,
                   "orv_fwd_s": t_orv_fwd, "orv_bwd_s": t_orv_bwd},
        "peak_mb": {"pyt_bwd": peak_pyt_bwd, "orv_bwd": peak_orv_bwd},
    }
    print("PARITY15BBWD:" + json.dumps(outj, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
