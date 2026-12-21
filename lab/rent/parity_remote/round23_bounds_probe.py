# -*- coding: utf-8 -*-
"""V100 Round 23: 用 PyTorch 的 RoPE 表 / SDPA / softmax 逐项替换 ORV 对应算子，
估计 d1024 全模型 1.5e-6 残差里各算子最多能贡献多少（只做 forward 探针）。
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
import torch.nn.functional as F

import tgai_go.train as T
from tgai_go.train import v3_csa as C
from tgai_go.train import v3_ops as V
from tgai_go.train import v3_pretrain as VP
from tgai_go.train import v3_train_cli as CLI
import model_v3 as M
import faithful_parity as FP
from fwd_ablation_probe import make_tcfg, orv_args


def _arr(x):
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    if hasattr(x, "to_numpy"):
        return x.to_numpy()
    return np.asarray(x, np.float32)


def main():
    T.set_default_device("cuda")
    seq, B = 128, 1
    rng = np.random.default_rng(2026)
    ids = rng.integers(0, 256, (B, seq)).astype(np.int32)
    seg = np.zeros((B, seq), np.int64)
    tcfg = make_tcfg(attn_res=True, hetero=True, qknorm=True)
    torch.manual_seed(1234)
    mod = M.TGAIV3Model(tcfg).cuda(); mod.train()
    ids_t = torch.tensor(ids.astype(np.int64), device="cuda")
    seg_t = torch.tensor(seg.astype(np.int64), device="cuda")
    with torch.no_grad():
        o = mod(ids_t, targets=ids_t, seg_id=seg_t, return_qk_max=True)
        lc = o[1] if isinstance(o, tuple) else o
        au = mod.aux_loss() if hasattr(mod, "aux_loss") else 0.0
        pyt_total = float(lc.detach().float().cpu()) + float(au.detach().float().cpu())

    ap = VP.build_arg_parser(); a = ap.parse_args(orv_args(attn_res=True, hetero=True, qknorm=True))
    cfg = VP._expand_cfg(a); cfg["_csa_mod"] = C; kinds = CLI.layer_kinds(cfg)
    P = CLI.build(cfg, np.random.default_rng(1234)); w = FP.map_weights(mod, cfg, kinds); P = FP.set_orv(P, w); del w

    tables_orv = VP.make_rope_tables(cfg, seq)
    pyt_local_cos = _arr(mod.blocks[0].attn.l_rope.cos)[0, 0, :seq].copy()
    pyt_local_sin = _arr(mod.blocks[0].attn.l_rope.sin)[0, 0, :seq].copy()
    pyt_glob_cos = _arr(mod.blocks[3].attn.rope.cos)[0, 0, :seq].copy()
    pyt_glob_sin = _arr(mod.blocks[3].attn.rope.sin)[0, 0, :seq].copy()
    tables_pyt = {"local": (T.tensor(pyt_local_cos), T.tensor(pyt_local_sin)),
                  "global": (T.tensor(pyt_glob_cos), T.tensor(pyt_glob_sin))}

    def run_loss(tables):
        ms = {"bias": {}, "scores": {}, "usage": {}}
        lo, meta = VP.forward_loss(P, cfg, kinds, tables, tables["local"][1], ids, ids, seg,
                                   top_k=2, shared=True, use_seg=True, moe_state=ms,
                                   include_aux=True, return_qk_max=True)
        return float(lo.to_numpy().reshape(-1)[0]), float(meta.get("aux", 0.0))

    def rel(x, y): return abs(x - y) / max(abs(y), 1e-12)

    res = {"pyt_total": pyt_total}
    base, aux0 = run_loss(tables_orv); res["base"] = {"total": base, "rel": rel(base, pyt_total), "aux": aux0}
    rope, aux1 = run_loss(tables_pyt); res["rope_pyt_tables"] = {"total": rope, "rel": rel(rope, pyt_total), "aux": aux1}

    # wrappers
    saved_sdpa = T.functional.scaled_dot_product_attention
    saved_softmax = T.functional.softmax

    def sdpa_torch(q, k, v, causal=False, attn_mask=None, lowmem=False, **kw):
        qt = torch.from_numpy(np.ascontiguousarray(_arr(q))).cuda()
        kt = torch.from_numpy(np.ascontiguousarray(_arr(k))).cuda()
        vt = torch.from_numpy(np.ascontiguousarray(_arr(v))).cuda()
        if attn_mask is not None:
            mt = torch.from_numpy(np.ascontiguousarray(_arr(attn_mask))).cuda()
            o = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mt, is_causal=False)
        else:
            o = F.scaled_dot_product_attention(qt, kt, vt, is_causal=bool(causal))
        return T.tensor(np.ascontiguousarray(o.cpu().numpy()))

    def softmax_torch(x, axis=-1, **kw):
        t = torch.from_numpy(np.ascontiguousarray(_arr(x))).cuda()
        o = torch.softmax(t, dim=int(axis))
        return T.tensor(np.ascontiguousarray(o.cpu().numpy()))

    T.functional.scaled_dot_product_attention = sdpa_torch
    T.functional.softmax = softmax_torch
    try:
        both, aux2 = run_loss(tables_pyt)
        res["rope_pyt+sdpa+softmax_torch"] = {"total": both, "rel": rel(both, pyt_total), "aux": aux2}
    finally:
        T.functional.scaled_dot_product_attention = saved_sdpa
        T.functional.softmax = saved_softmax

    # CE: replace ORV numpy-fp64 cross_entropy by torch F.cross_entropy on ORV logits
    saved_ce = T.functional.cross_entropy

    def ce_torch(logits, target, ignore_index=-100, **kw):
        lt = torch.from_numpy(np.ascontiguousarray(_arr(logits))).cuda()
        tt = torch.from_numpy(np.ascontiguousarray(_arr(target))).long().cuda()
        o = F.cross_entropy(lt, tt, ignore_index=int(ignore_index))
        return T.tensor(np.asarray(float(o.detach().cpu()), np.float32))

    T.functional.cross_entropy = ce_torch
    try:
        ce_only, aux3 = run_loss(tables_orv)
        res["ce_torch_only"] = {"total": ce_only, "rel": rel(ce_only, pyt_total), "aux": aux3}
    finally:
        T.functional.cross_entropy = saved_ce

    # numpy float32 formula (same as proposed ORV fix; no torch on logits)
    def ce_numpy32(logits, target, ignore_index=-100, **kw):
        lg = np.ascontiguousarray(_arr(logits), np.float32)
        tg = np.asarray(_arr(target), np.int64).reshape(-1)
        rows = np.arange(lg.shape[0])
        m = lg.max(axis=1, keepdims=True)
        ex = np.exp((lg - m).astype(np.float32))
        s = ex.sum(axis=1, keepdims=True, dtype=np.float32)
        lse = (m + np.log(s)).reshape(-1)
        terms = (lse - lg[rows, tg]).astype(np.float32)
        val = np.mean(terms, dtype=np.float32)
        return T.tensor(np.asarray(val, np.float32))

    T.functional.cross_entropy = ce_numpy32
    try:
        ce_np, aux4 = run_loss(tables_orv)
        res["ce_numpy32_only"] = {"total": ce_np, "rel": rel(ce_np, pyt_total), "aux": aux4}
    finally:
        T.functional.cross_entropy = saved_ce
    print("R23BOUNDS:" + json.dumps(res, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
