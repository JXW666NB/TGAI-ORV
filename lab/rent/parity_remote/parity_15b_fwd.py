# -*- coding: utf-8 -*-
"""1.5B 生产配置（save_v3_1_5b）低负载前向对拍（B=1, seq=128, fp32；forward-only）。

目的：在不触发满负载/训练的前提下，首次给出 1.5B 生产架构上
  - PyT fp32 loss/aux/qk_max
  - PyT amp fp16（autocast，forward-only）loss/aux/qk_max
  - ORV fp32（preset save_v3_1_5b, max_seq=1024, NS 无关）loss/aux/qk_max
的实测对比，量化 1.5B 上 AMP fp16 的前向差异与 ORV↔PyT fp32 前向差异。

⚠ 低负载、单样本、仅前向；不启动训练/不 backward/不建优化器。
"""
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


def _np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x, np.float32)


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

    # PyT fp32 forward
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        out = mod(ids_t, targets=ids_t, seg_id=seg_t, return_qk_max=True)
        loss_ce = out[1] if isinstance(out, tuple) else out
        aux = mod.aux_loss() if hasattr(mod, "aux_loss") else 0.0
        qk = _np(mod._qk_max)
        peak_pyt_fp32 = float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2)
    t_pyt_fp32 = time.time() - t0
    pyt_fp32 = {"loss_ce": float(loss_ce.detach().float().cpu()),
                "loss_total": float(loss_ce.detach().float().cpu()) + float(aux.detach().float().cpu()),
                "aux": float(aux.detach().float().cpu()), "qk_max": qk,
                "sec": t_pyt_fp32, "peak_alloc_mb": peak_pyt_fp32}

    # PyT amp fp16 forward（forward-only；autocast 与 train_v3.py 生产路径一致）
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        out = mod(ids_t, targets=ids_t, seg_id=seg_t, return_qk_max=True)
        loss_ce16 = out[1] if isinstance(out, tuple) else out
        aux16 = mod.aux_loss() if hasattr(mod, "aux_loss") else 0.0
        qk16 = _np(mod._qk_max)
        peak_pyt_amp = float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2)
    t_pyt_amp = time.time() - t0
    pyt_amp16 = {"loss_ce": float(loss_ce16.detach().float().cpu()),
                 "loss_total": float(loss_ce16.detach().float().cpu()) + float(aux16.detach().float().cpu()),
                 "aux": float(aux16.detach().float().cpu()), "qk_max": qk16,
                 "sec": t_pyt_amp, "peak_alloc_mb": peak_pyt_amp}
    torch.cuda.empty_cache()

    # ORV cfg/P：preset save_v3_1_5b + max_seq=1024；先映射权重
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
    # 释放 PyT 模型后再跑 ORV 前向（降低峰值显存）
    del mod
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    tables = VP.make_rope_tables(cfg, seq)
    moe_state = {"bias": {}, "scores": {}, "usage": {}}
    # 注意：ORV forward_loss 默认 include_aux=True（loss = CE + aux）；PyT 的
    # out[1] 是 CE-only、aux 单独返回。这里分别跑 include_aux=False 取 CE、
    # include_aux=True 取 loss_total/aux/qk_max，避免把 aux 重复相加。
    t0 = time.time()
    loss_o, _meta_ce = VP.forward_loss(
        P, cfg, kinds, tables, tables["local"][1], ids, ids, seg,
        top_k=2, shared=True, use_seg=True, moe_state=moe_state,
        include_aux=False, return_qk_max=True)
    torch.cuda.synchronize()
    t_orv_ce = time.time() - t0
    t0 = time.time()
    loss_ot, meta = VP.forward_loss(
        P, cfg, kinds, tables, tables["local"][1], ids, ids, seg,
        top_k=2, shared=True, use_seg=True, moe_state=moe_state,
        include_aux=True, return_qk_max=True)
    torch.cuda.synchronize()
    t_orv_all = time.time() - t0
    ce_o = float(loss_o.to_numpy().reshape(-1)[0])
    lt_o = float(loss_ot.to_numpy().reshape(-1)[0])
    aux_o = float(meta.get("aux", 0.0))
    qk_o = np.asarray(meta.get("qk_max"), np.float32)
    orv = {"loss_ce": ce_o, "loss_total": lt_o, "aux": aux_o,
           "qk_max": qk_o, "sec": t_orv_ce + t_orv_all}

    def _loss_rel(a_, b_):
        return abs(a_ - b_) / max(abs(b_), 1e-12)

    def _qk_st(a_, b_):
        d = np.abs(a_ - b_)
        return {"max_abs": float(d.max()), "max_rel": float(d.max() / max(float(np.abs(b_).max()), 1e-12))}

    out = {
        "seq": seq, "batch": 1, "config": {"n_layers": int(tcfg.n_layers),
        "d_model": int(tcfg.d_model), "n_experts": int(tcfg.n_experts),
        "n_activated": int(tcfg.n_activated), "vocab_size": int(tcfg.vocab_size),
        "max_seq_len": 1024, "attn_global_every": int(tcfg.attn_global_every),
        "csa_compress": int(tcfg.csa_compress)},
        "pyt_fp32": {"loss_ce": pyt_fp32["loss_ce"], "loss_total": pyt_fp32["loss_total"],
                     "aux": pyt_fp32["aux"], "sec": t_pyt_fp32,
                     "peak_alloc_mb": pyt_fp32["peak_alloc_mb"]},
        "pyt_amp16": {"loss_ce": pyt_amp16["loss_ce"], "loss_total": pyt_amp16["loss_total"],
                      "aux": pyt_amp16["aux"], "sec": t_pyt_amp,
                      "peak_alloc_mb": pyt_amp16["peak_alloc_mb"]},
        "orv_fp32": {"loss_ce": orv["loss_ce"], "loss_total": orv["loss_total"],
                     "aux": orv["aux"], "sec": orv["sec"]},
        "compare": {
            "pyt_amp16_vs_pyt_fp32": {
                "loss_ce_rel": _loss_rel(pyt_amp16["loss_ce"], pyt_fp32["loss_ce"]),
                "loss_total_rel": _loss_rel(pyt_amp16["loss_total"], pyt_fp32["loss_total"]),
                "aux_rel": _loss_rel(pyt_amp16["aux"], pyt_fp32["aux"]),
                "qk": _qk_st(pyt_amp16["qk_max"], pyt_fp32["qk_max"])},
            "orv_fp32_vs_pyt_fp32": {
                "loss_ce_rel": _loss_rel(orv["loss_ce"], pyt_fp32["loss_ce"]),
                "loss_total_rel": _loss_rel(orv["loss_total"], pyt_fp32["loss_total"]),
                "aux_rel": _loss_rel(orv["aux"], pyt_fp32["aux"]),
                "qk": _qk_st(qk_o, pyt_fp32["qk_max"])},
            "orv_fp32_vs_pyt_amp16": {
                "loss_ce_rel": _loss_rel(orv["loss_ce"], pyt_amp16["loss_ce"]),
                "loss_total_rel": _loss_rel(orv["loss_total"], pyt_amp16["loss_total"]),
                "aux_rel": _loss_rel(orv["aux"], pyt_amp16["aux"]),
                "qk": _qk_st(qk_o, pyt_amp16["qk_max"])}},
        "timing": {"build_pyt_s": t_build_pyt, "map_orv_s": t_map},
    }
    print("PARITY15BFWD:" + json.dumps(out, ensure_ascii=True))


if __name__ == "__main__":
    main()
