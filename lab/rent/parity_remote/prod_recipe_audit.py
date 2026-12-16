# -*- coding: utf-8 -*-
"""生产配方差距审计（小模型 CSA 全特性，2 步）：

对照 PyTorch `train_v3.py` 生产日志：精度 fp16（autocast+GradScaler）、
Muon NS=fp16/state=fp16、moe_impl=sorted、ce_chunk=512、grad_ckpt=1。
本脚本量化：
  A) PyT moe_impl sorted vs mask（是否逐位等价）；
  B) PyT ce_chunk=32 vs 0（tokens=128，强制分块）；
  C) PyT amp fp16（autocast+GradScaler）vs fp32；
  D) ORV fp32 vs PyT fp32（含 ce_chunk 对拍）；
  E) ORV `T.amp_on(fp16)`（GEMM-only，激活 fp32）vs PyT amp fp16 → 生产 AMP 差距。
"""
import json
import math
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
from tgai_go.train import optim_muon as OM
import model_v3 as M
import optim_v3 as O
import faithful_parity as FP
import muon_parity as MP


def _np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x.cpu().to_numpy(), np.float32)


def make_tcfg(moe_impl="mask", ce_chunk=0):
    return M.TGAIV3Config(
        vocab_size=1024, d_model=128, n_layers=4, n_heads=4, n_kv_heads=1,
        d_ff=256, max_seq_len=128, n_experts=2, n_activated=2,
        n_shared_experts=1, attn_global_every=4, csa_compress=4,
        csa_latent=32, csa_conv_kernel=3, csa_local_window=32,
        attn_qk_norm=True, tie_embeddings=True, moe_post_norm=True,
        moe_balance="quantile", attn_res_enabled=True, attn_res_block=2,
        pad_token_id=256, hetero_rope=True, rope_theta=10000.0,
        rope_theta_local=10000.0, rope_theta_global=160000.0,
        partial_rotary_global=0.25, partial_rotary_local=1.0,
        sliding_window=32, qk_clip_tau=0.0, qk_telemetry_every=1,
        moe_router_z_loss=1e-4, moe_aux_alpha=1e-4,
        moe_impl=moe_impl, ce_chunk=ce_chunk)


def data():
    rng = np.random.default_rng(2026)
    ids = rng.integers(0, 256, (2, 64)).astype(np.int32)
    seg = np.zeros((2, 64), np.int64)
    seg[:, :32] = 0
    seg[:, 32:] = 1
    return ids, seg


def run_pyt(amp="fp32", moe_impl="mask", ce_chunk=0):
    tcfg = make_tcfg(moe_impl, ce_chunk)
    torch.manual_seed(1234)
    mod = M.TGAIV3Model(tcfg).cuda()
    mod.train()
    opts, _ = O.build_optimizers(
        mod, lr_muon=0.042, lr_adamw=5.2e-4, weight_decay=0.1,
        betas=(0.9, 0.95), momentum=0.95, ns_steps=5, use_muon=True,
        adjust_mode="match_rms_adamw", ns_dtype="fp16", state_dtype="fp16")
    scaler = torch.amp.GradScaler("cuda") if amp == "fp16" else None
    ids, seg = data()
    ids_t = torch.tensor(ids.astype(np.int64), device="cuda")
    seg_t = torch.tensor(seg.astype(np.int64), device="cuda")
    steps = []
    for st in range(2):
        lr = O.cosine_schedule(st, 2, 1, 5.2e-4, 0.02)
        for i, o in enumerate(opts):
            base = 0.042 if i == 0 else 5.2e-4
            for g in o.param_groups:
                g["lr"] = lr * (base / 5.2e-4)
            o.zero_grad(set_to_none=True)
        if amp == "fp16":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = mod(ids_t, targets=ids_t, seg_id=seg_t, return_qk_max=False)
                loss_ce = out[1] if isinstance(out, tuple) else out
                aux = mod.aux_loss() if hasattr(mod, "aux_loss") else 0.0
            total = loss_ce.float() + aux.float()
            lt = float(loss_ce.detach().float().cpu()) + float(aux.detach().float().cpu())
            scaler.scale(total).backward()
            for o in opts:
                scaler.unscale_(o)
            gnt = float(torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0))
            for o in opts:
                scaler.step(o)
            scaler.update()
        else:
            out = mod(ids_t, targets=ids_t, seg_id=seg_t, return_qk_max=False)
            loss_ce = out[1] if isinstance(out, tuple) else out
            aux = mod.aux_loss() if hasattr(mod, "aux_loss") else 0.0
            total = loss_ce + aux
            lt = float(loss_ce.detach().cpu()) + float(aux.detach().cpu())
            total.backward()
            gnt = float(torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0))
            for o in opts:
                o.step()
        mod.update_moe_bias()
        steps.append({"step": st, "lr": lr, "loss": lt, "gnorm": gnt})
    w = {n: _np(p) for n, p in mod.named_parameters()}
    return {"steps": steps, "weights": w,
            "scaler_scale": (scaler.get_scale() if scaler is not None else None)}


def _orv_weights(P, named):
    out = {}
    for n, p in named:
        pn = MP._map_orv_to_pyt_name(n)
        if pn is None:
            continue
        vo = _np(p)
        if n.endswith(".attn.csa_conv.weight"):
            vt = np.flip(vo.reshape(vo.shape[0], -1), axis=1).astype(np.float32)
            out[pn] = vt
        else:
            out[pn] = vo
    return out


def _orv_named(P):
    named = VP._named_params_pyt(P)
    return named


def build_orv():
    ap = VP.build_arg_parser()
    a = ap.parse_args([
        "--data", "x", "--csa", "4", "--d", "128", "--layers", "4", "--E", "2",
        "--n_q", "4", "--d_ff", "256", "--vocab", "1024", "--top_k", "2",
        "--tie-embeddings", "--moe-balance", "quantile", "--pad-id", "256",
        "--z-loss", "1e-4", "--aux-alpha", "1e-4", "--moe-bias-lr", "1e-3",
        "--attn-res", "--attn-res-block", "2", "--moe-post-norm", "--qk-norm",
        "--n-kv-heads", "1", "--csa-compress", "4", "--csa-latent", "32",
        "--csa-local-window", "32", "--sliding-window", "32",
        "--rope-theta", "10000", "--hetero-rope", "--rope-theta-global", "160000",
        "--rope-theta-local", "10000", "--partial-rotary-global", "0.25",
        "--partial-rotary-local", "1.0", "--max-seq", "128"])
    cfg = VP._expand_cfg(a)
    cfg["_csa_mod"] = C
    kinds = CLI.layer_kinds(cfg)
    P = CLI.build(cfg, np.random.default_rng(1234))
    # 与 PyT 同初始权重：用 PyT mask/fp32 初始模型映射
    torch.manual_seed(1234)
    mod0 = M.TGAIV3Model(make_tcfg()).cuda()
    w = FP.map_weights(mod0, cfg, kinds)
    P = FP.set_orv(P, w)
    del mod0
    torch.cuda.empty_cache()
    return cfg, kinds, P


def run_orv(amp_gemm=False, ce_chunk=0):
    T.set_default_device("cuda")
    cfg, kinds, P = build_orv()
    T.amp_off()
    if amp_gemm:
        T.amp_on(dtype="fp16", weight_cache=True)
    params = CLI.params_of(P)
    named = _orv_named(P)
    mu_o, ad_o, _ = OM.split_params_for_muon(named)
    opt = OM.MixedMuonAdamW(
        mu_o, ad_o, lr_muon=0.042, lr_adamw=5.2e-4, weight_decay=0.1,
        betas=(0.9, 0.95), eps=1e-8, momentum=0.95, ns_steps=5,
        adjust_mode="match_rms_adamw", ns_dtype="fp16", state_dtype="fp16")
    ids, seg = data()
    tables = VP.make_rope_tables(cfg, 64)
    moe_state = {"bias": {}, "scores": {}, "usage": {}}
    steps = []
    for st in range(2):
        lr = O.cosine_schedule(st, 2, 1, 5.2e-4, 0.02)
        opt.lr = lr
        opt.zero_grad()
        moe_state["scores"].clear()
        moe_state["usage"].clear()
        loss_o, _ = VP.forward_loss(
            P, cfg, kinds, tables, tables["local"][1], ids, ids, seg,
            top_k=2, shared=True, use_seg=True, moe_state=moe_state,
            ce_chunk=ce_chunk)
        lo = float(loss_o.to_numpy().reshape(-1)[0])
        loss_o.backward()
        if amp_gemm:
            T.amp_invalidate()
        gno = float(T.clip_grad_norm_(params, 1.0))
        opt.step()
        CLI.update_moe_bias(P, cfg, moe_state)
        steps.append({"step": st, "lr": lr, "loss": lo, "gnorm": gno})
    w = _orv_weights(P, named)
    T.amp_off()
    return {"steps": steps, "weights": w}


def wdiff(wa, wb):
    keys = [k for k in wa if k in wb and wa[k].shape == wb[k].shape]
    mx = mr = es = 0.0
    worst = None
    for k in keys:
        d = np.abs(wa[k].astype(np.float32) - wb[k].astype(np.float32))
        m = float(d.max())
        r = m / max(float(np.abs(wb[k]).max()), 1e-12)
        es += float((wa[k] == wb[k]).mean())
        if m > mx:
            mx, worst = m, k
        mr = max(mr, r)
    return {"n": len(keys), "max_abs": mx, "max_rel": mr,
            "mean_eq_frac": es / max(1, len(keys)), "worst": worst,
            "missing": [k for k in wa if k not in wb]}


def main():
    runs = {}
    runs["pyt_fp32_mask"] = run_pyt("fp32", "mask", 0)
    runs["pyt_fp32_sorted"] = run_pyt("fp32", "sorted", 0)
    runs["pyt_fp32_sorted_ce32"] = run_pyt("fp32", "sorted", 32)
    runs["pyt_amp16_sorted_ce32"] = run_pyt("fp16", "sorted", 32)
    runs["orv_fp32"] = run_orv(False, 0)
    runs["orv_fp32_ce32"] = run_orv(False, 32)
    runs["orv_amp_gemm_ce32"] = run_orv(True, 32)
    pairs = [
        ("A_pyt_sorted_vs_mask", "pyt_fp32_sorted", "pyt_fp32_mask"),
        ("B_pyt_ce32_vs_ce0", "pyt_fp32_sorted_ce32", "pyt_fp32_sorted"),
        ("C_pyt_amp16_vs_fp32", "pyt_amp16_sorted_ce32", "pyt_fp32_sorted_ce32"),
        ("D_orv_fp32_vs_pyt_fp32", "orv_fp32", "pyt_fp32_mask"),
        ("D2_orv_ce32_vs_pyt_ce32", "orv_fp32_ce32", "pyt_fp32_sorted_ce32"),
        ("E_orv_amp_vs_pyt_amp16", "orv_amp_gemm_ce32", "pyt_amp16_sorted_ce32"),
        ("E2_orv_amp_vs_pyt_fp32", "orv_amp_gemm_ce32", "pyt_fp32_sorted_ce32"),
    ]
    out = {"runs": {k: {"steps": v["steps"], "scaler_scale": v.get("scaler_scale")}
                    for k, v in runs.items()},
           "pairs": {}}
    for name, ka, kb in pairs:
        a, b = runs[ka], runs[kb]
        out["pairs"][name] = {
            "steps": [{"step": s0["step"],
                       "loss_rel": abs(s0["loss"] - s1["loss"]) / max(abs(s1["loss"]), 1e-12),
                       "gnorm_rel": abs(s0["gnorm"] - s1["gnorm"]) / max(abs(s1["gnorm"]), 1e-12)}
                      for s0, s1 in zip(a["steps"], b["steps"])],
            "weights": wdiff(a["weights"], b["weights"])}
    print("PRODAUDIT:" + json.dumps(out, ensure_ascii=True))


if __name__ == "__main__":
    main()
