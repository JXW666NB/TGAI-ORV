# -*- coding: utf-8 -*-
"""CSA 路径多步（真实 seg）ORV↔PyTorch 对拍：生产特性小模型 + 生产优化器/LR 语义。

模型（faithful 全特性）：d128 / 4 层（3 CSA + 1 global，csa=4）/ E2 / n_q4 /
n_kv=1（MQA）/ csa_latent 32 / csa_local_window 32 / SWA 32 / hetero RoPE
(local 10000/1.0, global 160000/0.25) / qk_norm / attn_res block2 / tie /
quantile / moe_post_norm / aux+z 1e-4；qk_clip_tau=0（QK-Clip 已单独对拍）。
数据：seq64、B=2、6 步；偶数步每样本前半 doc0/后半 doc1，奇数步整批同一 doc2
（覆盖 batch 边界同文档，即 Round 11 修的 slot_pos 复位路径）。
优化器：Mixed Muon+AdamW（lr_muon 0.042 / lr 5.2e-4，wd 0.1，momentum 0.95，
match_rms_adamw，NS 5 步）；LR 用 PyT cosine_schedule（total=6, warmup=3,
base 5.2e-4, min_ratio 0.02）；两种精度：
  A) production: ns_dtype=fp16, state_dtype=fp16
  B) strict:     ns_dtype=fp32, state_dtype=fp32
逐 step 记录 loss/CE/aux/gnorm/lr 与最终参数、动量缓冲差异。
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
from tgai_go.train import v3_pretrain as VP
from tgai_go.train import v3_train_cli as CLI
from tgai_go.train import optim_muon as OM
import model_v3 as M
import optim_v3 as O
import faithful_parity as FP
import muon_parity as MP


def run_case(ns_dtype, state_dtype):
    T.set_default_device("cuda")
    seq, vocab, B = 64, 1024, 2
    tcfg = M.TGAIV3Config(
        vocab_size=vocab, d_model=128, n_layers=4, n_heads=4, n_kv_heads=1,
        d_ff=256, max_seq_len=128, n_experts=2, n_activated=2,
        n_shared_experts=1, attn_global_every=4, csa_compress=4,
        csa_latent=32, csa_conv_kernel=3, csa_local_window=32,
        attn_qk_norm=True, tie_embeddings=True, moe_post_norm=True,
        moe_balance="quantile", attn_res_enabled=True, attn_res_block=2,
        pad_token_id=256, hetero_rope=True, rope_theta=10000.0,
        rope_theta_local=10000.0, rope_theta_global=160000.0,
        partial_rotary_global=0.25, partial_rotary_local=1.0,
        sliding_window=32, qk_clip_tau=0.0, qk_telemetry_every=1,
        moe_router_z_loss=1e-4, moe_aux_alpha=1e-4)
    torch.manual_seed(1234)
    mod = M.TGAIV3Model(tcfg).cuda()
    mod.train()
    ap = VP.build_arg_parser()
    a = ap.parse_args([
        "--data", "x", "--csa", "4", "--d", "128", "--layers", "4", "--E", "2",
        "--n_q", "4", "--d_ff", "256", "--vocab", str(vocab), "--top_k", "2",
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
    w = FP.map_weights(mod, cfg, kinds)
    P = FP.set_orv(P, w)
    params = CLI.params_of(P)
    named = VP._named_params_pyt(P)
    mu_o, ad_o, st_o = OM.split_params_for_muon(named)
    mu_t, ad_t, st_t = O.split_params_for_muon(mod)
    sd_pyt = dict(mod.named_parameters())
    opt_o = OM.MixedMuonAdamW(
        mu_o, ad_o, lr_muon=0.042, lr_adamw=5.2e-4, weight_decay=0.1,
        betas=(0.9, 0.95), eps=1e-8, momentum=0.95, ns_steps=5,
        adjust_mode="match_rms_adamw", ns_dtype=ns_dtype, state_dtype=state_dtype)
    opt_o.lr = 5.2e-4
    opts_t, _ = O.build_optimizers(
        mod, lr_muon=0.042, lr_adamw=5.2e-4, weight_decay=0.1,
        betas=(0.9, 0.95), momentum=0.95, ns_steps=5, use_muon=True,
        adjust_mode="match_rms_adamw", ns_dtype=ns_dtype, state_dtype=state_dtype)
    # 数据：6 步；偶数步两文档，奇数步整批同一文档（batch 边界同 doc）
    rng = np.random.default_rng(2026)
    ids_all = rng.integers(0, 256, (6, B, seq)).astype(np.int32)
    seg_all = np.zeros((6, B, seq), np.int64)
    for st in range(6):
        if st % 2 == 0:
            seg_all[st, :, : seq // 2] = 0
            seg_all[st, :, seq // 2:] = 1
        else:
            seg_all[st, :, :] = 2
    tables = VP.make_rope_tables(cfg, seq)
    moe_state = {"bias": {}, "scores": {}, "usage": {}}
    base_adamw, base_muon = 5.2e-4, 0.042
    total_steps, warmup, min_ratio = 6, 3, 0.02
    lr_sched = T.optim.lr_scheduler.CosineDecayLR(
        type("O", (), {"lr": base_adamw})(), total_steps=total_steps,
        warmup_steps=warmup, min_lr_ratio=min_ratio)
    steps = []
    for st in range(total_steps):
        lr = lr_sched.step()
        lr_pyt = O.cosine_schedule(st, total_steps, warmup, base_adamw, min_ratio)
        assert lr == lr_pyt
        opt_o.lr = lr
        for i, o in enumerate(opts_t):
            base = base_muon if i == 0 else base_adamw
            for g in o.param_groups:
                g["lr"] = lr * (base / base_adamw)
        opt_o.zero_grad()
        moe_state["scores"].clear()
        moe_state["usage"].clear()
        ids = ids_all[st]
        seg = seg_all[st]
        loss_o, _ = VP.forward_loss(
            P, cfg, kinds, tables, tables["local"][1], ids, ids, seg,
            top_k=2, shared=True, use_seg=True, moe_state=moe_state)
        lo = float(loss_o.to_numpy().reshape(-1)[0])
        loss_o.backward()
        gno = float(T.clip_grad_norm_(params, 1.0))
        opt_o.step()
        CLI.update_moe_bias(P, cfg, moe_state)
        for o in opts_t:
            o.zero_grad(set_to_none=True)
        ids_t = torch.tensor(ids.astype(np.int64), device="cuda")
        seg_t = torch.tensor(seg.astype(np.int64), device="cuda")
        out = mod(ids_t, targets=ids_t, seg_id=seg_t, return_qk_max=False)
        loss_ce = out[1] if isinstance(out, tuple) else out
        aux = mod.aux_loss() if hasattr(mod, "aux_loss") else 0.0
        total = loss_ce + aux
        lt = float(loss_ce.detach().cpu()) + float(aux.detach().cpu())
        total.backward()
        gnt = float(torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0))
        for o in opts_t:
            o.step()
        if hasattr(mod, "update_moe_bias"):
            mod.update_moe_bias()
        steps.append({"step": st, "lr": lr, "loss_orv": lo, "loss_pyt": lt,
                      "loss_rel": abs(lo - lt) / max(abs(lt), 1e-12),
                      "gnorm_orv": gno, "gnorm_pyt": gnt,
                      "gnorm_rel": abs(gno - gnt) / max(abs(gnt), 1e-12)})
    # 参数/动量对比
    mu_ids = set(id(x) for x in mu_o)
    mu_named = [(n, p) for n, p in named if id(p) in mu_ids]
    ad_ids = set(id(x) for x in ad_o)
    ad_named = [(n, p) for n, p in named if id(p) in ad_ids]
    wstats, missing = {}, []
    for n, p in mu_named + ad_named:
        pn = MP._map_orv_to_pyt_name(n)
        if pn is None or pn not in sd_pyt:
            missing.append(n)
            continue
        vo = MP._np(p)
        vt = MP._np(sd_pyt[pn])
        if n.endswith(".attn.csa_conv.weight"):
            vt = np.flip(vt.reshape(vo.shape[0], -1), axis=1).astype(np.float32)
        elif n.endswith(".attn.csa_gate") or ".attn_res." in n:
            vt = vt.reshape(vo.shape)
        if vo.shape != vt.shape:
            missing.append(n + "(shape)")
            continue
        wstats[n] = {"max_abs": float(np.abs(vo - vt).max()),
                     "rel": float(np.abs(vo - vt).max() /
                                  max(float(np.abs(vt).max()), 1e-12))}
    st_muon = {}
    if opts_t and hasattr(opts_t[0], "state"):
        for i, (n, p) in enumerate(mu_named):
            pn = MP._map_orv_to_pyt_name(n)
            pt = sd_pyt.get(pn)
            if pt is None or pt not in opts_t[0].state:
                continue
            bt = opts_t[0].state[pt].get("momentum_buffer")
            if bt is None:
                continue
            xo = MP._raw(opt_o.muon.buf[i])
            xt = np.asarray(bt.detach().cpu().numpy(),
                            np.float16 if state_dtype == "fp16" else np.float32)
            if state_dtype == "fp16":
                xo = xo.view(np.float16)
            st_muon[n] = {
                "max_abs": float(np.abs(xo.astype(np.float32) - xt.astype(np.float32)).max()),
                "eq_frac": float((xo == xt).mean()),
                "ref_max": float(np.abs(xt.astype(np.float32)).max())}
    worst = sorted(wstats.items(), key=lambda kv: -kv[1]["rel"])[:8]
    return {
        "ns_dtype": ns_dtype, "state_dtype": state_dtype,
        "kinds": kinds,
        "routing": {k: st_o[k] for k in ("muon_tensors", "muon_numel",
                                         "adamw_tensors", "adamw_numel")},
        "steps": steps,
        "weights": {"n": len(wstats), "missing": missing[:10],
                    "max_abs": max([v["max_abs"] for v in wstats.values()] or [0.0]),
                    "max_rel": max([v["rel"] for v in wstats.values()] or [0.0]),
                    "worst": [{"name": k, **v} for k, v in worst]},
        "muon_state": {"n": len(st_muon),
                       "max_abs": max([v["max_abs"] for v in st_muon.values()] or [0.0]),
                       "min_eq_frac": min([v["eq_frac"] for v in st_muon.values()] or [1.0]),
                       "worst": sorted(st_muon.items(), key=lambda kv: -kv[1]["max_abs"])[:5]},
    }


def main():
    out = {"A_fp16": run_case("fp16", "fp16"), "B_fp32": run_case("fp32", "fp32")}
    print("CSAPROD:" + json.dumps(out, ensure_ascii=True))


if __name__ == "__main__":
    main()
