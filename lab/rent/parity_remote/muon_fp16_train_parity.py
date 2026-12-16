# -*- coding: utf-8 -*-
"""混合 Muon+AdamW 两步端到端训练对拍：生产 fp16 NS/fp16 动量 + PyTorch cosine_schedule。

小模型（d128/L2/E2/csa2，faithful 架构，seq64，batch1，accum1）两优化器步：
  A) ns_dtype=fp16, state_dtype=fp16（PyTorch 生产配方）
  B) ns_dtype=fp32, state_dtype=fp32（控制组）
LR 用生产语义 `total=2, warmup=2, base=5.2e-4, min_ratio=.02`；ORV 用
`CosineDecayLR` + `MixedMuonAdamW.lr`，PyT 用 `O.cosine_schedule` + `Trainer.set_lr`
等价缩放。记录每步 loss/CE/aux/gnorm/lr、最终参数与 Muon 动量缓冲差异。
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
from tgai_go.train import v3_pretrain as VP
from tgai_go.train import v3_train_cli as CLI
from tgai_go.train import optim_muon as OM
from tgai_go.train import v3_csa as C
import model_v3 as M
import optim_v3 as O
import faithful_parity as FP
import muon_parity as MP


def run_case(ns_dtype, state_dtype):
    T.set_default_device("cuda")
    rt = T._cuda()
    seq, vocab = 64, 1024
    tcfg = M.TGAIV3Config(
        vocab_size=vocab, d_model=128, n_layers=2, n_heads=4, n_kv_heads=0,
        d_ff=256, max_seq_len=128, n_experts=2, n_activated=2,
        n_shared_experts=1, attn_global_every=2, csa_compress=4,
        csa_latent=32, csa_conv_kernel=3, csa_local_window=0,
        attn_qk_norm=True, tie_embeddings=True, moe_post_norm=True,
        moe_balance="quantile", attn_res_enabled=True, attn_res_block=2,
        pad_token_id=256, hetero_rope=False, rope_theta=500000.0,
        qk_clip_tau=0.0, qk_telemetry_every=1,
        moe_router_z_loss=1e-4, moe_aux_alpha=1e-4)
    torch.manual_seed(1234)
    mod = M.TGAIV3Model(tcfg).cuda()
    mod.train()
    ap = VP.build_arg_parser()
    a = ap.parse_args([
        "--data", "x", "--csa", "2", "--d", "128", "--layers", "2", "--E", "2",
        "--n_q", "4", "--d_ff", "256", "--vocab", str(vocab), "--top_k", "2",
        "--tie-embeddings", "--moe-balance", "quantile", "--pad-id", "256",
        "--z-loss", "1e-4", "--aux-alpha", "1e-4", "--moe-bias-lr", "1e-3",
        "--attn-res", "--attn-res-block", "2", "--moe-post-norm", "--qk-norm",
        "--csa-compress", "4", "--csa-latent", "32", "--csa-local-window", "0",
        "--rope-theta", "500000", "--max-seq", "128"])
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
    tables = VP.make_rope_tables(cfg, seq)
    data = np.random.default_rng(42).integers(0, 256, (2, seq)).astype(np.int32)
    moe_state = {"bias": {}, "scores": {}, "usage": {}}
    base_adamw, base_muon = 5.2e-4, 0.042
    total_steps, warmup, min_ratio = 2, 2, 0.02
    steps = []
    for st in range(total_steps):
        lr = O.cosine_schedule(st, total_steps, warmup, base_adamw, min_ratio)
        opt_o.lr = lr
        for i, o in enumerate(opts_t):
            base = base_muon if i == 0 else base_adamw
            for g in o.param_groups:
                g["lr"] = lr * (base / base_adamw)
        opt_o.zero_grad()
        moe_state["scores"].clear()
        moe_state["usage"].clear()
        row = data[st].reshape(1, -1)
        loss_o, _ = VP.forward_loss(P, cfg, kinds, tables, tables["local"][1],
                                    row, row, None, top_k=2, shared=True,
                                    use_seg=False, moe_state=moe_state)
        lo = float(loss_o.to_numpy().reshape(-1)[0])
        loss_o.backward()
        gno = float(T.clip_grad_norm_(params, 1.0))
        opt_o.step()
        CLI.update_moe_bias(P, cfg, moe_state)
        for o in opts_t:
            o.zero_grad(set_to_none=True)
        row_t = torch.tensor(row.astype(np.int64), device="cuda")
        out = mod(row_t, targets=row_t, seg_id=None, return_qk_max=False)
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
    # 参数/动量缓冲对比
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
                     "rel": float(np.abs(vo - vt).max() / max(float(np.abs(vt).max()), 1e-12))}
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
            st_muon[n] = {"max_abs": float(np.abs(xo.astype(np.float32) - xt.astype(np.float32)).max()),
                          "eq_frac": float((xo == xt).mean()),
                          "ref_max": float(np.abs(xt.astype(np.float32)).max())}
    worst = sorted(wstats.items(), key=lambda kv: -kv[1]["rel"])[:8]
    return {
        "ns_dtype": ns_dtype, "state_dtype": state_dtype,
        "routing_orv": {k: st_o[k] for k in ("muon_tensors", "muon_numel", "adamw_tensors", "adamw_numel")},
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
    out = {
        "A_fp16": run_case("fp16", "fp16"),
        "B_fp32": run_case("fp32", "fp32"),
    }
    print("FP16TRAIN:" + json.dumps(out, ensure_ascii=True))


if __name__ == "__main__":
    main()
