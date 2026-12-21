# -*- coding: utf-8 -*-
"""V100 Round 22c: MoE MLP 模块逐段对拍（d1024/L4/E2/seq128 B1，config B）

Round 22 发现 3D×2D GEMM 差并修了 attention（模块误差 5e-7→2e-7），
但 d1024 总 loss_rel 仍 ~1.52e-6 —— 接着按 Round 20 审计里较大的 MoE MLP 找。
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
from tgai_go.train import v3_moe as MOE
from tgai_go.train import v3_ops as V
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
    o = np.asarray(o, np.float32).reshape(np.asarray(r).shape)
    r = np.asarray(r, np.float32)
    d = np.abs(o - r)
    den = max(float(np.abs(r).max()), 1e-12)
    return {"max_abs": float(d.max()), "max_rel": float(d.max() / den),
            "mean_abs": float(d.mean()), "eq_frac": float((o == r).mean()),
            "shape": list(r.shape)}


def main():
    T.set_default_device("cuda")
    seq, B = 128, 1
    LID = 0
    rng = np.random.default_rng(2026)
    ids = rng.integers(0, 256, (B, seq)).astype(np.int32)
    seg = np.zeros((B, seq), np.int64)

    tcfg = make_tcfg(attn_res=True, hetero=True, qknorm=True)
    torch.manual_seed(1234)
    mod = M.TGAIV3Model(tcfg).cuda()
    mod.train()
    ids_t = torch.tensor(ids.astype(np.int64), device="cuda")
    seg_t = torch.tensor(seg.astype(np.int64), device="cuda")

    cap = {}

    def h_ln2(m, inp, out):
        cap["h_in"] = inp[0].detach().clone()
        cap["hn"] = out.detach().clone()

    def h_ffn(m, inp, out):
        cap["ffn_in"] = inp[0].detach().clone()
        cap["ffn_o"] = out.detach().clone()

    h1 = mod.blocks[LID].ln2.register_forward_hook(h_ln2)
    h2 = mod.blocks[LID].ffn.register_forward_hook(h_ffn)
    with torch.no_grad():
        mod(ids_t, targets=ids_t, seg_id=seg_t, return_qk_max=True)
    h1.remove(); h2.remove()

    hn = cap["hn"]                 # (1,128,1024) = ln2(h)
    xf = hn.reshape(-1, hn.shape[-1])
    ffn = mod.blocks[LID].ffn
    N, D = xf.shape

    ap = VP.build_arg_parser()
    a = ap.parse_args(orv_args(attn_res=True, hetero=True, qknorm=True))
    cfg = VP._expand_cfg(a)
    cfg["_csa_mod"] = C
    kinds = CLI.layer_kinds(cfg)
    P = CLI.build(cfg, np.random.default_rng(1234))
    w = FP.map_weights(mod, cfg, kinds)
    P = FP.set_orv(P, w)
    del w
    L = P["layers"][LID]
    xf_o = T.tensor(np.ascontiguousarray(_np(xf)))
    hn_o3 = T.tensor(np.ascontiguousarray(_np(hn)))

    res = {"config": "d1024/L4/E2/seq128 B1", "layer": LID}

    # ---- shared expert / post-norm weights ----
    with torch.no_grad():
        sh_t = ffn.shared_experts[0](xf)
        sh_o = V.situ_glu_orv(xf_o, L["S1"], L["S2"], L["S3"])
    res["shared_expert"] = _st(_np(sh_o), _np(sh_t))

    # ---- PyTorch MoE manual (same as MoEv3.forward mask path) ----
    with torch.no_grad():
        logits_t = ffn.router(xf)
        s_t = torch.sigmoid(logits_t.float()).to(xf.dtype)
        sel = s_t + ffn.expert_bias.to(s_t.dtype)
        topv, topi = torch.topk(sel, ffn.top_k, dim=-1)
        gsel = torch.gather(s_t, 1, topi)
        gate_t = gsel / gsel.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        ids_flat = topi.reshape(-1)
        gate_flat = gate_t.reshape(-1)
        x_dup = xf.repeat_interleave(ffn.top_k, dim=0)
        counts = torch.bincount(ids_flat, minlength=ffn.n_experts).tolist()
        out_flat = torch.zeros_like(x_dup)
        for eid in range(ffn.n_experts):
            if counts[eid] == 0:
                continue
            m = ids_flat == eid
            sel_ = x_dup[m]
            g_ = gate_flat[m]
            _e = ffn.experts[eid](sel_)
            out_flat[m] = (_e * g_.unsqueeze(-1)).to(out_flat.dtype)
        routed_t = out_flat.view(N, ffn.top_k, D).sum(dim=1)
        post_t = ffn.post_norm(routed_t)
        final_t = post_t + sh_t
        final_t = final_t.view(B, seq, D)

    # ---- ORV route / routed / post ----
    eids, gates, s_o = CLI._route_quantile(xf_o, L["router"], 2, None)
    mo_o = MOE.moe_topk_orv(xf_o, eids, gates, L["W1"], L["W2"], L["W3"])
    post_o = V.rmsnorm_orv(mo_o, L["post_norm"])
    final_o = post_o + sh_o
    final_o3 = final_o.reshape(B, seq, D)

    res["router_logits"] = _st(_np(xf_o @ L["router"].transpose(0, 1)), _np(logits_t))
    res["s_all"] = _st(_np(s_o), _np(s_t))
    # eids / gates compare
    eids_t = topi.detach().cpu().numpy().astype(np.int64)
    gates_t = gate_t.detach().cpu().numpy()
    res["eids_exact"] = {"eq_frac": float((np.asarray(eids) == eids_t).mean()),
                         "shape": list(np.asarray(eids).shape)}
    res["gates"] = _st(_np(gates), gates_t)
    res["routed"] = _st(_np(mo_o), _np(routed_t))
    res["post_norm"] = _st(_np(post_o), _np(post_t))
    res["final_vs_pyt_module"] = _st(_np(final_o3), _np(cap["ffn_o"]))
    res["final_manual_vs_pyt_module"] = _st(_np(final_t), _np(cap["ffn_o"]))
    print("R22MOE:" + json.dumps(res, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
