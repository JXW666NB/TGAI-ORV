# -*- coding: utf-8 -*-
"""生产配置小模型：梯度对拍 + 同梯度下优化器逐位对拍（Round 16）。

目的：把「全流程训练漂移」拆成两层：
  1) 前向/反向梯度差：ORV vs PyTorch（同一初始化/数据/seg），记录 max_abs/rel/eq；
  2) 优化器实现差：给 ORV 与 PyTorch **完全相同的 ORV 梯度**（含同一梯度裁剪后的
     结果），分别 step 一次，比较所有参数与动量缓冲。

若 2) 全 0 而 1) ~1e-7，则训练轨迹差只来自前向/反向浮点差（以及 fp16 NS 对
归一化边界的离散翻转），不是优化器语义差。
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


def _np(t):
    if isinstance(t, torch.Tensor):
        return t.detach().float().cpu().numpy()
    if hasattr(t, "cpu") and hasattr(t, "to_numpy"):
        return np.asarray(t.cpu().to_numpy(), np.float32)
    return np.asarray(t, np.float32)


def _orv_grad_to_pyt(n, g, py_shape):
    if n.endswith(".attn.csa_conv.weight"):
        return np.flip(g.reshape(g.shape[0], -1), axis=1).reshape(py_shape).astype(np.float32)
    if n.endswith(".attn.csa_gate") or ".attn_res." in n:
        return g.reshape(py_shape).astype(np.float32)
    return g.reshape(py_shape).astype(np.float32)


def _pyt_grad_to_orv(n, gp, orv_shape):
    if n.endswith(".attn.csa_conv.weight"):
        return np.flip(gp.reshape(orv_shape[0], -1), axis=1).astype(np.float32)
    return gp.reshape(orv_shape).astype(np.float32)


def _stats(rows):
    if not rows:
        return {"n": 0}
    mx = max(r["max_abs"] for r in rows)
    mr = max(r["rel"] for r in rows)
    eq = float(np.mean([r["eq"] for r in rows]))
    worst = sorted(rows, key=lambda r: -r["max_abs"])[:6]
    return {"n": len(rows), "max_abs": mx, "max_rel": mr, "mean_eq_frac": eq,
            "worst": [{k: r[k] for k in ("name", "max_abs", "rel", "eq")} for r in worst]}


def main():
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
    mu_o, ad_o, _ = OM.split_params_for_muon(named)
    sd_pyt = dict(mod.named_parameters())

    # 数据：与 csa_multistep_prod_parity 同步 0（seq64, B2, 前半 doc0/后半 doc1）
    rng = np.random.default_rng(2026)
    ids = rng.integers(0, 256, (B, seq)).astype(np.int32)
    seg = np.zeros((B, seq), np.int64)
    seg[:, : seq // 2] = 0
    seg[:, seq // 2:] = 1
    tables = VP.make_rope_tables(cfg, seq)
    moe_state = {"bias": {}, "scores": {}, "usage": {}}
    lr = O.cosine_schedule(0, 6, 3, 5.2e-4, 0.02)

    # ---- 1) ORV 前向/反向 + 梯度 ----
    opt_o0 = OM.MixedMuonAdamW(
        mu_o, ad_o, lr_muon=0.042, lr_adamw=5.2e-4, weight_decay=0.1,
        betas=(0.9, 0.95), eps=1e-8, momentum=0.95, ns_steps=5,
        adjust_mode="match_rms_adamw", ns_dtype="fp32", state_dtype="fp32")
    opt_o0.lr = lr
    opt_o0.zero_grad()
    loss_o, _ = VP.forward_loss(
        P, cfg, kinds, tables, tables["local"][1], ids, ids, seg,
        top_k=2, shared=True, use_seg=True, moe_state=moe_state)
    lo = float(loss_o.to_numpy().reshape(-1)[0])
    loss_o.backward()
    g_raw_orv = {}
    for n, p in named:
        pn = MP._map_orv_to_pyt_name(n)
        if pn in sd_pyt and p.grad is not None:
            g_raw_orv[n] = _np(p.grad).copy()
    gno = float(T.clip_grad_norm_(params, 1.0))
    g_clip_orv = {}
    for n, p in named:
        pn = MP._map_orv_to_pyt_name(n)
        if pn in sd_pyt and p.grad is not None:
            g_clip_orv[n] = _np(p.grad).copy()

    # ---- 2) PyTorch 前向/反向 + 梯度 ----
    ids_t = torch.tensor(ids.astype(np.int64), device="cuda")
    seg_t = torch.tensor(seg.astype(np.int64), device="cuda")
    out = mod(ids_t, targets=ids_t, seg_id=seg_t, return_qk_max=False)
    loss_ce = out[1] if isinstance(out, tuple) else out
    aux = mod.aux_loss() if hasattr(mod, "aux_loss") else 0.0
    total = loss_ce + aux
    lt = float(loss_ce.detach().cpu()) + float(aux.detach().cpu())
    total.backward()
    g_raw_pyt = {}
    for n, p in named:
        pn = MP._map_orv_to_pyt_name(n)
        if pn in sd_pyt and sd_pyt[pn].grad is not None:
            g_raw_pyt[n] = _np(sd_pyt[pn].grad).copy()
    gnt = float(torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0))

    # 梯度差（ORV 对 PyTorch；用相同映射后比较）
    grad_rows = []
    for n, go in g_raw_orv.items():
        gp = g_raw_pyt.get(n)
        if gp is None:
            continue
        try:
            gp = _pyt_grad_to_orv(n, gp, go.shape)
        except Exception:
            grad_rows.append({"name": n, "max_abs": float("inf"), "rel": float("inf"),
                              "eq": 0.0, "shape": [list(go.shape), list(gp.shape)]})
            continue
        if go.shape != gp.shape:
            grad_rows.append({"name": n, "max_abs": float("inf"), "rel": float("inf"),
                              "eq": 0.0, "shape": [list(go.shape), list(gp.shape)]})
            continue
        d = np.abs(go - gp)
        ref = max(float(np.abs(gp).max()), 1e-12)
        grad_rows.append({"name": n, "max_abs": float(d.max()),
                          "rel": float(d.max() / ref),
                          "eq": float((go == gp).mean())})

    # ---- 2b) fp16 NS 对梯度 1e-7 级差异的边界敏感性 ----
    # 对每个 Muon 矩阵：用 ORV/PyT 各自的原始梯度走 ORV fp16 NS（含归一化→fp16），
    # 统计归一化 fp16 输入翻转元素数，以及 NS 输出差。用于解释「同优化器但多步漂移」。
    rt = T._cuda()
    muo_ids = set(id(q) for q in mu_o)
    sens = {"n_tensors": 0, "n_elem": 0, "n_flip": 0,
            "ns_max_abs": 0.0, "ns_max_rel": 0.0, "worst": []}
    for n, p in named:
        if id(p) not in muo_ids:
            continue
        if n not in g_raw_orv or n not in g_raw_pyt:
            continue
        go = np.ascontiguousarray(g_raw_orv[n], np.float32)
        gp = np.ascontiguousarray(g_raw_pyt[n], np.float32)
        if go.shape != gp.shape:
            continue
        bo = rt.h2d(go)
        bp = rt.h2d(gp)
        do = np.float32(rt.norm_l2_torch_host(bo) + np.float32(1e-7))
        dp = np.float32(rt.norm_l2_torch_host(bp) + np.float32(1e-7))
        xo = rt.d2h(rt.cast_f32_to_f16(rt.div_scalar(bo, float(do)))).view(np.float16)
        xp = rt.d2h(rt.cast_f32_to_f16(rt.div_scalar(bp, float(dp)))).view(np.float16)
        flips = int(np.sum(xo != xp))
        oo = rt.d2h(T._newton_schulz5_gpu_fp16(rt, bo, steps=5))
        op = rt.d2h(T._newton_schulz5_gpu_fp16(rt, bp, steps=5))
        d = np.abs(oo - op)
        md = float(d.max())
        mr = float(md / max(float(np.abs(op).max()), 1e-12))
        sens["n_tensors"] += 1
        sens["n_elem"] += int(go.size)
        sens["n_flip"] += flips
        sens["ns_max_abs"] = max(sens["ns_max_abs"], md)
        sens["ns_max_rel"] = max(sens["ns_max_rel"], mr)
        sens["worst"].append({"name": n, "flips": flips, "size": int(go.size),
                              "ns_max_abs": md, "ns_max_rel": mr})
    sens["flip_frac"] = (sens["n_flip"] / sens["n_elem"]) if sens["n_elem"] else 0.0
    _all = sens["worst"]
    sens["worst"] = sorted(_all, key=lambda r: -r["ns_max_abs"])[:6]
    sens["worst_flips"] = sorted(_all, key=lambda r: -r["flips"])[:6]

    # ---- 3) 同梯度下优化器对拍（两种精度组合）----
    opt_res = {}
    for nsdt, sdt in (("fp16", "fp16"), ("fp32", "fp32")):
        # 重置 ORV 参数与 PyT 参数到同一初始值（用初始 sd / w）
        P2 = FP.set_orv(CLI.build(cfg, np.random.default_rng(1234)), w)
        params2 = CLI.params_of(P2)
        named2 = VP._named_params_pyt(P2)
        mu2, ad2, _ = OM.split_params_for_muon(named2)
        # 写回裁剪后的 ORV 梯度
        for n, p in named2:
            p.grad = T.tensor(g_clip_orv[n].copy()).cuda() if n in g_clip_orv else None
        opt_o = OM.MixedMuonAdamW(
            mu2, ad2, lr_muon=0.042, lr_adamw=5.2e-4, weight_decay=0.1,
            betas=(0.9, 0.95), eps=1e-8, momentum=0.95, ns_steps=5,
            adjust_mode="match_rms_adamw", ns_dtype=nsdt, state_dtype=sdt)
        opt_o.lr = lr
        # 用初始 mod.state_dict 恢复：重新构建同 seed 模型最稳
        torch.manual_seed(1234)
        mod2 = M.TGAIV3Model(tcfg).cuda()
        mod2.train()
        sd_pyt2 = dict(mod2.named_parameters())
        for n, p in named2:
            pn = MP._map_orv_to_pyt_name(n)
            if pn in sd_pyt2 and n in g_clip_orv:
                gp = _orv_grad_to_pyt(n, g_clip_orv[n], tuple(sd_pyt2[pn].shape))
                sd_pyt2[pn].grad = torch.tensor(gp, device="cuda")
        opts_t, _ = O.build_optimizers(
            mod2, lr_muon=0.042, lr_adamw=5.2e-4, weight_decay=0.1,
            betas=(0.9, 0.95), momentum=0.95, ns_steps=5, use_muon=True,
            adjust_mode="match_rms_adamw", ns_dtype=nsdt, state_dtype=sdt)
        for i, o in enumerate(opts_t):
            base = 0.042 if i == 0 else 5.2e-4
            for g in o.param_groups:
                g["lr"] = lr * (base / 5.2e-4)
        opt_o.step()
        for o in opts_t:
            o.step()
        w_rows = []
        mu_set = set(id(q) for q in mu2)
        for n, p in named2:
            pn = MP._map_orv_to_pyt_name(n)
            if pn not in sd_pyt2:
                continue
            vo = _np(p)
            vt = _np(sd_pyt2[pn])
            if n.endswith(".attn.csa_conv.weight"):
                vt = np.flip(vt.reshape(vo.shape[0], -1), axis=1).astype(np.float32)
            elif n.endswith(".attn.csa_gate") or ".attn_res." in n:
                vt = vt.reshape(vo.shape)
            if vo.shape != vt.shape:
                continue
            d = np.abs(vo - vt)
            w_rows.append({"name": n, "max_abs": float(d.max()),
                           "rel": float(d.max() / max(float(np.abs(vt).max()), 1e-12)),
                           "eq": float((vo == vt).mean()),
                           "kind": "muon" if id(p) in mu_set else "adamw"})
        # 动量缓冲（Muon）
        buf_rows = []
        mu_idx = {id(q): i for i, q in enumerate(mu2)}
        for n, p in named2:
            if id(p) not in mu_idx:
                continue
            i = mu_idx[id(p)]
            pn = MP._map_orv_to_pyt_name(n)
            if pn not in sd_pyt2 or i >= len(opt_o.muon.buf):
                continue
            bo = np.asarray(rt_d2h(opt_o.muon.buf[i]))
            if sdt == "fp16":
                bo = bo.view(np.float16)
            bt = opt_state_buf(opts_t[0], sd_pyt2[pn])
            if bt is None:
                continue
            d = np.abs(bo.astype(np.float32) - bt.astype(np.float32))
            buf_rows.append({"name": n, "max_abs": float(d.max()),
                             "rel": float(d.max() / max(float(np.abs(bt).max()), 1e-12)),
                             "eq": float((bo == bt).mean())})
        opt_res[f"ns_{nsdt}_state_{sdt}"] = {
            "params": _stats(w_rows),
            "params_muon": _stats([r for r in w_rows if r["kind"] == "muon"]),
            "params_adamw": _stats([r for r in w_rows if r["kind"] == "adamw"]),
            "muon_buf": _stats(buf_rows)}

    out = {
        "loss_orv": lo, "loss_pyt": lt,
        "loss_rel": abs(lo - lt) / max(abs(lt), 1e-12),
        "gnorm_orv": gno, "gnorm_pyt": gnt,
        "gnorm_rel": abs(gno - gnt) / max(abs(gnt), 1e-12),
        "grad_diff": _stats(grad_rows),
        "fp16_ns_flip_sensitivity": sens,
        "same_grad_opt": opt_res,
    }
    print("OPTEXACT:" + json.dumps(out, ensure_ascii=True))


_RT = None


def rt_d2h(buf):
    global _RT
    if _RT is None:
        _RT = T._cuda()
    return _RT.d2h(buf)


def opt_state_buf(opt, p):
    st = opt.state.get(p) if hasattr(opt, "state") else None
    if not st:
        return None
    b = st.get("momentum_buffer")
    if b is None:
        return None
    return b.detach().float().cpu().numpy()


if __name__ == "__main__":
    main()
