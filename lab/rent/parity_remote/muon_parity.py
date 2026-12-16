# -*- coding: utf-8 -*-
"""Muon+AdamW 混合优化器、参数路由、优化器状态与续训对拍（V100）。

A) ORV 命名路由 vs PyTorch optim_v3.split_params_for_muon（张量数/参数量/形状多重集）
B) 两步训练优化器对拍（fp32 NS/state；adjust=match_rms_adamw；lr_muon=0.042/lr=5.2e-4）：
   loss/gnorm/代表权重 + Muon 动量缓冲 / AdamW m,v 缓冲
C) ORV CLI checkpoint/resume 精确性：--opt muon（fp16 动量状态）与 --opt adafactor
   不中断 4 步 vs 2+2 步中断续训：losses 与最终参数
输出 `MUON:{json}`。
"""
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.environ.get("ORV_OVERLAY", r"D:\orv_work\orv_1036\python"))
sys.path.insert(0, os.environ.get("PYT_DIR", r"D:\TGAI-V3-1.5B\03_src"))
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


def _np(t):
    if isinstance(t, torch.Tensor):
        return t.detach().float().cpu().numpy()
    if hasattr(t, "to_numpy"):
        return np.asarray(t.to_numpy(), np.float32)
    return np.asarray(t, np.float32)


def _raw(buf):
    return VP._buffer_to_np_raw(buf)


def _map_orv_to_pyt_name(name):
    if name in ("embed.weight", "lm_head.weight"):
        return name
    if name == "norm.weight":
        return "final_norm.weight"
    if name.startswith("layers."):
        parts = name.split(".", 2)
        li, rest = parts[1], parts[2]
        if rest.startswith("attn_res."):
            k = rest.split(".", 1)[1]
            tbl = {"w_attn": "attn_res_proj.%s.proj.weight",
                   "gn_attn": "attn_res_proj.%s.norm.weight",
                   "w_mlp": "mlp_res_proj.%s.proj.weight",
                   "gn_mlp": "mlp_res_proj.%s.norm.weight"}
            return tbl[k] % li if k in tbl else None
        if rest == "attn.csa_conv.weight":
            return "blocks.%s.attn.conv.weight" % li
        if rest == "attn.csa_norm.weight":
            return "blocks.%s.attn.latent_norm.weight" % li
        if rest == "attn.csa_gate":
            return "blocks.%s.attn.gate" % li
        if rest.startswith("ffn.shared_experts."):
            rest = rest.replace("ffn.shared_experts.", "ffn.shared_experts.0.")
        return "blocks.%s.%s" % (li, rest)
    return None


def _shape_multiset(params):
    return sorted([tuple(int(s) for s in p.shape) for p in params])


def _cli_run(base, work, name, extra, env):
    outdir = os.path.join(work, name)
    cmd = base + extra + ["--out", outdir,
                          "--json-out", os.path.join(outdir, "result.json")]
    r = subprocess.run(cmd, capture_output=True, timeout=900, env=env,
                       cwd=r"D:\orv_work\orv_1036")
    txt = ((r.stdout or b"") + (r.stderr or b"")).decode("gbk", "replace")
    if r.returncode != 0:
        raise RuntimeError("%s rc=%d tail=%s" % (name, r.returncode, txt[-1500:]))
    return outdir


def part_a_b(ap):
    T.set_default_device("cuda")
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
    route = {
        "orv": {"muon_tensors": st_o["muon_tensors"], "muon_numel": st_o["muon_numel"],
                "adamw_tensors": st_o["adamw_tensors"], "adamw_numel": st_o["adamw_numel"]},
        "pyt": {"muon_tensors": st_t["muon_tensors"], "muon_numel": st_t["muon_numel"],
                "adamw_tensors": st_t["adamw_tensors"], "adamw_numel": st_t["adamw_numel"]},
        "muon_shapes_equal": _shape_multiset(mu_o) == _shape_multiset(mu_t),
        "adamw_shapes_equal": _shape_multiset(ad_o) == _shape_multiset(ad_t),
        "tie_preserved": bool(P["head"] is P["emb"]),
    }

    # ---------- B) 两步训练优化器对拍 (fp32 NS/state) ----------
    opt_o = OM.MixedMuonAdamW(
        mu_o, ad_o, lr_muon=0.042, lr_adamw=5.2e-4, weight_decay=0.1,
        betas=(0.9, 0.95), eps=1e-8, momentum=0.95, ns_steps=5,
        adjust_mode="match_rms_adamw", ns_dtype="fp32", state_dtype="fp32")
    opt_o.lr = 5.2e-4
    opts_t, _ = O.build_optimizers(
        mod, lr_muon=0.042, lr_adamw=5.2e-4, weight_decay=0.1,
        betas=(0.9, 0.95), momentum=0.95, ns_steps=5, use_muon=True,
        adjust_mode="match_rms_adamw", ns_dtype="fp32", state_dtype="fp32")
    tables = VP.make_rope_tables(cfg, seq)
    data = np.random.default_rng(42).integers(0, 256, (2, seq)).astype(np.int32)
    moe_state = {"bias": {}, "scores": {}, "usage": {}}
    steps = []
    for st in range(2):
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
        steps.append({"step": st, "loss_orv": lo, "loss_pyt": lt,
                      "loss_rel": abs(lo - lt) / max(abs(lt), 1e-12),
                      "gnorm_orv": gno, "gnorm_pyt": gnt,
                      "gnorm_rel": abs(gno - gnt) / max(abs(gnt), 1e-12)})

    # 代表权重对比（经名称映射）
    mu_ids = set(id(x) for x in mu_o)
    mu_named = [(n, p) for n, p in named if id(p) in mu_ids]
    ad_ids = set(id(x) for x in ad_o)
    ad_named = [(n, p) for n, p in named if id(p) in ad_ids]
    wstats = {}
    missing = []
    for n, p in mu_named + ad_named:
        pn = _map_orv_to_pyt_name(n)
        if pn is None or pn not in sd_pyt:
            missing.append(n)
            continue
        vo = _np(p)
        vt = _np(sd_pyt[pn])
        if n.endswith(".attn.csa_conv.weight"):
            # ORV conv=(latent,k) 且已翻转方向；PyT conv=(latent,1,k)
            vt = np.flip(vt.reshape(vo.shape[0], -1), axis=1).astype(np.float32)
        elif n.endswith(".attn.csa_gate"):
            vt = vt.reshape(vo.shape)
        elif ".attn_res." in n:
            vt = vt.reshape(vo.shape)
        if vo.shape != vt.shape:
            missing.append(n + "(shape %s vs %s)" % (vo.shape, vt.shape))
            continue
        wstats[n] = {"max_abs": float(np.abs(vo - vt).max()),
                     "max_abs_over_refmax": float(np.abs(vo - vt).max() /
                                                  max(float(np.abs(vt).max()), 1e-12))}
    # 优化器状态缓冲对比：Muon momentum & AdamW m/v
    st_o_muon = {}
    if opts_t and hasattr(opts_t[0], "state"):
        # ORV muon param index 与 mu_o 顺序一致
        for i, (n, p) in enumerate(mu_named):
            pn = _map_orv_to_pyt_name(n)
            pt = sd_pyt.get(pn)
            if pt is None or pt not in opts_t[0].state:
                continue
            buf_t = opts_t[0].state[pt].get("momentum_buffer")
            if buf_t is None:
                continue
            xo = _raw(opt_o.muon.buf[i])
            xt = _np(buf_t)
            st_o_muon[n] = {"max_abs": float(np.abs(xo - xt).max()),
                            "ref_max": float(np.abs(xt).max())}
    st_o_adam = {}
    embed_state = None
    if len(opts_t) > 1 and hasattr(opts_t[1], "state"):
        for i, (n, p) in enumerate(ad_named):
            pn = _map_orv_to_pyt_name(n)
            pt = sd_pyt.get(pn)
            if pt is None or pt not in opts_t[1].state:
                continue
            stt = opts_t[1].state[pt]
            if "exp_avg" not in stt:
                continue
            for tag, obuf, tkey in (("m", opt_o.adamw.m[i], "exp_avg"),
                                    ("v", opt_o.adamw.v[i], "exp_avg_sq")):
                xo = _raw(obuf)
                xt = _np(stt[tkey])
                if n.endswith(".attn.csa_conv.weight"):
                    xt = np.flip(xt.reshape(xo.shape[0], -1), axis=1).astype(np.float32)
                elif n.endswith(".attn.csa_gate") or ".attn_res." in n:
                    xt = xt.reshape(xo.shape)
                st_o_adam[n + "." + tag] = {
                    "max_abs": float(np.abs(xo - xt).max()),
                    "ref_max": float(np.abs(xt).max())}
                if n == "embed.weight":
                    if embed_state is None:
                        embed_state = {}
                    embed_state[tag] = {"max_abs": float(np.abs(xo - xt).max()),
                                        "ref_max": float(np.abs(xt).max())}

    def _agg(d):
        if not d:
            return {"n": 0}
        _mref = max(v.get("ref_max", 1e-30) for v in d.values())
        _worst = max(d.items(), key=lambda kv: kv[1]["max_abs"])
        return {"n": len(d),
                "max_abs": max(v["max_abs"] for v in d.values()),
                "max_ref": _mref,
                "max_abs_over_maxref": max(v["max_abs"] for v in d.values()) /
                max(_mref, 1e-30),
                "worst": {"name": _worst[0], **_worst[1]}}

    _worst = sorted(wstats.items(), key=lambda kv: -kv[1]["max_abs_over_refmax"])[:10]
    return {
        "routing": route,
        "steps": steps,
        "weights": {"n_compared": len(wstats),
                    "max_abs_over_refmax": max([v["max_abs_over_refmax"]
                                                for v in wstats.values()] or [0.0]),
                    "missing_mapping": missing[:20],
                    "selected": {k: wstats[k] for k in list(wstats)[:8]},
                    "worst": [{"name": k, **v} for k, v in _worst]},
        "muon_state": _agg(st_o_muon),
        "adamw_state": _agg(st_o_adam),
        "embed_state": embed_state,
    }


def part_c_cli():
    work = r"D:\orv_work\muon_test"
    if os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(work, exist_ok=True)
    seq, vocab = 64, 512
    ids = np.random.default_rng(42).integers(0, 256, (1, seq * 8)).astype(np.int64)
    npz = os.path.join(work, "tiny.npz")
    np.savez(npz, input_ids=ids, labels=ids.copy(), seg_id=np.zeros_like(ids))
    base = [
        r"C:\Python311\python.exe", "-m", "tgai_go.train.v3_pretrain",
        "--data", npz, "--seq", str(seq), "--d", "64", "--layers", "2", "--E", "2",
        "--n_q", "4", "--d_ff", "128", "--vocab", str(vocab), "--csa", "2",
        "--qk-norm", "--moe-post-norm", "--tie-embeddings", "--moe-balance", "quantile",
        "--z-loss", "1e-4", "--aux-alpha", "1e-4", "--seed", "42",
        "--lr", "5.2e-4", "--wd", "0.1", "--warmup-steps", "0",
        "--min-lr-ratio", "0.1", "--grad-clip", "1.0", "--log-every", "1",
        "--ckpt-every", "0", "--amp", "off", "--no-seg", "--batch", "1",
        "--accum", "1"]
    env = {**os.environ, "PYTHONUTF8": "1",
           "PYTHONPATH": r"D:\orv_work\orv_1036\python",
           "ORV_OVERLAY": r"D:\orv_work\orv_1036\python",
           "PYT_DIR": r"D:\TGAI-V3-1.5B\03_src"}
    cases = {
        "muon_fp16": ["--opt", "muon", "--muon-lr", "0.042", "--muon-adjust",
                      "match_rms_adamw", "--ns-steps", "5", "--ns-dtype", "fp32",
                      "--muon-state-dtype", "fp16"],
        "muon_fp32": ["--opt", "muon", "--muon-lr", "0.042", "--muon-adjust",
                      "match_rms_adamw", "--ns-steps", "5", "--ns-dtype", "fp32",
                      "--muon-state-dtype", "fp32"],
        "adafactor": ["--opt", "adafactor"],
    }
    res = {}
    for name, opt_args in cases.items():
        try:
            u = _cli_run(base + opt_args, work, name + "_full",
                         ["--steps", "4"], env)
            u2 = _cli_run(base + opt_args, work, name + "_full2",
                          ["--steps", "4"], env)
            s1 = _cli_run(base + opt_args, work, name + "_part",
                          ["--steps", "4", "--stop-at", "2"], env)
            # resume: 从 part 里最新 checkpoint 继续；同 --out 写最终 step4
            cmd = base + opt_args + ["--steps", "4", "--resume", s1] + \
                ["--out", s1, "--json-out", os.path.join(s1, "result2.json")]
            r = subprocess.run(cmd, capture_output=True, timeout=900, env=env,
                               cwd=r"D:\orv_work\orv_1036")
            txt = ((r.stdout or b"") + (r.stderr or b"")).decode("gbk", "replace")
            if r.returncode != 0:
                raise RuntimeError("resume rc=%d tail=%s" % (r.returncode, txt[-1500:]))
            ju = json.load(open(os.path.join(u, "result.json"), encoding="utf-8"))
            ju2 = json.load(open(os.path.join(u2, "result.json"), encoding="utf-8"))
            js = json.load(open(os.path.join(s1, "result.json"), encoding="utf-8"))
            jr = json.load(open(os.path.join(s1, "result2.json"), encoding="utf-8"))
            loss_u = ju["losses"]
            loss_r = js["losses"] + jr["losses"]
            # 参数对比 step_000004
            pu = os.path.join(u, "step_000004", "params")
            pr = os.path.join(s1, "step_000004", "params")
            pu2 = os.path.join(u2, "step_000004", "params")
            files = sorted(os.listdir(pu))
            md = 0.0
            md_base = 0.0
            for fn in files:
                a1 = np.load(os.path.join(pu, fn)).astype(np.float32)
                a2 = np.load(os.path.join(pr, fn)).astype(np.float32)
                ab = np.load(os.path.join(pu2, fn)).astype(np.float32)
                assert a1.shape == a2.shape, fn
                md = max(md, float(np.abs(a1 - a2).max()))
                md_base = max(md_base, float(np.abs(a1 - ab).max()))
            # 找最大差异参数文件
            worst_fn, worst_abs = None, -1.0
            for fn in files:
                a1 = np.load(os.path.join(pu, fn)).astype(np.float32)
                a2 = np.load(os.path.join(pr, fn)).astype(np.float32)
                d = float(np.abs(a1 - a2).max())
                if d > worst_abs:
                    worst_fn, worst_abs = fn, d
            res[name] = {
                "loss_full": loss_u, "loss_resumed": loss_r,
                "loss_abs": [abs(x - y) for x, y in zip(loss_u, loss_r)],
                "param_max_abs": md, "n_param_files": len(files),
                "baseline_param_max_abs": md_base,
                "baseline_loss_abs": [abs(x - y) for x, y in zip(loss_u, ju2["losses"])],
                "worst_param": worst_fn, "worst_abs": worst_abs,
                "opt": ju.get("opt"), "accum": ju.get("accum"),
            }
        except Exception as e:  # noqa: BLE001
            res[name] = {"error": repr(e)}
    return res


def main():
    out = {}
    try:
        out["opt_parity"] = part_a_b(VP.build_arg_parser())
    except Exception as e:  # noqa: BLE001
        import traceback
        out["opt_error"] = repr(e) + "\n" + traceback.format_exc()[-1800:]
    try:
        out["resume"] = part_c_cli()
    except Exception as e:  # noqa: BLE001
        import traceback
        out["resume_error"] = repr(e) + "\n" + traceback.format_exc()[-1500:]
    print("MUON:" + json.dumps(out, ensure_ascii=True))


if __name__ == "__main__":
    main()
