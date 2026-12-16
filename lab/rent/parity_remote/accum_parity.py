# -*- coding: utf-8 -*-
"""梯度累积 --accum 对拍（V100）。

两部分：
  A) ORV CLI 端到端：`--batch 1 --accum 2` 与 `--batch 2 --accum 1`（同数据/同种子/2 步）
     应数学等价（有效 batch=2 序列）；比较 result.json 的 losses、train_log gnorm、最终参数。
  B) 函数级 ORV↔PyTorch 训练器语义对拍（accum=2，2 optimizer steps，AdamW，clip=1.0，
     quantile MoE + bias update）：PyTorch 侧完全照 train_v3.Trainer：
       micro_step: (CE + aux) * (1/accum) -> backward
       optim_step: clip_grad_norm -> step -> update_moe_bias
     比较每步 loss / gnorm / 最终参数。
输出 `ACCUM:{json}`。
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
import model_v3 as M
import faithful_parity as FP


def _np(t):
    if isinstance(t, torch.Tensor):
        return t.detach().float().cpu().numpy()
    if hasattr(t, "to_numpy"):
        return np.asarray(t.to_numpy(), np.float32)
    return np.asarray(t, np.float32)


def part_a_cli():
    work = r"D:\orv_work\accum_test"
    if os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(work, exist_ok=True)
    seq, vocab = 64, 512
    rng = np.random.default_rng(42)
    ids = rng.integers(0, vocab, (1, seq * 8)).astype(np.int64)
    npz = os.path.join(work, "tiny.npz")
    np.savez(npz, input_ids=ids, labels=ids.copy(), seg_id=np.zeros_like(ids))
    base = [
        r"C:\Python311\python.exe", "-m", "tgai_go.train.v3_pretrain",
        "--data", npz, "--seq", str(seq), "--d", "64", "--layers", "2", "--E", "2",
        "--n_q", "4", "--d_ff", "128", "--vocab", str(vocab), "--csa", "2",
        "--qk-norm", "--moe-post-norm", "--tie-embeddings", "--moe-balance", "quantile",
        "--z-loss", "1e-4", "--aux-alpha", "1e-4", "--seed", "42", "--opt", "adamw",
        "--lr", "3e-4", "--wd", "0.1", "--steps", "2", "--warmup-steps", "0",
        "--min-lr-ratio", "0.1", "--grad-clip", "1.0", "--log-every", "1",
        "--ckpt-every", "0", "--amp", "off", "--no-seg"]
    runs = {"accum2_b1": ["--batch", "1", "--accum", "2"],
            "accum1_b2": ["--batch", "2", "--accum", "1"]}
    env = {**os.environ, "PYTHONUTF8": "1",
           "PYTHONPATH": r"D:\orv_work\orv_1036\python",
           "ORV_OVERLAY": r"D:\orv_work\orv_1036\python",
           "PYT_DIR": r"D:\TGAI-V3-1.5B\03_src"}
    outs = {}
    for name, extra in runs.items():
        outdir = os.path.join(work, name)
        cmd = base + extra + ["--out", outdir,
                              "--json-out", os.path.join(outdir, "result.json")]
        r = subprocess.run(cmd, capture_output=True, timeout=600, env=env,
                           cwd=r"D:\orv_work\orv_1036")
        txt = ((r.stdout or b"") + (r.stderr or b"")).decode("gbk", "replace")
        if r.returncode != 0:
            return {"error": name, "rc": r.returncode, "tail": txt[-2000:]}
        outs[name] = outdir
    res = {}
    parsed = {}
    for name, outdir in outs.items():
        rj = os.path.join(outdir, "result.json")
        j = json.load(open(rj, encoding="utf-8"))
        log = [json.loads(l) for l in open(os.path.join(outdir, "train_log.jsonl"),
                                           encoding="utf-8") if l.strip()]
        parsed[name] = {"losses": j["losses"], "gnorm": [x["gnorm"] for x in log],
                        "tok": [x["tok"] for x in log], "accum": j.get("accum"),
                        "global_batch": j.get("global_batch"), "outdir": outdir}
    a, b = parsed["accum2_b1"], parsed["accum1_b2"]
    res = {
        "losses_a": a["losses"], "losses_b": b["losses"],
        "gnorm_a": a["gnorm"], "gnorm_b": b["gnorm"],
        "tok_a": a["tok"], "tok_b": b["tok"],
        "accum_a": a["accum"], "accum_b": b["accum"],
        "global_batch_a": a["global_batch"], "global_batch_b": b["global_batch"],
        "loss_abs": [abs(x - y) for x, y in zip(a["losses"], b["losses"])],
        "loss_rel": [abs(x - y) / max(abs(y), 1e-12)
                     for x, y in zip(a["losses"], b["losses"])],
        "gnorm_abs": [abs(x - y) for x, y in zip(a["gnorm"], b["gnorm"])],
        "gnorm_rel": [abs(x - y) / max(abs(y), 1e-12)
                      for x, y in zip(a["gnorm"], b["gnorm"])],
    }
    # 最终参数对比（step_000002/params/*.npy）
    def find_step_params(outdir):
        cands = [d for d in os.listdir(outdir)
                 if os.path.isdir(os.path.join(outdir, d, "params"))]
        return os.path.join(outdir, sorted(cands)[-1], "params")
    pa, pb = find_step_params(a["outdir"]), find_step_params(b["outdir"])
    files = sorted(os.listdir(pa))
    md, mr = 0.0, 0.0
    for fn in files:
        xa = np.load(os.path.join(pa, fn)).astype(np.float32)
        xb = np.load(os.path.join(pb, fn)).astype(np.float32)
        assert xa.shape == xb.shape, fn
        d = np.abs(xa - xb)
        md = max(md, float(d.max()))
        mr = max(mr, float((d / np.maximum(np.abs(xb), 1e-6)).max()))
    res["params_max_abs"] = md
    res["params_max_rel"] = mr
    res["n_param_files"] = len(files)
    return res


def part_b_micro_parity():
    T.set_default_device("cuda")
    ap = VP.build_arg_parser()
    seq, vocab, accum, steps = 64, 512, 2, 2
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
    rng = np.random.default_rng(1234)
    P = CLI.build(cfg, rng)
    w = FP.map_weights(mod, cfg, kinds)
    P = FP.set_orv(P, w)
    params = CLI.params_of(P)
    tables = VP.make_rope_tables(cfg, seq)
    # 数据：steps*accum 条序列，只在前 256 取 id（避开 pad_id=256）
    data = np.random.default_rng(42).integers(0, 256, (steps * accum, seq)).astype(np.int32)
    opt_o = T.optim.AdamW(params, lr=3e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1)
    opt_t = torch.optim.AdamW(mod.parameters(), lr=3e-4, betas=(0.9, 0.999),
                              eps=1e-8, weight_decay=0.1)
    moe_state = {"bias": {}, "scores": {}, "usage": {}}
    log_o, gn_o, log_t, gn_t = [], [], [], []
    for st in range(steps):
        opt_o.zero_grad()
        moe_state["scores"].clear()
        moe_state["usage"].clear()
        opt_t.zero_grad(set_to_none=True)
        mo_l, mt_l = [], []
        for m in range(accum):
            row = data[st * accum + m]
            row = row.reshape(1, -1)
            loss, _meta = VP.forward_loss(P, cfg, kinds, tables, tables["local"][1],
                                          row, row, None, top_k=2, shared=True,
                                          use_seg=False, moe_state=moe_state)
            mo_l.append(float(loss.to_numpy().reshape(-1)[0]))
            (loss * (1.0 / accum)).backward()
            row_t = torch.tensor(row.astype(np.int64), device="cuda")
            out = mod(row_t, targets=row_t, seg_id=None, return_qk_max=False)
            loss_ce = out[1] if isinstance(out, tuple) else out
            aux = mod.aux_loss() if hasattr(mod, "aux_loss") else 0.0
            mt_l.append(float(loss_ce.detach().cpu()) + float(aux.detach().cpu()))
            ((loss_ce.float() + aux.float()) * (1.0 / accum)).backward()
        gnv_o = float(T.clip_grad_norm_(params, 1.0))
        opt_o.step()
        CLI.update_moe_bias(P, cfg, moe_state)
        gnv_t = float(torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0))
        opt_t.step()
        if hasattr(mod, "update_moe_bias"):
            mod.update_moe_bias()
        log_o.append(sum(mo_l) / len(mo_l))
        log_t.append(sum(mt_l) / len(mt_l))
        gn_o.append(gnv_o)
        gn_t.append(gnv_t)
    wd = {}
    pairs = {
        "emb": (P["emb"], mod.embed.weight),
        "l0_wq": (P["layers"][0]["csa"]["wq"], mod.blocks[0].attn.q_proj.weight),
        "l1_wq": (P["layers"][1]["wq"], mod.blocks[1].attn.q_proj.weight),
    }
    for k, (vo, vt) in pairs.items():
        a1, a2 = _np(vo), _np(vt)
        wd[k] = {"max_abs": float(np.abs(a1 - a2).max()),
                 "max_abs_over_refmax": float(np.abs(a1 - a2).max() /
                                              max(float(np.abs(a2).max()), 1e-12))}
    return {
        "kinds": kinds, "tie_preserved": bool(P["head"] is P["emb"]),
        "loss_orv": log_o, "loss_pyt": log_t,
        "loss_rel": [abs(x - y) / max(abs(y), 1e-12) for x, y in zip(log_o, log_t)],
        "gnorm_orv": gn_o, "gnorm_pyt": gn_t,
        "gnorm_rel": [abs(x - y) / max(abs(y), 1e-12) for x, y in zip(gn_o, gn_t)],
        "weights": wd,
    }


def main():
    out = {}
    try:
        out["cli_accum2_vs_batch2"] = part_a_cli()
    except Exception as e:  # noqa: BLE001
        out["cli_error"] = repr(e)
    try:
        out["micro_parity"] = part_b_micro_parity()
    except Exception as e:  # noqa: BLE001
        import traceback
        out["micro_error"] = repr(e) + "\n" + traceback.format_exc()[-1500:]
    print("ACCUM:" + json.dumps(out, ensure_ascii=True))


if __name__ == "__main__":
    main()
