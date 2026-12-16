# -*- coding: utf-8 -*-
"""训练可观测性对拍（V100）：6σ 尖峰检测 / val CE / BPB / CLI 集成。

输出 `OBS:{json}`。
"""
import json
import math
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

sys.path.insert(0, os.environ.get("ORV_OVERLAY", r"D:\orv_work\orv_1036\python"))
sys.path.insert(0, os.environ.get("PYT_DIR", r"D:\TGAI-V3-1.5B\03_src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch

import tgai_go.train as T
from tgai_go.train import v3_csa as C
from tgai_go.train import v3_pretrain as VP
from tgai_go.train import v3_train_cli as CLI
from tgai_go.train import observability as OBS
import model_v3 as M
import faithful_parity as FP
import train_v3 as T3


def _raw(t):
    if isinstance(t, torch.Tensor):
        return t.detach().float().cpu().numpy()
    if hasattr(t, "to_numpy"):
        return np.asarray(t.to_numpy(), np.float32)
    return np.asarray(t, np.float32)


def part_a_spike():
    rng = np.random.default_rng(0)
    seq = [5.0 + 0.05 * i + float(rng.normal(0, 0.01)) for i in range(40)]
    seq[25] = 8.0
    seq[30] = 3.0
    seq.append(9.5)
    det = OBS.SpikeDetector(window=32, sigma=6.0)
    dummy = SimpleNamespace(loss_window=[], args=SimpleNamespace(
        spike_window=32, spike_sigma=6.0))
    flags_o, flags_t = [], []
    for x in seq:
        flags_o.append(det.check(x)["spike"])
        flags_t.append(bool(T3.Trainer.check_spike(dummy, x)))
    return {
        "flags_equal": flags_o == flags_t,
        "orv_spike_steps": [i for i, v in enumerate(flags_o) if v],
        "pyt_spike_steps": [i for i, v in enumerate(flags_t) if v],
        "n_steps": len(seq),
    }


def part_b_val(ap):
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
        qk_clip_tau=0.0, moe_router_z_loss=1e-4, moe_aux_alpha=1e-4)
    torch.manual_seed(1234)
    mod = M.TGAIV3Model(tcfg).cuda()
    mod.eval()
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
    P = FP.set_orv(P, FP.map_weights(mod, cfg, kinds))
    rng = np.random.default_rng(7)
    raw = []
    for _ in range(3):
        ids = rng.integers(0, 255, (2, seq)).astype(np.int32)
        raw.append((ids, ids.copy()))
    tables = VP.make_rope_tables(cfg, seq)
    bpt = 4.7363
    out = {}
    for mode in ("seg_zeros", "seg_two_doc"):
        batches = []
        for ids, lab in raw:
            if mode == "seg_zeros":
                seg = np.zeros((2, seq), np.int64)
            else:
                seg = np.zeros((2, seq), np.int64)
                seg[:, seq // 2:] = 1
            batches.append((ids, lab, seg))
        val_o, nb_o, per_o = VP.eval_val_batches(
            P, cfg, kinds, tables, tables["local"][1], batches,
            top_k=2, shared=True, use_seg=True, ce_chunk=0)
        per_t = []
        with torch.no_grad():
            for ids, lab, seg in batches:
                it = torch.tensor(ids.astype(np.int64), device="cuda")
                lt = torch.tensor(lab.astype(np.int64), device="cuda")
                st = torch.tensor(seg.astype(np.int64), device="cuda")
                o = mod(it, targets=lt, seg_id=st)
                per_t.append(float(o[1].detach().cpu()))
        val_t = sum(per_t) / len(per_t)
        mo = OBS.val_metrics(val_o, bpt)
        mt = {"bpb": val_t / (bpt * math.log(2.0)), "ppl": math.exp(val_t)}
        out[mode] = {
            "val_orv": val_o, "val_pyt": val_t,
            "rel": abs(val_o - val_t) / max(abs(val_t), 1e-12),
            "per_batch_rel": [abs(x - y) / max(abs(y), 1e-12)
                              for x, y in zip(per_o, per_t)],
            "n_batches": [nb_o, len(per_t)],
            "bpb_orv": mo["bpb"], "bpb_pyt": mt["bpb"],
            "bpb_rel": abs(mo["bpb"] - mt["bpb"]) / max(mt["bpb"], 1e-12),
            "ppl_orv": mo["ppl"], "ppl_pyt": mt["ppl"],
            "bytes_per_token": bpt,
        }
    # 额外对照：无 seg 路径（use_seg=False / seg_id=None）
    batches0 = [(ids, lab, np.zeros((2, seq), np.int64)) for ids, lab in raw]
    val_o, _, per_o = VP.eval_val_batches(
        P, cfg, kinds, tables, tables["local"][1], batches0,
        top_k=2, shared=True, use_seg=False, ce_chunk=0)
    per_t = []
    with torch.no_grad():
        for ids, lab, _ in batches0:
            it = torch.tensor(ids.astype(np.int64), device="cuda")
            lt = torch.tensor(lab.astype(np.int64), device="cuda")
            o = mod(it, targets=lt, seg_id=None)
            per_t.append(float(o[1].detach().cpu()))
    val_t = sum(per_t) / len(per_t)
    out["noseg"] = {"val_orv": val_o, "val_pyt": val_t,
                    "rel": abs(val_o - val_t) / max(abs(val_t), 1e-12)}
    return out


def _run(cmd, env, cwd):
    r = subprocess.run(cmd, capture_output=True, timeout=900, env=env, cwd=cwd)
    txt = ((r.stdout or b"") + (r.stderr or b"")).decode("gbk", "replace")
    return r.returncode, txt


def part_c_cli():
    work = r"D:\orv_work\obs_test"
    if os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(work, exist_ok=True)
    seq, vocab = 64, 512
    rng = np.random.default_rng(42)
    ids = rng.integers(0, 255, (1, seq * 8)).astype(np.int64)
    npz = os.path.join(work, "train.npz")
    np.savez(npz, input_ids=ids, labels=ids.copy(), seg_id=np.zeros_like(ids))
    vids = rng.integers(0, 255, (1, seq * 6)).astype(np.int64)
    vnpz = os.path.join(work, "val.npz")
    np.savez(vnpz, input_ids=vids, labels=vids.copy(), seg_id=np.zeros_like(vids))
    env = {**os.environ, "PYTHONUTF8": "1",
           "PYTHONPATH": r"D:\orv_work\orv_1036\python",
           "ORV_OVERLAY": r"D:\orv_work\orv_1036\python",
           "PYT_DIR": r"D:\TGAI-V3-1.5B\03_src"}
    base = [
        r"C:\Python311\python.exe", "-m", "tgai_go.train.v3_pretrain",
        "--data", npz, "--seq", str(seq), "--d", "64", "--layers", "2", "--E", "2",
        "--n_q", "4", "--d_ff", "128", "--vocab", str(vocab), "--csa", "2",
        "--qk-norm", "--moe-post-norm", "--tie-embeddings", "--moe-balance", "quantile",
        "--z-loss", "1e-4", "--aux-alpha", "1e-4", "--pad-id", "256", "--seed", "42",
        "--opt", "adamw", "--lr", "3e-4", "--wd", "0.1", "--warmup-steps", "0",
        "--min-lr-ratio", "0.1", "--grad-clip", "1.0", "--log-every", "1",
        "--ckpt-every", "0", "--amp", "off", "--no-seg", "--batch", "1",
        "--accum", "1", "--steps", "4"]
    outdir = os.path.join(work, "obs_run")
    rc, txt = _run(base + [
        "--val-data", vnpz, "--val-every", "2", "--val-batches", "2",
        "--bytes-per-token", "4.7363", "--spike-window", "32", "--spike-sigma", "6.0",
        "--on-spike", "warn", "--qk-clip-tau", "100", "--qk-telemetry-every", "1",
        "--out", outdir, "--json-out", os.path.join(outdir, "result.json")], env, work)
    if rc != 0:
        return {"stage": "main", "rc": rc, "tail": txt[-2000:]}
    j = json.load(open(os.path.join(outdir, "result.json"), encoding="utf-8"))
    recs = [json.loads(l) for l in open(os.path.join(outdir, "train_log.jsonl"),
                                        encoding="utf-8") if l.strip()]
    val_steps = [r["step"] for r in recs if "val_loss" in r]
    bpb_ok = all(abs(r["val_bpb"] - r["val_loss"] / (4.7363 * math.log(2.0))) < 1e-8
                 for r in recs if "val_loss" in r)
    ppl_ok = all(abs(r["val_ppl"] - math.exp(r["val_loss"])) /
                 max(math.exp(r["val_loss"]), 1e-9) < 1e-8
                 for r in recs if "val_loss" in r)
    qk_vals = [r.get("qk_max") for r in recs]
    # 尖峰告警 CLI（前 19 个窗口为固定简单模式 → loss 下降；第 20 个窗口随机 → 跳升）
    pseq = 32
    sp = os.path.join(work, "spike.npz")
    _tmp = np.zeros((25, pseq), np.int64)
    np.savez(sp, input_ids=_tmp, labels=_tmp.copy(), seg_id=np.zeros_like(_tmp))
    _vc = VP.PackedCorpus([sp], seq=pseq, seed=7, vocab=256, verbose=False)
    _order = [int(x) for x in _vc.window_order(0, 0)]
    rows = np.zeros((25, pseq), np.int64)
    for _t, _k in enumerate(_order[:25]):
        # 前 19 个被取到的窗口 = 全 0（loss 快速下降）；之后随机（loss 跳升）
        if _t >= 19:
            rows[_k] = rng.integers(0, 255, pseq).astype(np.int64)
    np.savez(sp, input_ids=rows, labels=rows.copy(), seg_id=np.zeros_like(rows))
    sb = [
        r"C:\Python311\python.exe", "-m", "tgai_go.train.v3_pretrain",
        "--data", sp, "--seq", str(pseq), "--d", "32", "--layers", "1", "--E", "2",
        "--n_q", "2", "--d_ff", "64", "--vocab", "256", "--seed", "7",
        "--opt", "adamw", "--lr", "1e-2", "--wd", "0.0", "--warmup-steps", "0",
        "--min-lr-ratio", "0.1", "--grad-clip", "1.0", "--log-every", "5",
        "--ckpt-every", "0", "--amp", "off", "--no-seg", "--batch", "1",
        "--accum", "1", "--steps", "25", "--spike-window", "32",
        "--spike-sigma", "0.0", "--on-spike", "warn"]
    s_out = os.path.join(work, "spike_warn")
    rc_s, txt_s = _run(sb + ["--out", s_out,
                             "--json-out", os.path.join(s_out, "result.json")], env, work)
    spike_res = {"rc": rc_s}
    if rc_s == 0:
        js = json.load(open(os.path.join(s_out, "result.json"), encoding="utf-8"))
        spike_res.update({
            "n_spikes": len(js.get("spikes") or []),
            "spikes": (js.get("spikes") or [])[:3],
            "stdout_has_spike": "[spike]" in txt_s,
            "status": js.get("status"),
        })
    else:
        spike_res["tail"] = txt_s[-1200:]
    # abort 模式（同一数据/阈值）
    s_out2 = os.path.join(work, "spike_abort")
    cmd_ab = [x for x in sb if x not in ("--on-spike", "warn")] + [
        "--on-spike", "abort", "--out", s_out2,
        "--json-out", os.path.join(s_out2, "result.json")]
    rc_a, txt_a = _run(cmd_ab, env, work)
    spike_abort = {"rc": rc_a}
    if rc_a == 2:
        m = [l for l in txt_a.splitlines() if l.startswith("RESULT ")]
        rr = json.loads(m[-1][7:]) if m else None
        spike_abort.update({
            "result": rr,
            "has_abort_dump": bool(rr and os.path.isdir(rr.get("dump", ""))),
            "status_kind": "aborted",
        })
    else:
        spike_abort["tail"] = txt_a[-1200:]
    return {
        "val_steps": val_steps,
        "rec_keys": sorted(recs[0].keys()),
        "n_recs": len(recs),
        "val_history_len": len(j.get("val_history") or []),
        "val_history": (j.get("val_history") or [])[:2],
        "best_val": j.get("best_val"), "best_val_step": j.get("best_val_step"),
        "bpb_ok": bpb_ok, "ppl_ok": ppl_ok,
        "result_has": {k: (k in j) for k in
                       ("val_history", "best_val", "spikes", "spike",
                        "bytes_per_token", "bpb_k", "ce_losses", "aux_losses",
                        "qk_clip")},
        "qk_max_nonnull": sum(1 for x in qk_vals if x is not None),
        "qk_max_first": next((x for x in qk_vals if x is not None), None),
        "log_has_val": ("val=" in txt and "bpb=" in txt),
        "log_has_qkmax": ("qkmax=" in txt),
        "ces_aux_ok": all(abs(r["loss"] - r["aux"] - r["ce_loss"]) < 1e-8
                          for r in recs),
        "spike_warn": spike_res,
        "spike_abort": spike_abort,
    }


def part_d_order():
    """数据顺序对拍：ORV PackedCorpus.window_order vs PyT PackedDataset.order。"""
    work = r"D:\orv_work\obs_order"
    if os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(work, exist_ok=True)
    seq, vocab = 64, 128
    ns = [3, 2, 4]
    starts = np.cumsum([0] + ns[:-1]).tolist()
    for si, n in enumerate(ns):
        ids = np.zeros((n, seq), np.int64)
        for k in range(n):
            ids[k, :] = starts[si] + k + 1     # 编码全局窗口号+1（每个 token 相同）
        np.savez(os.path.join(work, "part-%05d.npz" % si),
                 input_ids=ids, labels=ids.copy(), seg_id=np.zeros_like(ids))
    paths = sorted(os.path.join(work, f) for f in os.listdir(work)
                   if f.endswith(".npz"))
    pc = VP.PackedCorpus(paths, seq=seq, seed=43, vocab=vocab, verbose=False)
    ds = T3.PackedDataset(work, seed=43)
    out = {"n_windows": [pc.total_windows, ds.n]}
    for ep in (0, 999):
        order = [int(x) for x in ds.order(epoch=ep)]
        pc.rewind(epoch=ep)
        ids_o, _, _ = pc.take(len(order))
        seq_o = [int(x) - 1 for x in ids_o[:, 0]]
        ids_t, _, _ = ds.get_batch(order)
        seq_t = [int(x) - 1 for x in ids_t[:, 0].cpu().numpy()]
        out["epoch%d" % ep] = {
            "match_pyt_order": seq_o == seq_t,
            "match_global_order": seq_o == order,
            "orv_first8": seq_o[:8], "pyt_first8": seq_t[:8],
        }
    return out


def main():
    out = {}
    try:
        out["spike_detector"] = part_a_spike()
    except Exception as e:  # noqa: BLE001
        out["spike_error"] = repr(e)
    ap = VP.build_arg_parser()
    try:
        out["val_parity"] = part_b_val(ap)
    except Exception as e:  # noqa: BLE001
        import traceback
        out["val_error"] = repr(e) + "\n" + traceback.format_exc()[-1500:]
    try:
        out["cli"] = part_c_cli()
    except Exception as e:  # noqa: BLE001
        import traceback
        out["cli_error"] = repr(e) + "\n" + traceback.format_exc()[-1500:]
    try:
        out["data_order"] = part_d_order()
    except Exception as e:  # noqa: BLE001
        import traceback
        out["order_error"] = repr(e) + "\n" + traceback.format_exc()[-1500:]
    print("OBS:" + json.dumps(out, ensure_ascii=True))


if __name__ == "__main__":
    main()
