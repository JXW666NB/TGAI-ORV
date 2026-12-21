# -*- coding: utf-8 -*-
"""Round 48: controlled single-variable ablations on B4 accum1 seq1024 real data (seed 42).

All variants share: save_v3_1_5b, seq1024, batch=4, accum=1, 1 step, muon, ns_steps=5,
muon-state-dtype=fp16, amp off, grad_ckpt, ce_chunk=512, real train data (first 4 windows),
exact same code/overlay and seed 42. Only ONE knob differs per variant:
  base_vec1        : current defaults (vecnorm RMSNorm, exact CE, ns fp16)
  vec0             : TG_RMSNORM_VECNORM=0   (old pow/mean RMSNorm kernel)
  fastce           : TG_CE_FAST=1           (fast CUDA CE)
  ns_fp32          : --ns-dtype fp32         (optimizer NS precision only)
  base_repeat      : repeats base_vec1       (determinism check)
  vec0_repeat      : repeats vec0            (determinism check)
"""
import json
import os
import shutil
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PY = r"C:\Python311\python.exe"
OVERLAY = r"D:\orv_work\orv_1036\python"
DATA = r"D:\TGAI-V3-1.5B\01_corpus\packed_1024\train"
WORKROOT = r"D:\orv_work\ablate_r48"

VARIANTS = [
    ("base_vec1", {}, None),
    ("vec0", {"TG_RMSNORM_VECNORM": "0"}, None),
    ("fastce", {"TG_CE_FAST": "1"}, None),
    ("ns_fp32", {}, "fp32"),
    ("base_repeat", {}, None),
    ("vec0_repeat", {"TG_RMSNORM_VECNORM": "0"}, None),
]

BASE = [
    PY, "-u", "-m", "tgai_go.train.v3_pretrain",
    "--preset", "save_v3_1_5b", "--seq", "1024", "--max-seq", "1024",
    "--data", DATA, "--batch", "4", "--accum", "1", "--steps", "1", "--stop-at", "1",
    "--opt", "muon", "--lr", "5.2e-4", "--muon-lr", "0.042",
    "--muon-adjust", "match_rms_adamw", "--ns-steps", "5",
    "--ns-dtype", "fp16", "--muon-state-dtype", "fp16",
    "--wd", "0.1", "--momentum", "0.95", "--grad-clip", "1.0",
    "--warmup-steps", "2000", "--min-lr-ratio", "0.02",
    "--amp", "off", "--grad-ckpt", "--ce-chunk", "512",
    "--qk-telemetry-every", "4", "--log-every", "1", "--seed", "42",
    "--no-final-save",
]


def main():
    if os.path.isdir(WORKROOT):
        shutil.rmtree(WORKROOT)
    os.makedirs(WORKROOT, exist_ok=True)
    rows = []
    for tag, env_extra, ns_override in VARIANTS:
        work = os.path.join(WORKROOT, tag)
        cmd = list(BASE) + ["--out", work, "--json-out", os.path.join(work, "result.json")]
        if ns_override is not None:
            i = cmd.index("--ns-dtype")
            cmd[i + 1] = ns_override
        env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=OVERLAY, ORV_OVERLAY=OVERLAY,
                   PYT_DIR=r"D:\TGAI-V3-1.5B\03_src", PYTHONIOENCODING="utf-8",
                   TG_CE_FAST="0", TG_RMSNORM_VECNORM="1")
        env.update(env_extra)
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, timeout=300, env=env, cwd=r"D:\orv_work")
        wall = time.time() - t0
        txt = ((r.stdout or b"") + (r.stderr or b"")).decode("utf-8", "replace")
        os.makedirs(work, exist_ok=True)
        open(os.path.join(work, "run.log"), "w", encoding="utf-8").write(txt)
        rec = {"tag": tag, "rc": r.returncode, "wall": round(wall, 2), "env": env_extra,
               "ns_dtype": ns_override or "fp16"}
        lp = os.path.join(work, "train_log.jsonl")
        if os.path.isfile(lp) and os.path.getsize(lp) > 0:
            d = json.loads(open(lp, encoding="utf-8").read().splitlines()[0])
            for k in ("loss", "gnorm", "ce_loss", "aux", "n_valid", "qk_max", "qk_clipped",
                      "lr", "sec", "tok_s", "peak_live"):
                rec[k] = d.get(k)
        rp = os.path.join(work, "result.json")
        if os.path.isfile(rp):
            j = json.load(open(rp, encoding="utf-8"))
            rec["status"] = j.get("status")
            rec["nvidia_peak_mib"] = j.get("nvidia_peak_mib")
            rec["pool_peak_live_gib"] = j.get("pool_peak_live_gib")
        rows.append(rec)
        print("R48ABLATE:" + json.dumps(rec, ensure_ascii=True), flush=True)
    open(os.path.join(WORKROOT, "summary.json"), "w", encoding="utf-8").write(
        json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
