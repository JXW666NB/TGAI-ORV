# -*- coding: utf-8 -*-
"""R221: V100 AMP-5e6 crash diagnostic runner.

Reproduces the R209 setup (V3-1.5B preset, seq1024, batch4/accum48, --opt muon,
--amp gemm, TG_FP16_MIN_OUTPUT=5000000, CUDA_LAUNCH_BLOCKING=1) and runs
controlled variants to localise the crash:

    repro        blocking=1, min_out=5e6   (expect: crash in optimizer init)
    default_min  blocking=1, default min_out (262144)  -> does blocking alone crash?
    block1e8     blocking=1, min_out=1e8   (fp16 rarely used)
    adamw        blocking=1, min_out=5e6, --opt adamw (no Muon)
    noblock5e6   no blocking, min_out=5e6, stop-at 2

usage:  python tools\\v100_amp_diag_r221.py <mode> [--timeout SEC]

Writes run.log / result.json under D:\\orv_r133\\_r221_diag\\<mode>\\ and prints
a compact summary (rc / elapsed / last error line / last step line).
"""
import argparse
import os
import subprocess
import sys
import time

PY = r"C:\Python311\python.exe"
ROOT = r"D:\orv_r133"
BASE_OUT = os.path.join(ROOT, "_r221_diag")

MODES = {
    "repro":       dict(blocking=True,  minout="5000000",   opt="muon",  stop=4),
    "default_min": dict(blocking=True,  minout=None,        opt="muon",  stop=1),
    # R224: 非 blocking + 默认 min_out（262144）—— 检验"崩不崩"到底是 5e6 导致，还是非 blocking 导致
    "default_min_noblock": dict(blocking=False, minout=None, opt="muon", stop=1),
    "block1e8":    dict(blocking=True,  minout="100000000", opt="muon",  stop=1),
    "adamw":       dict(blocking=True,  minout="5000000",   opt="adamw", stop=1),
    "noblock5e6":  dict(blocking=False, minout="5000000",   opt="muon",  stop=2),
    # R222: accum=1 变体 —— 每步只做 1 个 micro-batch（同形状，省 48× 计算）→ 给 compute-sanitizer 用
    "noblock5e6_acc1": dict(blocking=False, minout="5000000", opt="muon", stop=2, accum=1),
}


def build_cmd(out, opt, stop, accum=48):
    return [PY, "-m", "tgai_go.train.v3_pretrain", "--preset", "save_v3_1_5b",
            "--seq", "1024", "--max-seq", "1024",
            "--data", r"D:\TGAI-V3-1.5B\01_corpus\packed_1024\train",
            "--batch", "4", "--accum", str(accum), "--steps", "27669",
            "--stop-at", str(stop),
            "--opt", opt, "--lr", "5.2e-4", "--muon-lr", "0.042",
            "--muon-adjust", "match_rms_adamw", "--ns-steps", "5",
            "--ns-dtype", "fp16", "--muon-state-dtype", "fp16",
            "--wd", "0.1", "--momentum", "0.95", "--grad-clip", "1.0",
            "--warmup-steps", "2000", "--min-lr-ratio", "0.02",
            "--amp", "gemm", "--grad-ckpt", "--ce-chunk", "512",
            "--qk-telemetry-every", "4", "--log-every", "1",
            "--seed", "42", "--no-final-save",
            "--out", out, "--json-out", os.path.join(out, "result.json")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=sorted(MODES))
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--stop", type=int, default=0, help="override stop-at (0=use mode default)")
    a = ap.parse_args()
    cfg = MODES[a.mode]
    out = os.path.join(BASE_OUT, a.mode)
    os.makedirs(out, exist_ok=True)
    logp = os.path.join(out, "run.log")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.join(ROOT, "python")
    env["TG_CE_FAST"] = "1"
    env.pop("TG_FP16_MIN_OUTPUT", None)
    if cfg["minout"] is not None:
        env["TG_FP16_MIN_OUTPUT"] = cfg["minout"]
    env.pop("CUDA_LAUNCH_BLOCKING", None)
    if cfg["blocking"]:
        env["CUDA_LAUNCH_BLOCKING"] = "1"
    cmd = build_cmd(out, cfg["opt"], a.stop or cfg["stop"], accum=cfg.get("accum", 48))
    t0 = time.time()
    timed_out = False
    with open(logp, "w", encoding="utf-8", errors="replace") as lf:
        try:
            r = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT,
                               env=env, timeout=a.timeout)
            rc = r.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            rc = -999
    el = time.time() - t0
    try:
        s = open(logp, encoding="utf-8", errors="replace").read()
    except OSError:
        s = ""
    lines = s.splitlines()
    err = [l for l in lines if ("Error" in l or "Traceback" in l or "失败" in l)]
    steps = [l for l in lines if l.startswith("step ")]
    print("=== mode=%s rc=%s elapsed=%.1fs timeout=%s lines=%d"
          % (a.mode, rc, el, timed_out, len(lines)))
    print("  steps: %d  last_step: %s" % (len(steps), steps[-1][:200] if steps else "-"))
    print("  err_lines: %d" % len(err))
    for l in err[-3:]:
        print("   |", l[:300])
    if not err and lines:
        print("  last:", lines[-1][:300])
    print("  log:", logp)


if __name__ == "__main__":
    main()
