# -*- coding: utf-8 -*-
"""R249: reproducible parallel verification report (CPU-verifiable scopes only).

What this tool verifies (honest scope):
  * ``mp_queue``  — MultiProcessGroup (spawned CPU processes + mp queues) collective contract;
  * ``gloo``      — GlooProcessGroup (torch.distributed gloo, real CPU sockets, 2 processes)
                    collective contract + one FSDP Adam step;
  * ``--full``    — existing ORV CPU multiprocess same-math selftests:
                    FSDP, ZeRO-1, TP (autograd train), EP (vs dense torch oracle).

What it does NOT verify (explicitly reported as not_verified):
  * multi-GPU NCCL collectives / multi-GPU training (needs >= 2 GPUs and NCCL);
  * GPU perf numbers; wiring FSDP/TP/PP/CP/EP into v3_pretrain; multi-node.

Exit code is 0 iff every executed check passed (a skipped optional check such as
missing gloo still exits 0 but is reported as skipped; pass ``--require-gloo`` to
make it a failure).  ``--json`` prints machine-readable output only.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from datetime import datetime, timezone

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(REPO, "python") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "python"))


def _timed(label, fn):
    t0 = time.time()
    try:
        res = fn()
        return {"ok": bool(res.get("ok")), "elapsed_s": round(time.time() - t0, 3),
                "detail": res}
    except Exception as exc:                             # noqa: BLE001
        return {"ok": False, "elapsed_s": round(time.time() - t0, 3),
                "error": "%s: %s" % (type(exc).__name__, exc),
                "traceback_tail": traceback.format_exc().splitlines()[-4:]}


def _ranks_ok(res, world):
    return {"ok": len(res) == world and all(bool(r.get("ok")) for r in res),
            "world": world, "returned": len(res),
            "pids": [r.get("pid") for r in res if "pid" in r]}


def _algo_check(fn, world, thresholds):
    """Run an MP training selftest returning {rank_results, *_rel...}; check thresholds."""
    res = fn()
    rr = res.get("rank_results") or []
    ranks_ok = len(rr) == world and all(bool(r.get("ok")) for r in rr)
    metrics = {k: round(float(res[k]), 12) for k in thresholds if k in res}
    bad = [k for k, th in thresholds.items()
           if k not in res or not (float(res[k]) < float(th))]
    pids = [r.get("pid") for r in rr if "pid" in r]
    return {"ok": bool(ranks_ok and not bad), "world": world, "ranks_ok": ranks_ok,
            "metrics": metrics, "thresholds": thresholds, "failed_metrics": bad,
            "distinct_pids": len(set(pids)), "pids": pids}


def main(argv=None):
    ap = argparse.ArgumentParser(description="ORV parallel verification (CPU-verifiable levels)")
    ap.add_argument("--json", action="store_true", help="print JSON report only")
    ap.add_argument("--full", action="store_true",
                    help="also run FSDP/ZeRO-1/TP/EP CPU multiprocess training selftests")
    ap.add_argument("--world", type=int, default=2, help="world size for algorithm selftests")
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--require-gloo", action="store_true",
                    help="fail if torch.distributed gloo is unavailable")
    args = ap.parse_args(argv)

    import tgai_go.train as T

    st = T.torch_distributed_status()
    world = max(1, int(args.world))
    checks = {}

    checks["mp_queue_collectives"] = _timed(
        "mp_queue_collectives",
        lambda: _ranks_ok(T.run_multiprocess_selftest(2, timeout=args.timeout), 2))

    if st.get("gloo"):
        checks["gloo_collectives_fsdp"] = _timed(
            "gloo_collectives_fsdp",
            lambda: _ranks_ok(T.run_multiprocess_gloo_selftest(
                2, timeout=args.timeout, include_fsdp=True), 2))
    else:
        checks["gloo_collectives_fsdp"] = {
            "ok": None, "skipped": True,
            "reason": "torch.distributed gloo unavailable (torch=%r)" % st.get("torch")}

    if args.full:
        checks["fsdp_mp_train"] = _timed(
            "fsdp_mp_train",
            lambda: _algo_check(
                lambda: T.run_multiprocess_fsdp_train_selftest(
                    world, steps=3, lr=0.01, timeout=args.timeout),
                world, {"loss_rel": 1e-5, "max_param_rel": 1e-5}))
        checks["zero1_mp_train"] = _timed(
            "zero1_mp_train",
            lambda: _algo_check(
                lambda: T.run_multiprocess_zero1_train_selftest(
                    world, steps=3, lr=0.01, timeout=args.timeout),
                world, {"loss_rel": 1e-5, "max_param_rel": 1e-5}))
        checks["tp_mp_train"] = _timed(
            "tp_mp_train",
            lambda: _algo_check(
                lambda: T.run_multiprocess_tp_train_selftest(
                    world, steps=2, lr=0.01, timeout=args.timeout),
                world, {"loss_rel": 1e-5, "max_grad_rel": 1e-5, "max_param_rel": 1e-5}))
        checks["ep_mp"] = _timed(
            "ep_mp",
            lambda: _algo_check(
                lambda: T.run_multiprocess_ep_selftest(
                    world=world, top_k=2, seed=0, timeout=args.timeout),
                world, {"out_rel": 1e-5, "dx_rel": 1e-5, "dwg_rel": 1e-5,
                        "expert_grad_rel": 1e-5, "loss_rel": 1e-6}))

    gpu_n = int(st.get("cuda_gpu_count") or 0)
    if not st.get("nccl"):
        gpu_reason = ("torch.distributed NCCL backend not available on this host "
                      "(torch=%r, gpu_count=%d)" % (st.get("torch"), gpu_n))
    elif gpu_n < 2:
        gpu_reason = ("NCCL backend compiled but only %d CUDA GPU(s) visible; multi-rank "
                      "NCCL requires >= 2 GPUs" % gpu_n)
    else:
        gpu_reason = ("%d CUDA GPUs visible; multi-GPU NCCL integration is NOT exercised "
                      "by this CPU tool and must be verified separately" % gpu_n)

    failed = [k for k, v in checks.items() if v.get("ok") is False]
    skipped = [k for k, v in checks.items() if v.get("ok") is None]
    if args.require_gloo and "gloo_collectives_fsdp" in skipped:
        failed.append("gloo_collectives_fsdp(required)")

    report = {
        "tool": "tools/verify_parallel.py",
        "round": "R249",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": st.get("torch"),
            "cuda_available": bool(st.get("cuda_available")),
            "cuda_gpu_count": gpu_n,
            "torch_distributed": bool(st.get("distributed")),
            "gloo_backend": bool(st.get("gloo")),
            "nccl_backend": bool(st.get("nccl")),
        },
        "checks": checks,
        "verified_scope": [
            "ThreadedProcessGroup contract (pytest tests/test_process_group.py)",
            "MultiProcessGroup collectives over spawned CPU processes + mp queues",
            "GlooProcessGroup collectives + one FSDP Adam step over torch.distributed gloo (CPU sockets)",
            "FSDP/ZeRO-1/TP/EP/PP/CP CPU reference same-math suites (pytest; --full reruns MP train selftests)",
        ],
        "not_verified": [
            "multi-GPU NCCL collectives and GPU training (no multi-GPU host in R249)",
            "DP 2x5090 historical speedup 1.10-1.25x (5090 unavailable; not re-run)",
            "wiring FSDP/ZeRO/TP/PP/CP/EP into v3_pretrain training loop",
            "multi-node / InfiniBand / NVLink performance",
        ],
        "gpu_nccl": {"verified": False, "multi_gpu_ready": gpu_n >= 2,
                     "nccl_backend_available": bool(st.get("nccl")),
                     "reason": gpu_reason},
        "ok": not failed,
        "failed": failed,
        "skipped": skipped,
    }

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        env = report["environment"]
        print("[verify_parallel R249] python=%s torch=%s cuda=%s gpu_count=%d gloo=%s nccl=%s"
              % (env["python"], env["torch"], env["cuda_available"], gpu_n,
                 env["gloo_backend"], env["nccl_backend"]))
        for k, v in checks.items():
            if v.get("ok") is None:
                status = "SKIP"
            else:
                status = "PASS" if v.get("ok") else "FAIL"
            extra = ""
            if v.get("ok") is False:
                extra = " :: " + str(v.get("error") or v.get("detail"))[:200]
            print("  %-24s %-4s %.2fs%s" % (k, status, v.get("elapsed_s", 0.0), extra))
        print("[gpu/NCCL] verified=False: %s" % gpu_reason)
        print("[scope] verified: " + "; ".join(report["verified_scope"]))
        print("[scope] not verified: " + "; ".join(report["not_verified"]))
        print("RESULT: %s" % ("OK" if report["ok"] else "FAILED: %s" % ", ".join(failed)))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
