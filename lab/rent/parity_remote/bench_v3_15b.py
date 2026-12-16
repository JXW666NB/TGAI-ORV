# -*- coding: utf-8 -*-
"""V100 1.5B/16E/seq1024（save_v3_1_5b 生产配置）ORV 显存/速度基准复现脚本。

用法（V100，保证 GPU 空闲）：
  C:\\Python311\\python.exe bench_v3_15b.py --mode small_off
  C:\\Python311\\python.exe bench_v3_15b.py --mode small_gemm
  C:\\Python311\\python.exe bench_v3_15b.py --mode full_off   # ⚠ 生产满配置

⚠ 生产配方对齐提示（Round 17 审计，见 docs/measurements/PROD_RECIPE_GAP_20261216.md）：
   PyTorch 生产日志为 `精度: fp16 (autocast+GradScaler)`、`NS=fp16 state=fp16`、
   `moe_impl=sorted`、`ce_chunk=512`、`grad_ckpt=1`。本脚本已把 NS 改为 fp16
   （state 早已 fp16，匹配生产）；但 ORV 的 `--amp off/gemm` 是**保守 GEMM fp16**
   （激活/梯度仍 fp32），不是 PyT autocast；`moe_impl=sorted` 在 ORV 无对应开关
   （ORV mask 与 PyT sorted 前向 loss 相同但反向梯度差 ~1.3e-7）。
   因此 full_off/full 的运行数据不是「PyT amp fp16 生产配方」的等价基准，
   生产等价 AMP 仍待实现。

⚠ 硬件提示（2026-12-16 实测）：V100 主机在 full_off 生产满配置运行期间发生过
  两次 WHEA Machine Check Exception（处理器核心 Bus/Interconnect Error）导致
  主机意外重启（10:40:17 与 10:48:30）。full_off 模式峰值显存 32,529/32,768 MiB；
  再次运行满配置前请先排查主机硬件/供电/散热，并确保没有其他 GPU 任务。
  脚本本身不修改 ORV 代码，只按生产参数启动 v3_pretrain 并收集日志/结果。
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATA = r"D:\TGAI-V3-1.5B\01_corpus\packed_1024\train"
OVERLAY = r"D:\orv_work\orv_1036\python"
PY = r"C:\Python311\python.exe"

MODES = {
    "small_off": dict(batch=1, accum=2, amp="off", stop_at=2,
                      note="低负载：2 微步/步，2 步；NS/state fp16 匹配生产优化器"),
    "small_gemm": dict(batch=1, accum=2, amp="gemm", stop_at=2,
                       note="低负载 + ORV 保守 GEMM fp16（非 PyT autocast）"),
    "full_off": dict(batch=4, accum=48, amp="off", stop_at=2,
                     note="生产满配置 4x48=192 序列/步；⚠ 需硬件健康检查；amp off 非 PyT amp fp16"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="small_off", choices=sorted(MODES))
    ap.add_argument("--work", default=None)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--stop-at", dest="stop_at", type=int, default=None,
                    help="覆盖模式默认 stop_at（full_off 建议 1 以降低风险）")
    a = ap.parse_args()
    m = MODES[a.mode]
    stop_at = int(a.stop_at if a.stop_at is not None else m["stop_at"])
    work = a.work or (r"D:\orv_work\bench15b_%s" % a.mode)
    if os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(work, exist_ok=True)
    cmd = [PY, "-u", "-m", "tgai_go.train.v3_pretrain",
           "--preset", "save_v3_1_5b", "--seq", "1024", "--max-seq", "1024",
           "--data", DATA, "--batch", str(m["batch"]), "--accum", str(m["accum"]),
           "--steps", "27669", "--stop-at", str(stop_at),
           "--opt", "muon", "--lr", "5.2e-4", "--muon-lr", "0.042",
           "--muon-adjust", "match_rms_adamw", "--ns-steps", "5",
           "--ns-dtype", "fp16", "--muon-state-dtype", "fp16",
           "--wd", "0.1", "--momentum", "0.95", "--grad-clip", "1.0",
           "--warmup-steps", "2000", "--min-lr-ratio", "0.02",
           "--amp", m["amp"], "--grad-ckpt", "--ce-chunk", "512",
           "--qk-telemetry-every", "4", "--log-every", "1", "--seed", "42",
           "--no-final-save", "--out", work,
           "--json-out", os.path.join(work, "result.json")]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=OVERLAY,
               ORV_OVERLAY=OVERLAY, PYT_DIR=r"D:\TGAI-V3-1.5B\03_src")
    print("[bench] mode=%s note=%s stop_at=%d work=%s" % (a.mode, m["note"], stop_at, work))
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, timeout=a.timeout, env=env,
                       cwd=r"D:\orv_work")
    wall = time.time() - t0
    txt = ((r.stdout or b"") + (r.stderr or b"")).decode("utf-8", "replace")
    open(os.path.join(work, "run.log"), "w", encoding="utf-8").write(txt)
    print("[bench] rc=%d wall=%.2fs" % (r.returncode, wall))
    rp = os.path.join(work, "result.json")
    if os.path.isfile(rp):
        j = json.load(open(rp, encoding="utf-8"))
        keys = ("status", "params", "step_s_mean", "step_s_steady", "tok_s_steady",
                "pool_peak_live_gib", "nvidia_peak_mib", "losses", "batch", "accum")
        print("[bench] " + json.dumps({k: j.get(k) for k in keys}, ensure_ascii=True))
    else:
        print("[bench] no result.json; log tail:\n" + "\n".join(txt.splitlines()[-20:]))
    return 0 if r.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
