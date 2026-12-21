# -*- coding: utf-8 -*-
"""Round 43 NaN isolation: run B1 seq1024 accum1 exact on a modified copy of first real shard."""
import os, sys, shutil, subprocess, time, json
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

variant = sys.argv[1]
src = r"D:\TGAI-V3-1.5B\01_corpus\packed_1024\train\part-00000.npz"
droot = r"D:\orv_work\diag_data_%s" % variant
if os.path.isdir(droot):
    shutil.rmtree(droot)
os.makedirs(droot, exist_ok=True)
z = np.load(src)
data = {k: z[k] for k in z.files}
if variant == "labels_ids":
    data["labels"] = data["input_ids"].copy()
elif variant == "lowids":
    data["input_ids"] = (data["input_ids"].astype(np.int64) % 512).astype(np.int32)
    data["labels"] = data["input_ids"].copy()
elif variant == "segzero":
    data["seg_id"] = np.zeros_like(data["seg_id"])
elif variant == "interior_ignore":
    data["labels"] = data["input_ids"].copy()
    data["labels"][:, 100] = -100
    data["labels"][:, 600] = -100
elif variant == "seg_pad":
    data["labels"] = data["input_ids"].copy()
    data["labels"][:, -2:] = -100
    data["seg_id"][:, -2:] = -1
elif variant == "pad_tail":
    data["labels"] = data["input_ids"].copy()
    data["input_ids"][:, -2:] = 256
    data["labels"][:, -2:] = -100
    data["seg_id"][:, -2:] = -1
elif variant == "seg_pad_noignore":
    data["labels"] = data["input_ids"].copy()
    data["seg_id"][:, -2:] = -1
elif variant == "origcopy":
    pass
else:
    raise SystemExit("unknown variant " + variant)
np.savez(os.path.join(droot, "part-00000.npz"), **data)

work = r"D:\orv_work\diag_var_%s%s" % (variant, os.environ.get("DIAG_TAG",""))
if os.path.isdir(work):
    shutil.rmtree(work)
os.makedirs(work, exist_ok=True)
OVERLAY = r"D:\orv_work\orv_1036\python"
PY = r"C:\Python311\python.exe"
cmd = [PY, "-u", "-m", "tgai_go.train.v3_pretrain",
       "--preset", "save_v3_1_5b", "--seq", "1024", "--max-seq", "1024",
       "--data", droot, "--batch", "1", "--accum", "1", "--steps", "1", "--stop-at", "1",
       "--opt", "muon", "--lr", "5.2e-4", "--muon-lr", "0.042",
       "--muon-adjust", "match_rms_adamw", "--ns-steps", "5",
       "--ns-dtype", "fp16", "--muon-state-dtype", "fp16",
       "--wd", "0.1", "--momentum", "0.95", "--grad-clip", "1.0",
       "--warmup-steps", "2000", "--min-lr-ratio", "0.02",
       "--amp", "off", "--grad-ckpt", "--ce-chunk", "512",
       "--qk-telemetry-every", "4", "--log-every", "1", "--seed", "42",
       "--no-final-save", "--out", work, "--json-out", os.path.join(work, "result.json")]
if os.environ.get("DIAG_NO_CKPT") == "1":
    cmd.remove("--grad-ckpt")
if os.environ.get("DIAG_NO_CE_CHUNK") == "1":
    cmd.remove("--ce-chunk"); cmd.remove("512")
if os.environ.get("DIAG_NO_PADMASK") == "1":
    cmd += ["--pad-id", "999999"]
if os.environ.get("DIAG_NO_AUX") == "1":
    cmd += ["--z-loss", "0", "--aux-alpha", "0"]
env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=OVERLAY, ORV_OVERLAY=OVERLAY,
           PYT_DIR=r"D:\TGAI-V3-1.5B\03_src", PYTHONIOENCODING="utf-8",
           TG_CE_FAST="0")
t = time.time()
r = subprocess.run(cmd, capture_output=True, timeout=300, env=env, cwd=r"D:\orv_work")
txt = ((r.stdout or b"") + (r.stderr or b"")).decode("utf-8", "replace")
print("VARIANT", variant, "RC", r.returncode, "wall", round(time.time() - t, 1))
print(txt[-1800:])
open(os.path.join(work, "run.log"), "w", encoding="utf-8").write(txt)
