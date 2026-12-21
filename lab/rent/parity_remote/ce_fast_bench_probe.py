# -*- coding: utf-8 -*-
"""Round 38: TG_CE_FAST=1 accuracy/speed at V=96000 (production vocab) vs exact numpy path."""
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\orv_work\orv_1036\python")
import numpy as np
import torch
import torch.nn.functional as F

import tgai_go.train as T

T.set_default_device("cuda")


def rel(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return float(np.abs(a - b).max() / max(float(np.abs(b).max()), 1e-12))


def main():
    rng = np.random.default_rng(38)
    V = 96000
    out = {}
    for N in (512, 1024):
        lg_np = rng.normal(0, 1, (N, V)).astype(np.float32)
        tg_np = rng.integers(0, V, (N,)).astype(np.int64)
        lg_t = torch.tensor(lg_np, device="cuda", requires_grad=True)
        tg_t = torch.tensor(tg_np, device="cuda")
        lt = F.cross_entropy(lg_t, tg_t, reduction="sum")
        gt = torch.autograd.grad(lt, [lg_t])[0]
        r = {}
        for fast in (0, 1):
            os.environ["TG_CE_FAST"] = str(fast)
            lo = T.tensor(lg_np, requires_grad=True)
            lv = T.functional.cross_entropy(lo, tg_np, reduction="sum")
            val = float(np.asarray(lv.to_numpy()).reshape(-1)[0])
            lv.backward()
            torch.cuda.synchronize()
            go = lo.grad.to_numpy()
            # timing fwd+bwd (sync)
            lo2 = T.tensor(lg_np, requires_grad=True)
            T.functional.cross_entropy(lo2, tg_np, reduction="sum").backward()  # warmup
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(3):
                lo2.grad = None
                l2 = T.functional.cross_entropy(lo2, tg_np, reduction="sum")
                l2.backward()
                torch.cuda.synchronize()
            dt = (time.time() - t0) / 3
            r["fast" if fast else "numpy"] = {
                "loss_rel": abs(val - float(lt.detach().cpu())) / abs(float(lt.detach().cpu())),
                "grad_max_rel": rel(go, gt.detach().cpu().numpy()),
                "fwd_bwd_s": dt}
            lo.grad = None; lo2.grad = None
        os.environ["TG_CE_FAST"] = "1"
        out["N%d" % N] = r
    print("R38CEBENCH:" + json.dumps(out, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
