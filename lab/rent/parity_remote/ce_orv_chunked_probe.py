# -*- coding: utf-8 -*-
"""V100 Round 24: 验证 ORV 分块 CE（全 N + ignore_index）forward/backward 对拍 PyTorch。"""
import json
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\orv_work\orv_1036\python")
import numpy as np
import torch
import torch.nn.functional as F

import tgai_go.train as T

T.set_default_device("cuda")


def arr(x):
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    if hasattr(x, "to_numpy"):
        return np.asarray(x.to_numpy(), np.float32)
    return np.asarray(x, np.float32)


def run_case(N, V, ignore_frac, scale=1.0):
    rng = np.random.default_rng(2026 + N + V + int(ignore_frac * 100))
    x = rng.normal(0, scale, (N, V)).astype(np.float32)
    tg = rng.integers(0, V, (N,)).astype(np.int64)
    if ignore_frac > 0:
        tg[rng.random(N) < ignore_frac] = -100
    xt = torch.from_numpy(x).cuda().requires_grad_(True)
    ref = F.cross_entropy(xt, torch.from_numpy(tg).cuda(), ignore_index=-100)
    ref.backward()
    refg = xt.grad.detach().cpu().numpy()

    xo = T.tensor(np.ascontiguousarray(x), requires_grad=True)
    t0 = time.time()
    out = T.functional.cross_entropy(xo, T.tensor(np.ascontiguousarray(tg)))
    out.backward()
    sec = time.time() - t0
    ov = float(np.asarray(out.to_numpy()).reshape(-1)[0])
    rv = float(ref.detach().cpu())
    g = xo.grad
    gv = arr(g) if g is not None else None
    res = {"N": N, "V": V, "ignore_frac": ignore_frac, "sec": round(sec, 3),
           "orv": ov, "pyt": rv, "loss_rel": abs(ov - rv) / max(abs(rv), 1e-12)}
    if gv is not None and np.isfinite(refg).all():
        d = np.abs(gv - refg)
        res.update({"grad_max_abs": float(d.max()),
                    "grad_max_rel": float(d.max() / max(float(np.abs(refg).max()), 1e-12)),
                    "grad_eq_frac": float((gv == refg).mean())})
    else:
        res["grad"] = "none"
    return res


def main():
    out = []
    for cfg in ((128, 1024, 0.0), (128, 1024, 0.25), (4096, 1024, 0.0),
                (4096, 1024, 0.25), (128, 96000, 0.0), (1024, 96000, 0.0)):
        r = run_case(*cfg)
        out.append(r)
        print(json.dumps(r, ensure_ascii=True), flush=True)
    print("R24ORV:" + json.dumps(out, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
