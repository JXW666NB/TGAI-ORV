# -*- coding: utf-8 -*-
"""Round 33: ORV AdamW (CUDA) vs torch.optim.AdamW default (foreach=True) bitwise."""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\orv_work\orv_1036\python")
import numpy as np
import torch

import tgai_go.train as T

T.set_default_device("cuda")


def main():
    out = {}
    rng = np.random.default_rng(23)
    shapes = [(10000,), (1024, 256), (33, 7), (4,)]
    for wd in (0.1, 0.0):
        p0 = [rng.normal(0, 0.1, s).astype(np.float32) for s in shapes]
        gs = [[rng.normal(0, 0.01, s).astype(np.float32) for s in shapes] for _ in range(3)]
        ours = [T.tensor(a.copy(), requires_grad=True) for a in p0]
        ref = [torch.tensor(a.copy(), device="cuda", requires_grad=True) for a in p0]
        lr, betas, eps = 5.2e-4, (0.9, 0.95), 1e-8
        opt_o = T.optim.AdamW(ours, lr=lr, betas=betas, eps=eps, weight_decay=wd)
        opt_r = torch.optim.AdamW(ref, lr=lr, betas=betas, eps=eps, weight_decay=wd)
        steps = []
        for st in range(3):
            for i in range(len(ours)):
                ours[i].grad = T.tensor(gs[st][i].copy(), requires_grad=False)
                ref[i].grad = torch.tensor(gs[st][i].copy(), device="cuda")
            opt_o.step(); opt_r.step()
            opt_o.zero_grad(); opt_r.zero_grad()
            so = [np.asarray(x.to_numpy(), np.float32) for x in ours]
            sr = [x.detach().cpu().numpy() for x in ref]
            all_eq = float(np.mean([float((a == b).mean()) for a, b in zip(so, sr)]))
            mx = float(max(float(np.abs(a - b).max()) for a, b in zip(so, sr)))
            meq = []; veq = []
            for i in range(len(ours)):
                stt = opt_r.state[ref[i]]
                mo = T.Tensor._from_gpu(opt_o.m[i], requires_grad=False).to_numpy()
                vo = T.Tensor._from_gpu(opt_o.v[i], requires_grad=False).to_numpy()
                mt = stt["exp_avg"].detach().float().cpu().numpy()
                vt = stt["exp_avg_sq"].detach().float().cpu().numpy()
                meq.append(float((mo == mt).mean())); veq.append(float((vo == vt).mean()))
            steps.append({"step": st, "eq_frac": all_eq, "max_abs": mx,
                          "m_eq_frac": float(np.mean(meq)), "v_eq_frac": float(np.mean(veq))})
        out["wd_%g" % wd] = steps
    print("R33ADAMW:" + json.dumps(out, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
