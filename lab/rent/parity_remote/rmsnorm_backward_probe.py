# -*- coding: utf-8 -*-
"""Round 26: RMSNorm backward 对拍（ORV 新 vector_norm 前向 + 旧 rmsnorm_bwd）vs PyTorch autograd。
仅测量，不改代码：定位反向是否还与 PyTorch vector_norm autograd 有 1e-7 级差。"""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\orv_work\orv_1036\python")
import numpy as np
import torch

import tgai_go.train as T
from tgai_go.train import v3_ops as V

T.set_default_device("cuda")


def arr(x):
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x.to_numpy(), np.float32)


def st(a, b):
    d = np.abs(a - b)
    return {"max_abs": float(d.max()),
            "max_rel": float(d.max() / max(float(np.abs(b).max()), 1e-12)),
            "eq": float((a == b).mean())}


def main():
    torch.manual_seed(25)
    out = []
    for rows, d in ((128, 1024), (2048, 64), (128, 256), (128, 128)):
        x = torch.randn(rows, d, device="cuda", dtype=torch.float32) * 0.7
        w = torch.randn(d, device="cuda", dtype=torch.float32) * 0.2 + 1.0
        dy = torch.randn(rows, d, device="cuda", dtype=torch.float32) * 0.3
        xt = x.clone().requires_grad_(True); wt = w.clone().requires_grad_(True)
        n = torch.linalg.vector_norm(xt, 2, -1, keepdim=True, dtype=torch.float32).clamp_min(1e-12)
        rms = torch.rsqrt(n * n / d + 1e-6)
        y = (xt * rms).type_as(xt) * wt
        (y * dy).sum().backward()
        xo = T.tensor(np.ascontiguousarray(x.cpu().numpy()), requires_grad=True)
        wo = T.tensor(np.ascontiguousarray(w.cpu().numpy()), requires_grad=True)
        dyo = T.tensor(np.ascontiguousarray(dy.cpu().numpy()))
        yo = V.rmsnorm_orv(xo, wo)
        (yo * dyo).sum().backward()
        r = {"rows": rows, "d": d,
             "dx": st(arr(xo.grad), xt.grad.detach().cpu().numpy()),
             "dw": st(arr(wo.grad), wt.grad.detach().cpu().numpy())}
        out.append(r)
        print(json.dumps(r, ensure_ascii=True), flush=True)
    print("R26RMSBWD:" + json.dumps(out, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
