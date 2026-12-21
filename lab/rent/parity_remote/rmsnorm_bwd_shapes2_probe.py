# -*- coding: utf-8 -*-
"""Round 28b: 边界/广形状 RMSNorm fwd+bwd 逐位对拍（小 rows、非 2 幂 d、非 4 倍数回退等）。"""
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
    return {"max_abs": float(d.max()), "max_rel": float(d.max() / max(float(np.abs(b).max()), 1e-12)),
            "eq": float((a == b).mean())}


def main():
    torch.manual_seed(29)
    shapes = [(1, 1024), (2, 1024), (4, 1024), (8, 1024), (15, 1024), (17, 1024),
              (1, 256), (4, 256), (8, 256), (1, 64), (4, 64), (8, 64), (3, 64),
              (128, 1664), (64, 1664), (128, 132), (64, 132), (128, 512),
              (128, 96), (128, 160), (128, 384), (64, 128), (7, 128), (4, 128),
              (9, 1024), (1, 128), (2, 128), (127, 64), (33, 768)]
    out = []
    for rows, d in shapes:
        x = torch.randn(rows, d, device="cuda", dtype=torch.float32) * 0.7
        w = torch.randn(d, device="cuda", dtype=torch.float32) * 0.2 + 1.0
        dy = torch.randn(rows, d, device="cuda", dtype=torch.float32) * 0.3
        xt = x.clone().requires_grad_(True); wt = w.clone().requires_grad_(True)
        n = torch.linalg.vector_norm(xt, 2, -1, keepdim=True, dtype=torch.float32).clamp_min(1e-12)
        rms = torch.rsqrt(n * n / d + 1e-6); y = (xt * rms).type_as(xt) * wt
        (y * dy).sum().backward()
        xo = T.tensor(np.ascontiguousarray(x.cpu().numpy()), requires_grad=True)
        wo = T.tensor(np.ascontiguousarray(w.cpu().numpy()), requires_grad=True)
        dyo = T.tensor(np.ascontiguousarray(dy.cpu().numpy()))
        yo = V.rmsnorm_orv(xo, wo); (yo * dyo).sum().backward()
        r = {"rows": rows, "d": d,
             "y": st(arr(yo), y.detach().cpu().numpy()),
             "dx": st(arr(xo.grad), xt.grad.detach().cpu().numpy()),
             "dw": st(arr(wo.grad), wt.grad.detach().cpu().numpy())}
        out.append(r); print(json.dumps(r, ensure_ascii=True), flush=True)
    print("R28SHAPES2:" + json.dumps(out, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
