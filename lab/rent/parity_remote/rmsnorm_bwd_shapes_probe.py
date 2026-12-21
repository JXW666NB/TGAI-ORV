# -*- coding: utf-8 -*-
"""Round 28: 广形状 RMSNorm forward/backward 逐位对拍（ORV vector_norm 内核 vs PyTorch 公式+autograd）。"""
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
    torch.manual_seed(28)
    shapes = [(32, 256), (256, 256), (512, 256), (1024, 256), (2048, 256),
              (16, 1024), (8, 1024), (256, 1024), (1024, 1024),
              (128, 64), (64, 64), (32, 64), (512, 64), (1024, 64),
              (127, 1024), (200, 64), (128, 768), (192, 256)]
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
    print("R28SHAPES:" + json.dumps(out, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
