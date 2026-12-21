# -*- coding: utf-8 -*-
"""Round 30: ORV accurate `__truediv__` + native sigmoid forward/backward vs PyTorch."""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\orv_work\orv_1036\python")
import numpy as np
import torch

import tgai_go.train as T
from tgai_go.train import nn_ops

T.set_default_device("cuda")


def _np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x.to_numpy(), np.float32)


def st(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    d = np.abs(a - b)
    return {"max_abs": float(d.max()), "max_rel": float(d.max() / max(float(np.abs(b).max()), 1e-12)),
            "eq_frac": float((d == 0).mean())}


def main():
    torch.manual_seed(11)
    out = {}
    # same-shape tensor/tensor
    a = torch.randn(128, 64, device="cuda") * 2 + 5
    b = torch.randn(128, 64, device="cuda").abs() + 0.5
    dy = torch.randn(128, 64, device="cuda") * 0.3
    at = a.clone().requires_grad_(True); bt = b.clone().requires_grad_(True)
    ((at / bt) * dy).sum().backward()
    ao = T.tensor(np.ascontiguousarray(a.cpu().numpy()), requires_grad=True)
    bo = T.tensor(np.ascontiguousarray(b.cpu().numpy()), requires_grad=True)
    dyo = T.tensor(np.ascontiguousarray(dy.cpu().numpy()))
    oo = ao / bo; (oo * dyo).sum().backward()
    out["div_same"] = {"fwd": st(_np(oo), (a / b).cpu().numpy()),
                       "da": st(_np(ao.grad), at.grad.cpu().numpy()),
                       "db": st(_np(bo.grad), bt.grad.cpu().numpy())}
    # broadcast: [N,k] / [N,1]
    g = torch.rand(128, 2, device="cuda") * 0.3 + 0.1
    den = g.sum(-1, keepdim=True).clamp_min(1e-9)
    dyg = torch.randn(128, 2, device="cuda") * 0.3
    gt = g.clone().requires_grad_(True); dt = den.clone().requires_grad_(True)
    ((gt / dt) * dyg).sum().backward()
    go = T.tensor(np.ascontiguousarray(g.cpu().numpy()), requires_grad=True)
    do = T.tensor(np.ascontiguousarray(den.cpu().numpy()), requires_grad=True)
    dgo = T.tensor(np.ascontiguousarray(dyg.cpu().numpy()))
    oo2 = go / do; (oo2 * dgo).sum().backward()
    out["div_bcast"] = {"fwd": st(_np(oo2), (g / den).cpu().numpy()),
                        "da": st(_np(go.grad), gt.grad.cpu().numpy()),
                        "db": st(_np(do.grad), dt.grad.cpu().numpy())}
    # scalar divisor
    s = 3.0
    at2 = a.clone().requires_grad_(True); ((at2 / s) * dy).sum().backward()
    ao2 = T.tensor(np.ascontiguousarray(a.cpu().numpy()), requires_grad=True)
    oo3 = ao2 / s; (oo3 * dyo).sum().backward()
    out["div_scalar"] = {"fwd": st(_np(oo3), (a / s).cpu().numpy()),
                         "da": st(_np(ao2.grad), at2.grad.cpu().numpy())}
    # sigmoid forward/backward (native PyTorch backward formula)
    z = torch.randn(128, 2, device="cuda") * 2.0
    dz = torch.randn(128, 2, device="cuda") * 0.3
    zt = z.clone().requires_grad_(True)
    yt = torch.sigmoid(zt); (yt * dz).sum().backward()
    zo = T.tensor(np.ascontiguousarray(z.cpu().numpy()), requires_grad=True)
    yo = nn_ops.sigmoid(zo)
    (yo * T.tensor(np.ascontiguousarray(dz.cpu().numpy()))).sum().backward()
    out["sigmoid"] = {"fwd": st(_np(yo), yt.detach().cpu().numpy()),
                      "bwd": st(_np(zo.grad), zt.grad.cpu().numpy())}
    print("R30DIVSIG:" + json.dumps(out, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
