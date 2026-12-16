# -*- coding: utf-8 -*-
"""V100：ORV `V.situ_glu_orv` 前向 vs PyTorch SiTUGLUFFN 公式逐位对拍（Round 20）。"""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\orv_work\orv_1036\python")

import numpy as np
import torch

import tgai_go.train as T
from tgai_go.train import v3_ops as V


def main():
    T.set_default_device("cuda")
    torch.manual_seed(21)
    res = {}
    for M, d, dff in ((128, 1024, 1664), (128, 128, 256), (1, 1024, 1664),
                      (2048, 64, 256), (64, 1024, 1664)):
        x = torch.randn(M, d, device="cuda") * 0.5
        w1 = torch.randn(dff, d, device="cuda") * 0.05
        w2 = torch.randn(dff, d, device="cuda") * 0.05
        w3 = torch.randn(d, dff, device="cuda") * 0.05
        g = x @ w1.T
        u = x @ w2.T
        gate = (4.0 * torch.tanh(g / 4.0)) * torch.sigmoid(g)
        up = 25.0 * torch.tanh(u / 25.0)
        ref = ((gate * up) @ w3.T).cpu().numpy()
        ox = T.tensor(np.ascontiguousarray(x.cpu().numpy()))
        ow1 = T.tensor(np.ascontiguousarray(w1.cpu().numpy()))
        ow2 = T.tensor(np.ascontiguousarray(w2.cpu().numpy()))
        ow3 = T.tensor(np.ascontiguousarray(w3.cpu().numpy()))
        o = V.situ_glu_orv(ox, ow1, ow2, ow3).to_numpy()
        dd = np.abs(o - ref)
        res[f"{M}x{d}x{dff}"] = {
            "max_abs": float(dd.max()),
            "rel": float(dd.max() / max(float(np.abs(ref).max()), 1e-12)),
            "eq": float((o == ref).mean()),
        }
    print("SITUPAR:" + json.dumps(res, ensure_ascii=True))


if __name__ == "__main__":
    main()
