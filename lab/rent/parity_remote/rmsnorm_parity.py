# -*- coding: utf-8 -*-
"""V100：ORV `V.rmsnorm_orv` vs PyTorch 手动 RMSNorm 逐位对拍（Round 19）。

PyTorch 参考：`x * torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+1e-6) * w`，
与 `model_v3.py::RMSNorm.forward` 相同。覆盖生产 dims（d=1024/64）与多种
rows/d、对齐/非对齐尾部；并记录 d=129/255 非对齐行首的已知残差。
"""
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
    torch.manual_seed(12)
    shapes = [(128, 1024), (2048, 64), (128, 64), (128, 128), (8, 128),
              (1, 128), (128, 256), (128, 512), (64, 1664), (128, 32),
              (128, 16), (100, 100), (1, 1024), (8, 1024), (128, 132),
              (128, 129), (128, 255)]
    out = {}
    for rows, d in shapes:
        x = torch.randn(rows, d, device="cuda", dtype=torch.float32)
        w = torch.randn(d, device="cuda", dtype=torch.float32) * 0.2 + 1.0
        ref = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w).cpu().numpy()
        xt = T.tensor(np.ascontiguousarray(x.cpu().numpy()), requires_grad=False)
        wt = T.tensor(np.ascontiguousarray(w.cpu().numpy()), requires_grad=False)
        o = V.rmsnorm_orv(xt, wt).to_numpy()
        dd = np.abs(o - ref)
        out[f"{rows}x{d}"] = {
            "max_abs": float(dd.max()),
            "rel": float(dd.max() / max(float(np.abs(ref).max()), 1e-12)),
            "eq": float((o == ref).mean()),
        }
    prod = {k: out[k] for k in ("128x1024", "2048x64", "128x64", "128x128")}
    all_exact = all(v["eq"] == 1.0 for v in out.values())
    print("RMSPAR:" + json.dumps({"prod": prod, "all": out,
                                  "prod_exact": all(v["eq"] == 1.0 for v in prod.values()),
                                  "all_exact": all_exact}, ensure_ascii=True))


if __name__ == "__main__":
    main()
