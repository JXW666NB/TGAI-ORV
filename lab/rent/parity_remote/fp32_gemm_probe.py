# -*- coding: utf-8 -*-
"""d=1024 形状的 ORV vs PyTorch fp32 GEMM / RMSNorm 精度探针（Round 19）。

用于定位 1.5B 前向残差（d1024 时 loss_rel 从 1e-7 升到 1.5e-6）是否来自
ORV `_sgemm`（cublasSgemm_v2 + PEDANTIC）与 PyTorch `cublasGemmEx`
（CUBLAS_COMPUTE_32F + CUBLAS_GEMM_DEFAULT_TENSOR_OP）的算法/归约差异。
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
    rt = T._cuda()
    torch.backends.cuda.matmul.allow_tf32 = False
    shapes = [(128, 1024, 1024), (128, 1024, 1664), (128, 1664, 1024),
              (128, 1024, 96000), (2048, 64, 128), (128, 64, 2048),
              (128, 256, 1024)]
    g = {}
    for (M, K, N) in shapes:
        torch.manual_seed(11)
        A = torch.randn(M, K, device="cuda", dtype=torch.float32) * 0.1
        B = torch.randn(N, K, device="cuda", dtype=torch.float32) * 0.1
        ref = (A @ B.T).cpu().numpy()
        a = rt.h2d(np.ascontiguousarray(A.cpu().numpy()))
        b = rt.h2d(np.ascontiguousarray(B.cpu().numpy()))
        out = rt.d2h(rt.gemm_nt(a, b))
        d = np.abs(out - ref)
        g[f"{M}x{K}x{N}"] = {
            "max_abs": float(d.max()),
            "rel": float(d.max() / max(float(np.abs(ref).max()), 1e-12)),
            "eq": float((out == ref).mean()),
        }
    # RMSNorm parity
    torch.manual_seed(12)
    x = torch.randn(128, 1024, device="cuda", dtype=torch.float32)
    w = (torch.randn(1024, device="cuda", dtype=torch.float32) * 0.2 + 1.0)
    ref_rn = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w).cpu().numpy()
    xt = T.tensor(np.ascontiguousarray(x.cpu().numpy()), requires_grad=False)
    wt = T.tensor(np.ascontiguousarray(w.cpu().numpy()), requires_grad=False)
    orv_rn = V.rmsnorm_orv(xt, wt).to_numpy()
    d = np.abs(orv_rn - ref_rn)
    rn = {"max_abs": float(d.max()),
          "rel": float(d.max() / max(float(np.abs(ref_rn).max()), 1e-12)),
          "eq": float((orv_rn == ref_rn).mean())}
    print("FP32GEMMPROBE:" + json.dumps({"gemm_nt": g, "rmsnorm": rn}, ensure_ascii=True))


if __name__ == "__main__":
    main()
