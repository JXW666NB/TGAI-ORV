# -*- coding: utf-8 -*-
"""V100：ORV `norm_l2_torch_host` vs PyTorch 2.6 CUDA `torch.norm` 逐位对拍。

覆盖 13 种形状 × 4 seeds（含非方阵、转置/连续、ctas 全局归约 1024×1024、
1664×1024）；并验证 PyTorch NS 里转置非连续视图 `G.T.norm()` 与连续 `G.norm()`
逐位相同（6 形状 × 20 seeds）。
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\orv_work\orv_1036\python")

import numpy as np
import torch

import tgai_go.train as T


def main():
    T.set_default_device("cuda")
    rt = T._cuda()
    shapes = [(32, 32), (48, 64), (64, 128), (128, 64), (128, 128),
              (256, 128), (1024, 256), (64, 1024), (256, 1024),
              (1024, 1024), (1664, 1024), (1024, 1664), (16, 1024),
              # n%4 != 0（尾部路径）与奇数尺寸
              (13, 13), (17, 31), (33, 31), (101, 41), (13, 1009), (31, 31)]
    rows = {}
    total = match = 0
    max_abs = 0.0
    for shp in shapes:
        hit = n = 0
        md = 0.0
        for sd in range(7000, 7004):
            torch.manual_seed(sd)
            G = torch.randn(*shp, device="cuda", dtype=torch.float32)
            nt = float(G.norm().item())
            xg = rt.h2d(np.ascontiguousarray(G.cpu().numpy()))
            o = float(rt.norm_l2_torch_host(xg))
            n += 1
            hit += int(o == nt)
            md = max(md, abs(o - nt))
            total += 1
            match += int(o == nt)
            max_abs = max(max_abs, abs(o - nt))
        rows[str(shp)] = {"match": hit, "n": n, "max_abs": md}
    # PyTorch NS 里转置非连续视图的 norm 等价性
    trans = {}
    for shp in ((128, 64), (256, 128), (1024, 256), (256, 64),
                (1664, 1024), (1024, 512)):
        hit = n = 0
        for sd in range(9000, 9020):
            torch.manual_seed(sd)
            G = torch.randn(*shp, device="cuda", dtype=torch.float32)
            hit += int(float(G.T.norm().item()) == float(G.norm().item()))
            n += 1
        trans[str(shp)] = {"match": hit, "n": n}
    out = {"norm": rows, "total": total, "match": match, "max_abs": max_abs,
           "transposed_noncontig": trans,
           "device_props": list(rt.device_props())}
    print("NORMPARITY:" + json.dumps(out, ensure_ascii=True))


if __name__ == "__main__":
    main()
