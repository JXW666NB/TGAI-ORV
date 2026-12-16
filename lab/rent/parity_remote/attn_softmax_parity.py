# -*- coding: utf-8 -*-
"""V100：ORV `attn_mask_softmax_` vs PyTorch `torch.softmax(-1)` 对拍（Round 21）。

用于判断 d=1024 前向残差是否可能来自 attention softmax 的 1 ulp 归约差。
"""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\orv_work\orv_1036\python")

import numpy as np
import torch

import tgai_go.train as T


def main():
    T.set_default_device("cuda")
    rt = T._cuda()
    torch.manual_seed(33)
    res = {}
    for rows, k in ((2048, 128), (16384, 128), (128, 128), (2048, 32)):
        s = torch.randn(rows, k, device="cuda", dtype=torch.float32)
        ref = torch.softmax(s, dim=-1).cpu().numpy()
        b = rt.h2d(np.ascontiguousarray(s.cpu().numpy()))
        rt.attn_mask_softmax_(b, causal=False)
        o = rt.d2h(b)
        dd = np.abs(o - ref)
        res[f"{rows}x{k}"] = {"max_abs": float(dd.max()),
                              "rel": float(dd.max() / max(float(np.abs(ref).max()), 1e-12)),
                              "eq": float((o == ref).mean())}
    print("SOFTPAR:" + json.dumps(res, ensure_ascii=True))


if __name__ == "__main__":
    main()
