# -*- coding: utf-8 -*-
"""Round 28: sum(dim=0) 的全局归约（R=2048,D=64 -> output_vec_size=4, bw=16, bh=8, ctas=16）
候选复刻 torch.sum(dim=0) 的 bitwise 结果。"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch

torch.manual_seed(7)


def st(a, b):
    d = np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32)); b = np.asarray(b, np.float32)
    return {"max_abs": float(d.max()), "max_rel": float(d.max() / max(float(np.abs(b).max()), 1e-12)),
            "eq": float((d == 0).mean())}


def add4(a0, a1, a2, a3):
    return (((a0 + a1).astype(np.float32) + a2).astype(np.float32) + a3).astype(np.float32)


def sum0_global(prod):
    R, D = prod.shape
    ovs = 4; bw = 16; bh = 8; ctas = 16
    # lane = group g (0..15), warp = y (0..7), cta = (0..15)
    # input_idx = warp*1 + cta*8; stride = 128; vt0=4
    # per group g (4 cols):
    out = np.zeros(D, np.float32)
    for g in range(D // ovs):
        cols = [4 * g + i for i in range(4)]
        P = []
        for cta in range(ctas):
            wvals = []
            for y in range(bh):
                idx = y + cta * bh
                stride = 128
                acc = [np.zeros(4, np.float32) for _ in range(4)]
                while idx + 3 * stride < R:
                    for i in range(4):
                        rr = idx + i * stride
                        acc[i] = (acc[i] + prod[rr, cols]).astype(np.float32)
                    idx += stride * 4
                for i in range(4):
                    if idx < R:
                        acc[i] = (acc[i] + prod[idx, cols]).astype(np.float32)
                    idx += stride
                wvals.append(add4(*acc))
            # block_y tree: bh=8: off=4,2,1
            v = wvals
            off = bh // 2
            while off > 0:
                nv = [None] * off
                for yy in range(off):
                    nv[yy] = (v[yy] + v[yy + off]).astype(np.float32)
                v = nv
                off //= 2
            P.append(v[0])
        # global reduce: lane thread y combines cta=y, y+8 sequentially; then block_y tree across 8 warps
        gw = []
        for y in range(bh):
            v0 = P[y]
            v1 = P[y + bh]
            gw.append((v0 + v1).astype(np.float32))
        off = bh // 2
        while off > 0:
            ng = [None] * off
            for yy in range(off):
                ng[yy] = (gw[yy] + gw[yy + off]).astype(np.float32)
            gw = ng
            off //= 2
        for i, c in enumerate(cols):
            out[c] = gw[0][i]
    return out


def main():
    for R, D in ((2048, 64), (512, 64), (256, 64), (1024, 64)):
        v = torch.randn(R, D, device="cuda", dtype=torch.float32)
        ref = v.sum(0).cpu().numpy(); vn = v.cpu().numpy()
        # only the 2048 case follows the derived 16-CTA plan; others just report config shape mismatch risk
        if R == 2048:
            cand = sum0_global(vn); print(R, D, st(cand, ref), flush=True)
        else:
            print("skip", R, D, flush=True)


if __name__ == "__main__":
    main()
