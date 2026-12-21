# -*- coding: utf-8 -*-
"""Round 27: 验证 PyTorch AddOps 的 sum(-1) / sum(0) 归约计划，用于 RMSNorm backward 对齐。"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch

torch.manual_seed(25)


def st(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    d = np.abs(a - b)
    return {"max_abs": float(d.max()), "max_rel": float(d.max() / max(float(np.abs(b).max()), 1e-12)),
            "eq": float((d == 0).mean())}


def _tree(v):
    """v: (32, cols) -> lane0，warp shfl_down offsets 1,2,4,8,16（缺失 lane 视 0 补齐）。"""
    v = v.astype(np.float32)
    for off in (1, 2, 4, 8, 16):
        v = (v[:32 - off] + v[off:]).astype(np.float32)
        if off < 16:
            pad = np.zeros((32, v.shape[1]), np.float32)
            pad[:v.shape[0]] = v
            v = pad
    return v[0]


def add_last_plan(vals):
    """模拟 torch.sum(last dim) 的 AddOps 计划：d>128 向量化 float4；d<=128 标量；block=(32,bh)。"""
    vals = np.ascontiguousarray(vals, np.float32)
    rows, d = vals.shape
    if d > 128:
        dim0 = d // 4
        acc = np.zeros((rows, 32, 4), np.float32)
        for idx0 in range(0, dim0, 32):
            l = np.arange(min(32, dim0 - idx0))
            vv = vals[:, idx0 * 4:(idx0 + len(l)) * 4].reshape(rows, -1, 4)
            acc[:, l, :] = (acc[:, l, :] + vv).astype(np.float32)
        v = (((acc[:, :, 0] + acc[:, :, 1]).astype(np.float32) + acc[:, :, 2]).astype(np.float32)
             + acc[:, :, 3]).astype(np.float32)
    else:
        acc = np.zeros((rows, 32, 4), np.float32)
        idx = 0
        while idx + 3 * 32 < d:
            for i in range(4):
                j = idx + i * 32
                acc[:, :, i] = (acc[:, :, i] + vals[:, j:j + 32]).astype(np.float32)
            idx += 128
        for i in range(4):
            j = idx + i * 32
            if j < d:
                w = min(32, d - j)
                acc[:, :w, i] = (acc[:, :w, i] + vals[:, j:j + w]).astype(np.float32)
        v = (((acc[:, :, 0] + acc[:, :, 1]).astype(np.float32) + acc[:, :, 2]).astype(np.float32)
             + acc[:, :, 3]).astype(np.float32)
    v = v.T                                  # (32, rows)
    return _tree(v)


def sum0_plan(prod):
    """模拟 torch.sum(dim=0)：标量 AddOps，block.x=32 沿 rows 归约，每输出列一个 warp。"""
    prod = np.ascontiguousarray(prod, np.float32)
    rows, d = prod.shape
    accs = [np.zeros((32, d), np.float32) for _ in range(4)]
    idx = 0
    while idx + 3 * 32 < rows:
        for i in range(4):
            accs[i] = (accs[i] + prod[idx + i * 32:idx + i * 32 + 32, :]).astype(np.float32)
        idx += 128
    for i in range(4):
        j = idx + i * 32
        if j < rows:
            w = min(32, rows - j)
            accs[i][:w, :] = (accs[i][:w, :] + prod[j:j + w, :]).astype(np.float32)
    v = (((accs[0] + accs[1]).astype(np.float32) + accs[2]).astype(np.float32) + accs[3]).astype(np.float32)
    return _tree(v)


def main():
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
        xn = x.cpu().numpy(); wn = w.cpu().numpy(); dyn = dy.cpu().numpy()
        rmsn = rms.detach().cpu().numpy()[:, 0]; nn = n.detach().cpu().numpy()[:, 0]
        refdx = xt.grad.detach().cpu().numpy(); refdw = wt.grad.detach().cpu().numpy()
        prod = (dyn * (xn * rmsn[:, None])).astype(np.float32)
        dw = sum0_plan(prod)
        g1 = (dyn * wn).astype(np.float32)
        dot = add_last_plan((g1 * xn).astype(np.float32))
        gu = (-0.5 * dot * (rmsn ** 3)).astype(np.float32)
        gn = ((gu / np.float32(d)).astype(np.float32) * (2 * nn)).astype(np.float32)
        dx = (g1 * rmsn[:, None] + (gn[:, None] * xn / nn[:, None])).astype(np.float32)
        r = {"rows": rows, "d": d, "dw": st(dw, refdw), "dx": st(dx, refdx)}
        out.append(r); print(r, flush=True)
    print("R27SUM:" + str(out))


if __name__ == "__main__":
    main()
