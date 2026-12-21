# -*- coding: utf-8 -*-
"""V100 Round 25: 按 PyTorch 2.6 ReduceNormKernel（vector_norm）的 warp 归约顺序复刻逐行 L2 范数。

参考：aten/src/ATen/native/cuda/Reduce.cuh::setReduceConfig + thread_reduce + block_x_reduce
（rows=128,d=1024 等生产形状：block=(32,16)，每个 warp 处理一行；d>128 走向量化 float4，
d<=128 走标量；warp 内 offset=1,2,4,8,16 的树形归约）。
"""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch

WARP = 32


def _lane_partials(x, vectorized):
    """返回 (rows,32) 每个 lane 的 partial。x: (rows,d) float32, C-contig."""
    rows, d = x.shape
    if vectorized:
        dim0 = d // 4
        acc = np.zeros((rows, WARP, 4), np.float32)
        # idx = lane, lane+32, ... while idx*4+3 < d
        for idx0 in range(0, dim0, WARP):
            l = np.arange(min(WARP, dim0 - idx0))
            vec = x[:, idx0 * 4:(idx0 + min(WARP, dim0 - idx0)) * 4].reshape(rows, -1, 4)
            acc[:, l, :] = (acc[:, l, :] + vec * vec).astype(np.float32)
        v = (((acc[:, :, 0] + acc[:, :, 1]).astype(np.float32) + acc[:, :, 2]).astype(np.float32)
             + acc[:, :, 3]).astype(np.float32)
        return v
    # scalar path: vt0=4 accumulators; while idx + 3*32 < d; then tail
    acc = np.zeros((rows, WARP, 4), np.float32)
    idx = 0
    while idx + (4 - 1) * WARP < d:
        for i in range(4):
            j = idx + i * WARP
            v2 = (x[:, j:j + WARP] ** 2).astype(np.float32)
            acc[:, :, i] = (acc[:, :, i] + v2).astype(np.float32)
        idx += 4 * WARP
    for i in range(4):
        j = idx + i * WARP
        if j < d:
            w = min(WARP, d - j)
            acc[:, :w, i] = (acc[:, :w, i] + x[:, j:j + w] ** 2).astype(np.float32)
    v = (((acc[:, :, 0] + acc[:, :, 1]).astype(np.float32) + acc[:, :, 2]).astype(np.float32)
         + acc[:, :, 3]).astype(np.float32)
    return v


def norm_row_np(x):
    """逐行 L2 norm，匹配 torch.linalg.vector_norm(x,2,-1,dtype=float32) 的归约顺序。"""
    x = np.ascontiguousarray(x, np.float32)
    rows, d = x.shape
    vectorized = (d > 128)
    v = _lane_partials(x, vectorized)          # (rows,32)
    # block_x_reduce: offset=1,2,4,8,16; value[l] = value[l] + shfl_down(value[l], offset)
    for off in (1, 2, 4, 8, 16):
        v = (v[:, :WARP - off] + v[:, off:]).astype(np.float32)
        # after each step lane0..(31-off) valid; pad to 32 for next? only lane0 matters
        if off < 16:
            pad = np.zeros((rows, WARP), np.float32)
            pad[:, :v.shape[1]] = v
            v = pad
    return np.sqrt(v[:, 0].astype(np.float32)).astype(np.float32)


def rmsnorm_vecnorm_np(x, w, eps=1e-6):
    x = np.ascontiguousarray(x, np.float32)
    rows, d = x.shape
    n = np.maximum(norm_row_np(x), np.float32(1e-12))
    rms = (1.0 / np.sqrt((n * n / np.float32(d) + np.float32(eps)).astype(np.float32))).astype(np.float32)
    return ((x * rms[:, None]).astype(np.float32) * w[None, :]).astype(np.float32)


def main():
    torch.manual_seed(2026)
    out = []
    for rows, d in ((128, 1024), (2048, 64), (128, 128), (64, 1664), (128, 256), (128, 132)):
        x = (torch.randn(rows, d, device="cuda", dtype=torch.float32) * 0.7)
        w = (torch.randn(d, device="cuda", dtype=torch.float32) * 0.2 + 1.0)
        # torch.linalg.vector_norm / RMSNorm formula
        n_ref = torch.linalg.vector_norm(x, 2, -1, keepdim=True, dtype=torch.float32).clamp_min(1e-12)
        rms_ref = torch.rsqrt(n_ref * n_ref / d + 1e-6)
        y_ref = (x * rms_ref).type_as(x) * w
        n_np = norm_row_np(x.cpu().numpy())
        y_np = rmsnorm_vecnorm_np(x.cpu().numpy(), w.cpu().numpy())
        dn = np.abs(n_np - n_ref.detach().cpu().numpy().reshape(-1))
        dy = np.abs(y_np - y_ref.detach().cpu().numpy())
        out.append({"rows": rows, "d": d,
                    "norm_max_abs": float(dn.max()), "norm_eq_frac": float((dn == 0).mean()),
                    "rms_max_abs": float(dy.max()),
                    "rms_max_rel": float(dy.max() / max(float(np.abs(y_ref.detach().cpu().numpy()).max()), 1e-12)),
                    "rms_eq_frac": float((dy == 0).mean())})
        print(out[-1], flush=True)
    print("R25VECNORM:" + json.dumps(out, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
