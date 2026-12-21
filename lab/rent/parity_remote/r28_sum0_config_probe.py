# -*- coding: utf-8 -*-
"""Round 28: 推导 PyTorch torch.sum(dim=0) 的 ReduceConfig（output_vec_size / block_y / 全局归约），
对比 numpy 候选与 torch.sum 的真实结果，目标是让 RMSNorm dw 的 sum(0) 逐位。"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch

torch.manual_seed(7)


def st(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    d = np.abs(a - b)
    return {"max_abs": float(d.max()), "max_rel": float(d.max() / max(float(np.abs(b).max()), 1e-12)),
            "eq": float((d == 0).mean())}


def addv(arr, mask=None):
    """按顺序 float32 加：arr: list of arrays/lists，逐项 np.float32 加法。"""
    out = arr[0].astype(np.float32)
    for x in arr[1:]:
        out = (out + x).astype(np.float32)
    return out


def block_y_reduce(vals):
    """vals: list [bh] of arrays (cols); 逆序偏移 tree: for off=bh//2..1: v[y]+=v[y+off]."""
    bh = len(vals)
    v = [x.astype(np.float32) for x in vals]
    off = bh // 2
    while off > 0:
        for y in range(off):
            if y + off < bh:
                v[y] = (v[y] + v[y + off]).astype(np.float32)
        off //= 2
    return v[0]


def sum0_candidate(prod, ovs=4, global_reduce=False, debug=False):
    """模拟 setReduceConfig(sum dim=0, [R,D] contiguous fp32).
    ovs: output_vec_size; 若 ovs=4，每个 lane 处理连续 4 列（每列独立累加）。
    返回 (dw, cfg) —— 仅实现 no-global 的 R=128 情形；global 另做。"""
    R, D = prod.shape
    max_thr = 512 // ovs
    dim0 = D // ovs
    # last_pow2
    def lp2(n):
        return 1 << (int(n).bit_length() - 1) if n > 0 else 1
    d0p = lp2(dim0) if dim0 < max_thr else max_thr
    d1p = lp2(R) if R < max_thr else max_thr
    bw = min(d0p, 32)
    bh = min(d1p, max_thr // bw)
    bw = min(d0p, max_thr // bh)
    # reduction_on_fastest=False -> output_mult[0]=split_output(bw); no split_input(bw)
    step_output = 1
    output_mult0 = step_output; step_output *= bw
    vpt_pre = R // 1
    if vpt_pre >= min(bh * 16, 256):
        input_mult1 = 1
        step_input = bh
        output_mult1 = 0
    else:
        input_mult1 = 0
        output_mult1 = step_output; step_output *= bh
        step_input = 1
    # block_y_reduce only if input_mult1 != 0 (split across warps)
    out = np.zeros(D, np.float32)
    n_groups = (D + ovs - 1) // ovs
    for g in range(n_groups):
        cols = [g * ovs + i for i in range(ovs) if g * ovs + i < D]
        # output mapping: output_idx = lane*output_mult0 + warp*output_mult1 + cta1*step_output
        owner = None
        for lane in range(bw):
            for warp in range(bh):
                for cta1 in range(1 + (D // ovs) // max(step_output, 1)):
                    oi = lane * output_mult0 + warp * output_mult1 + cta1 * step_output
                    if oi == g:
                        owner = (lane, warp)
                        break
                if owner:
                    break
            if owner:
                break
        if owner is None:
            raise RuntimeError("no owner for group %d cfg bw=%d bh=%d" % (g, bw, bh))
        lane, warp = owner
        # thread_reduce_impl: input_idx = warp*input_mult1 (lane*0)
        idx = warp * input_mult1
        stride = step_input
        vt0 = 4
        if input_mult1:
            vals = [np.zeros(len(cols), np.float32) for _ in range(vt0)]
            while idx + (vt0 - 1) * stride < R:
                for i in range(vt0):
                    rows = idx + i * stride
                    if rows < R:
                        vals[i] = (vals[i] + prod[rows, cols]).astype(np.float32)
                idx += stride * vt0
            for i in range(vt0):
                if idx < R:
                    vals[i] = (vals[i] + prod[idx, cols]).astype(np.float32)
                idx += stride
            v = addv(vals)
            # block_y_reduce across warps: need values from all warps for this group
            allwarp = []
            for w in range(bh):
                iw = w * input_mult1
                stp = stride
                vv = [np.zeros(len(cols), np.float32) for _ in range(vt0)]
                j = iw
                while j + (vt0 - 1) * stp < R:
                    for i in range(vt0):
                        rr = j + i * stp
                        if rr < R:
                            vv[i] = (vv[i] + prod[rr, cols]).astype(np.float32)
                    j += stp * vt0
                for i in range(vt0):
                    if j < R:
                        vv[i] = (vv[i] + prod[j, cols]).astype(np.float32)
                    j += stp
                allwarp.append(addv(vv))
            v = block_y_reduce(allwarp)
        else:
            # output_mult1 split: each warp handles separate groups; thread loops all rows serial
            v = np.zeros(len(cols), np.float32)
            while idx + (vt0 - 1) * stride < R:
                for i in range(vt0):
                    rr = idx + i * stride
                    if rr < R:
                        v = (v + prod[rr, cols]).astype(np.float32)
                idx += stride * vt0
            for i in range(vt0):
                if idx < R:
                    v = (v + prod[idx, cols]).astype(np.float32)
                idx += stride
        for c, val in zip(cols, v):
            out[c] = val
    cfg = {"ovs": ovs, "bw": bw, "bh": bh, "input_mult1": input_mult1, "step_input": step_input,
           "step_output": step_output}
    return out, cfg


def main():
    out = []
    for R, D in ((128, 1024), (128, 256), (128, 128)):
        v = torch.randn(R, D, device="cuda", dtype=torch.float32)
        ref = v.sum(0).cpu().numpy(); vn = v.cpu().numpy()
        for ovs in (1, 2, 4):
            try:
                cand, cfg = sum0_candidate(vn, ovs=ovs)
                r = {"R": R, "D": D, **cfg, **st(cand, ref)}
                out.append(r); print(r, flush=True)
            except Exception as e:
                print("ERR", R, D, ovs, e, flush=True)
    print("R28SUM0:" + str(out))


if __name__ == "__main__":
    main()
