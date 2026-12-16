# -*- coding: utf-8 -*-
"""Muon fp16 Newton-Schulz / fp16 动量 / LR warmup 对齐 PyTorch 生产语义（V100）。

Part A: ORV CosineDecayLR vs optim_v3.cosine_schedule（生产参数，逐点 ==）
Part B: ORV Newton-Schulz fp16 vs optim_v3.zeropower_via_newtonschulz5(ns_dtype='fp16')
Part C: ORV Muon vs PyTorch Muon 2 步：4 组 (ns_dtype, state_dtype) 组合，
        同一初始权重与同一组梯度，逐 step 记录参数/动量最大偏差与精确相等比例。
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\orv_work\orv_1036\python")
sys.path.insert(0, r"D:\TGAI-V3-1.5B\03_src")

import numpy as np
import torch

import tgai_go.train as T
import optim_v3 as O


def _np(x):
    return np.asarray(x.detach().cpu().numpy(), np.float32)


def part_a_lr():
    out = {"n_checked": 0, "n_mismatch": 0, "first_mismatch": None}
    total, warmup, base, ratio = 27669, 2000, 5.2e-4, 0.02
    opt = type("Opt", (), {"lr": base})()
    s = T.optim.lr_scheduler.CosineDecayLR(
        opt, total_steps=total, warmup_steps=warmup, min_lr_ratio=ratio)
    lrs = [s.step() for _ in range(total + 5)]
    for n, got in enumerate(lrs):
        want = O.cosine_schedule(n, total, warmup, base, ratio)
        out["n_checked"] += 1
        if got != want:
            out["n_mismatch"] += 1
            if out["first_mismatch"] is None:
                out["first_mismatch"] = [n, got, want]
    out["samples"] = {str(n): lrs[n] for n in (0, 1, 2, 1999, 2000, 2001, 13834, 27668, 27669, 27673)}
    out["log_head_1_to_3"] = ["%.3e" % lrs[i] for i in range(3)]
    return out


def part_b_ns():
    T.set_default_device("cuda")
    rt = T._cuda()
    res = {}
    torch.manual_seed(1)
    shapes = [(32, 32), (48, 64), (64, 128), (128, 64), (128, 128),
              (256, 128), (1024, 256), (1024, 1024)]
    for shp in shapes:
        G = torch.randn(*shp, device="cuda", dtype=torch.float32)
        ref16 = O.zeropower_via_newtonschulz5(G, steps=5, ns_dtype="fp16")
        ref32 = O.zeropower_via_newtonschulz5(G, steps=5, ns_dtype="fp32")
        xg = rt.h2d(np.ascontiguousarray(_np(G)))
        got16 = rt.d2h(T._newton_schulz5_gpu_fp16(rt, xg, steps=5))
        got32 = rt.d2h(T._newton_schulz5_gpu(rt, xg, steps=5, fast=True))
        r16 = _np(ref16)
        r32 = _np(ref32)
        d16 = np.abs(got16 - r16)
        d32 = np.abs(got32 - r32)
        base16_32 = np.abs(r16 - r32)
        res[str(shp)] = {
            "fp16_ns_maxdiff": float(d16.max()),
            "fp16_ns_exact_frac": float((got16 == r16).mean()),
            "fp16_ns_rel": float(d16.max() / max(1e-12, np.abs(r16).max())),
            "fp32_ns_maxdiff": float(d32.max()),
            "fp32_ns_exact_frac": float((got32 == r32).mean()),
            "pyt_fp16_vs_fp32_maxdiff": float(base16_32.max()),
        }
    return res


def part_c_muon():
    T.set_default_device("cuda")
    rt = T._cuda()
    shapes = [(32, 32), (48, 64), (64, 128), (128, 64)]
    rng = np.random.default_rng(2026)
    w0 = [rng.normal(0, 0.1, s).astype(np.float32) for s in shapes]
    grads = [[rng.normal(0, 0.05, s).astype(np.float32) for s in shapes]
             for _ in range(2)]
    lr = 0.042
    # 先算 PyTorch 参考（与 ORV 同初始权重/同梯度）
    torch_outs = {}
    for nsdt in ("fp16", "fp32"):
        for sdt in ("fp16", "fp32"):
            ps = [torch.nn.Parameter(torch.tensor(w, device="cuda")) for w in w0]
            opt = O.Muon(ps, lr=lr, momentum=0.95, nesterov=True,
                         weight_decay=0.1, adjust_mode="match_rms_adamw",
                         ns_steps=5, ns_dtype=nsdt, state_dtype=sdt)
            hist = []
            for st in range(2):
                for p, g in zip(ps, grads[st]):
                    p.grad = torch.tensor(g, device="cuda")
                opt.step()
                hist.append({
                    "params": [_np(p) for p in ps],
                    "bufs": [
                        np.asarray(opt.state[p]["momentum_buffer"].detach().cpu().numpy(),
                                   np.float16 if sdt == "fp16" else np.float32)
                        for p in ps],
                })
            torch_outs[(nsdt, sdt)] = hist
    # ORV
    res = {}
    for nsdt in ("fp16", "fp32"):
        for sdt in ("fp16", "fp32"):
            key = "ns_%s_state_%s" % (nsdt, sdt)
            ps = [T.tensor(w.copy()).cuda() for w in w0]
            opt = T.optim.Muon(ps, lr=lr, momentum=0.95, nesterov=True,
                               weight_decay=0.1, fp16_mom=(sdt == "fp16"),
                               ns_steps=5, adjust_mode="match_rms_adamw",
                               ns_dtype=nsdt, ns_fast=True)
            steps = []
            for st in range(2):
                for p, g in zip(ps, grads[st]):
                    p.grad = T.tensor(g.copy()).cuda()
                opt.step()
                ref = torch_outs[(nsdt, sdt)][st]
                p_d, p_rel, p_eq = [], [], []
                b_d, b_eq = [], []
                for i, p in enumerate(ps):
                    po = np.asarray(p.cpu().to_numpy(), np.float32)
                    pt = ref["params"][i]
                    d = np.abs(po - pt)
                    p_d.append(float(d.max()))
                    p_rel.append(float(d.max() / max(1e-12, np.abs(pt).max())))
                    p_eq.append(float((po == pt).mean()))
                    bo = np.asarray(rt.d2h(opt.buf[i]))
                    if sdt == "fp16":
                        bo = bo.view(np.float16)
                    bt = ref["bufs"][i]
                    b_d.append(float(np.abs(bo.astype(np.float32) - bt.astype(np.float32)).max()))
                    b_eq.append(float((bo == bt).mean()))
                steps.append({
                    "step": st,
                    "param_maxdiff": max(p_d), "param_rel": max(p_rel),
                    "param_eq_frac": float(np.mean(p_eq)),
                    "buf_maxdiff": max(b_d), "buf_eq_frac": float(np.mean(b_eq)),
                })
            res[key] = steps
    return res


def main():
    out = {"lr": part_a_lr(), "ns": part_b_ns(), "muon": part_c_muon()}
    print("FP16PARITY:" + json.dumps(out, ensure_ascii=True))


if __name__ == "__main__":
    main()
