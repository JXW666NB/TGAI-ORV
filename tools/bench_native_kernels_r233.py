#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""R233 — 原生 CUDA 内核逐算子基准（ORV 原生 vs PyTorch 2.6 CUDA，async，fwd+bwd）。

用法（V100）：
    python tools/bench_native_kernels_r233.py [--json out.json] [--iters 5]

指标：orv_ms / torch_ms / ratio（orv/torch）；elementwise 另给有效带宽 GB/s
（fwd: 读 a 写 c = 8B/elem；bwd: 读 a,g 写 c = 12B/elem；合计 20B/elem）。
"""
import argparse
import json
import time

import numpy as np

import tgai_go.train as T
from tgai_go.train import native_kernels as NK

try:
    import torch
    import torch.nn.functional as TF
except Exception:                                       # noqa: BLE001
    torch = None
    TF = None


def _bench_orv(fn, warm=2, iters=5):
    for _ in range(warm):
        fn()
    rt = T._cuda()
    rt.sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    rt.sync()
    return (time.perf_counter() - t0) / iters * 1e3


def _bench_torch(fn, warm=2, iters=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    assert torch is not None, "需要 torch 参考"
    assert NK.native_ready(), "需要 CUDA 与原生内核可用"
    rng = np.random.default_rng(0)
    results = []

    def add(name, orv_fn, torch_fn, extra=None):
        try:
            to = _bench_orv(orv_fn, 2, args.iters)
            tt = _bench_torch(torch_fn, 2, args.iters)
            row = {"name": name, "orv_ms": to, "torch_ms": tt, "ratio": to / max(tt, 1e-9)}
            if extra:
                row.update(extra)
            results.append(row)
            print("[BENCH] %-42s orv=%8.3f ms  torch=%8.3f ms  ratio=%7.2fx"
                  % (name, to, tt, row["ratio"]), flush=True)
        except Exception as ex:                          # noqa: BLE001
            print("[BENCH] %-42s FAILED: %r" % (name, ex), flush=True)

    # ---------------- unary elementwise (1M) ----------------
    n = 1024 * 1024
    x_np = rng.normal(size=(1024, 1024)).astype(np.float32)
    pos_np = np.abs(x_np) + 0.1
    xo = T.tensor(x_np.copy(), device="cuda", requires_grad=True)
    xt = torch.from_numpy(x_np.copy()).cuda().requires_grad_(True)
    po = T.tensor(pos_np.copy(), device="cuda", requires_grad=True)
    pt = torch.from_numpy(pos_np.copy()).cuda().requires_grad_(True)
    wo = T.tensor(np.ones((1024, 1024), np.float32), device="cuda")
    wt = torch.ones((1024, 1024), device="cuda")

    def mk_orv(fn, param):
        def run():
            param.grad = None
            y = fn(param)
            (y * wo).sum().backward()
        return run

    def mk_torch(fn, param):
        def run():
            param.grad = None
            y = fn(param)
            (y * wt).sum().backward()
        return run

    unary = [
        ("hardsigmoid", lambda a: T.hardsigmoid(a), lambda a: TF.hardsigmoid(a), xo, xt),
        ("hardswish", lambda a: T.hardswish(a), lambda a: TF.hardswish(a), xo, xt),
        ("relu6", lambda a: T.relu6(a), lambda a: TF.relu6(a), xo, xt),
        ("softsign", lambda a: T.softsign(a), lambda a: TF.softsign(a), xo, xt),
        ("reciprocal", lambda a: T.reciprocal(a), lambda a: torch.reciprocal(a), po, pt),
        ("threshold", lambda a: T.threshold(a, 0.0, -1.0), lambda a: TF.threshold(a, 0.0, -1.0), xo, xt),
        ("hardtanh", lambda a: T.hardtanh(a, -1.5, 2.0), lambda a: TF.hardtanh(a, -1.5, 2.0), xo, xt),
        ("logsigmoid", lambda a: T.logsigmoid(a), lambda a: TF.logsigmoid(a), xo, xt),
        ("tanhshrink", lambda a: T.tanhshrink(a), lambda a: TF.tanhshrink(a), xo, xt),
    ]
    for nm, fo, ft, po_, pt_ in unary:
        add("unary %s [1024,1024]" % nm, mk_orv(fo, po_), mk_torch(ft, pt_),
            extra={"kind": "elementwise", "bytes_per_elem": 20})

    # ---------------- pooling / adaptive / reduce ----------------
    def pair_tensor(arr, shape=None):
        if shape is not None:
            arr = arr.reshape(shape)
        return (T.tensor(arr.copy(), device="cuda", requires_grad=True),
                torch.from_numpy(arr.copy()).cuda().requires_grad_(True))

    def make_pool_case(nm, arr, fo, ft, shape=None):
        xoo, xtt = pair_tensor(arr, shape)
        out_o = fo(xoo)
        out_t = ft(xtt)
        w_o = T.tensor(rng.normal(size=tuple(out_o.shape)).astype(np.float32), device="cuda")
        w_t = torch.from_numpy(w_o.to_numpy().copy()).cuda()

        def ro():
            xoo.grad = None
            y = fo(xoo)
            (y * w_o).sum().backward()

        def rt_():
            xtt.grad = None
            y = ft(xtt)
            (y * w_t).sum().backward()

        add(nm, ro, rt_)

    x2 = rng.normal(size=(8, 64, 56, 56)).astype(np.float32)
    make_pool_case("max_pool2d [8,64,56,56] k3 s2 p1", x2,
                   lambda a: T.max_pool2d(a, 3, 2, 1), lambda a: TF.max_pool2d(a, 3, 2, 1))
    make_pool_case("avg_pool2d [8,64,56,56] k3 s2 p1", x2,
                   lambda a: T.avg_pool2d(a, 3, 2, 1), lambda a: TF.avg_pool2d(a, 3, 2, 1))
    make_pool_case("adaptive_avg_pool2d [8,64,56,56]->7x7", x2,
                   lambda a: T.adaptive_avg_pool2d(a, (7, 7)), lambda a: TF.adaptive_avg_pool2d(a, (7, 7)))
    make_pool_case("adaptive_max_pool2d [8,64,56,56]->7x7", x2,
                   lambda a: T.adaptive_max_pool2d(a, (7, 7)), lambda a: TF.adaptive_max_pool2d(a, (7, 7)))
    x3 = rng.normal(size=(2, 8, 16, 32, 32)).astype(np.float32)
    make_pool_case("max_pool3d [2,8,16,32,32] k3 s2 p1", x3,
                   lambda a: T.max_pool3d(a, 3, 2, 1), lambda a: TF.max_pool3d(a, 3, 2, 1))
    make_pool_case("avg_pool3d [2,8,16,32,32] k3 s2 p1", x3,
                   lambda a: T.avg_pool3d(a, 3, 2, 1), lambda a: TF.avg_pool3d(a, 3, 2, 1))
    make_pool_case("adaptive_avg_pool3d ->(4,8,8)", x3,
                   lambda a: T.adaptive_avg_pool3d(a, (4, 8, 8)), lambda a: TF.adaptive_avg_pool3d(a, (4, 8, 8)))
    make_pool_case("adaptive_max_pool3d ->(4,8,8)", x3,
                   lambda a: T.adaptive_max_pool3d(a, (4, 8, 8)), lambda a: TF.adaptive_max_pool3d(a, (4, 8, 8)))
    x1 = rng.normal(size=(8, 64, 4096)).astype(np.float32)
    make_pool_case("max_pool1d [8,64,4096] k5 s2 p2", x1,
                   lambda a: T.max_pool1d(a, 5, 2, 2), lambda a: TF.max_pool1d(a, 5, 2, 2))
    make_pool_case("avg_pool1d [8,64,4096] k5 s2 p2", x1,
                   lambda a: T.avg_pool1d(a, 5, 2, 2), lambda a: TF.avg_pool1d(a, 5, 2, 2))

    # amax / amin
    xr = rng.normal(size=(1024, 1024)).astype(np.float32)
    for nm, fo, ft in [("amax", T.amax, torch.amax), ("amin", T.amin, torch.amin)]:
        xoo, xtt = pair_tensor(xr)
        # dim=None
        def ro():
            xoo.grad = None
            fo(xoo).backward()
        def rt_():
            xtt.grad = None
            ft(xtt).backward()
        add("%s [1024,1024] dim=None" % nm, ro, rt_)
        xoo2, xtt2 = pair_tensor(xr)
        def ro2():
            xoo2.grad = None
            fo(xoo2, dim=-1).sum().backward()
        def rt2():
            xtt2.grad = None
            ft(xtt2, dim=-1).sum().backward()
        add("%s [1024,1024] dim=-1" % nm, ro2, rt2)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"results": results,
                       "status": NK.native_status()}, f, ensure_ascii=False, indent=1)
        print("wrote", args.json, flush=True)
    return results


if __name__ == "__main__":
    main()
