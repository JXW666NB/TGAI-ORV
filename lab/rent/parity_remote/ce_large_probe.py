# -*- coding: utf-8 -*-
"""V100 Round 24: 用 PyTorch 2.6 NLL 源码的 32-thread strided mean 归约，设计大 N / ignore_index
的 chunked CE（forward + backward 原型），并测与 F.cross_entropy 的误差/耗时。

参考：pytorch v2.6.0 aten/src/ATen/native/cuda/Loss.cu
  nll_loss_forward_reduce_cuda_kernel_2d:
    sh_inputs[threadIdx.x] -= input[i*ndim+t] for i=tid, tid+32,... (skip ignore_index)
    output_acc = sum_{i=0..31} sh_inputs[i] (in order)
    total_weight_acc = sum acc_weight (count valid)
    output = output_acc / total_weight_acc
  nll_loss_backward_reduce_cuda_kernel_2d:
    grad = -(grad_output / total_weight); grad_input[i,t] = grad
  再经 log_softmax backward -> (softmax - onehot)/N_valid。
"""
import json
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch
import torch.nn.functional as F

NTHREADS = 32


def chunked_terms(lg_chunk, tg_chunk, ignore_index):
    """返回 rows 的 (terms, ex, s)；与 ORV numpy CE 同公式。"""
    rows = np.arange(lg_chunk.shape[0])
    m = lg_chunk.max(axis=1, keepdims=True)
    ex = np.exp((lg_chunk - m).astype(np.float32)).astype(np.float32)
    s = ex.sum(axis=1, keepdims=True, dtype=np.float32)
    lse = (m + np.log(s)).reshape(-1)
    terms = (lse - lg_chunk[rows, tg_chunk]).astype(np.float32)
    return terms, ex, s


def proto_forward_backward(logits, target, ignore_index=-100, chunk=64, want_grad=True):
    """原型：chunked forward（32-thread strided mean）+ chunked backward。"""
    n, v = logits.shape
    tgt = np.asarray(target, np.int64).reshape(-1)
    valid = tgt != ignore_index
    nvalid = int(valid.sum())
    acc = np.zeros(NTHREADS, np.float32)
    if want_grad:
        grad = np.zeros((n, v), np.float32)
    t0 = time.time()
    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        lg = np.ascontiguousarray(logits[s0:s1])
        tg = tgt[s0:s1]
        terms, ex, ss = chunked_terms(lg, tg, ignore_index)
        m = valid[s0:s1]
        for j in range(s1 - s0):
            i = s0 + j
            if m[j]:
                acc[i % NTHREADS] = np.float32(acc[i % NTHREADS] + terms[j])
        if want_grad and nvalid > 0:
            p = (ex / ss).astype(np.float32)
            # target col -1; ignored rows have no target -> zero
            for j in range(s1 - s0):
                if m[j]:
                    p[j, tg[j]] = np.float32(p[j, tg[j]] - np.float32(1.0))
            # (p-onehot)/nvalid, zero for ignored rows
            p[~m] = 0.0
            p = (p * np.float32(1.0 / np.float32(nvalid))).astype(np.float32)
            grad[s0:s1] = p
    total = np.float32(0.0)
    for i in range(NTHREADS):
        total = np.float32(total + acc[i])
    loss = np.float32(total / np.float32(nvalid)) if nvalid else np.float32(0.0)
    return float(loss), (grad if want_grad else None), round(time.time() - t0, 3)


def run_case(N, V, ignore_frac, scale, chunk=64, want_grad=True):
    rng = np.random.default_rng(2026 + N + V)
    x = (rng.normal(0, scale, (N, V)).astype(np.float32))
    tgt = rng.integers(0, V, (N,)).astype(np.int64)
    if ignore_frac > 0:
        tgt[rng.random(N) < ignore_frac] = -100
    xt = torch.from_numpy(x).cuda().requires_grad_(True)
    ref = F.cross_entropy(xt, torch.from_numpy(tgt).cuda(), ignore_index=-100)
    ref.backward()
    refg = xt.grad.detach().cpu().numpy()
    t0 = time.time()
    loss, grad, proto_sec = proto_forward_backward(x, tgt, -100, chunk, want_grad)
    fp = float(ref.detach().cpu())
    out = {
        "N": N, "V": V, "ignore_frac": ignore_frac, "scale": scale, "chunk": chunk,
        "pyt_loss": fp, "proto_loss": loss,
        "loss_rel": abs(loss - fp) / max(abs(fp), 1e-12),
        "proto_sec": proto_sec,
    }
    if want_grad:
        if grad is not None and np.isfinite(refg).all():
            d = np.abs(grad - refg)
            out.update({
                "grad_max_abs": float(d.max()),
                "grad_max_rel": float(d.max() / max(float(np.abs(refg).max()), 1e-12)),
                "grad_eq_frac": float((grad == refg).mean()),
            })
        else:
            out["grad"] = "ignored/all"
    return out


def main():
    res = []
    for cfg in ((128, 1024, 0.0, 1.0), (128, 1024, 0.25, 1.0),
                (4096, 1024, 0.0, 1.0), (4096, 1024, 0.25, 1.0),
                (128, 96000, 0.0, 1.0)):
        res.append(run_case(*cfg, chunk=64, want_grad=(cfg[1] <= 1024)))
    print("R24CE:" + json.dumps(res, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
