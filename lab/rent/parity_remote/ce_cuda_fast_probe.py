# -*- coding: utf-8 -*-
"""Round 38 probe: accuracy/speed of existing ORV CUDA CE kernels vs PyTorch for chunk=512."""
import json
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\orv_work\orv_1036\python")
import numpy as np
import torch
import torch.nn.functional as F
import ctypes

import tgai_go.train as T
from tgai_go.train import _cross_entropy_cuda_numpy

T.set_default_device("cuda")
rt = T._cuda()


def rel(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return float(np.abs(a - b).max() / max(float(np.abs(b).max()), 1e-12))


def main():
    rng = np.random.default_rng(38)
    V = 96000
    out = {}
    for N in (512, 1023):
        lg_np = rng.normal(0, 1, (N, V)).astype(np.float32)
        tg_np = rng.integers(0, V, (N,)).astype(np.int32)
        lg_t = torch.tensor(lg_np, device="cuda", requires_grad=True)
        tg_t = torch.tensor(tg_np.astype(np.int64), device="cuda")
        for red in ("mean", "sum"):
            lt = F.cross_entropy(lg_t, tg_t, reduction=red)
            gt = torch.autograd.grad(lt, [lg_t])[0]
            # ORV CUDA fwd terms
            lt_o = T.tensor(lg_np, requires_grad=True)
            tt = rt.h2d(np.ascontiguousarray(tg_np, dtype=np.int32), dtype=np.int32)
            terms = rt.empty((N,), dtype=np.float32)
            rt.launch("ce_fwd_rows", (N, 1, 1), (256, 1, 1), [
                rt._ptr(lt_o._gpu), rt._ptr(tt), rt._ptr(terms),
                (N, ctypes.c_int), (V, ctypes.c_int)])
            tm = rt.d2h(terms).astype(np.float32)
            # 32-thread serial reduction (chunk 512/511 -> 32 threads)
            acc = np.zeros(32, np.float32)
            for i in range(N):
                acc[i % 32] = np.float32(acc[i % 32] + tm[i])
            total = np.float32(0)
            for i in range(32):
                total = np.float32(total + acc[i])
            val = total if red == "sum" else np.float32(total / np.float32(N))
            dl = rt.ce_bwd(lt_o._gpu, tt, N, V)
            g_o = dl.to_numpy() if hasattr(dl, "to_numpy") else T.Tensor._from_gpu(dl, requires_grad=False).to_numpy()
            scale = np.float32(1.0) if red == "mean" else np.float32(float(N))
            g_o = (g_o * scale).astype(np.float32)
            # also numpy reference ORV current
            ln = _cross_entropy_cuda_numpy(lt_o, tg_np, -100, reduction=red)
            out["N%d_%s" % (N, red)] = {
                "cuda_loss_abs": float(abs(float(val) - float(lt.detach().cpu()))),
                "cuda_loss_rel": float(abs(float(val) - float(lt.detach().cpu()))) / max(abs(float(lt.detach().cpu())), 1e-12),
                "cuda_grad_max_rel": rel(g_o, gt.detach().cpu().numpy()),
                "numpy_loss_rel": float(abs(float(np.asarray(ln.to_numpy()).reshape(-1)[0]) - float(lt.detach().cpu()))) / max(abs(float(lt.detach().cpu())), 1e-12),
            }
            # timing single (cuda fwd terms + bwd)
            t0 = time.time()
            for _ in range(3):
                terms = rt.empty((N,), dtype=np.float32)
                rt.launch("ce_fwd_rows", (N, 1, 1), (256, 1, 1), [
                    rt._ptr(lt_o._gpu), rt._ptr(tt), rt._ptr(terms),
                    (N, ctypes.c_int), (V, ctypes.c_int)])
                dl = rt.ce_bwd(lt_o._gpu, tt, N, V)
            out["N%d_%s" % (N, red)]["cuda_fwd_bwd_s"] = (time.time() - t0) / 3
            t0 = time.time()
            for _ in range(2):
                ln = _cross_entropy_cuda_numpy(lt_o, tg_np, -100, reduction=red)
                ln.backward()
            out["N%d_%s" % (N, red)]["numpy_fwd_bwd_s"] = (time.time() - t0) / 2
            lt_o.grad = None
    print("R38CEFAST:" + json.dumps(out, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
