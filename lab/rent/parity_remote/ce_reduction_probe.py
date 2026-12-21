# -*- coding: utf-8 -*-
"""Round 36: CE reduction parity after dynamic nll_loss_threads + sum reduction (PyTorch 2.6).

Also checks ORV `_chunked_ce(chunk=512)` vs PyTorch model_v3 ce_chunk loop semantics
(per-chunk reduction='sum', then tot / nvalid)."""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\orv_work\orv_1036\python")
import numpy as np
import torch
import torch.nn.functional as F

import tgai_go.train as T
from tgai_go.train import v3_pretrain as VP

T.set_default_device("cuda")


def rel(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return float(np.abs(a - b).max() / max(float(np.abs(b).max()), 1e-12))


def main():
    out = {}
    rng = np.random.default_rng(36)
    V = 1024
    for N in (128, 511, 512, 1023, 1024, 4096):
        lg = torch.tensor(rng.normal(0, 1, (N, V)).astype(np.float32), device="cuda", requires_grad=True)
        tg = torch.tensor(rng.integers(0, V, (N,)).astype(np.int64), device="cuda")
        lo = T.tensor(lg.detach().cpu().numpy().copy(), requires_grad=True)
        r = {}
        for red in ("mean", "sum"):
            lt = F.cross_entropy(lg, tg, reduction=red)
            g_t = torch.autograd.grad(lt, [lg])[0]
            l_o = T.functional.cross_entropy(lo, tg.cpu().numpy(), reduction=red)
            lv = float(np.asarray(l_o.to_numpy()).reshape(-1)[0])
            l_o.backward()
            g_o = lo.grad.to_numpy()
            r[red] = {"loss_abs": float(abs(float(lt.detach().cpu()) - lv)),
                      "loss_rel": float(abs(float(lt.detach().cpu()) - lv)) / max(abs(float(lt.detach().cpu())), 1e-12),
                      "grad_max_rel": rel(g_o, g_t.detach().cpu().numpy())}
            lo.grad = None
        out["N%d" % N] = r
    # ignore_index + ce_chunk=512
    N = 1023
    xh = rng.normal(0, 0.05, (N, 128)).astype(np.float32)
    head = rng.normal(0, 0.05, (V, 128)).astype(np.float32)
    tgt = rng.integers(0, V, (N,)).astype(np.int64); tgt[rng.random(N) < 0.1] = -100
    xh_t = torch.tensor(xh, device="cuda", requires_grad=True)
    head_t = torch.tensor(head, device="cuda", requires_grad=True)
    tgt_t = torch.tensor(tgt, device="cuda")
    nvalid = int((tgt != -100).sum())
    tot = torch.zeros((), device="cuda")
    for s0 in range(0, N, 512):
        s1 = min(s0 + 512, N)
        lg = xh_t[s0:s1] @ head_t.T
        tot = tot + F.cross_entropy(lg, tgt_t[s0:s1], reduction="sum", ignore_index=-100)
    lt = tot / max(1, nvalid)
    gt, gh = torch.autograd.grad(lt, [xh_t, head_t])
    xo = T.tensor(xh, requires_grad=True); ho = T.tensor(head, requires_grad=True)
    lo = VP._chunked_ce(xo, tgt, ho, 512)
    lov = float(np.asarray(lo.to_numpy()).reshape(-1)[0])
    lo.backward()
    out["ce_chunk512_ignore"] = {
        "N": N, "nvalid": nvalid,
        "loss_abs": float(abs(float(lt.detach().cpu()) - lov)),
        "loss_rel": float(abs(float(lt.detach().cpu()) - lov)) / max(abs(float(lt.detach().cpu())), 1e-12),
        "gx_max_rel": rel(xo.grad.to_numpy(), gt.detach().cpu().numpy()),
        "gh_max_rel": rel(ho.grad.to_numpy(), gh.detach().cpu().numpy())}
    print("R36CE:" + json.dumps(out, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
