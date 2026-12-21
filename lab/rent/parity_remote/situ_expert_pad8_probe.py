# -*- coding: utf-8 -*-
"""Round 31: PyTorch MoEv3 `_pad_to_multiple(seg, 8)` semantics for ORV SiTU-GLU.

PyTorch repeats the last row to make expert slice rows a multiple of 8 before
the expert GEMM (and slices back). cuBLAS may pick a different kernel for the
padded M; for m=63, unpadded ORV matches unpadded torch but differs from
padded torch by 2.09e-7; padded ORV matches padded torch bitwise."""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\orv_work\orv_1036\python")
import numpy as np
import torch

import tgai_go.train as T
from tgai_go.train import v3_ops as V

T.set_default_device("cuda")


def _np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x.to_numpy(), np.float32)


def st(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    d = np.abs(a - b)
    return {"max_abs": float(d.max()), "eq_frac": float((d == 0).mean())}


def main():
    torch.manual_seed(13)
    D, F = 128, 256
    w1 = torch.randn(F, D, device="cuda") * 0.05
    w2 = torch.randn(F, D, device="cuda") * 0.05
    w3 = torch.randn(D, F, device="cuda") * 0.05
    w1o = T.tensor(np.ascontiguousarray(w1.cpu().numpy()))
    w2o = T.tensor(np.ascontiguousarray(w2.cpu().numpy()))
    w3o = T.tensor(np.ascontiguousarray(w3.cpu().numpy()))

    def pyt(x):
        g = x @ w1.T; u = x @ w2.T
        gate = (4.0 * torch.tanh(g / 4.0)) * torch.sigmoid(g)
        up = 25.0 * torch.tanh(u / 25.0)
        return (gate * up) @ w3.T

    out = {}
    for m in (1, 7, 8, 9, 31, 33, 63, 64, 65, 100, 127, 129):
        x = torch.randn(m, D, device="cuda")
        y = pyt(x)
        pad = (-m) % 8
        if pad:
            xp = torch.cat([x, x[-1:].expand(pad, D)], 0)
            yp = pyt(xp)[:m]
        else:
            xp = x; yp = y
        xo = T.tensor(np.ascontiguousarray(x.cpu().numpy()))
        yo = V.situ_glu_orv(xo, w1o, w2o, w3o)
        pad_idx = np.concatenate([np.arange(m, dtype=np.int64),
                                  np.full(pad, m - 1, dtype=np.int64)]) if pad else np.arange(m, dtype=np.int64)
        from tgai_go.train import indexing as _idx
        xop = _idx.index_select(xo, 0, pad_idx) if pad else xo
        yop = V.situ_glu_orv(xop, w1o, w2o, w3o)
        if pad:
            yop = _idx.index_select(yop, 0, np.arange(m, dtype=np.int64))
        out[str(m)] = {"unpad_vs_unpadded_pyt": st(_np(yo), _np(y)),
                       "unpad_vs_padded_pyt": st(_np(yo), _np(yp)),
                       "padded_vs_padded_pyt": st(_np(yop), _np(yp))}
    print("R31PAD8:" + json.dumps(out, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
