# -*- coding: utf-8 -*-
"""V100: 验证 PyTorch 当前 RMSNorm（vector_norm 路径）差异对 d1024 全模型 loss 的影响。

只在 parity 探针里把 ORV 的 RMSNorm 临时替换成 PyTorch `linalg.vector_norm` 公式
（不进入生产路径；仅验证根因/估计上限）。
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\orv_work\orv_1036\python")
sys.path.insert(0, r"D:\TGAI-V3-1.5B\03_src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

import tgai_go.train as T
from tgai_go.train import v3_csa as C
from tgai_go.train import v3_ops as V
from tgai_go.train import v3_pretrain as VP
from tgai_go.train import v3_train_cli as CLI
from tgai_go.train import nn_ops
import model_v3 as M
import faithful_parity as FP
from fwd_ablation_probe import make_tcfg, orv_args


def _arr(x):
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    if hasattr(x, "to_numpy"):
        return x.to_numpy()
    return np.asarray(x, np.float32)


_CALLS = [0]
_MAXDIFF = [0.0]
_ORIG_FUSED = [None]


def rms_vec(x, weight, eps=1e-6):
    """PyTorch 当前 model_v3.py::RMSNorm.forward（vector_norm 路径）的 forward 复刻。"""
    _CALLS[0] += 1
    xn = np.ascontiguousarray(np.asarray(_arr(x), np.float32))
    wn = np.ascontiguousarray(np.asarray(_arr(weight), np.float32))
    t = torch.from_numpy(xn).cuda()
    w = torch.from_numpy(wn).cuda()
    n = torch.linalg.vector_norm(t, 2, -1, keepdim=True, dtype=torch.float32).clamp_min(1e-12)
    rms = torch.rsqrt(n * n / t.shape[-1] + float(eps))
    y = (t * rms).type_as(t) * w
    yn = np.ascontiguousarray(y.cpu().numpy())
    try:
        if _ORIG_FUSED[0] is not None:
            yo = np.asarray(_arr(_ORIG_FUSED[0](x, weight, eps)), np.float32)
            _MAXDIFF[0] = max(_MAXDIFF[0], float(np.abs(yn - yo).max()))
    except Exception:
        pass
    return T.tensor(yn)


def main():
    T.set_default_device("cuda")
    seq, B = 128, 1
    rng = np.random.default_rng(2026)
    ids = rng.integers(0, 256, (B, seq)).astype(np.int32)
    seg = np.zeros((B, seq), np.int64)
    tcfg = make_tcfg(attn_res=True, hetero=True, qknorm=True)
    torch.manual_seed(1234)
    mod = M.TGAIV3Model(tcfg).cuda(); mod.train()
    ids_t = torch.tensor(ids.astype(np.int64), device="cuda")
    seg_t = torch.tensor(seg.astype(np.int64), device="cuda")
    with torch.no_grad():
        o = mod(ids_t, targets=ids_t, seg_id=seg_t, return_qk_max=True)
        lc = o[1] if isinstance(o, tuple) else o
        au = mod.aux_loss() if hasattr(mod, "aux_loss") else 0.0
        pyt_total = float(lc.detach().float().cpu()) + float(au.detach().float().cpu())

    ap = VP.build_arg_parser(); a = ap.parse_args(orv_args(attn_res=True, hetero=True, qknorm=True))
    cfg = VP._expand_cfg(a); cfg["_csa_mod"] = C; kinds = CLI.layer_kinds(cfg)
    P = CLI.build(cfg, np.random.default_rng(1234)); w = FP.map_weights(mod, cfg, kinds); P = FP.set_orv(P, w); del w
    tables = VP.make_rope_tables(cfg, seq)
    ids_t_o = ids

    def run_loss():
        ms = {"bias": {}, "scores": {}, "usage": {}}
        lo, meta = VP.forward_loss(P, cfg, kinds, tables, tables["local"][1], ids_t_o, ids_t_o, seg,
                                   top_k=2, shared=True, use_seg=True, moe_state=ms,
                                   include_aux=True, return_qk_max=True)
        return float(lo.to_numpy().reshape(-1)[0]), float(meta.get("aux", 0.0)), np.asarray(meta.get("qk_max"), np.float32)

    # baseline (current ORV RMSNorm = pow.mean plan)
    base_total, base_aux, base_qk = run_loss()
    # monkeypatch to vector_norm semantics
    saved = (V.rmsnorm_orv, V.rmsnorm_orv_fused, nn_ops.rms_norm)
    _ORIG_FUSED[0] = saved[1]
    V.rmsnorm_orv = rms_vec
    V.rmsnorm_orv_fused = rms_vec
    nn_ops.rms_norm = rms_vec
    try:
        vec_total, vec_aux, vec_qk = run_loss()
    finally:
        V.rmsnorm_orv, V.rmsnorm_orv_fused, nn_ops.rms_norm = saved

    def rel(x, y):
        return abs(x - y) / max(abs(y), 1e-12)

    print("R23RMS:" + json.dumps({
        "pyt_total": pyt_total, "orv_base_total": base_total,
        "orv_vecnorm_total": vec_total,
        "loss_rel_base": rel(base_total, pyt_total),
        "loss_rel_vecnorm": rel(vec_total, pyt_total),
        "aux_base": base_aux, "aux_vecnorm": vec_aux,
        "rms_vec_calls": _CALLS[0],
        "rms_vec_vs_orig_maxdiff": _MAXDIFF[0],
        "qk_rel_base": float(np.abs(base_qk - 0).max()) if False else None,
    }, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
