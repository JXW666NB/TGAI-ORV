# -*- coding: utf-8 -*-
"""QK-Clip / QKmax 遥测 ORV↔PyTorch 对拍（V100）。

验证：
  1) head_max（QKmax）逐层逐头与 PyTorch `_sdpa_with_max` 一致（Global + CSA，B=2）
  2) 同一 qk_max 下 apply_qk_clip 后的 Q/K 权重与 PyTorch `optim_v3.apply_qk_clip` 一致
    （Global: q_proj/k_proj；CSA: q_proj/k_down；GQA 的最小 γ 走 CPU 单测）
输出一行 `QKCLIP:{json}`。
"""
import json
import os
import sys

sys.path.insert(0, os.environ.get("ORV_OVERLAY", r"D:\orv_work\orv_1036\python"))
sys.path.insert(0, os.environ.get("PYT_DIR", r"D:\TGAI-V3-1.5B\03_src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from types import SimpleNamespace

import numpy as np
import torch

import tgai_go.train as T
from tgai_go.train import qk_clip as QKC
from tgai_go.train import v3_csa as C
from tgai_go.train import v3_pretrain as VP
import model_v3 as M
import optim_v3 as O
import loss_curve_parity as LCP


def main():
    T.set_default_device("cuda")
    a = SimpleNamespace(
        d=512, layers=4, E=4, n_q=8, d_ff=2048, vocab=96000, seq=256, top_k=2, csa=4,
        faithful=True, quantile=True, z_loss=1e-4, aux_alpha=1e-4, pad_id=256,
        init_seed=1234, data_seed=42, steps=1, lr=3e-4, wd=0.1, clip=1.0,
        beta1=0.9, beta2=0.999, eps=1e-8, attn_res=True, post_norm=True, tie=True,
        no_attn_res=False, no_post_norm=False, no_tie=False, attn_res_block=4)
    mod, P, cfg, kinds, params = LCP.build_pairs(a)
    mod.eval()
    csac = cfg["csa_cfg"]
    cos, sin = C.rope_tables(csac, a.seq)

    B = 2
    rng = np.random.default_rng(a.data_seed)
    ids = rng.integers(0, a.vocab, (B, a.seq)).astype(np.int32)
    ids_t = torch.tensor(ids.astype(np.int64), device="cuda")
    with torch.no_grad():
        _ = mod(ids_t, return_qk_max=True)
    qk_pyt = mod._qk_max.detach().float().cpu().numpy().copy()
    loss, meta = VP.forward_loss(P, cfg, kinds, cos, sin, ids, ids, None,
                                 top_k=2, shared=True, use_seg=False,
                                 return_qk_max=True)
    qk_orv = np.asarray(meta["qk_max"], np.float32)
    res = {"kinds": list(kinds), "shape_pyt": list(qk_pyt.shape),
           "shape_orv": list(qk_orv.shape),
           "max_abs_heads": float(np.abs(qk_orv - qk_pyt).max()),
           "max_rel_heads": float((np.abs(qk_orv - qk_pyt) /
                                   np.maximum(np.abs(qk_pyt), 1e-6)).max()),
           "per_layer_max_abs": [float(np.abs(qk_orv[i] - qk_pyt[i]).max())
                                 for i in range(qk_pyt.shape[0])],
           "qk_pyt": qk_pyt.tolist(), "qk_orv": qk_orv.tolist()}

    # ---- QK-Clip 权重应用对拍 ----
    qk_test = np.full_like(qk_pyt, 50.0)
    qk_test[:, 1] = 150.0
    qk_test[:, 2] = 250.0
    qk_test[:, 4] = 60.0
    qk_test[:, 6] = 300.0
    entries = VP._qk_clip_entries(P, cfg)
    # 先记录 ORV 原始权重
    orv_before = []
    for L in P["layers"]:
        cw = L.get("csa")
        q, k = (cw["wq"], cw["wk"]) if cw is not None else (L["wq"], L["wk"])
        orv_before.append((q.to_numpy().copy(), k.to_numpy().copy()))
    st_o = QKC.apply_qk_clip(entries, qk_test, tau=100.0, alpha=0.5)
    st_t = O.apply_qk_clip(mod, torch.tensor(qk_test, device="cuda"),
                           tau=100.0, alpha=0.5)
    diffs = []
    for i, blk in enumerate(mod.blocks):
        att = blk.attn
        qp = att.q_proj.weight.detach().float().cpu().numpy()
        kp = (att.k_proj.weight if hasattr(att, "k_proj")
              else att.k_down.weight).detach().float().cpu().numpy()
        L = P["layers"][i]
        cw = L.get("csa")
        q, k = (cw["wq"], cw["wk"]) if cw is not None else (L["wq"], L["wk"])
        qo, ko = q.to_numpy(), k.to_numpy()
        dq = np.abs(qo - qp)
        dk = np.abs(ko - kp)
        diffs.append({"layer": i, "kind": kinds[i],
                      "q_max_abs": float(dq.max()),
                      "q_bitwise_eq": float((qo == qp).mean()),
                      "k_max_abs": float(dk.max()),
                      "k_bitwise_eq": float((ko == kp).mean()),
                      "q_unchanged_rows": int(np.all(qo == orv_before[i][0], axis=1).sum()),
                      "k_unchanged_rows": int(np.all(ko == orv_before[i][1], axis=1).sum())})
    res["clip"] = {
        "stats_orv": {k: (v if k != "gammas" else len(v)) for k, v in st_o.items()},
        "stats_pyt": {k: (v if k != "gammas" else len(v)) for k, v in st_t.items()},
        "layers": diffs,
    }
    print("QKCLIP:" + json.dumps(res, ensure_ascii=True))


if __name__ == "__main__":
    main()
