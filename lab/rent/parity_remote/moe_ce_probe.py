# -*- coding: utf-8 -*-
"""PyT moe_impl=sorted vs mask、ce_chunk=32 vs 0：前向/梯度/1 步 fp32 更新差异。

用于判断生产配方 `moe_impl=sorted` 与 `ce_chunk=512` 是否只是序列化差异，
还是会产生 1e-7 级梯度差（随后被 fp16 NS 边界翻转放大）。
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

import model_v3 as M
import optim_v3 as O
from prod_recipe_audit import make_tcfg, data as _data


def _np(t):
    return t.detach().float().cpu().numpy()


def run(moe_impl, ce_chunk, nsdt="fp32"):
    tcfg = make_tcfg(moe_impl, ce_chunk)
    torch.manual_seed(1234)
    mod = M.TGAIV3Model(tcfg).cuda()
    mod.train()
    ids, seg = _data()
    ids_t = torch.tensor(ids.astype(np.int64), device="cuda")
    seg_t = torch.tensor(seg.astype(np.int64), device="cuda")
    out = mod(ids_t, targets=ids_t, seg_id=seg_t, return_qk_max=False)
    loss_ce = out[1] if isinstance(out, tuple) else out
    aux = mod.aux_loss() if hasattr(mod, "aux_loss") else 0.0
    loss = float(loss_ce.detach().cpu()) + float(aux.detach().cpu())
    total = loss_ce + aux
    total.backward()
    grads = {n: _np(p.grad) for n, p in mod.named_parameters()
             if p.grad is not None}
    # 1 步更新（nsdt fp32/state fp32，避免 fp16 边界翻转；观察纯数学差）
    opts, _ = O.build_optimizers(
        mod, lr_muon=0.042, lr_adamw=5.2e-4, weight_decay=0.1,
        betas=(0.9, 0.95), momentum=0.95, ns_steps=5, use_muon=True,
        adjust_mode="match_rms_adamw", ns_dtype="fp32", state_dtype="fp32")
    gnorm = float(torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0))
    for o in opts:
        o.step()
    mod.update_moe_bias()
    w = {n: _np(p) for n, p in mod.named_parameters()}
    return {"loss": loss, "gnorm": gnorm, "grads": grads, "weights": w}


def diff(a, b):
    keys = [k for k in a if k in b and a[k].shape == b[k].shape]
    mx = mr = es = 0.0
    worst = None
    for k in keys:
        d = np.abs(a[k] - b[k])
        m = float(d.max())
        r = m / max(float(np.abs(b[k]).max()), 1e-12)
        es += float((a[k] == b[k]).mean())
        if m > mx:
            mx, worst = m, k
        mr = max(mr, r)
    return {"n": len(keys), "max_abs": mx, "max_rel": mr,
            "mean_eq_frac": es / max(1, len(keys)), "worst": worst}


def main():
    r_mask = run("mask", 0)
    r_sorted = run("sorted", 0)
    r_ce = run("mask", 32)
    out = {
        "loss": {"mask": r_mask["loss"], "sorted": r_sorted["loss"],
                 "ce32": r_ce["loss"]},
        "gnorm": {"mask": r_mask["gnorm"], "sorted": r_sorted["gnorm"],
                  "ce32": r_ce["gnorm"]},
        "sorted_vs_mask": {"grads": diff(r_sorted["grads"], r_mask["grads"]),
                           "weights_fp32_1step": diff(r_sorted["weights"], r_mask["weights"])},
        "ce32_vs_mask": {"loss_abs": abs(r_ce["loss"] - r_mask["loss"]),
                         "grads": diff(r_ce["grads"], r_mask["grads"]),
                         "weights_fp32_1step": diff(r_ce["weights"], r_mask["weights"])},
    }
    print("MOECEPROBE:" + json.dumps(out, ensure_ascii=True))


if __name__ == "__main__":
    main()
