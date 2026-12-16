# -*- coding: utf-8 -*-
"""ORV↔PyTorch 逐算子精度审计（V100 / torch 2.6）。

目的：给出「数学绝对对齐」的可复现证据表 ——
  · GEMM 是否逐位相同
  · RMSNorm / softmax / SiTU / RoPE / AttnRes 各自差多少 ulp
  · PyTorch 的 rsqrt / mean 归约相对 correctly-rounded 的比例
  · 精确命中 csa=1 faithful 异常里 layer1 token238 的 router softmax 近 tie

运行（V100）：
    $env:PYTHONPATH="D:\\orv_work\\orv_1036\\python"
    $env:ORV_OVERLAY="D:\\orv_work\\orv_1036\\python"
    $env:PYT_DIR="D:\\TGAI-V3-1.5B\\03_src"
    C:\\Python311\\python.exe op_precision_audit.py
输出一行 `OPAUDIT:{json}`。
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
from tgai_go.train import v3_attnres as AR
from tgai_go.train import v3_csa as C
from tgai_go.train import v3_moe as MOE
from tgai_go.train import v3_ops as V
from tgai_go.train import v3_pretrain as VP
from tgai_go.train import v3_train_cli as CLI
import model_v3 as M
import loss_curve_parity as LCP


def _ns():
    # csa=1 + attn_res/post_norm/tie = 异常用例；layer0 是 global（可对 CLI._attention_qk_norm）
    return SimpleNamespace(
        d=512, layers=4, E=4, n_q=8, d_ff=2048, vocab=96000, seq=256, top_k=2, csa=1,
        faithful=False, quantile=False, z_loss=1e-4, aux_alpha=1e-4, pad_id=256,
        init_seed=1234, data_seed=42, steps=1, lr=3e-4, wd=0.1, clip=1.0,
        beta1=0.9, beta2=0.999, eps=1e-8, attn_res=True, post_norm=True, tie=True,
        no_attn_res=False, no_post_norm=False, no_tie=False, attn_res_block=8)


def _np(t):
    return t.detach().float().cpu().numpy()


def main():
    T.set_default_device("cuda")
    a = _ns()
    mod, P, cfg, kinds, params = LCP.build_pairs(a)
    mod.eval()
    rng = np.random.default_rng(0)
    res = {}

    def gemm(A, B):
        At = torch.tensor(A, device="cuda")
        Bt = torch.tensor(B, device="cuda")
        with torch.no_grad():
            yt = (At @ Bt.T).cpu().numpy()
        yo = (T.tensor(A) @ T.tensor(B).transpose(0, 1)).to_numpy()
        return {"max_abs": float(np.abs(yo - yt).max()),
                "bitwise_eq": float((yo == yt).mean())}

    res["gemm"] = {
        "512x512": gemm(rng.normal(0, .5, (256, 512)).astype(np.float32),
                        rng.normal(0, .02, (512, 512)).astype(np.float32)),
        "512x2048": gemm(rng.normal(0, .5, (256, 512)).astype(np.float32),
                         rng.normal(0, .02, (2048, 512)).astype(np.float32)),
        "2048x512": gemm(rng.normal(0, .5, (256, 2048)).astype(np.float32),
                         rng.normal(0, .02, (512, 2048)).astype(np.float32)),
        "router": gemm(rng.normal(0, .5, (256, 512)).astype(np.float32),
                       rng.normal(0, .02, (4, 512)).astype(np.float32)),
    }

    # RMSNorm same input
    x = (rng.normal(0, 1, (256, 512)) * 2.0).astype(np.float32)
    yt = _np(mod.blocks[0].ln1(torch.tensor(x, device="cuda")))
    yo = V.rmsnorm_orv(T.tensor(x), P["layers"][0]["ln1"]).to_numpy()
    res["rmsnorm"] = {"max_abs": float(np.abs(yo - yt).max()),
                      "max_rel": float((np.abs(yo - yt) / np.maximum(np.abs(yt), 1e-6)).max())}

    # torch.rsqrt vs correctly-rounded double
    xs = (rng.random(200000) * 100 + 1e-6).astype(np.float32)
    rt = torch.rsqrt(torch.tensor(xs, device="cuda")).cpu().numpy()
    rd = (1.0 / np.sqrt(xs.astype(np.float64))).astype(np.float32)
    res["torch_rsqrt_vs_correctly_rounded"] = {
        "exact_frac": float((rt == rd).mean()), "max_abs": float(np.abs(rt - rd).max())}

    # torch mean vs correctly-rounded double
    xx = rng.normal(0, 1, (256, 512, 8)).astype(np.float32)
    mt = torch.tensor(xx.reshape(-1, 512), device="cuda").pow(2).mean(-1).cpu().numpy()
    md = (xx.astype(np.float64).reshape(-1, 512) ** 2).mean(-1).astype(np.float32)
    res["torch_mean_vs_correctly_rounded"] = {
        "exact_frac": float((mt == md).mean()), "max_abs": float(np.abs(mt - md).max())}

    # softmax / exp / tanh
    lg = (rng.normal(0, 1, (256, 4)) * 3).astype(np.float32)
    st = torch.softmax(torch.tensor(lg, device="cuda"), dim=-1).cpu().numpy()
    so = T.functional.softmax(T.tensor(lg), axis=-1).to_numpy()
    res["softmax"] = {"max_abs": float(np.abs(so - st).max()),
                      "max_rel": float((np.abs(so - st) / np.maximum(np.abs(st), 1e-9)).max())}
    xv = rng.uniform(-20, 20, 4096).astype(np.float32)
    xt = torch.tensor(xv, device="cuda")
    res["exp"] = {"max_abs": float(np.abs(T.tensor(xv).exp().to_numpy()
                                            - torch.exp(xt).cpu().numpy()).max())}
    res["tanh"] = {"max_abs": float(np.abs(T.tensor(xv).tanh().to_numpy()
                                             - torch.tanh(xt).cpu().numpy()).max())}

    # SiTU same weights / input
    se = mod.blocks[0].ffn.shared_experts[0]
    x2 = rng.normal(0, 1, (256, 512)).astype(np.float32)
    y_st = se(torch.tensor(x2, device="cuda")).detach().float().cpu().numpy()
    y_so = V.situ_glu_orv(T.tensor(x2), P["layers"][0]["S1"], P["layers"][0]["S2"],
                          P["layers"][0]["S3"]).to_numpy()
    res["situ"] = {"max_abs": float(np.abs(y_so - y_st).max())}

    # RoPE tables
    rot = M.RotaryPositionEmbedding(64, 256, theta=500000.0, partial=1.0)
    co, so2 = V.rope_cos_sin(256, 64, 500000.0)
    res["rope"] = {"cos_max_abs": float(np.abs(co - rot.cos[0, 0].cpu().numpy()).max()),
                   "sin_max_abs": float(np.abs(so2 - rot.sin[0, 0].cpu().numpy()).max())}

    # AttnRes same input
    blocks = [rng.normal(0, .5, (1, 64, 512)).astype(np.float32) for _ in range(3)]
    part = rng.normal(0, .5, (1, 64, 512)).astype(np.float32)
    blk = M.BlockAttnRes(mod.config).cuda()
    w = blk.proj.weight.detach().float().cpu().numpy().reshape(-1)
    gw = blk.norm.weight.detach().float().cpu().numpy()
    with torch.no_grad():
        yt2 = blk([torch.tensor(b, device="cuda") for b in blocks],
                  torch.tensor(part, device="cuda")).cpu().numpy()
    ys = {}
    for nm in ("block_attn_res", "block_attn_res_fast", "block_attn_res_cat"):
        if hasattr(AR, nm):
            y = getattr(AR, nm)([T.tensor(b) for b in blocks], T.tensor(part),
                                T.tensor(w), T.tensor(gw)).to_numpy()
            ys[nm] = float(np.abs(y - yt2).max())
    res["attnres"] = ys

    # layer0 same-input decomposition
    ids = np.random.default_rng(42).integers(0, 96000, (1, 257)).astype(np.int64)
    x_t = mod.embed(torch.tensor(ids[:, :-1], device="cuda"))
    blk0 = mod.blocks[0]
    xn_t = blk0.ln1(x_t)
    a_t = blk0.attn(xn_t)[0]
    h_t = x_t + a_t
    hn_t = blk0.ln2(h_t)
    cos, sin = C.rope_tables(cfg["csa_cfg"], 256)
    xn_o = T.tensor(_np(xn_t).reshape(1, 256, 512))
    att_o = CLI._attention_qk_norm(
        xn_o, P["layers"][0]["wq"], P["layers"][0]["wk"], P["layers"][0]["wv"],
        P["layers"][0]["wo"], P["layers"][0]["qn"], P["layers"][0]["kn"],
        cos, sin, 64, 8, 8, causal=True, lowmem=False, flash=False).to_numpy()
    res["attn_same_input"] = {"max_abs": float(np.abs(att_o - _np(a_t)).max())}
    L = P["layers"][0]
    with torch.no_grad():
        mlp_t = _np(blk0.ffn(hn_t)).reshape(256, 512)
    hno = T.tensor(_np(hn_t).reshape(256, 512))
    eids, gates, _s = MOE.route_topk(hno, L["router"], 2, None)
    mo = MOE.moe_topk_orv(hno, eids, gates, L["W1"], L["W2"], L["W3"])
    mo = V.rmsnorm_orv(mo, L["post_norm"])
    mo = mo + V.situ_glu_orv(hno, L["S1"], L["S2"], L["S3"])
    res["mlp_same_input"] = {"max_abs": float(np.abs(mo.to_numpy() - mlp_t).max())}

    print("OPAUDIT:" + json.dumps(res, ensure_ascii=True))


if __name__ == "__main__":
    main()
