# -*- coding: utf-8 -*-
"""ORV vs PyTorch 真 V3：同一初始化、同一份数据下的 **loss 曲线 1:1 对拍**。

与 `lab/faithful_parity.py` 的关系：那份只比重载后的**单批 logits**；
这份在**同一份 PyTorch 初始化权重**（经 map_weights 灌进 ORV）与**同一批 token** 下，
两侧各自走 `loss → backward → AdamW`，逐 step 记录 loss 并对比曲线。

用法（V100，torch 与 ORV 同进程）：
    C:\\Python311\\python.exe _loss_curve_parity.py --d 1024 --layers 4 --E 4 \
        --d_ff 2816 --vocab 96000 --seq 512 --steps 20

产物：每步 loss 对照表 + 汇总 JSON（max/median 绝对差、相对差、两侧步时）。
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.environ.get("ORV_OVERLAY", "/home/featurize/ovl_repo"))
sys.path.insert(0, os.environ.get("PYT_DIR", "/home/featurize/orvbench/ref_pyt"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

# ★ 导入顺序很关键：faithful_parity 在 import 时会把自己那套 sys.path 插到最前，
#   并在模块级 import tgai_go —— 若先导它，tgai_go 就会从 site-packages（已安装版）
#   缓存进 sys.modules，overlay 里的新代码永远不生效。所以：
#   ① 先让 overlay 在 sys.path[0]；② 先 import tgai_go 各模块；③ 最后才 import FP。
import model_v3 as M
import tgai_go.train as T
from tgai_go.train import v3_csa as C
from tgai_go.train import v3_train_cli as CLI
from tgai_go.train import v3_pretrain as VP
import faithful_parity as FP          # 复用 map_weights / set_orv


def torch_cfg_match(a):
    """PyT 侧配置，对齐 v3_pretrain._expand_cfg 真正训练的模型：
    无 AttnRes、无 MoE post_norm、无 QK-Norm、tie=False、moe_balance='sign'。"""
    return M.TGAIV3Config(
        vocab_size=a.vocab, d_model=a.d, n_layers=a.layers, n_heads=a.n_q,
        n_kv_heads=0, d_ff=a.d_ff or 4 * a.d, n_experts=a.E,
        n_activated=a.top_k, n_shared_experts=1, max_seq_len=a.seq,
        csa_compress=4, csa_conv_kernel=3, csa_local_window=0, csa_latent=0,
        attn_global_every=a.csa, rope_theta=500000.0,
        attn_qk_norm=True if a.faithful else True,
        tie_embeddings=bool(getattr(a, "faithful", False)),
        moe_post_norm=bool(getattr(a, "faithful", False)),
        moe_balance="quantile" if getattr(a, "quantile", False) else "sign",
        attn_res_enabled=bool(getattr(a, "faithful", False)),
        attn_res_block=4,
        pad_token_id=(getattr(a, "pad_id", None)
                      if getattr(a, "pad_id", None) is not None
                      else (256 if a.vocab > 256 else 0)))


def build_pairs(a):
    from types import SimpleNamespace
    tcfg = torch_cfg_match(a)
    torch.manual_seed(a.init_seed)
    mod = M.TGAIV3Model(tcfg).cuda()
    mod.eval()

    # ORV 侧：用训练器自己的 _expand_cfg 构造，保证"同一套架构"
    ns = SimpleNamespace(d=a.d, layers=a.layers, E=a.E, n_q=a.n_q,
                         d_ff=a.d_ff, vocab=a.vocab, seq=a.seq, csa=a.csa,
                         tie_embeddings=bool(getattr(a, "faithful", False)),
                         grad_ckpt=bool(int(os.environ.get("PARITY_GKPT", "0"))), grad_ckpt_layers=0,
                         attn_res=bool(getattr(a, "faithful", False)),
                         attn_res_block=4,
                         moe_post_norm=bool(getattr(a, "faithful", False)),
                         qk_norm=bool(getattr(a, "faithful", False)),
                         moe_balance=("quantile" if getattr(a, "quantile", False)
                                      else "sign"),
                         pad_id=getattr(a, "pad_id", None),
                         top_k=a.top_k)
    cfg = VP._expand_cfg(ns)
    # ★ 架构对齐：model_v3 的 qk-norm 是全局开关（global+CSA 一起），
    #   而 ORV 训练器默认是"CSA 开 / global 关"的混合形态。为了让两侧是
    #   同一个模型，这里显式打开 qk_norm（生产训练默认不变，见文档局限）。
    cfg["qk_norm"] = True
    cfg["_csa_mod"] = C
    rng = np.random.default_rng(a.init_seed)
    P = CLI.build(cfg, rng)
    kinds = CLI.layer_kinds(cfg)

    # CSA 权重转换器读 csa_cfg.attn_qk_norm；训练器不开 QK-Norm ⇒ 置 False，
    # 否则它会去找 PyT 侧不存在的 q_norm/k_norm（KeyError）。
    w = FP.map_weights(mod, cfg, kinds)
    def _shp(x):
        try:
            return tuple(x.shape)
        except Exception:
            return type(x).__name__
    print('[dbg] ORV top:', {k: _shp(v) for k, v in P.items() if not isinstance(v, list)}, flush=True)
    print('[dbg] W  top:', {k: _shp(v) for k, v in w.items() if not isinstance(v, list)}, flush=True)
    P = FP.set_orv(P, w)
    params = CLI.params_of(P)
    return mod, P, cfg, kinds, params


def make_data(a):
    rng = np.random.default_rng(a.data_seed)
    ids = rng.integers(0, a.vocab, (a.steps, a.seq + 1)).astype(np.int64)
    return ids


def orv_step(P, cfg, kinds, params, opt, ids_row, cos, sin, a, moe_state=None):
    # 与训练器一致：ids 和 labels 都传**完整一行**（长度 T）。
    # forward_loss 内部自己截 logits[:, :T-1] 与 labels[:, 1:]，等价于 torch 侧
    # 的 model(row[:-1]) 对 row[1:] 做 CE。
    row = ids_row[:-1]                      # 长度 = seq（生成时多留了 1 位给 torch 侧切片）
    ids_t = row.reshape(1, -1).astype(np.int32)
    lab = row.reshape(1, -1).astype(np.int32)
    if moe_state is not None and moe_state.get("scores"):
        moe_state["scores"].clear()          # 只留本步亲和度
    loss, _meta = VP.forward_loss(P, cfg, kinds, cos, sin, ids_t, lab, None,
                                  top_k=a.top_k, shared=True, use_seg=False,
                                  moe_state=moe_state)
    lv = float(loss.to_numpy().reshape(-1)[0])
    opt.zero_grad()
    loss.backward()
    gnorm = float(T.clip_grad_norm_(params, float(a.clip)))
    opt.step()
    if cfg.get("moe_balance") == "quantile" and moe_state is not None:
        CLI.update_moe_bias(P, cfg, moe_state)      # 参考：opt.step() 之后
    return lv, gnorm


def torch_step(mod, opt, ids_row, a):
    x = torch.tensor(ids_row[:-1].reshape(1, -1), device="cuda")
    y = torch.tensor(ids_row[1:].reshape(1, -1), device="cuda")
    out = mod(x)
    logits = out[0] if isinstance(out, tuple) else out
    # 与 ORV forward_loss 对齐：只监督前 T-1 个位置（ORV 内部 xh[:, :T-1]）。
    logits = logits[:, :-1, :]
    y = y[:, :-1]
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1),
        ignore_index=-100)
    lv = float(loss.detach().cpu())
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gnorm = float(torch.nn.utils.clip_grad_norm_(mod.parameters(), float(a.clip)))
    opt.step()
    if getattr(a, "quantile", False) and hasattr(mod, "update_moe_bias"):
        mod.update_moe_bias()                       # 参考 Trainler.optim_step 的顺序
    return lv, gnorm


def main():
    ap = argparse.ArgumentParser()
    for k, dflt in (("d", 128), ("layers", 4), ("E", 4), ("n_q", 4),
                    ("d_ff", 0), ("vocab", 1024), ("seq", 64), ("top_k", 2),
                    ("csa", 2), ("init_seed", 1234), ("data_seed", 42),
                    ("steps", 20)):
        ap.add_argument("--" + k, type=int, default=dflt)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--quantile", action="store_true",
                    help="K3 quantile 平衡（sigmoid 亲和度 + 每步 bias 更新）")
    ap.add_argument("--pad-id", type=int, default=None,
                    help="padding token id（两侧一致；None=不启用）")
    ap.add_argument("--faithful", action="store_true",
                    help="打开真 V3 的 AttnRes + MoE post-norm + QK-Norm + tie")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    os.environ.setdefault("TG_DETERMINISTIC", "1")
    T.set_default_device("cuda")

    print("[build] torch model + ORV params（同一份初始化）", flush=True)
    mod, P, cfg, kinds, params = build_pairs(a)
    csac = cfg["csa_cfg"]
    cos, sin = C.rope_tables(csac, a.seq)
    print("[build] layers=%d kinds=%s params=%d" % (len(kinds), kinds, len(params)))

    opt_o = T.optim.AdamW(params, lr=a.lr, betas=(a.beta1, a.beta2),
                          eps=a.eps, weight_decay=a.wd)
    opt_t = torch.optim.AdamW(mod.parameters(), lr=a.lr, betas=(a.beta1, a.beta2),
                              eps=a.eps, weight_decay=a.wd)

    data = make_data(a)
    moe_state = {"bias": {}, "scores": {}}

    # ---- 诊断：同一批数据下比较两侧 logits，区分"前向差异"与"CE 差异" ----
    row = data[0][:-1].astype(np.int64)
    plan_d = C.make_plan(csac, 1, a.seq)
    ids_d = row.astype(np.int64)          # 1-D，与 faithful_parity 一致
    lo = CLI.forward_logits(P, cfg, kinds, plan_d, cos, sin, ids_d)
    lo = np.asarray(lo.to_numpy(), np.float32).reshape(a.seq, -1)
    with torch.no_grad():
        out_d = mod(torch.tensor(row.reshape(1, -1), device="cuda"))
        lt = (out_d[0] if isinstance(out_d, tuple) else out_d)
        lt = lt[0].detach().float().cpu().numpy()
    n = min(lo.shape[0], lt.shape[0]) - 1
    dd = np.abs(lo[:n] - lt[:n])
    scale = max(float(np.abs(lt[:n]).max()), 1e-30)
    print("[diag] logits max_abs=%.3e max_rel=%.3e |ref|max=%.4g"
          % (float(dd.max()), float(dd.max()) / scale, scale), flush=True)
    # ORV 自己的 CE（T 张量）+ forward_loss 的 meta，定位 0.03 的来源
    lg_o = T.tensor(np.ascontiguousarray(lo[:n][None]), requires_grad=False)
    tg_o = T.tensor(np.ascontiguousarray(row[1:][:n].reshape(1, -1).astype(np.int32)))
    ce_o = T.functional.cross_entropy(lg_o.reshape(1 * n, -1), tg_o.reshape(-1),
                                      ignore_index=-100)
    _orig_ce = T.functional.cross_entropy
    _cap = {}

    def _spy(lg, tg, ignore_index=-100, **kw):
        _cap["logits"] = lg
        _cap["target"] = tg
        return _orig_ce(lg, tg, ignore_index=ignore_index, **kw)

    T.functional.cross_entropy = _spy
    try:
        fl, fmeta = VP.forward_loss(P, cfg, kinds, cos, sin, ids_d.reshape(1, -1),
                                    ids_d.reshape(1, -1), None, top_k=a.top_k,
                                    shared=True, use_seg=False)
    finally:
        T.functional.cross_entropy = _orig_ce
    if "logits" in _cap:
        lg_cap = np.asarray(_cap["logits"].to_numpy(), np.float32)
        _tg = _cap["target"]
        tg_cap = np.asarray(_tg.to_numpy() if hasattr(_tg, "to_numpy") else _tg).reshape(-1)
        d2 = np.abs(lg_cap.reshape(n, -1) - lo[:n])
        tg_expect = row[1:][:n]
        same_tg = np.array_equal(tg_cap.astype(np.int64), tg_expect.astype(np.int64))
        print("[diag2] forward_loss 内部 logits 与 forward_logits 差 max=%.3e；target 相同=%s"
              % (float(d2.max()), same_tg), flush=True)
        if not same_tg:
            bad = np.nonzero(tg_cap.astype(np.int64) != tg_expect.astype(np.int64))[0][:8]
            print("[diag2] target 不同的位置:", bad.tolist(),
                  "cap=", tg_cap[bad].tolist(), "expect=", tg_expect[bad].tolist(), flush=True)
    print("[diag] ORV CE(own op,T)=%.6f  forward_loss=%.6f  meta.n_valid=%s meta.aux=%s"
          % (float(ce_o.to_numpy().reshape(-1)[0]),
             float(fl.to_numpy().reshape(-1)[0]),
             fmeta.get("n_valid"), fmeta.get("aux")), flush=True)

    tgt = torch.tensor(row[1:].reshape(1, -1), device="cuda")
    lg_t = torch.tensor(lo[:n][None], device="cuda")
    ce_orv = float(torch.nn.functional.cross_entropy(
        lg_t.reshape(-1, lg_t.shape[-1]), tgt.reshape(-1)[:n]))
    print("[diag] CE(from ORV logits)=%.6f  CE(from PyT logits)=%.6f"
          % (ce_orv, float(torch.nn.functional.cross_entropy(
              torch.tensor(lt[:n][None], device="cuda").reshape(-1, lt.shape[-1]),
              tgt.reshape(-1)[:n]))), flush=True)

    rows = []
    for step in range(a.steps):
        t0 = time.perf_counter()
        lo, gno = orv_step(P, cfg, kinds, params, opt_o, data[step], cos, sin, a,
                           moe_state=moe_state)
        t_orv = time.perf_counter() - t0
        t0 = time.perf_counter()
        lt, gnt = torch_step(mod, opt_t, data[step], a)
        t_pyt = time.perf_counter() - t0
        d = lo - lt
        rows.append({"step": step, "orv": lo, "pyt": lt, "diff": d,
                     "rel": d / max(abs(lt), 1e-30),
                     "gnorm_orv": gno, "gnorm_pyt": gnt,
                     "t_orv": t_orv, "t_pyt": t_pyt})
        _bo = moe_state["bias"]
        _pv = [float(np.linalg.norm(v)) for v in _bo.values()]
        _pb = []
        for _blk in getattr(mod, "blocks", []):
            _ffn = getattr(_blk, "ffn", None)
            if _ffn is not None and hasattr(_ffn, "expert_bias"):
                _pb.append(float(_ffn.expert_bias.detach().norm()))
        print("  step %3d  ORV %.6f  PyT %.6f  diff %+.3e  rel %+.2e  | gnorm %.3f/%.3f"
              " | bias|ORV|=%s |PyT|=%s"
              % (step, lo, lt, d, d / max(abs(lt), 1e-30), gno, gnt,
                 ["%.3f" % v for v in _pv][:3], ["%.3f" % v for v in _pb][:3]),
              flush=True)

    diffs = np.array([r["diff"] for r in rows])
    rels = np.array([r["rel"] for r in rows])
    summary = {
        "cfg": {k: getattr(a, k) for k in ("d", "layers", "E", "n_q", "d_ff",
                                           "vocab", "seq", "top_k", "csa",
                                           "steps", "lr", "wd", "clip")},
        "loss_first": {"orv": rows[0]["orv"], "pyt": rows[0]["pyt"]},
        "loss_last": {"orv": rows[-1]["orv"], "pyt": rows[-1]["pyt"]},
        "abs_diff": {"max": float(np.abs(diffs).max()),
                     "median": float(np.abs(diffs).mean()),
                     "final": float(abs(diffs[-1]))},
        "rel_diff": {"max": float(np.abs(rels).max()),
                     "median": float(np.abs(rels).mean()),
                     "final": float(abs(rels[-1]))},
        "step_time": {"orv_median": float(np.median([r["t_orv"] for r in rows])),
                      "pyt_median": float(np.median([r["t_pyt"] for r in rows]))},
        "rows": rows,
    }
    print("\n[summary] " + json.dumps({k: summary[k] for k in
          ("loss_first", "loss_last", "abs_diff", "rel_diff", "step_time")},
          ensure_ascii=False))
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=1)
        print("[written]", a.json_out)


if __name__ == "__main__":
    main()
