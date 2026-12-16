# -*- coding: utf-8 -*-
"""第 9 项：ORV V3 参数 → PyTorch 生产推理 checkpoint（`.pt`）→ `inference_v3.py`
加载/前向/生成 + GO 转换器 V3 支持审计（V100，小模型全特性）。

验证链：
  1) PyT 全特性小模型（vocab=96000 以匹配真实 V3 tokenizer；d128/4 层=3 CSA+1 global/
     MQA n_kv=1/hetero RoPE/SWA/attn_res/tie/quantile）→ `map_weights` 灌入 ORV；
  2) `export_v3.v3_to_pytorch_state` 反向映射；逐 key 与原始 PyT state_dict 比对
     （参数应逐位一致；rope 表为 ORV 同式 numpy 计算，单独记录差异）；
  3) 写 `.pt`；用 `inference_v3.TGAIv3Inference` 加载（检查 missing/unexpected）、
     比较原 PyT vs 导出模型 logits / CE、比较 ORV CE vs 导出模型 CE（eval、CE-only）；
  4) 调 `generate_ids("你好", ...)` 与 `inference_v3.py` CLI 子进程，验证可生成；
  5) 记录 `TGAI-GO-wt/tools/tgai_convert.py` 对 V3 `.pt` 的 V3-WARN（GO 引擎未实现
     hetero_rope/CSA/SWA/shared experts ⇒ 数值不可用）。
输出 `EXPORTV3:{json}`。
"""
import json
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\orv_work\orv_1036\python")
sys.path.insert(0, r"D:\TGAI-V3-1.5B\03_src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn.functional as F

import tgai_go.train as T
from tgai_go.train import v3_csa as C
from tgai_go.train import v3_pretrain as VP
from tgai_go.train import v3_train_cli as CLI
from tgai_go.train import export_v3 as EX
import model_v3 as M
import faithful_parity as FP
import inference_v3 as INF


TOKENIZER = r"D:\TGAI-V3-1.5B\02_tokenizer\vocab_v3.txt"
# 96k 词表（tokenizer.json 是 32770 旧词表，converter 会拒绝）
TOKENIZER_JSON = r"D:\TGAI-V3-1.5B\02_tokenizer\tokenizer_v3.json"
GO_CONVERT = r"D:\tgai\TGAI-GO-wt\tools\tgai_convert.py"
WORK = r"D:\orv_work\export_parity"


def _np(t):
    if isinstance(t, torch.Tensor):
        return t.detach().float().cpu().numpy()
    return np.asarray(t, np.float32)


def _copy_into(dst, src):
    """按 dst（CLI.build 规范结构）的键顺序填值；避免 FP.set_orv 重建导致
    save_params 槽位顺序与训练 checkpoint 不同。"""
    if isinstance(dst, dict):
        for k in dst:
            if k in src:
                if isinstance(dst[k], dict) or isinstance(dst[k], list):
                    _copy_into(dst[k], src[k])
                else:
                    dst[k] = src[k]
    elif isinstance(dst, list):
        for i in range(min(len(dst), len(src))):
            if isinstance(dst[i], dict) or isinstance(dst[i], list):
                _copy_into(dst[i], src[i])
            else:
                dst[i] = src[i]
    else:
        return src
    return dst


def main():
    os.makedirs(WORK, exist_ok=True)
    T.set_default_device("cuda")
    seq, vocab = 64, 96000
    tcfg = M.TGAIV3Config(
        vocab_size=vocab, d_model=128, n_layers=4, n_heads=4, n_kv_heads=1,
        d_ff=256, max_seq_len=128, n_experts=2, n_activated=2,
        n_shared_experts=1, attn_global_every=4, csa_compress=4,
        csa_latent=32, csa_conv_kernel=3, csa_local_window=32,
        attn_qk_norm=True, tie_embeddings=True, moe_post_norm=True,
        moe_balance="quantile", attn_res_enabled=True, attn_res_block=2,
        pad_token_id=256, hetero_rope=True, rope_theta=10000.0,
        rope_theta_local=10000.0, rope_theta_global=160000.0,
        partial_rotary_global=0.25, partial_rotary_local=1.0,
        sliding_window=32, qk_clip_tau=0.0, qk_telemetry_every=1,
        moe_router_z_loss=1e-4, moe_aux_alpha=1e-4)
    torch.manual_seed(1234)
    mod = M.TGAIV3Model(tcfg).cuda()
    mod.train()
    # 让 expert_bias 非零（验证从 ORV train_state["moe_bias"] 导出）
    with torch.no_grad():
        for i, b in enumerate(mod.blocks):
            b.ffn.expert_bias.copy_(torch.tensor([0.25 * (i + 1), -0.125 * (i + 1)],
                                                 device="cuda", dtype=torch.float32))
    ap = VP.build_arg_parser()
    a = ap.parse_args([
        "--data", "x", "--csa", "4", "--d", "128", "--layers", "4", "--E", "2",
        "--n_q", "4", "--d_ff", "256", "--vocab", str(vocab), "--top_k", "2",
        "--tie-embeddings", "--moe-balance", "quantile", "--pad-id", "256",
        "--z-loss", "1e-4", "--aux-alpha", "1e-4", "--moe-bias-lr", "1e-3",
        "--attn-res", "--attn-res-block", "2", "--moe-post-norm", "--qk-norm",
        "--n-kv-heads", "1", "--csa-compress", "4", "--csa-latent", "32",
        "--csa-local-window", "32", "--sliding-window", "32",
        "--rope-theta", "10000", "--hetero-rope", "--rope-theta-global", "160000",
        "--rope-theta-local", "10000", "--partial-rotary-global", "0.25",
        "--partial-rotary-local", "1.0", "--max-seq", "128"])
    cfg = VP._expand_cfg(a)
    cfg["_csa_mod"] = C
    kinds = CLI.layer_kinds(cfg)
    P = CLI.build(cfg, np.random.default_rng(1234))
    w = FP.map_weights(mod, cfg, kinds)
    P = FP.set_orv(P, w)
    biases = {str(i): _np(mod.blocks[i].ffn.expert_bias).tolist()
              for i in range(tcfg.n_layers)}
    train_state = {"moe_bias": biases, "step": 42, "tokens": 123456,
                   "best_val": 2.5}
    sd_orig = {k: _np(v) for k, v in mod.state_dict().items()}
    ckpt = EX.export_checkpoint_dict(
        P, cfg, kinds, step=42, tokens=123456, best_val=2.5,
        train_state=train_state)
    sd_exp = ckpt["model"]

    # ---- 1) state_dict 逐 key 比对（原始 PyT vs 导出） ----
    cat = {"params": [], "rope": [], "bias": [], "tied": []}
    missing = [k for k in sd_orig if k not in sd_exp]
    extra = [k for k in sd_exp if k not in sd_orig]
    for k, vo in sd_orig.items():
        if k not in sd_exp:
            continue
        ve = sd_exp[k]
        if tuple(vo.shape) != tuple(ve.shape):
            cat["params"].append({"key": k, "shape_mismatch": [list(vo.shape), list(ve.shape)]})
            continue
        d = float(np.abs(vo - ve).max()) if vo.size else 0.0
        eq = float((vo == ve).mean()) if vo.size else 1.0
        row = {"max_abs": d, "eq_frac": eq}
        if k.endswith(".cos") or k.endswith(".sin"):
            cat["rope"].append({"key": k, **row})
        elif k.endswith("expert_bias"):
            cat["bias"].append({"key": k, **row})
        elif k in ("embed.weight", "lm_head.weight") and tcfg.tie_embeddings:
            cat["tied"].append({"key": k, **row})
        else:
            cat["params"].append({"key": k, **row})

    def _summ(rows):
        if not rows:
            return {"n": 0}
        return {"n": len(rows),
                "max_abs": max(r.get("max_abs", 0.0) for r in rows),
                "min_eq_frac": min(r.get("eq_frac", 1.0) for r in rows),
                "worst": sorted(rows, key=lambda r: -r.get("max_abs", 0.0))[:3]}

    out = {
        "kinds": kinds,
        "config": {k: ckpt["config"][k] for k in (
            "vocab_size", "d_model", "n_layers", "n_heads", "n_kv_heads",
            "max_seq_len", "attn_global_every", "csa_compress", "csa_latent",
            "csa_local_window", "sliding_window", "hetero_rope",
            "moe_balance", "n_experts", "n_activated")},
        "state": {
            "n_orig": len(sd_orig), "n_export": len(sd_exp),
            "missing": missing, "extra": extra,
            "params": _summ(cat["params"]),
            "rope": _summ(cat["rope"]),
            "expert_bias": _summ(cat["bias"]),
            "tied_embed_head": _summ(cat["tied"]),
            "params_nonzero": [r for r in cat["params"]
                               if r.get("max_abs", 0.0) > 0.0][:5],
        },
    }

    pt_path = os.path.join(WORK, "orv_export_v3.pt")
    EX.save_pytorch_checkpoint(pt_path, ckpt, dtype="fp32")
    out["pt"] = {"path": pt_path, "bytes": os.path.getsize(pt_path)}

    # ---- 1b) ORV checkpoint 目录（params/*.npy + train_state.json）→ .pt ----
    import shutil
    ck_dir = os.path.join(WORK, "orv_ckpt", "step_000042")
    shutil.rmtree(ck_dir, ignore_errors=True)
    os.makedirs(os.path.join(ck_dir, "params"), exist_ok=True)
    # 用 CLI.build 的规范键序重排一份（与训练时 save_run/save_params 完全同序）
    Pcan = CLI.build(cfg, np.random.default_rng(0))
    _copy_into(Pcan, P)
    npar = VP.save_params(os.path.join(ck_dir, "params"), Pcan)
    st_json = {
        "schema": 1, "step": 42, "kind": "ckpt",
        "data": {"tokens": 123456},
        "model": VP._jsonable(cfg),
        "moe_bias": biases, "best_val": 2.5,
    }
    with open(os.path.join(ck_dir, "train_state.json"), "w", encoding="utf-8") as f:
        json.dump(st_json, f, ensure_ascii=False, indent=1)
    pt2 = os.path.join(WORK, "orv_export_v3_from_ckpt.pt")
    t_ck = time.time()
    rep = EX.export_orv_checkpoint(ck_dir, pt2, dtype="fp32")
    out["checkpoint_export"] = {
        "ckpt_dir": ck_dir, "n_ckpt_param_files": npar,
        "wall_s": round(time.time() - t_ck, 2),
        "out": pt2, "bytes": rep["bytes"],
        "n_state_keys": rep["n_state_keys"],
        "n_param_scalars": rep["n_param_scalars"],
        "moe_bias_layers": rep["moe_bias_layers"],
    }
    # ---- 2) inference_v3.py 加载 + 前向 / 生成 ----
    ids_np = np.random.default_rng(77).integers(0, 256, (1, seq)).astype(np.int32)
    ids_t = torch.tensor(ids_np.astype(np.int64), device="cuda")
    mod.eval()
    with torch.no_grad():
        lo_mod = mod(ids_t, seg_id=None, return_qk_max=False)
        lo_mod = lo_mod[0] if isinstance(lo_mod, tuple) else lo_mod
        logits_orig = lo_mod.float().detach().cpu().numpy()
        ce_orig = float(F.cross_entropy(
            lo_mod[:, :-1].reshape(-1, lo_mod.shape[-1]).float(),
            ids_t[:, 1:].reshape(-1)).item())
    # ORV CE（include_aux=False，eval 语义；bias 用导出同一份）
    tables = VP.make_rope_tables(cfg, seq)
    moe_state = {"bias": {int(k): np.asarray(v, np.float32) for k, v in biases.items()},
                 "scores": {}, "usage": {}}
    loss_o, _ = VP.forward_loss(
        P, cfg, kinds, tables, tables["local"][1], ids_np, ids_np, None,
        top_k=2, shared=True, use_seg=False, moe_state=moe_state,
        include_aux=False)
    ce_orv = float(loss_o.to_numpy().reshape(-1)[0])

    inf = INF.TGAIv3Inference(ckpt=pt_path, device="cuda", dtype="fp32",
                              tokenizer=TOKENIZER)
    sd_inf = inf.model.state_dict()
    miss_inf = [k for k in sd_orig if k not in sd_inf]
    extra_inf = [k for k in sd_inf if k not in sd_orig]
    # 导出模型（TGAIv3Inference）前向
    inf.model.eval()
    with torch.no_grad():
        lo_exp = inf.model(ids_t, seg_id=None, return_qk_max=False)
        lo_exp = lo_exp[0] if isinstance(lo_exp, tuple) else lo_exp
        logits_exp = lo_exp.float().detach().cpu().numpy()
        ce_exp = float(F.cross_entropy(
            lo_exp[:, :-1].reshape(-1, lo_exp.shape[-1]).float(),
            ids_t[:, 1:].reshape(-1)).item())
    out["forward"] = {
        "infer_missing": miss_inf[:8], "infer_extra": extra_inf[:8],
        "logits_orig_vs_export_max_abs": float(np.abs(logits_orig - logits_exp).max()),
        "logits_orig_vs_export_rel": float(np.abs(logits_orig - logits_exp).max() /
                                           max(float(np.abs(logits_orig).max()), 1e-12)),
        "ce_orig": ce_orig, "ce_export": ce_exp,
        "ce_orv": ce_orv,
        "ce_export_vs_orig_rel": abs(ce_exp - ce_orig) / max(abs(ce_orig), 1e-12),
        "ce_export_vs_orv_rel": abs(ce_exp - ce_orv) / max(abs(ce_orig), 1e-12),
    }

    # ORV checkpoint 目录导出的 .pt：加载并验证与内存导出/ORV CE 一致
    inf2 = INF.TGAIv3Inference(ckpt=pt2, device="cuda", dtype="fp32",
                               tokenizer=TOKENIZER)
    inf2.model.eval()
    with torch.no_grad():
        lo2 = inf2.model(ids_t, seg_id=None, return_qk_max=False)
        lo2 = lo2[0] if isinstance(lo2, tuple) else lo2
        ce2 = float(F.cross_entropy(
            lo2[:, :-1].reshape(-1, lo2.shape[-1]).float(),
            ids_t[:, 1:].reshape(-1)).item())
    out["checkpoint_export"].update({
        "ce": ce2,
        "ce_vs_orv_rel": abs(ce2 - ce_orv) / max(abs(ce_orv), 1e-12),
        "logits_max_abs_vs_mem_export": float(
            np.abs(lo2.float().detach().cpu().numpy() - logits_exp).max()),
    })

    # 生成（class API + CLI 子进程）
    try:
        toks, txt = inf.generate_ids("你好", max_new_tokens=6, temperature=0.8,
                                     top_k=40, top_p=0.9, seed=123)
        out["generate"] = {"ok": True, "tokens": [int(x) for x in toks],
                           "text": txt}
    except Exception as e:
        out["generate"] = {"ok": False, "error": repr(e)[:500]}
    try:
        r = subprocess.run(
            [r"C:\Python311\python.exe", r"D:\TGAI-V3-1.5B\03_src\inference_v3.py",
             "--ckpt", pt_path, "--tokenizer", TOKENIZER, "--device", "cuda",
             "--dtype", "fp32", "--template", "direct", "--prompt", "你好",
             "--max-new-tokens", "6", "--seed", "123"],
            capture_output=True, timeout=180,
            env={**os.environ, "PYTHONUTF8": "1"})
        so = ((r.stdout or b"") + (r.stderr or b"")).decode("utf-8", "replace")
        out["cli"] = {"rc": r.returncode, "tail": so.strip().splitlines()[-8:]}
    except Exception as e:
        out["cli"] = {"error": repr(e)[:500]}

    # ---- 3) GO 转换器审计（V3-WARN） ----
    tg_path = os.path.join(WORK, "orv_export_v3.TG")
    try:
        r = subprocess.run(
            [r"C:\Python311\python.exe", GO_CONVERT, "--checkpoint", pt_path,
             "--output", tg_path, "--tokenizer", TOKENIZER_JSON,
             "--dtype", "fp16", "--arch", "tgai_moe"],
            capture_output=True, timeout=180,
            env={**os.environ, "PYTHONUTF8": "1"})
        so = ((r.stdout or b"") + (r.stderr or b"")).decode("utf-8", "replace")
        warns = [l.strip() for l in so.splitlines() if "V3-WARN" in l]
        notes = [l.strip() for l in so.splitlines()
                 if any(t in l for t in ("配置:", "V3 结构", "名字映射",
                                         "权重数", "vocab_size 一致"))]
        out["go_convert"] = {
            "rc": r.returncode,
            "warns": warns,
            "notes": notes,
            "tg_exists": os.path.exists(tg_path),
            "tg_bytes": (os.path.getsize(tg_path) if os.path.exists(tg_path) else 0),
            "tail": so.strip().splitlines()[-6:],
        }
    except Exception as e:
        out["go_convert"] = {"error": repr(e)[:500]}

    print("EXPORTV3:" + json.dumps(out, ensure_ascii=True))


if __name__ == "__main__":
    main()
