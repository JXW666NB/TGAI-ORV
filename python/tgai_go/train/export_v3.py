# -*- coding: utf-8 -*-
"""ORV V3 checkpoint → PyTorch 生产推理 checkpoint（`.pt`）导出。

用途
----
TGAI V3 生产推理服务 `03_src/inference_v3.py` 读取：

    {"config": <TGAIV3Config 字段>, "model": <TGAIV3Model.state_dict()>,
     "step": int, "tokens": int, "best_val": float|None}

但 ORV `v3_pretrain` 的 checkpoint 落盘是 `params/*.npy` + `train_state.json`
（没有 PyTorch state_dict）。本模块把 ORV 参数/配置/`moe_bias`/RoPE 表转换成该
`.pt` 结构，**无 torch 依赖的部分是纯 numpy**（`v3_to_pytorch_state` /
`pytorch_cfg_from_orv`），仅 `save_pytorch_checkpoint` / `export_orv_checkpoint`
按需 `import torch`。

覆盖的 V3 特性（与 `v3_pretrain` / `v3_train_cli` 同口径）
--------------------------------------------------------
* 3:1 CSA + global 混合层（`csa=4`）：CSA 的 q/kv/k/v/o、反向因果 conv、latent_norm、
  gate、qk_norm；global 层的 q/k/v/o、qk_norm；
* 多套 RoPE 表：PyTorch `CSAttention` 的 `l_rope` 与 `g_rope` **都**用
  `rope_cfg(False)`（local θ/partial；见 model_v3.py:624-630），global 层 `rope`
  用 `rope_cfg(True)`（global θ/partial）；hetero_rope 关闭时全部用 ORV
  `_rope_pair_for` 的有效 (θ, partial)；
* MoE：router / E×experts w1,w2,w3 / shared_experts.0 / post_norm / `ffn.expert_bias`
  （从 `train_state["moe_bias"]` 取，缺省 0；推理路由依赖它）；
* Block AttnRes（`attn_res_proj.i` / `mlp_res_proj.i`）、tie embeddings、
  MQA/GQA（`n_kv_heads`）。

限制（诚实记录）
----------------
* **TGAI GO 引擎**（`D:\\tgai\\TGAI-GO-wt` 的 `tools/tgai_convert.py`）目前明确
  未实现 `hetero_rope / CSA(csa_compress>1) / sliding_window / n_shared_experts`，
  转换时会打印 `[V3-WARN] 引擎当前【未实现】... 数值会不符`；因此生产 V3 1.5B
  目前只能走 `inference_v3.py`（PyTorch），不能走 GO 引擎；本模块导出的是
  `inference_v3.py`/`tgai_convert.py` 共同接受的 `.pt` 格式（`tgai_convert.py`
  的文件头/权重名映射可继续转 `.TG`，但 GO 侧 V3 算子缺失属 GO 引擎范围）。
* 未在 1.5B 全量权重上落盘（6GB 级 `.pt`）验证；配置映射与小模型全特性
  ORV→`.pt`→`inference_v3` 已实测（见 `lab/rent/parity_remote/export_v3_parity.py`）。
* GO 转换器对 V3 MoE 目前还会把 `blocks.N.ffn.experts.*` 误判为 dense FFN
  （`_has_moe` 只查 `blocks.0.moe.`；实测转换日志 `experts=0×top0`），因此
  `.TG` 仅“结构上写得出来”，对 V3 生产配置不能作为数值上线路径。
* 导出为 fp32；需要 fp16 时由 `inference_v3.py --dtype fp16` 在加载后转换。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# 配置映射：ORV cfg → PyTorch TGAIV3Config 字段
# ─────────────────────────────────────────────────────────────────────────────

def _cfg_int(cfg, key, default=0):
    v = cfg.get(key)
    return int(default if v is None else v)


def _cfg_float(cfg, key, default=0.0):
    v = cfg.get(key)
    return float(default if v is None else v)


def _effective_rope_theta(cfg):
    """对齐 `v3_pretrain._rope_pair_for` 的默认 θ 规则（非 hetero 时）。"""
    v = cfg.get("rope_theta")
    if v is not None:
        return float(v)
    return 500000.0 if _cfg_int(cfg, "csa", 0) > 0 else 10000.0


def pytorch_cfg_from_orv(cfg):
    """ORV 配置 dict → PyTorch `TGAIV3Config` 可用字段 dict。

    仅做字段映射，不 import torch / model_v3；结果可直接
    `M.TGAIV3Config(**exported["config"])`。
    """
    csa = _cfg_int(cfg, "csa", 0)
    # ORV layer_kinds：csa<=0 全部 global；csa=1 / >层数也全部 global；
    # PyT is_global：`(i % attn_global_every) == attn_global_every - 1`，
    # 因此 0/1 映射为 every=1（全部 global）。
    every = csa if csa > 1 else 1
    n_heads = _cfg_int(cfg, "n_q", 1)
    # ORV 有效 KV 头数：`cfg.get("n_kv_attn", cfg.get("n_kv", 0))`（见
    # v3_train_cli.build / v3_pretrain.forward_loss）；0 在 PyT 表示 = n_heads。
    n_kv_attn = cfg.get("n_kv_attn")
    if n_kv_attn is None:
        n_kv_attn = cfg.get("n_kv", 0)
    n_kv_heads = int(n_kv_attn or 0)
    hetero = bool(cfg.get("hetero_rope"))
    theta = _effective_rope_theta(cfg)
    if hetero:
        theta_l = _cfg_float(cfg, "rope_theta_local", theta)
        theta_g = _cfg_float(cfg, "rope_theta_global", theta)
        pr_l = _cfg_float(cfg, "partial_rotary_local", 1.0)
        pr_g = _cfg_float(cfg, "partial_rotary_global", 1.0)
    else:
        theta_l = theta_g = theta
        pr = _cfg_float(cfg, "rope_partial", 1.0)
        pr_l = pr_g = pr
    max_seq = cfg.get("max_seq")
    if max_seq is None:
        max_seq = 65536
    return {
        "vocab_size": _cfg_int(cfg, "vocab"),
        "d_model": _cfg_int(cfg, "d"),
        "n_layers": _cfg_int(cfg, "layers"),
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "d_ff": _cfg_int(cfg, "d_ff"),
        "max_seq_len": int(max_seq),
        "dropout": 0.0,
        "pad_token_id": _cfg_int(cfg, "pad_id", 256),
        "tie_embeddings": bool(cfg.get("tie")),
        "norm_eps": _cfg_float(cfg, "norm_eps", 1e-6),
        "attn_global_every": every,
        "csa_compress": _cfg_int(cfg, "csa_compress", 4),
        "csa_latent": _cfg_int(cfg, "csa_latent", 0),
        "csa_conv_kernel": _cfg_int(cfg, "csa_conv_kernel", 3),
        "csa_local_window": _cfg_int(cfg, "csa_local_window", 0),
        "attn_qk_norm": bool(cfg.get("qk_norm")),
        "csa_seg_isolate": True,
        "csa_causal_conv": True,
        "qk_telemetry_every": _cfg_int(cfg, "qk_telemetry_every", 1),
        "ce_chunk": _cfg_int(cfg, "ce_chunk", 0),
        "qk_clip_tau": _cfg_float(cfg, "qk_clip_tau", 0.0),
        "qk_clip_alpha": _cfg_float(cfg, "qk_clip_alpha", 0.5),
        "n_experts": _cfg_int(cfg, "E"),
        "n_activated": _cfg_int(cfg, "top_k"),
        # ORV P 始终包含 shared_experts（S1/S2/S3）
        "n_shared_experts": 1,
        "moe_bias_lr": _cfg_float(cfg, "moe_bias_lr", 1e-3),
        "moe_router_z_loss": _cfg_float(cfg, "moe_router_z_loss", 0.0),
        "moe_aux_alpha": _cfg_float(cfg, "moe_aux_alpha", 0.0),
        "moe_balance": str(cfg.get("moe_balance") or "sign"),
        "moe_impl": str(cfg.get("moe_impl") or "mask"),
        "dense_ffn": False,
        "moe_use_situ": bool(cfg.get("moe_use_situ", True)),
        "moe_post_norm": bool(cfg.get("moe_post_norm")),
        "attn_res_block": _cfg_int(cfg, "attn_res_block", 4),
        "attn_res_enabled": bool(cfg.get("attn_res")),
        "dense_attn_res_free": True,
        "layer_share_group": _cfg_int(cfg, "layer_share_group", 0),
        "rope_theta": theta,
        "rope_scaling": _cfg_float(cfg, "rope_scaling", 1.0),
        "self_extend": bool(cfg.get("self_extend", False)),
        "hard_max_seq": _cfg_int(cfg, "hard_max_seq", 0),
        "hetero_rope": hetero,
        "rope_theta_global": theta_g,
        "rope_theta_local": theta_l,
        "partial_rotary_global": pr_g,
        "partial_rotary_local": pr_l,
        "sliding_window": _cfg_int(cfg, "sliding_window", 0),
    }


# ─────────────────────────────────────────────────────────────────────────────
# RoPE 表：与 ORV `v3_ops.rope_cos_sin` / PyTorch `RotaryPositionEmbedding` 同式
# ─────────────────────────────────────────────────────────────────────────────

def _rope_rot_dim(d_k, partial):
    """对齐 ORV `v3_ops.rope_rot_dim`：round(d_k*partial) 取偶，裁剪 [2, d_k]。"""
    d_k = int(d_k)
    rd = int(round(d_k * float(partial)))
    if rd % 2:
        rd -= 1
    return max(2, min(rd, d_k))


def rope_tables(max_seq, rot_dim, theta, scaling=1.0):
    """与 `v3_ops.rope_cos_sin` 完全相同的 `(max_seq, rot_dim)` fp32 表。"""
    rd = int(rot_dim)
    j = np.arange(0, rd, 2, dtype=np.float32) / float(rd)
    freqs = 1.0 / (float(theta) ** j)
    pos = np.arange(int(max_seq), dtype=np.float32) / float(scaling)
    emb = np.outer(pos, freqs).repeat(2, axis=1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def _to_np(v):
    if hasattr(v, "to_numpy"):
        return np.asarray(v.to_numpy(), np.float32)
    return np.asarray(v, np.float32)


def _put(sd, name, arr, expect_shape=None):
    a = np.ascontiguousarray(np.asarray(_to_np(arr), np.float32))
    if expect_shape is not None and tuple(a.shape) != tuple(expect_shape):
        raise ValueError("导出张量 %s 形状不符：got %s, want %s"
                         % (name, a.shape, tuple(expect_shape)))
    sd[name] = a


def _rope_pairs(cfg, pyt_cfg, d_k):
    """返回 ((local_theta, local_partial), (global_theta, global_partial))。"""
    hetero = bool(pyt_cfg.get("hetero_rope"))
    if hetero:
        return (
            (float(pyt_cfg["rope_theta_local"]), float(pyt_cfg["partial_rotary_local"])),
            (float(pyt_cfg["rope_theta_global"]), float(pyt_cfg["partial_rotary_global"])),
        )
    th = float(pyt_cfg["rope_theta"])
    pr = float(pyt_cfg.get("partial_rotary_local", 1.0))
    return (th, pr), (th, pr)


def v3_to_pytorch_state(P, cfg, kinds, train_state=None, pyt_cfg=None):
    """把 ORV V3 参数 dict `P` 映射成 PyTorch `TGAIV3Model.state_dict()` 的 numpy dict。

    包含全部 persistent buffer：每层 `rope` / `l_rope` / `g_rope`、`ffn.expert_bias`，
    以及 tie 时的 `lm_head.weight`（与 `embed.weight` 相等）。
    `train_state` 可选（提供 `moe_bias` 与 `best_val` 等）。
    """
    if pyt_cfg is None:
        pyt_cfg = pytorch_cfg_from_orv(cfg)
    sd = {}
    max_seq = int(pyt_cfg["max_seq_len"])
    d = int(pyt_cfg["d_model"])
    n_heads = int(pyt_cfg["n_heads"])
    d_k = d // n_heads
    E = int(pyt_cfg["n_experts"])
    tie = bool(pyt_cfg["tie_embeddings"])
    hom_cfg = bool(pyt_cfg["attn_res_enabled"])
    qk_norm = bool(pyt_cfg["attn_qk_norm"])
    moe_post_norm = bool(pyt_cfg["moe_post_norm"])
    csa_latent = int(pyt_cfg["csa_latent"])
    csa_k = int(pyt_cfg["csa_conv_kernel"])
    n_layers = int(pyt_cfg["n_layers"])
    if len(kinds) != n_layers:
        raise ValueError("kinds 长度 %d ≠ n_layers %d" % (len(kinds), n_layers))
    (th_l, pr_l), (th_g, pr_g) = _rope_pairs(cfg, pyt_cfg, d_k)
    rd_l = _rope_rot_dim(d_k, pr_l)
    rd_g = _rope_rot_dim(d_k, pr_g)
    cos_l, sin_l = rope_tables(max_seq, rd_l, th_l,
                               float(pyt_cfg.get("rope_scaling", 1.0)))
    cos_g, sin_g = rope_tables(max_seq, rd_g, th_g,
                               float(pyt_cfg.get("rope_scaling", 1.0)))
    # PyT CSA 的 l_rope 与 g_rope 都用 rope_cfg(False)（local 表）；
    # 只有 GlobalAttention 用 rope_cfg(is_global=True)（global 表）。

    _put(sd, "embed.weight", P["emb"], (int(pyt_cfg["vocab_size"]), d))
    _put(sd, "final_norm.weight", P["ln_f"], (d,))
    _put(sd, "lm_head.weight", P["emb"] if tie else P["head"],
         (int(pyt_cfg["vocab_size"]), d))

    mb = (train_state or {}).get("moe_bias") or {}

    def _bias_for(i):
        v = mb.get(str(i), mb.get(i))
        if v is None:
            return np.zeros(E, np.float32)
        a = np.asarray(v, np.float32).reshape(-1)
        if a.size != E:
            raise ValueError("moe_bias[%s] 长度 %d ≠ E=%d" % (i, a.size, E))
        return a

    for i, kind in enumerate(kinds):
        L = P["layers"][i]
        p = "blocks.%d." % i
        _put(sd, p + "ln1.weight", L["ln1"], (d,))
        _put(sd, p + "ln2.weight", L["ln2"], (d,))
        _put(sd, p + "ffn.router.weight", L["router"], (E, d))
        for e in range(E):
            _put(sd, "%sffn.experts.%d.w1.weight" % (p, e), L["W1"][e])
            _put(sd, "%sffn.experts.%d.w2.weight" % (p, e), L["W2"][e])
            _put(sd, "%sffn.experts.%d.w3.weight" % (p, e), L["W3"][e])
        _put(sd, p + "ffn.shared_experts.0.w1.weight", L["S1"])
        _put(sd, p + "ffn.shared_experts.0.w2.weight", L["S2"])
        _put(sd, p + "ffn.shared_experts.0.w3.weight", L["S3"])
        _put(sd, p + "ffn.expert_bias", _bias_for(i), (E,))
        if moe_post_norm:
            _put(sd, p + "ffn.post_norm.weight", L["post_norm"], (d,))
        if hom_cfg:
            _put(sd, "attn_res_proj.%d.proj.weight" % i,
                 np.asarray(_to_np(L["res_w_attn"]), np.float32).reshape(1, d),
                 (1, d))
            _put(sd, "attn_res_proj.%d.norm.weight" % i, L["res_gn_attn"], (d,))
            _put(sd, "mlp_res_proj.%d.proj.weight" % i,
                 np.asarray(_to_np(L["res_w_mlp"]), np.float32).reshape(1, d),
                 (1, d))
            _put(sd, "mlp_res_proj.%d.norm.weight" % i, L["res_gn_mlp"], (d,))
        if kind == "csa":
            c = L["csa"]
            _put(sd, p + "attn.q_proj.weight", c["wq"])
            _put(sd, p + "attn.kv_down.weight", c["wkv"])
            _put(sd, p + "attn.k_down.weight", c["wk"])
            _put(sd, p + "attn.v_down.weight", c["wv"])
            _put(sd, p + "attn.o_proj.weight", c["wo"])
            # ORV conv 形状 (latent,k)，方向与 PyT (latent,1,k) 相反：
            #   PyT --flip(axis=-1)--> ORV；此处逆变换。
            conv = np.asarray(_to_np(c["conv"]), np.float32)
            if conv.ndim != 2 or conv.shape[0] != csa_latent or conv.shape[1] != csa_k:
                raise ValueError("CSA conv 形状 %s 与 cfg(latent=%d,k=%d) 不符"
                                 % (conv.shape, csa_latent, csa_k))
            _put(sd, p + "attn.conv.weight",
                 np.flip(conv, axis=1).reshape(csa_latent, 1, csa_k),
                 (csa_latent, 1, csa_k))
            _put(sd, p + "attn.latent_norm.weight", c["ln"], (csa_latent,))
            _put(sd, p + "attn.gate", c["gate"], (1,))
            _put(sd, p + "attn.l_rope.cos", cos_l[None, None], (1, 1, max_seq, rd_l))
            _put(sd, p + "attn.l_rope.sin", sin_l[None, None], (1, 1, max_seq, rd_l))
            _put(sd, p + "attn.g_rope.cos", cos_l[None, None], (1, 1, max_seq, rd_l))
            _put(sd, p + "attn.g_rope.sin", sin_l[None, None], (1, 1, max_seq, rd_l))
            if qk_norm:
                if c.get("qn") is None or c.get("kn") is None:
                    raise ValueError("cfg.attn_qk_norm=True 但 CSA 层缺 qn/kn")
                _put(sd, p + "attn.q_norm.weight", c["qn"], (d_k,))
                _put(sd, p + "attn.k_norm.weight", c["kn"], (d_k,))
        else:
            n_kv = int(pyt_cfg["n_kv_heads"]) or n_heads
            _put(sd, p + "attn.q_proj.weight", L["wq"], (n_heads * d_k, d))
            _put(sd, p + "attn.k_proj.weight", L["wk"], (n_kv * d_k, d))
            _put(sd, p + "attn.v_proj.weight", L["wv"], (n_kv * d_k, d))
            _put(sd, p + "attn.o_proj.weight", L["wo"], (d, n_heads * d_k))
            # global 层使用 global RoPE 表
            _put(sd, p + "attn.rope.cos", cos_g[None, None], (1, 1, max_seq, rd_g))
            _put(sd, p + "attn.rope.sin", sin_g[None, None], (1, 1, max_seq, rd_g))
            if qk_norm:
                _put(sd, p + "attn.q_norm.weight", L["qn"], (d_k,))
                _put(sd, p + "attn.k_norm.weight", L["kn"], (d_k,))
    return sd


def export_checkpoint_dict(P, cfg, kinds, *, step=0, tokens=0, best_val=None,
                           train_state=None, pyt_cfg=None):
    """返回可直接 `torch.save` 的 checkpoint dict（model 值为 numpy）。"""
    if pyt_cfg is None:
        pyt_cfg = pytorch_cfg_from_orv(cfg)
    sd = v3_to_pytorch_state(P, cfg, kinds, train_state=train_state,
                             pyt_cfg=pyt_cfg)
    out = {
        "config": dict(pyt_cfg),
        "model": sd,
        "step": int(step),
        "tokens": int(tokens),
        "best_val": (None if best_val is None else float(best_val)),
        "format": "tgai-orv-v3-pytorch-export",
    }
    return out


def save_pytorch_checkpoint(path, ckpt_dict, *, dtype="fp32"):
    """把 `export_checkpoint_dict` 产物写成 `inference_v3.py` 可加载的 `.pt`。

    需要 torch；无 torch 时抛 ImportError（纯 numpy 映射不受影响）。
    """
    import torch  # lazy

    dt = {"fp32": torch.float32, "fp16": torch.float16}[str(dtype).lower()]
    model = {}
    tie = bool(ckpt_dict["config"].get("tie_embeddings"))
    shared = None
    for k, v in ckpt_dict["model"].items():
        if tie and k == "embed.weight":
            shared = torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32))
            model[k] = shared if dt == torch.float32 else shared.to(dt)
        elif tie and k == "lm_head.weight" and shared is not None:
            # 共享存储，避免 1.5B 词表重复落盘 ~393MB
            model[k] = model["embed.weight"]
        elif tie and k == "lm_head.weight":
            model[k] = torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)).to(dt)
        else:
            model[k] = torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)).to(dt)
    payload = {
        "config": dict(ckpt_dict["config"]),
        "model": model,
        "step": int(ckpt_dict.get("step", 0)),
        "tokens": int(ckpt_dict.get("tokens", 0)),
        "best_val": ckpt_dict.get("best_val"),
        "format": ckpt_dict.get("format", "tgai-orv-v3-pytorch-export"),
    }
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    torch.save(payload, path)
    return path


def load_orv_checkpoint(ckpt_dir):
    """读取 ORV `v3_pretrain` checkpoint 目录，返回 `(P, cfg, kinds, train_state)`。"""
    from . import v3_pretrain as VP
    from . import v3_train_cli as CLI

    ckpt_dir = os.path.abspath(ckpt_dir)
    st_path = os.path.join(ckpt_dir, "train_state.json")
    if not os.path.isfile(st_path):
        raise SystemExit("找不到 %s（需要 v3_pretrain 的步级 checkpoint 目录）" % st_path)
    with open(st_path, "r", encoding="utf-8") as f:
        st = json.load(f)
    cfg = st.get("model")
    if not cfg:
        raise SystemExit("%s 里没有 model 配置（不是 v3_pretrain checkpoint？）" % st_path)
    kinds = CLI.layer_kinds(cfg)
    P = CLI.build(cfg, np.random.default_rng(0))
    pdir = os.path.join(ckpt_dir, "params")
    if not os.path.isdir(pdir):
        raise SystemExit("找不到参数目录 %s" % pdir)
    VP.load_params(pdir, P)
    return P, cfg, kinds, st


def export_orv_checkpoint(ckpt_dir, out_path, *, dtype="fp32", train_state=None):
    """ORV checkpoint 目录 → PyTorch `.pt`。返回导出 summary dict。"""
    P, cfg, kinds, st = load_orv_checkpoint(ckpt_dir)
    if train_state is None:
        train_state = st
    data = st.get("data") or {}
    tokens = int(data.get("tokens", st.get("tokens", 0)) or 0)
    ckpt = export_checkpoint_dict(
        P, cfg, kinds,
        step=int(st.get("step", 0) or 0),
        tokens=tokens,
        best_val=st.get("best_val"),
        train_state=train_state)
    save_pytorch_checkpoint(out_path, ckpt, dtype=dtype)
    model = ckpt["model"]
    n_params = int(sum(int(a.size) for k, a in model.items()
                       if not k.endswith(".cos") and not k.endswith(".sin")
                       and not k.endswith("expert_bias")))
    return {
        "ckpt_dir": os.path.abspath(ckpt_dir),
        "out": os.path.abspath(out_path),
        "config": ckpt["config"],
        "n_state_keys": len(model),
        "n_param_scalars": n_params,
        "moe_bias_layers": len((train_state or {}).get("moe_bias") or {}),
        "bytes": os.path.getsize(out_path),
        "step": ckpt["step"],
        "tokens": ckpt["tokens"],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="ORV v3_pretrain checkpoint → PyTorch inference_v3 .pt")
    ap.add_argument("--ckpt", required=True,
                    help="ORV checkpoint 目录（含 train_state.json 与 params/，"
                         "如 out/step_000004）")
    ap.add_argument("--out", required=True, help="输出 .pt 路径")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16"])
    args = ap.parse_args(argv)
    rep = export_orv_checkpoint(args.ckpt, args.out, dtype=args.dtype)
    print("[export_v3] wrote %s (%.1f MiB, %d keys, %d param scalars, step=%d)"
          % (rep["out"], rep["bytes"] / 1048576.0, rep["n_state_keys"],
             rep["n_param_scalars"], rep["step"]))
    print("[export_v3] config: " + json.dumps(
        {k: rep["config"][k] for k in (
            "vocab_size", "d_model", "n_layers", "n_heads", "n_kv_heads",
            "d_ff", "max_seq_len", "attn_global_every", "csa_compress",
            "csa_latent", "csa_local_window", "sliding_window",
            "hetero_rope", "rope_theta_local", "rope_theta_global",
            "partial_rotary_local", "partial_rotary_global",
            "tie_embeddings", "attn_res_enabled", "attn_res_block",
            "moe_post_norm", "attn_qk_norm", "n_experts", "n_activated",
            "n_shared_experts", "moe_balance", "qk_clip_tau")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
