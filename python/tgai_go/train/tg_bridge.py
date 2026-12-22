# -*- coding: utf-8 -*-
"""M1: TG4 → safetensors / HuggingFace directory export bridge (first slice).

Scope (honest):
* `tg_export_safetensors`: generic TG4 name-preserving safetensors export (no
  architecture/name mapping; works for any TG4 tensor set).
* `tg_export_hf_dir`: dense Qwen2 / Qwen3 / LLaMA-style models only. Uses
  `checkpoints.load_tg` (which de-permutes TG4 RoPE interleaving and normalizes
  linear layouts), maps our training names back to HF names, writes
  `model.safetensors` + `config.json`; then `AutoModelForCausalLM.from_pretrained`
  should load it. MoE / other architectures raise explicitly (not silently
  produce a broken model). GGUF writing is NOT implemented here.
"""
import json
import os
import struct

import numpy as np

from .. import tg4
from . import checkpoints as C

__all__ = ["tg_export_safetensors", "tg_export_hf_dir", "orv_to_hf_name"]

_ST_DTYPES = {
    np.dtype("float32"): "F32",
    np.dtype("float16"): "F16",
    np.dtype("int64"): "I64",
    np.dtype("int32"): "I32",
    np.dtype("int16"): "I16",
    np.dtype("int8"): "I8",
    np.dtype("uint8"): "U8",
    np.dtype("bool"): "BOOL",
}


def _write_safetensors(path, tensors, metadata=None):
    """Minimal pure-numpy safetensors writer (no safetensors dependency)."""
    header, chunks, pos = {}, [], 0
    for name in tensors:
        arr = np.ascontiguousarray(tensors[name])
        dt = _ST_DTYPES.get(arr.dtype)
        if dt is None:
            raise TypeError("safetensors 导出不支持的 dtype %r（tensor %r）" % (arr.dtype, name))
        raw = arr.tobytes(order="C")
        header[name] = {"dtype": dt, "shape": [int(s) for s in arr.shape],
                        "data_offsets": [pos, pos + len(raw)]}
        chunks.append(raw)
        pos += len(raw)
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    hb = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for raw in chunks:
            f.write(raw)
    return path


_OURS_TO_HF = [
    (r"^token_embedding\.weight$", "model.embed_tokens.weight"),
    (r"^lm_head\.weight$", "lm_head.weight"),
    (r"^final_norm\.weight$", "model.norm.weight"),
    (r"^blocks\.(\d+)\.ln1\.weight$", r"model.layers.\1.input_layernorm.weight"),
    (r"^blocks\.(\d+)\.ln2\.weight$", r"model.layers.\1.post_attention_layernorm.weight"),
    (r"^blocks\.(\d+)\.attn\.q_proj\.(weight|bias)$", r"model.layers.\1.self_attn.q_proj.\2"),
    (r"^blocks\.(\d+)\.attn\.k_proj\.(weight|bias)$", r"model.layers.\1.self_attn.k_proj.\2"),
    (r"^blocks\.(\d+)\.attn\.v_proj\.(weight|bias)$", r"model.layers.\1.self_attn.v_proj.\2"),
    (r"^blocks\.(\d+)\.attn\.out_proj\.(weight|bias)$", r"model.layers.\1.self_attn.o_proj.\2"),
    (r"^blocks\.(\d+)\.attn\.q_norm\.weight$", r"model.layers.\1.self_attn.q_norm.weight"),
    (r"^blocks\.(\d+)\.attn\.k_norm\.weight$", r"model.layers.\1.self_attn.k_norm.weight"),
    (r"^blocks\.(\d+)\.ffn\.w1\.weight$", r"model.layers.\1.mlp.gate_proj.weight"),
    (r"^blocks\.(\d+)\.ffn\.w2\.weight$", r"model.layers.\1.mlp.up_proj.weight"),
    (r"^blocks\.(\d+)\.ffn\.w3\.weight$", r"model.layers.\1.mlp.down_proj.weight"),
]


def orv_to_hf_name(name):
    """Our training name → HuggingFace tensor name (None if unsupported)."""
    import re
    for pat, rep in _OURS_TO_HF:
        if re.match(pat, name):
            return re.sub(pat, rep, name)
    return None


def tg_export_safetensors(tg_path, out_path, *, map_names=False, metadata=None):
    """Export all tensors of a TG4 file to a `.safetensors` file (names preserved)."""
    r = tg4.TG4(tg_path)
    try:
        names = r.names()
        tensors = {}
        for n in names:
            out = orv_to_hf_name(n) if map_names else n
            if out is None:
                raise NotImplementedError("TG4 tensor %r 没有 HF 名称映射；"
                                          "用 map_names=False 保留原名导出" % (n,))
            if out in tensors:
                raise ValueError("映射后 tensor 名重复: %r" % (out,))
            tensors[out] = np.ascontiguousarray(r.get(n))
    finally:
        r.close()
    meta = dict(metadata or {})
    meta.setdefault("format", "tg4")
    return _write_safetensors(out_path, tensors, metadata=meta)


_HF_ARCH = {
    "llama": ("llama", "LlamaForCausalLM"),
    "qwen2": ("qwen2", "Qwen2ForCausalLM"),
    "qwen3": ("qwen3", "Qwen3ForCausalLM"),
}

_TG4_DENSE_ALLOWED = (
    r"^(token_embedding|lm_head|final_norm)\.weight$",
    r"^blocks\.\d+\.(ln1|ln2)\.weight$",
    r"^blocks\.\d+\.attn\.(q_proj|k_proj|v_proj|out_proj)\.(weight|bias)$",
    r"^blocks\.\d+\.attn\.(q_norm|k_norm)\.weight$",
    r"^blocks\.\d+\.attn\.rope\.(cos|sin)$",
    r"^blocks\.\d+\.ffn\.(w1|w2|w3)\.weight$",
)


def tg_export_hf_dir(tg_path, out_dir, *, max_layers=None, eps=None, rope_scaling=None):
    """Export a dense Qwen2/Qwen3/LLaMA-style TG4 to a HF model directory.

    Supported: dense attention + MLP, optional QK norm (qwen3), optional qkv bias.
    Unsupported names/architectures (e.g. MoE) raise NotImplementedError before
    writing config that would misrepresent the model.

    TG4 头/ARC 目前不保存 eps 与 rope_scaling（load_tg 的 eps 默认 1e-6）；
    非 1e-6 的模型（如 Llama 的 1e-5）或带 rope_scaling 的模型必须显式传
    ``eps=`` / ``rope_scaling=``，否则导出配置会失真。
    """
    r = tg4.TG4(tg_path)
    try:
        h = r.header
        max_seq = int(h.get("max_seq") or 0)
        tg_names = r.names()
        arc = r.json_section(tg4.SEC_ARC) or {}
    finally:
        r.close()
    import re
    extra = [n for n in tg_names if not any(re.match(p, n) for p in _TG4_DENSE_ALLOWED)]
    if extra:
        raise NotImplementedError("TG4 含 dense HF 映射之外的 tensor（前 5 个：%s）；"
                                  "拒绝导出缺权重的 HF 模型" % (extra[:5],))
    ck = C.load_tg(tg_path, max_layers=max_layers)
    weights, cfg = dict(ck.weights), dict(ck.config)
    arch = str(cfg.get("arch", "qwen2")).lower()
    if arch not in _HF_ARCH:
        raise NotImplementedError("HF 导出目前只支持 dense qwen2/qwen3/llama；收到 arch=%r。"
                                  "MoE 等架构无标准 HF 映射，拒绝静默导出" % (arch,))
    model_type, arch_cls = _HF_ARCH[arch]

    hf_weights, unsupported = {}, []
    for n, arr in weights.items():
        hn = orv_to_hf_name(n)
        if hn is None:
            unsupported.append(n)
        else:
            hf_weights[hn] = np.ascontiguousarray(arr, np.float32)
    if unsupported:
        raise NotImplementedError("TG4 有 %d 个 tensor 无 HF 映射（前 5 个：%s）；"
                                  "拒绝导出不完整 HF 模型" % (len(unsupported), unsupported[:5]))
    if "model.embed_tokens.weight" not in hf_weights:
        raise C.CheckpointError("HF 导出缺 token_embedding.weight")
    tie = bool(cfg.get("tie_embeddings", "lm_head.weight" not in weights))
    if tie and "lm_head.weight" in hf_weights:
        # tied model: HF config allows omitting lm_head; keep only if equal
        if not np.array_equal(hf_weights["lm_head.weight"], hf_weights["model.embed_tokens.weight"]):
            raise C.CheckpointError("tie_embeddings=True 但 lm_head 与 embedding 不一致")
        hf_weights.pop("lm_head.weight")

    qkv_bias = any(k.endswith(("q_proj.bias", "k_proj.bias", "v_proj.bias")) for k in hf_weights)
    config = {
        "architectures": [arch_cls],
        "model_type": model_type,
        "hidden_size": int(cfg["n_embd"]),
        "intermediate_size": int(cfg["n_ff"]),
        "num_hidden_layers": int(cfg["n_layer"]),
        "num_attention_heads": int(cfg["n_head"]),
        "num_key_value_heads": int(cfg.get("n_head_kv") or cfg["n_head"]),
        "head_dim": int(cfg.get("head_dim") or (cfg["n_embd"] // cfg["n_head"])),
        "hidden_act": "silu",
        "max_position_embeddings": max_seq or 4096,
        "rms_norm_eps": float(eps if eps is not None else arc.get("eps", cfg.get("eps", 1e-6))),
        "rope_theta": float(cfg.get("rope_theta", 10000.0)),
        "tie_word_embeddings": tie,
        "vocab_size": int(cfg["vocab_size"]),
        "attention_bias": bool(qkv_bias),
        "mlp_bias": False,
        "torch_dtype": "float32",
        "use_cache": True,
        "initializer_range": 0.02,
    }
    rs = rope_scaling if rope_scaling is not None else arc.get("rope_scaling", cfg.get("rope_scaling"))
    if rs:
        config["rope_scaling"] = dict(rs)
    os.makedirs(out_dir, exist_ok=True)
    st_path = os.path.join(out_dir, "model.safetensors")
    _write_safetensors(st_path, hf_weights, metadata={"format": "pt"})
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    return {"dir": out_dir, "safetensors": st_path,
            "config": os.path.join(out_dir, "config.json"),
            "n_tensors": len(hf_weights), "arch": arch}
