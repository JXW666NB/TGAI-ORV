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
import re
import struct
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


# ---------------------------------------------------------------------------
# TG4 -> GGUF v3 writer (dense Llama/Qwen2/Qwen3, F32; basic tokenizer meta)
# ---------------------------------------------------------------------------
_GGUF_ALIGN = 32
_GGUF_ARCH = {"llama": "llama", "qwen2": "qwen2", "qwen3": "qwen3"}


def _gguf_pack_str(s):
    b = str(s).encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_pack_elem(et, v):
    if et == 7:
        return struct.pack("<?", bool(v))
    if et == 4:
        return struct.pack("<I", int(v))
    if et == 5:
        return struct.pack("<i", int(v))
    if et == 6:
        return struct.pack("<f", float(v))
    if et == 8:
        return _gguf_pack_str(v)
    raise NotImplementedError("GGUF array elem type %r 不支持" % (et,))


def _gguf_kv(key, value):
    """key + typed value (GGUF v3).  Scalars: bool/int/float/str; list of same."""
    out = bytearray(_gguf_pack_str(key))
    if isinstance(value, bool):
        out += struct.pack("<I?", 7, value)
    elif isinstance(value, int):
        if 0 <= value <= 0xFFFFFFFF:
            out += struct.pack("<II", 4, value)
        elif -0x80000000 <= value <= 0x7FFFFFFF:
            out += struct.pack("<Ii", 5, value)
        else:
            out += struct.pack("<Iq", 11, value)
    elif isinstance(value, float):
        out += struct.pack("<If", 6, value)
    elif isinstance(value, str):
        out += struct.pack("<I", 8) + _gguf_pack_str(value)
    elif isinstance(value, (list, tuple)):
        if all(isinstance(x, bool) for x in value):
            et = 7
        elif all(isinstance(x, str) for x in value):
            et = 8
        elif all(isinstance(x, int) and not isinstance(x, bool) for x in value):
            et = 5
        elif all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value):
            et = 6
        else:
            raise TypeError("GGUF metadata array 元素类型不支持: %s" % (key,))
        out += struct.pack("<IIQ", 9, et, len(value))
        for x in value:
            out += _gguf_pack_elem(et, x)
    else:
        raise TypeError("GGUF metadata 值类型不支持: %s=%r" % (key, type(value)))
    return bytes(out)


def _gguf_tensor_name(hf_name):
    """HF Llama/Qwen state_dict name → llama.cpp GGUF tensor name (None if unknown)."""
    if hf_name == "model.embed_tokens.weight":
        return "token_embd.weight"
    if hf_name == "model.norm.weight":
        return "output_norm.weight"
    if hf_name == "lm_head.weight":
        return "output.weight"
    m = re.match(r"^model\.layers\.(\d+)\.(.+)$", hf_name)
    if not m:
        return None
    i, s = m.group(1), m.group(2)
    table = {
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "self_attn.q_proj.weight": "attn_q.weight", "self_attn.q_proj.bias": "attn_q.bias",
        "self_attn.k_proj.weight": "attn_k.weight", "self_attn.k_proj.bias": "attn_k.bias",
        "self_attn.v_proj.weight": "attn_v.weight", "self_attn.v_proj.bias": "attn_v.bias",
        "self_attn.o_proj.weight": "attn_output.weight",
        "self_attn.q_norm.weight": "attn_q_norm.weight",
        "self_attn.k_norm.weight": "attn_k_norm.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
    }
    t = table.get(s)
    return ("blk.%s.%s" % (i, t)) if t else None


def _quantize_q8_0(arr):
    """GGML Q8_0 blocks: 32 elems → f16 scale d=max|x|/127 + 32 int8 (34 bytes)."""
    a = np.asarray(arr, np.float32).reshape(-1)
    if a.size % 32:
        raise ValueError("Q8_0 需要元素数被 32 整除，收到 %d" % a.size)
    blocks = a.reshape(-1, 32)
    amax = np.abs(blocks).max(axis=1)
    d16 = (amax / np.float32(127.0)).astype(np.float16)
    d32 = d16.astype(np.float32)
    inv = np.where(d32 > 0, 1.0 / d32, 0.0).astype(np.float32)
    q = np.clip(np.rint(blocks * inv[:, None]), -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), np.uint8)
    out[:, :2] = d16.astype("<f2").view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return np.ascontiguousarray(out.reshape(-1)).tobytes()


def tg_export_gguf(tg_path, out_path, *, max_layers=None, eps=None, dtype="f32",
                   pad_id=None, bos_id=None, eos_id=None, unk_id=None):
    """Export dense TG4 (Llama/Qwen2/Qwen3) to a GGUF v3 file (F32 tensors).

    Scope: dense attention+MLP only (same allow-list as HF export; MoE raises).
    Tensor names follow llama.cpp (token_embd / blk.i.attn_q / ffn_gate / ...);
    weights come from checkpoints.load_tg (already RoPE-layout depermuted).
    Tokenizer metadata: tokens + merges (if present) + special ids; basic GPT-2
    BPE model tag.  dtype: "f32" (type 0), "f16" (mostly F16, type 1) or
    "q8_0" (mostly Q8_0, type 8; norms/biases F32).  Roundtrip verified with
    tools/gguf_to_tg.py reader and
    llama.cpp (llama-tokenize/llama-cli).
    """
    if dtype not in ("f32", "f16", "q8_0"):
        raise ValueError("tg_export_gguf dtype 只支持 'f32'/'f16'/'q8_0'，收到 %r" % (dtype,))
    r = tg4.TG4(tg_path)
    try:
        h = r.header
        max_seq = int(h.get("max_seq") or 0)
        tg_names = r.names()
        arc = r.json_section(tg4.SEC_ARC) or {}
        toks, merges, _spec = r.tokenizer()
        hp = {k: h.get(k) for k in ("pad_id", "bos_id", "eos_id", "unk_id")}
    finally:
        r.close()
    extra = [n for n in tg_names
             if not any(re.match(p, n) for p in _TG4_DENSE_ALLOWED)]
    if extra:
        raise NotImplementedError("TG4 含 dense GGUF 映射之外的 tensor（前 5 个：%s）；"
                                  "拒绝导出缺权重的 GGUF" % (extra[:5],))
    ck = C.load_tg(tg_path, max_layers=max_layers)
    weights, cfg = dict(ck.weights), dict(ck.config)
    arch = str(cfg.get("arch", "qwen2")).lower()
    if arch not in _GGUF_ARCH:
        raise NotImplementedError("GGUF 导出目前只支持 dense llama/qwen2/qwen3，收到 arch=%r"
                                  % (arch,))
    garch = _GGUF_ARCH[arch]
    tensors = {}
    for n, arr in weights.items():
        if ".rope." in n:
            continue
        hn = orv_to_hf_name(n)
        if hn is None:
            raise NotImplementedError("GGUF 导出：无 HF 映射的 tensor %r" % (n,))
        gn = _gguf_tensor_name(hn)
        if gn is None:
            raise NotImplementedError("GGUF 导出：无 llama.cpp 名称映射的 tensor %r" % (hn,))
        tensors[gn] = np.ascontiguousarray(arr, np.float32)
    if "token_embd.weight" not in tensors:
        raise C.CheckpointError("GGUF 导出缺 token_embedding.weight")
    tie = bool(cfg.get("tie_embeddings", "lm_head.weight" not in weights))
    if tie and "output.weight" in tensors:
        if not np.array_equal(tensors["output.weight"], tensors["token_embd.weight"]):
            raise C.CheckpointError("tie_embeddings=True 但 lm_head 与 embedding 不一致")
        tensors.pop("output.weight")
    payloads = {}
    if dtype == "f16":
        # llama.cpp's usual "mostly F16" convention: norms and biases stay F32
        # (all-F16 norm/bias triggers CUDA binbcast asserts in llama.cpp).
        tensors = {k: np.ascontiguousarray(
            v, np.float32 if ("norm" in k or k.endswith(".bias")) else np.float16)
            for k, v in tensors.items()}
        file_type = 1
        payloads = {k: (1 if v.dtype == np.float16 else 0, v.tobytes(order="C"))
                    for k, v in tensors.items()}
    elif dtype == "q8_0":
        # llama.cpp's usual "mostly Q8_0": norms/biases F32; eligible 2D weights Q8_0.
        file_type = 7
        for k, v in tensors.items():
            if (("norm" in k) or k.endswith(".bias") or v.ndim != 2 or (v.size % 32)):
                payloads[k] = (0, np.ascontiguousarray(v, np.float32).tobytes(order="C"))
            else:
                payloads[k] = (8, _quantize_q8_0(v))
    else:
        file_type = 0
        payloads = {k: (0, np.ascontiguousarray(v, np.float32).tobytes(order="C"))
                    for k, v in tensors.items()}
    if not toks:
        raise ValueError("TG4 无 TOK 分词段（tokens 为空），无法写 GGUF tokenizer 元数据；"
                         "修法：先用 export.save_tg 等带词表的路径导出")
    n_embd = int(cfg["n_embd"]); n_head = int(cfg["n_head"])
    dh = int(cfg.get("head_dim") or (n_embd // n_head))
    n_kv = int(cfg.get("n_head_kv") or n_head)
    eps_v = float(eps if eps is not None else arc.get("eps", cfg.get("eps", 1e-6)))
    if pad_id is None: pad_id = int(hp.get("pad_id", 0) or 0)
    if bos_id is None: bos_id = int(hp.get("bos_id", 2) or 2)
    if eos_id is None: eos_id = int(hp.get("eos_id", 3) or 3)
    if unk_id is None: unk_id = int(hp.get("unk_id", 1) or 1)
    V = len(toks)
    merge_strs = []
    for ab in merges:
        try:
            a, b = int(ab[0]), int(ab[1])
        except Exception:
            continue
        if 0 <= a < V and 0 <= b < V:
            merge_strs.append("%s %s" % (toks[a], toks[b]))
    token_type = [1] * V
    for sid in (pad_id, bos_id, eos_id, unk_id):
        if 0 <= sid < V:
            token_type[sid] = 3
    kv = [
        ("general.architecture", garch),
        ("general.name", "tgai-orv-dense"),
        ("general.file_type", file_type),   # ALL_F32=0 / MOSTLY_F16=1
        ("general.alignment", _GGUF_ALIGN),
        ("%s.context_length" % garch, int(max_seq or 4096)),
        ("%s.embedding_length" % garch, n_embd),
        ("%s.block_count" % garch, int(cfg["n_layer"])),
        ("%s.feed_forward_length" % garch, int(cfg["n_ff"])),
        ("%s.attention.head_count" % garch, n_head),
        ("%s.attention.head_count_kv" % garch, n_kv),
        ("%s.attention.layer_norm_rms_epsilon" % garch, eps_v),
        ("%s.rope.freq_base" % garch, float(cfg.get("rope_theta", 10000.0))),
        ("%s.rope.dimension_count" % garch, dh),
        ("tokenizer.ggml.model", "gpt2"),
        ("tokenizer.ggml.pre", "qwen2" if arch in ("qwen2", "qwen3") else "default"),
        ("tokenizer.ggml.tokens", list(toks)),
        ("tokenizer.ggml.token_type", token_type),
        ("tokenizer.ggml.merges", merge_strs),
        ("tokenizer.ggml.bos_token_id", bos_id),
        ("tokenizer.ggml.eos_token_id", eos_id),
        ("tokenizer.ggml.unk_token_id", unk_id),
        ("tokenizer.ggml.padding_token_id", pad_id),
    ]
    if arch == "qwen3" or dh != n_embd // n_head:
        kv += [("%s.attention.key_length" % garch, dh),
               ("%s.attention.value_length" % garch, dh)]
    names = sorted(tensors)
    # infos + data offsets (relative to tensor_data_start, aligned)
    infos = []
    off = 0
    for name in names:
        arr = tensors[name]
        dims = list(reversed(arr.shape))
        typ, raw0 = payloads[name]
        infos.append((name, dims, typ, off))
        off = ((off + len(raw0)) + _GGUF_ALIGN - 1) // _GGUF_ALIGN * _GGUF_ALIGN
    with open(out_path, "wb") as f:
        f.write(struct.pack("<IIQQ", 0x46554747, 3, len(names), len(kv)))
        for k, v in kv:
            f.write(_gguf_kv(k, v))
        for name, dims, typ, o in infos:
            f.write(_gguf_pack_str(name))
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<Q", int(d)))
            f.write(struct.pack("<IQ", typ, int(o)))   # ggml type 0=F32, 1=F16
        pad = (-f.tell()) % _GGUF_ALIGN
        f.write(b"\0" * pad)
        base = f.tell()
        cur = 0
        for name, dims, typ, o in infos:
            assert o == cur
            raw = payloads[name][1]
            f.write(raw)
            cur += len(raw)
            p = (-cur) % _GGUF_ALIGN
            f.write(b"\0" * p)
            cur += p
    return {"path": out_path, "arch": arch, "gguf_architecture": garch,
            "n_tensors": len(names), "tensors": names, "bytes": os.path.getsize(out_path),
            "gguf_reader_data_start": base, "dtype": dtype}
