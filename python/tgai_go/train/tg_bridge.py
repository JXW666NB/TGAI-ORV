# -*- coding: utf-8 -*-
"""M1/R249: TG4 → safetensors / HuggingFace directory / GGUF export bridge.

Scope (honest):
* `tg_export_safetensors`: generic TG4 name-preserving safetensors export (no
  architecture/name mapping; works for any TG4 tensor set).
* `tg_export_hf_dir`: dense Qwen2 / Qwen3 / LLaMA-style models only. Uses
  `checkpoints.load_tg` (which de-permutes TG4 RoPE interleaving and normalizes
  linear layouts), maps our training names back to HF names, writes
  `model.safetensors` + `config.json` **and** a standard HF fast tokenizer
  (`tokenizer.json` + `tokenizer_config.json` + `special_tokens_map.json`)
  reconstructed from the TG4 ``TOK`` section; then
  `AutoModelForCausalLM.from_pretrained` / `AutoTokenizer.from_pretrained`
  should load it.  MoE / unknown architectures or tensors raise explicitly
  before any directory/file is created (never a half-written config).
* `tg_export_gguf`: dense Llama/Qwen2/Qwen3 -> GGUF v3; MoE/unknown arch or
  tensors are rejected before the output file is opened.

Tokenizer reconstruction rules/limitations are documented on
`tg_export_hf_dir` and `_build_hf_tokenizer` (the TG4 TOK section has no
token_type / post_processor / extended special-token table).
"""
import json
import os
import re
import struct
import warnings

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


# ---------------------------------------------------------------------------
# R249: HF tokenizer export from TG4 TOK section
# ---------------------------------------------------------------------------
_HF_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")

# Control-token-looking vocab entries: <PAD>, <|im_start|>, <用户>, <s>, </s> ...
# Byte-fallback tokens <b0>..<b255> are DATA (v3.7 byte fallback), not specials.
_SPECIAL_TOKEN_RE = re.compile(r"^<[^<>\x00-\x08\x0b\x0c\x0e-\x1f]{1,63}>$")
_BYTE_TOKEN_RE = re.compile(r"^<b\d+>$")
_QWEN_SPECIAL_RE = re.compile(r"^<\|[^<>]{1,63}\|>$")
# TGAI V2.7 chat markers: tools/write_chat_meta.py PRESETS['v27'] (+ engine turn markers).
_TGAI_CHAT_MARKERS = ("<用户>", "<TGAI>", "<思考>", "<回答>", "<系统>",
                      "<记忆>", "<工具表>", "<TGH>", "<工具结果>")
# Only consulted when the TG4 header ids are placeholders (all zero) / point at
# non-special tokens.  Exact token names present in the vocab; never invented.
_ROLE_NAME_FALLBACK = {
    "pad": ("<pad>", "<PAD>", "[PAD]", "<|pad|>", "<|padding|>", "<|endoftext|>"),
    "bos": ("<s>", "<bos>", "<BOS>", "[BOS]", "<|bos|>", "<|begin_of_text|>"),
    "eos": ("</s>", "<eos>", "<EOS>", "[EOS]", "<|eos|>", "<|end_of_text|>",
            "<|im_end|>", "<|endoftext|>"),
    "unk": ("<unk>", "<UNK>", "[UNK]", "<|unk|>"),
}
_ROLE_HEADER_KEYS = {"pad": "pad_id", "bos": "bos_id", "eos": "eos_id", "unk": "unk_id"}
_ROLE_NAMES = ("pad", "bos", "eos", "unk")


def _looks_special_token(tok):
    """True for control-token-like strings (excluding <bN> byte tokens)."""
    return isinstance(tok, str) and bool(_SPECIAL_TOKEN_RE.match(tok)) \
        and not bool(_BYTE_TOKEN_RE.match(tok))


def _raw_arch_code(header):
    try:
        return int(header.get("arch") or 0)
    except (TypeError, ValueError):
        return -1


def _moe_rejection_reason(header, arc):
    """Return a reason string if TG4 header/ARC declares MoE, else None."""
    try:
        ne = int(header.get("n_experts") or 0)
        na = int(header.get("n_activated") or 0)
    except (TypeError, ValueError):
        ne, na = 0, 0
    if ne > 1 or na > 1:
        return "TG4 header n_experts=%d n_activated=%d" % (ne, na)
    if isinstance(arc, dict):
        if arc.get("moe"):
            return "TG4 ARC 声明 moe=%r" % (arc.get("moe"),)
        for key in ("n_experts", "n_activated", "num_experts", "num_activated",
                    "num_local_experts"):
            try:
                val = int(arc.get(key) or 0)
            except (TypeError, ValueError):
                continue
            if val > 1:
                return "TG4 ARC %s=%d" % (key, val)
    return None


def _resolve_special_tokens(tokens, header, explicit=None):
    """Resolve pad/bos/eos/unk roles + extra special tokens from TG4 facts.

    Returns ``(roles, extra, warnings)``:
      * ``roles[role] = {"id": hf_vocab_id, "token": str, "source": str, "tg4_id": int|None}``
      * ``extra`` = list of ``{"id", "token", "source"}`` for Qwen/GPT ``<|...|>``
        and TGAI V2.7 chat markers present in the vocab (registered as
        additional_special_tokens so they are matched atomically).

    Policy (no invented chat templates):
      1. Explicit keyword overrides win (validated against vocab).
      2. TG4 header ids are used if they point at a control-style token.
         All-zero header ids are treated as placeholders (``export.save_tg``
         writes zeros for pad/bos/eos/unk) - never as "all roles = token 0".
      3. Remaining roles fall back to exact well-known token names in the vocab.
    """
    V = len(tokens)
    vocab = {}
    for i, t in enumerate(tokens):
        if isinstance(t, str) and t and t not in vocab:
            vocab[t] = i
    explicit = explicit or {}
    roles = {}
    ws = []
    all_zero = True
    for role in _ROLE_NAMES:
        try:
            hv = int(header.get(_ROLE_HEADER_KEYS[role]) or 0)
        except (TypeError, ValueError):
            hv = 0
        if hv != 0:
            all_zero = False
    ignored = []
    for role in _ROLE_NAMES:
        ex = explicit.get(role)
        if ex is not None:
            if isinstance(ex, bool) or not isinstance(ex, int) or ex < 0 or ex >= V:
                raise ValueError("%s_id=%r 越界（TG4 vocab=%d）。修法：传 [0, vocab) 内的 id"
                                 % (role, ex, V))
            tok = tokens[ex]
            if not isinstance(tok, str) or not tok:
                raise ValueError("%s_id=%r 指向空 token。修法：改传非空特殊 token 的 id" % (role, ex))
            if tok not in vocab:
                raise ValueError("%s_id=%r 指向的 token 不可用。修法：传词表内存在的 token id" % (role, ex))
            roles[role] = {"id": vocab[tok], "token": tok, "source": "explicit",
                           "tg4_id": ex}
            continue
        if all_zero:
            continue
        try:
            hv = int(header.get(_ROLE_HEADER_KEYS[role]) or 0)
        except (TypeError, ValueError):
            hv = 0
        if 0 <= hv < V and isinstance(tokens[hv], str) and tokens[hv]:
            if _looks_special_token(tokens[hv]):
                tok = tokens[hv]
                roles[role] = {"id": vocab.get(tok, hv), "token": tok,
                               "source": "header", "tg4_id": hv}
                continue
            ignored.append("%s_id=%d->%r" % (role, hv, tokens[hv][:32]))
        else:
            ignored.append("%s_id=%d(越界,vocab=%d)" % (role, hv, V))
    if all_zero:
        by_name = []
        for role in _ROLE_NAMES:
            if role in roles:
                continue
            for cand in _ROLE_NAME_FALLBACK[role]:
                if cand in vocab:
                    roles[role] = {"id": vocab[cand], "token": cand,
                                   "source": "token_name", "tg4_id": None}
                    by_name.append("%s=%s" % (role, cand))
                    break
        ws.append("TG4 header 的 pad/bos/eos/unk id 全为 0（占位），改按词表内标准特殊 "
                  "token 名解析：%s" % (", ".join(by_name) if by_name else "未解析出任何角色"))
    else:
        if ignored:
            ws.append("TG4 header 特殊 token id 未指向控制符风格 token，已忽略：%s"
                      % ", ".join(ignored[:8]))
        for role in _ROLE_NAMES:
            if role in roles:
                continue
            for cand in _ROLE_NAME_FALLBACK[role]:
                if cand in vocab:
                    roles[role] = {"id": vocab[cand], "token": cand,
                                   "source": "token_name", "tg4_id": None}
                    break
    missing = [r for r in _ROLE_NAMES if r not in roles]
    if missing:
        ws.append("未能解析出特殊 token 角色：%s（tokenizer_config 中留空，不编造）"
                  % ", ".join(missing))
    role_ids = {r["id"] for r in roles.values()}
    extra = []
    seen = set(role_ids)
    for i, t in enumerate(tokens):
        if not isinstance(t, str) or not t or i in seen:
            continue
        if vocab.get(t) != i:          # duplicate alias: only first occurrence
            continue
        if _QWEN_SPECIAL_RE.match(t) or t in _TGAI_CHAT_MARKERS:
            extra.append({"id": i, "token": t, "source": "token_pattern"})
            seen.add(i)
    extra.sort(key=lambda x: x["id"])
    return roles, extra, ws


def _build_hf_tokenizer(tokens, merges, header, *, max_seq=None, explicit=None,
                        model_vocab_size=None):
    """Build standard HF fast-tokenizer JSON payloads from TG4 TOK facts.

    TG4 stores ``tokens`` (list[str]), ``merges`` (list of (a_id, b_id) uint16
    pairs) and no token_type/post_processor.  This function is pure Python (no
    ``tokenizers``/``transformers`` import required) and returns
    ``(payloads, info)`` where payloads maps the 3 HF file names to JSON-ready
    dicts.  Serialization details:

    * BPE model ``vocab`` is ``{token: first_occurrence_id}`` (HF vocab is a
      unique string->id map; duplicate strings can only keep the first id and
      are reported as a limitation).
    * ``merges`` keeps TG4 order; pairs are resolved to token strings where
      ``tokens[a] + tokens[b]`` is a vocab entry (same as the C engine's
      merge_ab resolution).  When no token contains whitespace the standard
      ``"a b"`` string form is written; if any token contains whitespace (e.g.
      TGAI vocabs with literal ``' '``/``'\n'`` tokens) merges are written as
      ``["a", "b"]`` pairs because the string form would be ambiguous.
    * Byte-level GPT-2/Qwen vocabs (``Ġ``/``Ċ`` markers) get ``ByteLevel``
      pre-tokenizer/decoder; raw-character vocabs with ``▁`` get normalizer
      ``' ' -> '▁'`` and decoder ``'▁' -> ' '``; else null normalizer and a
      ``Fuse`` decoder (direct token concatenation; without it tokenizers
      inserts spaces between tokens on decode).
    * post_processor is null (no implicit BOS/EOS).
    """
    if not isinstance(tokens, (list, tuple)):
        raise TypeError("TG4 tokenizer tokens 必须是 list[str]。修法：检查 TG4 TOK 段解析结果")
    for t in tokens:
        if not isinstance(t, str):
            raise TypeError("TG4 tokenizer tokens 含非字符串项：%r。修法：检查 TG4 TOK 段是否损坏" % (t,))
    V = len(tokens)
    roles, extra, ws = _resolve_special_tokens(tokens, header, explicit)
    remarks = []
    vocabulary = {}
    dup_tokens = 0
    empty_tokens = 0
    for i, t in enumerate(tokens):
        if not t:
            empty_tokens += 1
            continue
        if t in vocabulary:
            dup_tokens += 1
        else:
            vocabulary[t] = i
    if not vocabulary:
        return None, {
            "written": False,
            "reason": "TG4 TOK 分词段的 tokens 全为空字符串，无法构建词表",
            "style": None, "n_tokens": V, "n_vocab": 0, "n_merges": 0,
            "special_ids": {r: None for r in _ROLE_NAMES},
            "special_tokens": {r: None for r in _ROLE_NAMES},
            "limitations": [], "warnings": list(ws) + ["tokens 全为空字符串，未写 tokenizer"],
        }
    if dup_tokens:
        msg = ("%d 个重复 token 字符串被折叠（HF vocab 是 token->id 唯一映射，"
               "保留首次出现 id；重复条目 id 不会被编码器产出）" % dup_tokens)
        remarks.append(msg)
    if empty_tokens:
        remarks.append("%d 个空 token 字符串未写入 vocab" % empty_tokens)
    has_ws_tokens = any(any(ch.isspace() for ch in t) for t in tokens if t)
    merge_pairs = []
    seen_pairs = set()
    skipped_merges = 0
    dup_merges = 0
    for m in merges or ():
        try:
            a, b = int(m[0]), int(m[1])
        except (TypeError, ValueError, IndexError):
            skipped_merges += 1
            continue
        if not (0 <= a < V and 0 <= b < V):
            skipped_merges += 1
            continue
        sa, sb = tokens[a], tokens[b]
        if not sa or not sb or (sa + sb) not in vocabulary:
            # C engine: merge_ab == -1 -> pair is ignored at encode time.
            skipped_merges += 1
            continue
        pair = (sa, sb)
        if pair in seen_pairs:
            dup_merges += 1
            continue
        seen_pairs.add(pair)
        merge_pairs.append(pair)
    if skipped_merges:
        remarks.append("%d 条 TG4 merge 因 token id 越界/拼接结果不在词表而跳过"
                       "（与引擎 merge_ab=-1 跳过一致）" % skipped_merges)
    if dup_merges:
        remarks.append("%d 条重复 merge 对已去重（只保留最早 rank）" % dup_merges)
    byte_level = any(("\u0120" in t or "\u010a" in t) for t in tokens if t)
    metaspace = (not byte_level) and ("\u2581" in vocabulary)
    if not merge_pairs:
        multi = [t for t in vocabulary
                 if len(t) > 1 and not _looks_special_token(t)]
        if multi:
            remarks.append("tokens 无 merges 且含 %d 个多字符词条（前 5 个：%s）："
                           "TGAI 引擎对无 merges 词表走最长匹配，标准 HF BPE 不会复刻该"
                           "分词行为（仅影响编码结果）" % (len(multi), multi[:5]))
    byte_tokens = [t for t in vocabulary if _BYTE_TOKEN_RE.match(t)]
    if byte_tokens:
        remarks.append("词表含 %d 个 <bN> 字节回退 token；标准 HF tokenizer 不复刻引擎的"
                       "字节回退编码（仅影响词表外字符）" % len(byte_tokens))
    role_tokens = {r: info["token"] for r, info in roles.items()}
    added = {}
    for r in _ROLE_NAMES:
        if r in roles:
            added[roles[r]["id"]] = roles[r]["token"]
    extra_tokens = []
    for e in extra:
        if e["id"] not in added:
            added[e["id"]] = e["token"]
            extra_tokens.append(e["token"])
    added_tokens = [
        {"id": int(i), "content": tok, "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": True}
        for i, tok in sorted(added.items())
    ]
    if has_ws_tokens:
        merge_json = [[a, b] for a, b in merge_pairs]
        merges_format = "pairs"
    else:
        merge_json = ["%s %s" % (a, b) for a, b in merge_pairs]
        merges_format = "strings"
    tokenizer_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": ({"type": "Replace", "pattern": {"String": " "},
                        "content": "\u2581"} if metaspace else None),
        "pre_tokenizer": ({"type": "ByteLevel", "add_prefix_space": False,
                           "trim_offsets": True, "use_regex": True}
                          if byte_level else None),
        "post_processor": None,
        "decoder": ({"type": "ByteLevel", "add_prefix_space": True,
                     "trim_offsets": True, "use_regex": True} if byte_level else
                    ({"type": "Replace", "pattern": {"String": "\u2581"},
                      "content": " "} if metaspace else {"type": "Fuse"})),
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": role_tokens.get("unk"),
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocabulary,
            "merges": merge_json,
        },
    }
    tokenizer_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "clean_up_tokenization_spaces": False,
        "add_bos_token": False,
        "add_eos_token": False,
    }
    for r in _ROLE_NAMES:
        if r in role_tokens:
            tokenizer_config[r + "_token"] = role_tokens[r]
    if extra_tokens:
        tokenizer_config["additional_special_tokens"] = list(extra_tokens)
    if max_seq and int(max_seq) > 0:
        tokenizer_config["model_max_length"] = int(max_seq)
    special_tokens_map = {}
    for r in _ROLE_NAMES:
        if r in role_tokens:
            special_tokens_map[r + "_token"] = role_tokens[r]
    if extra_tokens:
        special_tokens_map["additional_special_tokens"] = list(extra_tokens)
    if model_vocab_size is not None and int(model_vocab_size) != V:
        ws.append("tokenizer tokens=%d 与 config vocab_size=%d 不一致（各自按文件声明写出）"
                  % (V, int(model_vocab_size)))
    warnings_out = list(dict.fromkeys(list(ws) + remarks))
    limitations = list(dict.fromkeys(remarks))
    style = "byte_level" if byte_level else ("char_bpe_metaspace" if metaspace else "char_bpe")
    info = {
        "written": True,
        "format": "huggingface-tokenizers-json",
        "style": style,
        "merges_format": merges_format,
        "n_tokens": V,
        "n_vocab": len(vocabulary),
        "n_merges": len(merge_pairs),
        "n_skipped_merges": skipped_merges,
        "n_duplicate_merges": dup_merges,
        "n_duplicate_tokens": dup_tokens,
        "n_empty_tokens": empty_tokens,
        "special_ids": {r: (roles[r]["id"] if r in roles else None) for r in _ROLE_NAMES},
        "special_tokens": {r: (roles[r]["token"] if r in roles else None)
                           for r in _ROLE_NAMES},
        "special_sources": {r: (roles[r]["source"] if r in roles else None)
                            for r in _ROLE_NAMES},
        "extra_special_tokens": list(extra_tokens),
        "n_added_tokens": len(added_tokens),
        "limitations": limitations,
        "warnings": warnings_out,
    }
    payloads = {
        "tokenizer.json": tokenizer_json,
        "tokenizer_config.json": tokenizer_config,
        "special_tokens_map.json": special_tokens_map,
    }
    return payloads, info


def tg_export_hf_dir(tg_path, out_dir, *, max_layers=None, eps=None, rope_scaling=None,
                     pad_id=None, bos_id=None, eos_id=None, unk_id=None):
    """Export a dense Qwen2/Qwen3/LLaMA-style TG4 to a HF model directory.

    Supported: dense attention + MLP, optional QK norm (qwen3), optional qkv bias.
    Unsupported names/architectures (e.g. MoE) raise NotImplementedError before
    creating ``out_dir`` or writing config/tokenizer that would misrepresent
    the model; header/ARC-declared MoE (n_experts/n_activated > 1) and unknown
    raw arch codes are rejected even if all tensor names look dense.

    R249 tokenizer export
    ---------------------
    When the TG4 ``TOK`` section has tokens, three standard HuggingFace
    fast-tokenizer files are written alongside the model:

    * ``tokenizer.json``          -- BPE vocab + merges + added special tokens
      (+ normalizer/pre-tokenizer/decoder inferred from the vocab)
    * ``tokenizer_config.json``   -- ``PreTrainedTokenizerFast`` + roles
    * ``special_tokens_map.json`` -- the same roles in HF special-tokens-map form

    Reconstruction is derived from the file only (details in
    ``_build_hf_tokenizer`` / ``_resolve_special_tokens``):

    * ``pad/bos/eos/unk`` come from the TG4 header ids when they point at a
      control-style token, else from explicit ``pad_id=/bos_id=/eos_id=/unk_id=``
      overrides, else from exact well-known token names present in the vocab.
      All-zero header ids are treated as placeholders (``export.save_tg``
      historically writes zeros), never as "all roles = token 0".
    * Qwen/GPT ``<|...|>`` tokens and TGAI V2.7 chat markers present in the
      vocab are registered as ``additional_special_tokens`` (atomic matching).
    * ``post_processor`` is null: the generated tokenizer does NOT add BOS/EOS
      automatically (``add_bos_token``/``add_eos_token`` are false).  Callers
      add BOS/EOS according to their training/chat template (the C engine's
      ``tg_encode(add_bos=True)`` prepends BOS only).
    * ``config.json`` gets ``bos_token_id``/``eos_token_id``/``pad_token_id``
      from the resolved roles (only when the tokenizer was written).

    No-tokenizer behaviour: if ``tokens`` is empty, the model is still exported
    but **no fake tokenizer files are written**: ``info["tokenizer"]["written"]``
    is False, ``info["warnings"]`` explains why, and any stale tokenizer files
    from an earlier export in ``out_dir`` are removed.  A warning is emitted
    via ``warnings.warn`` as well.

    Fidelity gaps that cannot be represented in a standard HF tokenizer
    (duplicate vocab strings, skipped merges, no-merge lexicon vocabs, ``<bN>``
    byte fallback, extended v3 special-token table not present in TG4 TOK) are
    listed in ``info["tokenizer"]["limitations"]`` and top-level ``warnings``.
    ``merges`` are written as ``"a b"`` strings when no token contains
    whitespace, otherwise as ``["a", "b"]`` pairs (spaces inside TGAI tokens
    would make the string form ambiguous).

    TG4 头/ARC 目前不保存 eps 与 rope_scaling（load_tg 的 eps 默认 1e-6）；
    非 1e-6 的模型（如 Llama 的 1e-5）或带 rope_scaling 的模型必须显式传
    ``eps=`` / ``rope_scaling=``，否则导出配置会失真。

    Validation finishes before ``out_dir`` is created; all files are staged as
    ``*.tmp-export`` and ``config.json`` is moved into place last, so a failed
    export does not leave a partial config/tokenizer.  Return value keeps the
    old keys and adds ``tokenizer`` and ``warnings``.
    """
    r = tg4.TG4(tg_path)
    try:
        h = r.header
        max_seq = int(h.get("max_seq") or 0)
        tg_names = r.names()
        arc = r.json_section(tg4.SEC_ARC) or {}
        tokens, merges, _specials = r.tokenizer()
    finally:
        r.close()
    extra = [n for n in tg_names if not any(re.match(p, n) for p in _TG4_DENSE_ALLOWED)]
    if extra:
        raise NotImplementedError("TG4 含 dense HF 映射之外的 tensor（前 5 个：%s）；"
                                  "拒绝导出缺权重的 HF 模型" % (extra[:5],))
    moe = _moe_rejection_reason(h, arc)
    if moe:
        raise NotImplementedError("MoE 架构不支持 HF 导出（%s）；拒绝导出，不写任何 HF 文件。"
                                  "修法：仅 dense llama/qwen2/qwen3 可导出 HF，MoE 请保留 TG4/ORV 格式"
                                  % moe)
    raw_arch = _raw_arch_code(h)
    if raw_arch not in (0, 1, 3):
        raise NotImplementedError("HF 导出不支持 TG4 header arch code %r（只确认 dense "
                                  "llama/qwen2/qwen3）；拒绝导出。修法：确认模型是 dense "
                                  "llama/qwen2/qwen3 并用正确 arch 写出" % (raw_arch,))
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

    explicit = {"pad": pad_id, "bos": bos_id, "eos": eos_id, "unk": unk_id}
    all_warnings = []
    payloads = None
    if tokens:
        payloads, tok_info = _build_hf_tokenizer(
            tokens, merges, h, max_seq=max_seq, explicit=explicit,
            model_vocab_size=int(cfg["vocab_size"]))
    else:
        given = [k for k, v in explicit.items() if v is not None]
        if given:
            raise ValueError("TG4 无 TOK 分词段（tokens 为空），不能使用 %s 指定特殊 id"
                             "。修法：去掉显式特殊 id 参数，或使用带 TOK 段的 TG4"
                             % ", ".join("%s_id" % k for k in given))
        tok_info = {
            "written": False,
            "reason": "TG4 无 TOK 分词段或 tokens 为空；不写假 tokenizer 文件",
            "style": None,
            "n_tokens": 0, "n_vocab": 0, "n_merges": 0,
            "special_ids": {r: None for r in _ROLE_NAMES},
            "special_tokens": {r: None for r in _ROLE_NAMES},
            "limitations": [], "warnings": [],
        }
        all_warnings.append("TG4 无 TOK 分词段（tokens 为空）：未写 tokenizer 文件；"
                            "HF 目录只有 model.safetensors + config.json")
    all_warnings = list(dict.fromkeys(all_warnings + list(tok_info.get("warnings", []))))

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
    if tok_info.get("written"):
        model_vocab = int(cfg["vocab_size"])
        for role, cfg_key in (("bos", "bos_token_id"), ("eos", "eos_token_id"),
                              ("pad", "pad_token_id")):
            sid = tok_info["special_ids"].get(role)
            if sid is None:
                continue
            if 0 <= int(sid) < model_vocab:
                config[cfg_key] = int(sid)
            else:
                all_warnings.append("config.json 未写入 %s=%r（超出 config vocab_size=%d）"
                                    % (cfg_key, sid, model_vocab))
    rs = rope_scaling if rope_scaling is not None else arc.get("rope_scaling", cfg.get("rope_scaling"))
    if rs:
        config["rope_scaling"] = dict(rs)

    st_path = os.path.join(out_dir, "model.safetensors")
    cfg_path = os.path.join(out_dir, "config.json")
    tok_paths = {}
    written = bool(tok_info.get("written"))
    if written:
        if not payloads:
            raise ValueError("内部错误：tokenizer 标记 written 但 payloads 为空。"
                             "修法：检查 _build_hf_tokenizer 返回值")
        tok_paths = {name: os.path.join(out_dir, name) for name in _HF_TOKENIZER_FILES}
    out_dir_existed = os.path.isdir(out_dir)
    created_dir = False
    tmp_paths = []
    try:
        os.makedirs(out_dir, exist_ok=True)
        created_dir = not out_dir_existed
        st_tmp = st_path + ".tmp-export"
        tmp_paths.append(st_tmp)
        _write_safetensors(st_tmp, hf_weights, metadata={"format": "pt"})
        tmps = {st_path: st_tmp}
        texts = {}
        if written:
            texts[tok_paths["tokenizer.json"]] = json.dumps(
                payloads["tokenizer.json"], ensure_ascii=False, separators=(",", ":"))
            texts[tok_paths["tokenizer_config.json"]] = json.dumps(
                payloads["tokenizer_config.json"], ensure_ascii=False, indent=2)
            texts[tok_paths["special_tokens_map.json"]] = json.dumps(
                payloads["special_tokens_map.json"], ensure_ascii=False, indent=2)
        texts[cfg_path] = json.dumps(config, ensure_ascii=False, indent=2)
        for final, text in texts.items():
            tp = final + ".tmp-export"
            with open(tp, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            tmp_paths.append(tp)
            tmps[final] = tp
        # Everything was validated and staged in temp files; move into place.
        os.replace(st_tmp, st_path)
        tmp_paths.remove(st_tmp)
        if written:
            for name in _HF_TOKENIZER_FILES:
                os.replace(tmps[tok_paths[name]], tok_paths[name])
                tmp_paths.remove(tmps[tok_paths[name]])
        else:
            stale = [os.path.join(out_dir, n) for n in _HF_TOKENIZER_FILES
                     if os.path.isfile(os.path.join(out_dir, n))]
            for sp in stale:
                os.remove(sp)
            if stale:
                msg = ("本次导出未写 tokenizer（tokens 为空）；已移除 out_dir 中旧的 tokenizer "
                       "文件 %s" % ", ".join(os.path.basename(x) for x in stale))
                tok_info.setdefault("warnings", []).append(msg)
                all_warnings.append(msg)
        os.replace(tmps[cfg_path], cfg_path)   # config.json last (completion marker)
        tmp_paths.remove(tmps[cfg_path])
    except BaseException:
        for tp in tmp_paths:
            try:
                if os.path.exists(tp):
                    os.remove(tp)
            except OSError:
                pass
        if created_dir:
            try:
                os.rmdir(out_dir)      # only removes an empty dir (no partial artifacts)
            except OSError:
                pass
        raise
    for msg in all_warnings:
        warnings.warn("tg_export_hf_dir: " + msg, UserWarning, stacklevel=2)
    tok_info = dict(tok_info)
    if written:
        tok_info.update({"tokenizer": tok_paths["tokenizer.json"],
                         "tokenizer_config": tok_paths["tokenizer_config.json"],
                         "special_tokens_map": tok_paths["special_tokens_map.json"]})
    else:
        tok_info.update({"tokenizer": None, "tokenizer_config": None,
                         "special_tokens_map": None})
    return {"dir": out_dir, "safetensors": st_path,
            "config": cfg_path,
            "n_tensors": len(hf_weights), "arch": arch,
            "tokenizer": tok_info, "warnings": list(all_warnings)}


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

    Scope: dense attention+MLP only (same allow-list as HF export; MoE tensor
    names, header/ARC MoE (n_experts/n_activated > 1) and unknown raw arch
    codes raise before the output file is opened - no partial GGUF is written).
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
    moe = _moe_rejection_reason(h, arc)
    if moe:
        raise NotImplementedError("MoE 架构不支持 GGUF 导出（%s）；拒绝导出，不写任何 GGUF 文件。"
                                  "修法：仅 dense llama/qwen2/qwen3 可导出 GGUF，MoE 请保留 TG4/ORV 格式"
                                  % moe)
    raw_arch = _raw_arch_code(h)
    if raw_arch not in (0, 1, 3):
        raise NotImplementedError("GGUF 导出不支持 TG4 header arch code %r（只确认 dense "
                                  "llama/qwen2/qwen3）；拒绝导出。修法：确认模型是 dense "
                                  "llama/qwen2/qwen3 并用正确 arch 写出" % (raw_arch,))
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
