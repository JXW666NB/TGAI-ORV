# -*- coding: utf-8 -*-
"""R249: HF tokenizer export from TG4 TOK section.

Covers:
* dense tiny TG4 (+TOK) -> tokenizer.json/tokenizer_config.json/special_tokens_map.json,
  standard HF fast-tokenizer structure, special roles from TG4 header, extra
  special tokens (Qwen `<|...|>` / TGAI chat markers), config.json ids;
* loadable by tokenizers / transformers AutoTokenizer (skipped if unavailable),
  encode/decode roundtrip for raw-char + metaspace and byte-level vocabs;
* no TOK / empty tokens -> no fake tokenizer files, clear warning + stale cleanup;
* bad merges / duplicate tokens / no-merge lexicon / <bN> byte fallback limitations;
* all-zero header placeholder handling (name-based role recovery, never token 0
  for every role); literal-whitespace tokens use unambiguous pair merges.
"""
import json
import os
import sys
import warnings

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))

from tgai_go import tg4  # noqa: E402
from tgai_go.train import export as E  # noqa: E402
from tgai_go.train import tg_export_hf_dir  # noqa: E402
from tgai_go.train.tg_bridge import _build_hf_tokenizer  # noqa: E402

# --- raw-char BPE fixture (64 tokens, meta-space normalizer) -----------------
SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]
EXTRA_SPECIALS = ["<用户>", "<回答>", "<|im_start|>", "<|im_end|>"]
CHARS = list("abcdefghijklmnopqrstuvwxyz")
ZH = ["你", "好", "我", "吗", "▁"]
MERGED = ["你好", "▁你", "▁你好", "你好吗", "▁我", "我吗", "abc", "ab", "bc", "▁a"]
FILL = ["t%02d" % i for i in range(64 - 4 - 4 - 26 - 5 - 10)]
RAW_TOKENS = SPECIALS + EXTRA_SPECIALS + CHARS + ZH + MERGED + FILL
RAW_IDS = {t: i for i, t in enumerate(RAW_TOKENS)}
RAW_MERGES = [
    (RAW_IDS["▁"], RAW_IDS["你"]),
    (RAW_IDS["你"], RAW_IDS["好"]),
    (RAW_IDS["▁你"], RAW_IDS["好"]),
    (RAW_IDS["a"], RAW_IDS["b"]),
    (RAW_IDS["▁"], RAW_IDS["a"]),
]
assert len(RAW_TOKENS) == 64 and len(set(RAW_TOKENS)) == 64


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) \
        + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _byte_level_tokens():
    b2u = _bytes_to_unicode()
    base = [b2u[b] for b in range(256)]
    tokens = base + ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<s>", "Ġa", "ab"]
    return tokens


def _dense_tensors(V, seed=0):
    rng = np.random.default_rng(seed)
    D, NH, KV, FF, L, DH = 32, 4, 2, 64, 2, 8
    t = {"token_embedding.weight": rng.normal(0, .02, (V, D)).astype(np.float32),
         "final_norm.weight": rng.normal(1, .1, (D,)).astype(np.float32),
         "lm_head.weight": rng.normal(0, .02, (V, D)).astype(np.float32)}
    for i in range(L):
        p = "blocks.%d." % i
        t[p + "ln1.weight"] = rng.normal(1, .1, (D,)).astype(np.float32)
        t[p + "ln2.weight"] = rng.normal(1, .1, (D,)).astype(np.float32)
        t[p + "attn.q_proj.weight"] = rng.normal(0, .05, (NH * DH, D)).astype(np.float32)
        t[p + "attn.k_proj.weight"] = rng.normal(0, .05, (KV * DH, D)).astype(np.float32)
        t[p + "attn.v_proj.weight"] = rng.normal(0, .05, (KV * DH, D)).astype(np.float32)
        t[p + "attn.out_proj.weight"] = rng.normal(0, .05, (D, NH * DH)).astype(np.float32)
        t[p + "ffn.w1.weight"] = rng.normal(0, .05, (FF, D)).astype(np.float32)
        t[p + "ffn.w2.weight"] = rng.normal(0, .05, (FF, D)).astype(np.float32)
        t[p + "ffn.w3.weight"] = rng.normal(0, .05, (D, FF)).astype(np.float32)
    return t


def _make_tg(tmp_path, *, tokens=None, merges=None, vocab=64, arch=1,
             pad_id=0, bos_id=2, eos_id=3, unk_id=1, name="tiny.tg",
             max_seq=128):
    path = str(tmp_path / name)
    tensors = _dense_tensors(vocab)
    tok_blob = None
    if tokens is not None:
        wr = E.TGWriter(n_layers=2, d_model=32, n_heads=4, d_ff=64, vocab=vocab,
                        max_seq=max_seq, n_experts=1, n_activated=1, rope_theta=500000.0,
                        n_kv_heads=2, weight_dtype=tg4.DT_FP32, arch=arch)
        wr.set_tokenizer(tokens, merges=merges or [], special_ids=[0, 0, 0, 0])
        tok_blob = wr._tokenizer_bytes()
    cfg = dict(n_layers=2, d_model=32, n_heads=4, head_dim=8, d_ff=64, vocab=vocab,
               max_seq=max_seq, n_kv_heads=2, n_experts=1, n_activated=1, arch=arch,
               weight_dtype=tg4.DT_FP32, rope_theta=500000, pad_id=pad_id,
               bos_id=bos_id, eos_id=eos_id, unk_id=unk_id)
    tg4.write_tg4(path, tensors, cfg, tok=tok_blob, arc={"eps": 1e-5})
    return path


def _export_raw(tmp_path):
    tgp = _make_tg(tmp_path, tokens=RAW_TOKENS, merges=RAW_MERGES, vocab=64)
    out = tmp_path / "hf_raw"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        info = tg_export_hf_dir(tgp, str(out))
    # ResourceWarning("unclosed file") can come from the pre-existing
    # checkpoints.load_tg -> read_tg mmap handle when GC runs; only our
    # UserWarnings are relevant here.
    msgs = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    return tgp, out, info, msgs


# ---------------------------------------------------------------------------
# standard files + structure
# ---------------------------------------------------------------------------
def test_hf_export_writes_standard_tokenizer_files(tmp_path):
    _tgp, out, info, caught = _export_raw(tmp_path)
    assert caught == [], caught
    assert info["warnings"] == []
    assert info["arch"] == "llama" and info["n_tensors"] == 21
    for key in ("dir", "safetensors", "config", "n_tensors", "arch", "tokenizer",
                "warnings"):
        assert key in info
    ti = info["tokenizer"]
    assert ti["written"] is True
    assert ti["style"] == "char_bpe_metaspace"
    assert ti["merges_format"] == "strings"
    assert ti["n_tokens"] == 64 and ti["n_vocab"] == 64 and ti["n_merges"] == 5
    assert ti["special_ids"] == {"pad": 0, "bos": 2, "eos": 3, "unk": 1}
    assert ti["special_tokens"] == {"pad": "<pad>", "bos": "<bos>",
                                    "eos": "<eos>", "unk": "<unk>"}
    assert ti["special_sources"] == {"pad": "header", "bos": "header",
                                     "eos": "header", "unk": "header"}
    assert ti["extra_special_tokens"] == EXTRA_SPECIALS
    assert ti["limitations"] == []

    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        assert os.path.isfile(str(out / fn))
    assert ti["tokenizer"] == str(out / "tokenizer.json")
    assert ti["tokenizer_config"] == str(out / "tokenizer_config.json")
    assert ti["special_tokens_map"] == str(out / "special_tokens_map.json")

    tj = json.loads((out / "tokenizer.json").read_text(encoding="utf-8"))
    assert tj["version"] == "1.0" and tj["post_processor"] is None
    assert tj["model"]["type"] == "BPE"
    assert tj["model"]["vocab"] == RAW_IDS
    assert tj["model"]["unk_token"] == "<unk>"
    assert tj["model"]["merges"] == ["▁ 你", "你 好", "▁你 好", "a b", "▁ a"]
    assert tj["normalizer"] == {"type": "Replace", "pattern": {"String": " "},
                                "content": "▁"}
    assert tj["decoder"] == {"type": "Replace", "pattern": {"String": "▁"},
                             "content": " "}
    assert tj["pre_tokenizer"] is None
    added = {a["content"]: a for a in tj["added_tokens"]}
    assert set(added) == set(SPECIALS + EXTRA_SPECIALS)
    for tok, a in added.items():
        assert a["id"] == RAW_IDS[tok] and a["special"] is True
        assert a["normalized"] is False

    tc = json.loads((out / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert tc["tokenizer_class"] == "PreTrainedTokenizerFast"
    assert tc["bos_token"] == "<bos>" and tc["eos_token"] == "<eos>"
    assert tc["unk_token"] == "<unk>" and tc["pad_token"] == "<pad>"
    assert tc["add_bos_token"] is False and tc["add_eos_token"] is False
    assert tc["clean_up_tokenization_spaces"] is False
    assert tc["model_max_length"] == 128
    assert tc["additional_special_tokens"] == EXTRA_SPECIALS

    sm = json.loads((out / "special_tokens_map.json").read_text(encoding="utf-8"))
    assert sm == {"pad_token": "<pad>", "bos_token": "<bos>", "eos_token": "<eos>",
                  "unk_token": "<unk>", "additional_special_tokens": EXTRA_SPECIALS}

    conf = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert conf["model_type"] == "llama"
    assert conf["bos_token_id"] == 2 and conf["eos_token_id"] == 3
    assert conf["pad_token_id"] == 0 and conf["vocab_size"] == 64
    assert os.path.isfile(info["safetensors"])


def test_hf_tokenizer_loads_and_roundtrips_with_transformers(tmp_path):
    pytest.importorskip("tokenizers")
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    _tgp, out, info, _caught = _export_raw(tmp_path)
    tk = Tokenizer.from_file(str(out / "tokenizer.json"))
    enc = tk.encode(" 你好")
    assert enc.tokens == ["▁你好"] and enc.ids == [RAW_IDS["▁你好"]]
    assert tk.decode(enc.ids) == " 你好"
    enc2 = tk.encode("你好 我")
    assert enc2.ids == [RAW_IDS["你好"], RAW_IDS["▁"], RAW_IDS["我"]]
    assert tk.decode(enc2.ids) == "你好 我"

    at = AutoTokenizer.from_pretrained(str(out))
    assert at.bos_token == "<bos>" and at.eos_token == "<eos>"
    assert at.unk_token == "<unk>" and at.pad_token == "<pad>"
    assert at.bos_token_id == 2 and at.eos_token_id == 3
    assert at.unk_token_id == 1 and at.pad_token_id == 0
    e = at(" 你好", add_special_tokens=False)
    assert e["input_ids"] == [RAW_IDS["▁你好"]]
    assert at.decode(e["input_ids"]) == " 你好"
    e2 = at("你好 我", add_special_tokens=False)
    assert e2["input_ids"] == [RAW_IDS["你好"], RAW_IDS["▁"], RAW_IDS["我"]]
    assert at.decode(e2["input_ids"]) == "你好 我"
    # no implicit BOS/EOS from tokenizer_config (post_processor null)
    assert at("你好", add_special_tokens=True)["input_ids"] == [RAW_IDS["你好"]]
    # core + extra special tokens are matched atomically
    e3 = at("<bos>你好<eos>", add_special_tokens=False)
    assert e3["input_ids"] == [2, RAW_IDS["你好"], 3]
    assert at.decode(e3["input_ids"]) == "<bos>你好<eos>"
    assert at.decode(e3["input_ids"], skip_special_tokens=True) == "你好"
    for tok in ("<|im_start|>", "<|im_end|>", "<用户>", "<回答>"):
        enc_s = at(tok, add_special_tokens=False)["input_ids"]
        assert enc_s == [RAW_IDS[tok]], (tok, enc_s)
    assert at.decode(at("<|im_start|>", add_special_tokens=False)["input_ids"],
                     skip_special_tokens=True) == ""


def test_hf_export_byte_level_tokenizer(tmp_path):
    tokens = _byte_level_tokens()
    V = len(tokens)
    ids = {t: i for i, t in enumerate(tokens)}
    i_ab = ids["ab"]
    i_ga = ids["Ġa"]
    merges = [(ids["a"], ids["b"]), (ids["Ġ"], ids["a"])]
    tgp = _make_tg(tmp_path, tokens=tokens, merges=merges, vocab=V, arch=3,
                   pad_id=ids["<|endoftext|>"], bos_id=ids["<|endoftext|>"],
                   eos_id=ids["<|im_end|>"], unk_id=0, name="qwen.tg", max_seq=64)
    out = tmp_path / "hf_qwen"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        info = tg_export_hf_dir(tgp, str(out))
    ti = info["tokenizer"]
    assert ti["written"] is True and ti["style"] == "byte_level"
    assert ti["merges_format"] == "strings"
    assert ti["n_merges"] == 2 and ti["n_skipped_merges"] == 0
    assert ti["special_ids"] == {"pad": ids["<|endoftext|>"],
                                 "bos": ids["<|endoftext|>"],
                                 "eos": ids["<|im_end|>"], "unk": None}
    assert ti["special_sources"]["unk"] is None
    assert any("unk_id=0" in w for w in ti["warnings"])
    assert any("unk" in w for w in ti["warnings"])
    assert "<|im_start|>" in ti["extra_special_tokens"]
    assert "<|im_end|>" not in ti["extra_special_tokens"]  # role eos, not duplicate

    tj = json.loads((out / "tokenizer.json").read_text(encoding="utf-8"))
    assert tj["normalizer"] is None
    assert tj["pre_tokenizer"] == {"type": "ByteLevel", "add_prefix_space": False,
                                   "trim_offsets": True, "use_regex": True}
    assert tj["decoder"] == {"type": "ByteLevel", "add_prefix_space": True,
                             "trim_offsets": True, "use_regex": True}
    assert tj["model"]["merges"] == ["a b", "Ġ a"]
    assert tj["model"]["unk_token"] is None
    added = {a["content"]: a["id"] for a in tj["added_tokens"]}
    assert added["<|endoftext|>"] == ids["<|endoftext|>"]
    assert added["<|im_end|>"] == ids["<|im_end|>"]
    assert added["<|im_start|>"] == ids["<|im_start|>"]
    conf = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert conf["model_type"] == "qwen2"
    assert conf["bos_token_id"] == ids["<|endoftext|>"]
    assert conf["eos_token_id"] == ids["<|im_end|>"]

    pytest.importorskip("tokenizers")
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    tk = Tokenizer.from_file(str(out / "tokenizer.json"))
    enc = tk.encode("ab a")
    assert enc.tokens == ["ab", "Ġa"] and enc.ids == [i_ab, i_ga]
    assert tk.decode(enc.ids) == "ab a"
    enc_s = tk.encode("<|im_start|>ab<|im_end|>")
    assert enc_s.ids == [ids["<|im_start|>"], i_ab, ids["<|im_end|>"]]
    assert tk.decode(enc_s.ids, skip_special_tokens=True) == "ab"

    at = AutoTokenizer.from_pretrained(str(out))
    e = at("ab a", add_special_tokens=False)
    assert e["input_ids"] == [i_ab, i_ga]
    assert at.decode(e["input_ids"]) == "ab a"
    e2 = at("<|im_start|>ab<|im_end|>", add_special_tokens=False)
    assert e2["input_ids"] == [ids["<|im_start|>"], i_ab, ids["<|im_end|>"]]
    assert at.decode(e2["input_ids"], skip_special_tokens=True) == "ab"


# ---------------------------------------------------------------------------
# no tokenizer / empty TOK
# ---------------------------------------------------------------------------
def test_hf_export_without_tok_writes_no_fake_tokenizer(tmp_path):
    tgp = _make_tg(tmp_path, tokens=None)
    with tg4.TG4(tgp) as r:
        assert r.tokenizer() == ([], [], [])
    out = tmp_path / "hf_no_tok"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        info = tg_export_hf_dir(tgp, str(out))
    msgs = [str(w.message) for w in caught]
    assert any("无 TOK" in m or "tokens 为空" in m for m in msgs), msgs
    ti = info["tokenizer"]
    assert ti["written"] is False
    assert ti["tokenizer"] is None and ti["tokenizer_config"] is None
    assert ti["special_tokens_map"] is None
    assert "TOK" in ti["reason"]
    assert info["warnings"] and any("无 TOK" in w for w in info["warnings"])
    assert sorted(os.listdir(out)) == ["config.json", "model.safetensors"]
    conf = json.loads((out / "config.json").read_text(encoding="utf-8"))
    for k in ("bos_token_id", "eos_token_id", "pad_token_id"):
        assert k not in conf


def test_hf_export_without_tok_removes_stale_tokenizer_files(tmp_path):
    tgp = _make_tg(tmp_path, tokens=None)
    out = tmp_path / "hf_existing"
    out.mkdir()
    stale = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]
    for fn in stale:
        (out / fn).write_text("{\"stale\": true}", encoding="utf-8")
    (out / "keep.txt").write_text("keep", encoding="utf-8")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        info = tg_export_hf_dir(tgp, str(out))
    msgs = [str(w.message) for w in caught]
    assert any("旧的 tokenizer" in m for m in msgs), msgs
    assert any("旧的 tokenizer" in w for w in info["warnings"])
    for fn in stale:
        assert not (out / fn).exists()
    assert (out / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert (out / "config.json").is_file() and (out / "model.safetensors").is_file()
    assert info["tokenizer"]["written"] is False


def test_hf_export_write_failure_leaves_no_partial_files(tmp_path, monkeypatch):
    from tgai_go.train import tg_bridge as tb

    tgp = _make_tg(tmp_path, tokens=RAW_TOKENS, merges=RAW_MERGES, vocab=64,
                   name="ok.tg")

    def _boom(path, tensors, metadata=None):
        with open(path, "wb") as f:
            f.write(b"partial-safetensors")
        raise RuntimeError("simulated disk full")

    monkeypatch.setattr(tb, "_write_safetensors", _boom)
    out = tmp_path / "hf_fail"
    with pytest.raises(RuntimeError, match="simulated disk full"):
        tg_export_hf_dir(tgp, str(out))
    assert not out.exists()

    out2 = tmp_path / "hf_fail_existing"
    out2.mkdir()
    (out2 / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(RuntimeError, match="simulated disk full"):
        tg_export_hf_dir(tgp, str(out2))
    assert (out2 / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert sorted(p.name for p in out2.iterdir()) == ["keep.txt"]


def test_hf_export_rejects_explicit_special_id_when_tokens_empty(tmp_path):
    tgp = _make_tg(tmp_path, tokens=None)
    out = tmp_path / "hf_bad_ids"
    with pytest.raises(ValueError, match="tokens 为空"):
        tg_export_hf_dir(tgp, str(out), pad_id=0)
    assert not out.exists()


def test_hf_export_rejects_out_of_range_explicit_special_id(tmp_path):
    _tgp, _out, _info, _caught = _export_raw(tmp_path)
    tgp = str(tmp_path / "tiny.tg")
    out = tmp_path / "hf_bad_id2"
    with pytest.raises(ValueError, match="越界"):
        tg_export_hf_dir(tgp, str(out), bos_id=999)
    assert not out.exists()


# ---------------------------------------------------------------------------
# tokenizer fidelity limitations / edge cases
# ---------------------------------------------------------------------------
def test_hf_tokenizer_skips_bad_merges_and_reports_duplicates(tmp_path):
    tokens = list(RAW_TOKENS)
    tokens[63] = tokens[39]              # duplicate string -> only first id kept
    merges = (list(RAW_MERGES[:1]) + [(0, 999),          # out-of-range id
                                      (RAW_IDS["t00"], RAW_IDS["t01"]),  # concat not in vocab
                                      (RAW_IDS["▁"], RAW_IDS["你"])])     # duplicate pair
    tgp = _make_tg(tmp_path, tokens=tokens, merges=merges, vocab=64,
                   name="dup.tg")
    out = tmp_path / "hf_dup"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        info = tg_export_hf_dir(tgp, str(out))
    ti = info["tokenizer"]
    assert ti["written"] is True
    assert ti["n_tokens"] == 64 and ti["n_vocab"] == 63
    assert ti["n_merges"] == 1
    assert ti["n_skipped_merges"] == 2
    assert ti["n_duplicate_merges"] == 1
    assert ti["n_duplicate_tokens"] == 1
    lim = "\n".join(ti["limitations"])
    assert "重复 token" in lim and "merge" in lim
    msgs = [str(w.message) for w in caught]
    assert any("重复 token" in m for m in msgs), msgs
    assert any("merge" in m for m in msgs), msgs
    tj = json.loads((out / "tokenizer.json").read_text(encoding="utf-8"))
    assert tj["model"]["vocab"]["你好"] == 39
    assert len(tj["model"]["vocab"]) == 63
    assert tj["model"]["merges"] == ["▁ 你"]


def test_hf_tokenizer_lexicon_and_byte_fallback_limitations():
    tokens = ["<pad>", "<unk>", "<bos>", "<eos>", "<b0>", "<b1>", "你好", "世界"]
    header = {"pad_id": 0, "bos_id": 2, "eos_id": 3, "unk_id": 1}
    payloads, info = _build_hf_tokenizer(tokens, [], header, max_seq=16)
    assert info["written"] is True and info["style"] == "char_bpe"
    assert info["merges_format"] == "strings" and info["n_merges"] == 0
    assert payloads["tokenizer.json"]["decoder"] == {"type": "Fuse"}
    lim = "\n".join(info["limitations"])
    assert "最长匹配" in lim, lim
    assert "字节回退" in lim, lim
    # <bN> tokens are data, not special added tokens
    added = {a["content"]: a for a in payloads["tokenizer.json"]["added_tokens"]}
    assert "<b0>" not in added and "<b1>" not in added
    assert set(added) == {"<pad>", "<unk>", "<bos>", "<eos>"}
    assert payloads["tokenizer_config.json"]["model_max_length"] == 16


def test_hf_tokenizer_all_empty_tokens_is_not_written():
    payloads, info = _build_hf_tokenizer(
        ["", "", ""], [], {"pad_id": 0, "bos_id": 0, "eos_id": 0, "unk_id": 0})
    assert payloads is None
    assert info["written"] is False and info["n_vocab"] == 0
    assert any("全为空" in w for w in info["warnings"])


def test_hf_tokenizer_all_zero_header_uses_token_names_not_token0():
    tokens = ["<unk>", "<s>", "</s>", "a", "b", "ab"]
    header = {"pad_id": 0, "bos_id": 0, "eos_id": 0, "unk_id": 0}
    payloads, info = _build_hf_tokenizer(tokens, [(3, 4)], header)
    assert info["special_ids"] == {"pad": None, "bos": 1, "eos": 2, "unk": 0}
    assert info["special_sources"] == {"pad": None, "bos": "token_name",
                                       "eos": "token_name", "unk": "token_name"}
    assert info["special_tokens"]["pad"] is None
    assert any("全为 0" in w for w in info["warnings"])
    tc = payloads["tokenizer_config.json"]
    assert tc["bos_token"] == "<s>" and tc["eos_token"] == "</s>"
    assert tc["unk_token"] == "<unk>" and "pad_token" not in tc
    assert payloads["tokenizer.json"]["model"]["unk_token"] == "<unk>"


def test_hf_tokenizer_literal_whitespace_tokens_use_pair_merges():
    tokens = ["<pad>", "<unk>", "<bos>", "<eos>", " ", "a", " b", "  ", "ab", " a", "ba"]
    ids = {t: i for i, t in enumerate(tokens)}
    merges = [(ids[" "], ids["a"]), (ids[" "], ids[" "])]
    header = {"pad_id": 0, "bos_id": 2, "eos_id": 3, "unk_id": 1}
    payloads, info = _build_hf_tokenizer(tokens, merges, header)
    assert info["merges_format"] == "pairs"
    tj = payloads["tokenizer.json"]
    assert tj["model"]["merges"] == [[" ", "a"], [" ", " "]]
    assert tj["normalizer"] is None and tj["pre_tokenizer"] is None
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer
    tk = Tokenizer.from_str(json.dumps(tj, ensure_ascii=False))
    enc = tk.encode(" a  ")
    assert enc.tokens == [" a", "  "]
    assert enc.ids == [ids[" a"], ids["  "]]
    assert tk.decode(enc.ids) == " a  "


def test_hf_tokenizer_explicit_override_wins():
    tokens = ["<pad>", "<unk>", "<bos>", "<eos>", "x", "y"]
    header = {"pad_id": 0, "bos_id": 2, "eos_id": 3, "unk_id": 1}
    payloads, info = _build_hf_tokenizer(
        tokens, [], header, explicit={"bos": 4, "pad": None})
    assert info["special_ids"]["bos"] == 4
    assert info["special_sources"]["bos"] == "explicit"
    assert info["special_tokens"]["bos"] == "x"
    assert payloads["tokenizer_config.json"]["bos_token"] == "x"
    assert payloads["tokenizer.json"]["model"]["unk_token"] == "<unk>"
    with pytest.raises(ValueError, match="越界"):
        _build_hf_tokenizer(tokens, [], header, explicit={"eos": 99})
