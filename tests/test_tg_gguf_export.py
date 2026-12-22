# -*- coding: utf-8 -*-
"""R63 / M1: TG4 → GGUF v3 writer roundtrip via existing GGUFReader (dense llama)."""
import os
import struct
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, os.path.join(REPO, "tools"))

from tgai_go import tg4  # noqa: E402
from tgai_go.train import export as E  # noqa: E402
from tgai_go.train import tg_export_gguf, orv_to_hf_name  # noqa: E402
from tgai_go.train import checkpoints as C  # noqa: E402
from tgai_go.train.tg_bridge import _gguf_tensor_name  # noqa: E402
from gguf_to_tg import GGUFReader  # noqa: E402

TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"] + ["<t%d>" % i for i in range(60)]


def _dense_tensors():
    rng = np.random.default_rng(0)
    D, NH, KV, FF, V, L = 32, 4, 2, 64, 64, 2
    DH = D // NH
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


def _make_tg(tmp_path, names=None, qwen2=False):
    tensors = _dense_tensors()
    if qwen2:
        rng = np.random.default_rng(99)
        for i in range(2):
            p = "blocks.%d." % i
            tensors[p + "attn.q_proj.bias"] = rng.normal(0, .01, (32,)).astype(np.float32)
            tensors[p + "attn.k_proj.bias"] = rng.normal(0, .01, (16,)).astype(np.float32)
            tensors[p + "attn.v_proj.bias"] = rng.normal(0, .01, (16,)).astype(np.float32)
    if names:
        tensors.update(names)
    wr = E.TGWriter(n_layers=2, d_model=32, n_heads=4, d_ff=64, vocab=len(TOKENS),
                    max_seq=128, n_experts=1, n_activated=1, rope_theta=500000.0,
                    n_kv_heads=2, weight_dtype=tg4.DT_FP32, arch=3 if qwen2 else 1)
    wr.set_tokenizer(TOKENS, merges=[], special_ids=[0, 2, 3, 1])
    tok = wr._tokenizer_bytes()
    cfg = dict(n_layers=2, d_model=32, n_heads=4, head_dim=8, d_ff=64, vocab=len(TOKENS),
               max_seq=128, n_kv_heads=2, n_experts=1, n_activated=1,
               arch=3 if qwen2 else 1,
               weight_dtype=tg4.DT_FP32, rope_theta=500000, pad_id=0, bos_id=2,
               eos_id=3, unk_id=1)
    p = str(tmp_path / "m.tg")
    tg4.write_tg4(p, tensors, cfg, tok=tok, arc={"eps": 1e-5})
    return p


def test_tg_to_gguf_roundtrip_dense_llama(tmp_path):
    tgp = _make_tg(tmp_path)
    out = str(tmp_path / "m.gguf")
    info = tg_export_gguf(tgp, out)
    assert info["arch"] == "llama" and info["n_tensors"] == 21
    r = GGUFReader(out)
    try:
        md = r.metadata
        assert md["general.architecture"] == "llama"
        assert md["llama.block_count"] == 2
        assert md["llama.embedding_length"] == 32
        assert md["llama.feed_forward_length"] == 64
        assert md["llama.attention.head_count"] == 4
        assert md["llama.attention.head_count_kv"] == 2
        assert md["tokenizer.ggml.tokens"] == TOKENS
        assert md["tokenizer.ggml.pre"] == "default"
        assert md["tokenizer.ggml.bos_token_id"] == 2
        assert md["tokenizer.ggml.eos_token_id"] == 3
        cfg = r.get_config()
        assert cfg["n_layers"] == 2 and cfg["d_model"] == 32
        assert cfg["n_heads"] == 4 and cfg["n_kv_heads"] == 2
        assert cfg["vocab_size"] == 64 and cfg["max_seq_len"] == 128
        assert abs(cfg["rope_theta"] - 500000.0) < 1
        assert "token_embd.weight" in r.tensors and "output.weight" in r.tensors
        assert "blk.0.attn_q.weight" in r.tensors and "blk.1.ffn_down.weight" in r.tensors
        # every tensor data round-trips (flat F32) vs load_tg weights
        ck = C.load_tg(tgp)
        expected = {}
        for n, arr in ck.weights.items():
            if ".rope." in n:
                continue
            gn = _gguf_tensor_name(orv_to_hf_name(n))
            if gn:
                expected[gn] = np.ascontiguousarray(arr, np.float32)
        assert set(expected) == set(r.tensors)
        for gn, exp in expected.items():
            info_t = r.tensors[gn]
            # GGUF dims are [ne0,...] = reversed numpy shape
            assert list(info_t["dims"]) == list(reversed(exp.shape)), gn
            raw = r.read_tensor_data(gn)
            got = np.frombuffer(raw, dtype=np.float32)
            np.testing.assert_array_equal(got, exp.reshape(-1), err_msg=gn)
    finally:
        r.close()


def test_tg_to_gguf_rejects_moe(tmp_path):
    tgp = _make_tg(tmp_path, {"blocks.0.ffn.router.weight": np.zeros((4, 32), np.float32)})
    with pytest.raises(NotImplementedError, match="dense GGUF 映射之外"):
        tg_export_gguf(tgp, str(tmp_path / "bad.gguf"))
    assert not (tmp_path / "bad.gguf").exists()


def test_tg_to_gguf_qwen2_bias_metadata(tmp_path):
    tgp = _make_tg(tmp_path, qwen2=True)
    out = str(tmp_path / "q2.gguf")
    info = tg_export_gguf(tgp, out)
    assert info["arch"] == "qwen2"
    assert "blk.0.attn_q.bias" in info["tensors"]
    r = GGUFReader(out)
    try:
        md = r.metadata
        assert md["general.architecture"] == "qwen2"
        assert md["qwen2.attention.head_count_kv"] == 2
        assert md["tokenizer.ggml.pre"] == "qwen2"
        assert "blk.0.attn_k.bias" in r.tensors
        assert r.read_tensor_data("blk.0.attn_q.bias") is not None
    finally:
        r.close()


def test_tg_to_gguf_f16_roundtrip(tmp_path):
    tgp = _make_tg(tmp_path)
    out = str(tmp_path / "m16.gguf")
    info = tg_export_gguf(tgp, out, dtype="f16")
    assert info["dtype"] == "f16" and info["n_tensors"] == 21
    r = GGUFReader(out)
    try:
        assert r.metadata["general.file_type"] == 1
        ck = C.load_tg(tgp)
        expected = {}
        for n, arr in ck.weights.items():
            if ".rope." in n:
                continue
            gn = _gguf_tensor_name(orv_to_hf_name(n))
            if gn:
                is_f32 = ("norm" in gn or gn.endswith(".bias"))
                expected[gn] = (np.asarray(arr, np.float32 if is_f32 else np.float16).reshape(-1),
                                is_f32)
        assert set(r.tensors) == set(expected)
        for gn, (exp, is_f32) in expected.items():
            assert r.tensors[gn]["dtype"] == (0 if is_f32 else 1)
            got = np.frombuffer(r.read_tensor_data(gn),
                                dtype=np.float32 if is_f32 else np.float16)
            np.testing.assert_array_equal(got, exp, err_msg=gn)
        with pytest.raises(ValueError, match="f32.*f16"):
            tg_export_gguf(tgp, str(tmp_path / "bad.gguf"), dtype="q4")
    finally:
        r.close()


def test_tg_to_gguf_q8_0_roundtrip(tmp_path):
    tgp = _make_tg(tmp_path)
    out = str(tmp_path / "m_q8.gguf")
    info = tg_export_gguf(tgp, out, dtype="q8_0")
    assert info["dtype"] == "q8_0"
    r = GGUFReader(out)
    try:
        assert r.metadata["general.file_type"] == 7
        ck = C.load_tg(tgp)
        expected = {}
        for n, arr in ck.weights.items():
            if ".rope." in n:
                continue
            gn = _gguf_tensor_name(orv_to_hf_name(n))
            if gn:
                expected[gn] = np.asarray(arr, np.float32)
        assert set(r.tensors) == set(expected)
        n_q8 = 0
        for gn, arr in expected.items():
            info_t = r.tensors[gn]
            is_q8 = (not ("norm" in gn or gn.endswith(".bias"))) and arr.ndim == 2
            assert info_t["dtype"] == (8 if is_q8 else 0), (gn, info_t["dtype"])
            raw = r.read_tensor_data(gn)
            if not is_q8:
                np.testing.assert_array_equal(np.frombuffer(raw, np.float32), arr.reshape(-1))
                continue
            n_q8 += 1
            blocks = np.frombuffer(raw, np.uint8).reshape(-1, 34)
            d = blocks[:, :2].copy().view("<f2").astype(np.float32).reshape(-1)
            q = blocks[:, 2:].copy().view(np.int8).astype(np.float32)
            deq = (q * d[:, None]).reshape(arr.shape)
            rel = float(np.linalg.norm(deq - arr) / max(1e-9, np.linalg.norm(arr)))
            assert rel < 0.01, (gn, rel)
            amax = float(np.abs(arr).max())
            assert float(np.abs(deq - arr).max()) <= amax / 127.0 + 1e-6
        assert n_q8 > 0
    finally:
        r.close()
