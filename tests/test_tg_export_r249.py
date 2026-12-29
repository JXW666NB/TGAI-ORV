# -*- coding: utf-8 -*-
"""R249: MoE export boundaries + bf16 / numpy-scalar / PKL-fallback strictness.

Covers:
* HF dir export and GGUF export reject MoE at three levels - tensor names,
  TG4 header n_experts/n_activated, ARC moe declaration - and unknown arch
  codes, BEFORE creating out_dir / opening the output file (no partial config);
* tg_save safe-OBJ lossless roundtrip for numpy scalars + 0-d ndarray (no more
  silent auto-PKL downgrade);
* tg_save auto-PKL downgrade emits UserWarning + ARC auto_pickle/fallback_reason,
  strict=True refuses it without writing a file;
* torch.bfloat16 -> float32 is never silent: to_numpy_tree / pt_to_tg /
  tg_save record structured limitations (path/from/to/lossless) in
  ARC.limitations + UserWarning, strict=True raises TypeError and writes
  nothing; values are exact in fp32, dtype tag is the documented loss.
"""
import os
import sys
import warnings

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))

from tgai_go import tg4  # noqa: E402
from tgai_go.train import export as E  # noqa: E402
from tgai_go.train import tg_export_hf_dir, tg_export_gguf  # noqa: E402
from tgai_go.train import tg_archive as A  # noqa: E402
from tgai_go.train import tg_pt as TP  # noqa: E402
from tgai_go.train import tg_save, tg_load, tg_inspect  # noqa: E402


class _Custom:
    def __init__(self, x):
        self.x = x


# ---------------------------------------------------------------------------
# tiny dense TG4 helper (same shape as tests/test_tg_gguf_export.py)
# ---------------------------------------------------------------------------
def _tokens64():
    return ["<pad>", "<unk>", "<bos>", "<eos>"] + ["t%02d" % i for i in range(60)]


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


def _make_tg(tmp_path, *, tokens=True, vocab=64, n_experts=1, n_activated=1,
             arch=1, arc=None, extra_tensors=None, name="m.tg"):
    path = str(tmp_path / name)
    tensors = _dense_tensors(vocab)
    if extra_tensors:
        tensors.update(extra_tensors)
    tok_blob = None
    if tokens:
        toks = _tokens64() if tokens is True else list(tokens)
        wr = E.TGWriter(n_layers=2, d_model=32, n_heads=4, d_ff=64, vocab=vocab,
                        max_seq=128, n_experts=n_experts, n_activated=n_activated,
                        rope_theta=500000.0, n_kv_heads=2, weight_dtype=tg4.DT_FP32,
                        arch=arch)
        wr.set_tokenizer(toks, merges=[], special_ids=[0, 0, 0, 0])
        tok_blob = wr._tokenizer_bytes()
    cfg = dict(n_layers=2, d_model=32, n_heads=4, head_dim=8, d_ff=64, vocab=vocab,
               max_seq=128, n_kv_heads=2, n_experts=n_experts, n_activated=n_activated,
               arch=arch, weight_dtype=tg4.DT_FP32, rope_theta=500000,
               pad_id=0, bos_id=2, eos_id=3, unk_id=1)
    tg4.write_tg4(path, tensors, cfg, tok=tok_blob,
                  arc=arc if arc is not None else {"eps": 1e-5})
    return path


# ---------------------------------------------------------------------------
# MoE / arch boundaries
# ---------------------------------------------------------------------------
def test_hf_export_rejects_moe_header_before_creating_out_dir(tmp_path):
    tgp = _make_tg(tmp_path, n_experts=4, n_activated=2, name="moe_header.tg")
    out = tmp_path / "hf_moe_header"
    with pytest.raises(NotImplementedError, match="MoE"):
        tg_export_hf_dir(tgp, str(out))
    assert not out.exists()


def test_hf_export_rejects_moe_arc_before_creating_out_dir(tmp_path):
    tgp = _make_tg(tmp_path, arc={"eps": 1e-5, "moe": {"n_experts": 4}},
                   name="moe_arc.tg")
    out = tmp_path / "hf_moe_arc"
    with pytest.raises(NotImplementedError, match="MoE"):
        tg_export_hf_dir(tgp, str(out))
    assert not out.exists()


def test_hf_export_rejects_moe_tensors_without_partial_dir(tmp_path):
    extra = {"blocks.0.moe.gate.weight": np.zeros((4, 32), np.float32),
             "blocks.0.moe.experts.0.w1.weight": np.zeros((64, 32), np.float32),
             "blocks.0.moe._qb_bias": np.zeros((4,), np.float32)}
    tgp = _make_tg(tmp_path, extra_tensors=extra, name="moe_tensors.tg")
    out = tmp_path / "hf_moe_tensors"
    with pytest.raises(NotImplementedError, match="dense HF 映射之外"):
        tg_export_hf_dir(tgp, str(out))
    assert not out.exists()


def test_hf_export_moe_rejection_leaves_existing_out_dir_untouched(tmp_path):
    tgp = _make_tg(tmp_path, n_experts=4, n_activated=2, name="moe_existing.tg")
    out = tmp_path / "existing"
    out.mkdir()
    (out / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(NotImplementedError, match="MoE"):
        tg_export_hf_dir(tgp, str(out))
    assert (out / "keep.txt").read_text(encoding="utf-8") == "keep"
    for fn in ("config.json", "model.safetensors", "tokenizer.json",
               "tokenizer_config.json", "special_tokens_map.json"):
        assert not (out / fn).exists(), fn


def test_gguf_export_rejects_moe_header_before_opening_output(tmp_path):
    tgp = _make_tg(tmp_path, n_experts=2, n_activated=1, name="moe_gguf_h.tg")
    out = tmp_path / "moe_h.gguf"
    with pytest.raises(NotImplementedError, match="MoE"):
        tg_export_gguf(tgp, str(out))
    assert not out.exists()


def test_gguf_export_rejects_moe_arc_before_opening_output(tmp_path):
    tgp = _make_tg(tmp_path, arc={"moe": True}, name="moe_gguf_arc.tg")
    out = tmp_path / "moe_arc.gguf"
    with pytest.raises(NotImplementedError, match="MoE"):
        tg_export_gguf(tgp, str(out))
    assert not out.exists()


def test_gguf_export_rejects_moe_tensors_before_opening_output(tmp_path):
    extra = {"blocks.0.moe.gate.weight": np.zeros((4, 32), np.float32),
             "blocks.0.moe._qb_bias": np.zeros((4,), np.float32)}
    tgp = _make_tg(tmp_path, extra_tensors=extra, name="moe_gguf_t.g")
    out = tmp_path / "moe_t.gguf"
    with pytest.raises(NotImplementedError, match="dense GGUF 映射之外"):
        tg_export_gguf(tgp, str(out))
    assert not out.exists()


def test_hf_and_gguf_reject_unknown_arch_code_before_writing(tmp_path):
    tgp = _make_tg(tmp_path, arch=7, name="arch7.tg")
    hf_out = tmp_path / "hf_arch7"
    gg_out = tmp_path / "arch7.gguf"
    with pytest.raises(NotImplementedError, match="arch code"):
        tg_export_hf_dir(tgp, str(hf_out))
    assert not hf_out.exists()
    with pytest.raises(NotImplementedError, match="arch code"):
        tg_export_gguf(tgp, str(gg_out))
    assert not gg_out.exists()


def test_hf_and_gguf_reject_mistral_arch_code_before_writing(tmp_path):
    tgp = _make_tg(tmp_path, arch=2, name="mistral.tg")
    hf_out = tmp_path / "hf_mistral"
    gg_out = tmp_path / "mistral.gguf"
    with pytest.raises(NotImplementedError, match="arch code"):
        tg_export_hf_dir(tgp, str(hf_out))
    assert not hf_out.exists()
    with pytest.raises(NotImplementedError, match="arch code"):
        tg_export_gguf(tgp, str(gg_out))
    assert not gg_out.exists()


# ---------------------------------------------------------------------------
# numpy scalars / 0-d arrays / auto-PKL strictness
# ---------------------------------------------------------------------------
def test_tg_save_numpy_scalars_and_zero_dim_stay_safe_and_lossless(tmp_path):
    obj = {
        "f32": np.float32(1.5), "f64": np.float64(-2.25), "f16": np.float16(0.5),
        "i64": np.int64(-2 ** 40 - 3), "i32": np.int32(7), "u8": np.uint8(255),
        "b": np.bool_(True), "s": np.str_("xy"), "c": np.complex64(1 + 2j),
        "zero_d": np.array(3.25, dtype=np.float32),
        "nested": [np.array([1, -5], dtype=np.int64), np.float32(-0.5)],
        "plain": {"a": 1, "b": 2.5, "c": None, "d": b"xy"},
    }
    p = str(tmp_path / "scalars.tg")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tg_save(p, obj, allow_objects=False, strict=True)
    assert [str(w.message) for w in caught if issubclass(w.category, UserWarning)] == []
    inf = tg_inspect(p)
    assert inf["mode"] == "safe" and inf["requires_objects"] is False
    assert inf["has_pickle"] is False and inf["has_obj"] is True
    assert inf["limitations"] == [] and inf["auto_pickle"] is False
    assert inf["metadata"] == {}

    out = tg_load(p)
    for k in ("f32", "f64", "f16", "i64", "i32", "u8", "b", "s", "c"):
        got = out[k]
        assert isinstance(got, np.generic), (k, type(got))
        assert got.dtype == obj[k].dtype, k
        assert got == obj[k], k
    assert isinstance(out["zero_d"], np.ndarray)
    assert out["zero_d"].shape == () and out["zero_d"].dtype == np.float32
    assert float(out["zero_d"]) == 3.25
    assert isinstance(out["nested"][1], np.float32)
    assert out["nested"][0].dtype == np.int64
    assert out["plain"] == obj["plain"]


def test_tg_save_auto_pickle_warns_and_strict_refuses(tmp_path):
    p = str(tmp_path / "auto_pkl.tg")
    with pytest.warns(UserWarning, match="PKL"):
        tg_save(p, {"x": _Custom(3)})
    inf = tg_inspect(p)
    assert inf["mode"] == "pickle" and inf["requires_objects"] is True
    assert inf["auto_pickle"] is True
    assert "_Custom" in (inf["fallback_reason"] or "")
    assert inf["limitations"] == []
    with pytest.raises(TypeError, match="allow_objects=True"):
        tg_load(p)

    p_strict = str(tmp_path / "strict_pkl.tg")
    with pytest.raises(TypeError, match="strict"):
        tg_save(p_strict, {"x": _Custom(3)}, strict=True)
    assert not os.path.exists(p_strict)
    assert not os.path.exists(p_strict + ".tmp")

    p_forced = str(tmp_path / "forced_pkl.tg")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tg_save(p_forced, {"x": _Custom(3)}, allow_objects=True)
    assert [str(w.message) for w in caught if issubclass(w.category, UserWarning)] == []
    inf2 = tg_inspect(p_forced)
    assert inf2["mode"] == "pickle" and inf2["auto_pickle"] is False

    p_refuse = str(tmp_path / "refuse.tg")
    with pytest.raises(TypeError):
        tg_save(p_refuse, {"x": _Custom(3)}, allow_objects=False)
    assert not os.path.exists(p_refuse)


def test_tg_save_optimizer_numpy_scalars_are_safe(tmp_path):
    p = str(tmp_path / "opt_scalars.tg")
    tg_save(p, {"w": np.ones(4, np.float32)},
            optimizer={"t": np.int64(5), "beta": np.float32(0.9),
                       "m": np.zeros(4, np.float32)})
    assert tg_inspect(p)["mode"] == "safe"
    obj, opt = tg_load(p, with_optimizer=True)
    assert opt["t"].dtype == np.int64 and int(opt["t"]) == 5
    assert opt["beta"].dtype == np.float32
    np.testing.assert_array_equal(opt["m"], np.zeros(4, np.float32))


# ---------------------------------------------------------------------------
# torch.bfloat16 limitations (skipped when torch is absent)
# ---------------------------------------------------------------------------
def test_to_numpy_tree_bf16_limitations_warning_and_strict():
    torch = pytest.importorskip("torch")
    t = torch.tensor([1.5, -2.25, 0.1], dtype=torch.bfloat16)
    expected = t.float().numpy()
    lims = []
    out = TP.to_numpy_tree({"w": t, "nested": [t]}, limitations=lims)
    assert out["w"].dtype == np.float32
    np.testing.assert_array_equal(out["w"], expected)
    assert [x["path"] for x in lims] == ["$.w", "$.nested[0]"]
    for note in lims:
        assert note["kind"] == "dtype_downgrade"
        assert note["from"] == "torch.bfloat16" and note["to"] == "float32"
        assert note["lossless"] is False
    with pytest.raises(TypeError, match="bfloat16"):
        TP.to_numpy_tree({"w": t}, limitations=[], strict=True)
    with pytest.warns(UserWarning, match="bfloat16"):
        out2 = TP.to_numpy_tree({"w": t})
    np.testing.assert_array_equal(out2["w"], expected)
    # numpy scalars pass through unchanged in to_numpy_tree
    assert isinstance(TP.to_numpy_tree({"s": np.float32(1.5)})["s"], np.float32)


def test_tg_save_torch_bf16_direct_is_safe_with_limitations(tmp_path):
    torch = pytest.importorskip("torch")
    t = torch.tensor([1.5, -2.25], dtype=torch.bfloat16)
    u = torch.tensor([0.5, 4.0], dtype=torch.bfloat16)   # distinct object: own path
    expected = t.float().numpy()
    p = str(tmp_path / "bf16_direct.tg")
    with pytest.warns(UserWarning, match="bfloat16"):
        tg_save(p, {"w": t, "nested": [u]})
    inf = tg_inspect(p)
    assert inf["mode"] == "safe"          # previously silently fell back to PKL
    assert inf["requires_objects"] is False and inf["has_pickle"] is False
    assert inf["auto_pickle"] is False
    assert [x["path"] for x in inf["limitations"]] == ["$.w", "$.nested[0]"]
    obj = tg_load(p)
    assert obj["w"].dtype == np.float32
    np.testing.assert_array_equal(obj["w"], expected)
    np.testing.assert_array_equal(obj["nested"][0], u.float().numpy())

    p_strict = str(tmp_path / "bf16_strict.tg")
    with pytest.raises(TypeError, match="strict"):
        tg_save(p_strict, {"w": t}, strict=True)
    assert not os.path.exists(p_strict)
    assert not os.path.exists(p_strict + ".tmp")

    # torch.nn.Parameter is a Tensor subclass -> also safe-encoded (not PKL)
    p_param = str(tmp_path / "bf16_param.tg")
    param = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
    with pytest.warns(UserWarning, match="bfloat16"):
        tg_save(p_param, {"p": param})
    infp = tg_inspect(p_param)
    assert infp["mode"] == "safe" and infp["auto_pickle"] is False
    assert infp["limitations"][0]["path"] == "$.p"
    np.testing.assert_array_equal(tg_load(p_param)["p"], np.ones(2, np.float32))


def test_pt_to_tg_bf16_records_limitations_and_warns(tmp_path):
    torch = pytest.importorskip("torch")
    t = torch.tensor([1.5, -2.25, 0.1], dtype=torch.bfloat16)
    expected = t.float().numpy()
    pt = str(tmp_path / "bf16.pt")
    tg = str(tmp_path / "bf16.tg")
    torch.save({"w": t, "nested": [torch.ones(2, dtype=torch.bfloat16)],
                "step": torch.tensor(3, dtype=torch.int64), "name": "x"}, pt)
    with pytest.warns(UserWarning, match="bfloat16"):
        TP.pt_to_tg(pt, tg)
    inf = tg_inspect(tg)
    assert inf["mode"] == "safe" and inf["requires_objects"] is False
    assert inf["metadata"] == {}
    assert [x["path"] for x in inf["limitations"]] == ["$.w", "$.nested[0]"]
    for note in inf["limitations"]:
        assert note["kind"] == "dtype_downgrade"
        assert note["from"] == "torch.bfloat16" and note["to"] == "float32"
        assert note["lossless"] is False

    obj = tg_load(tg)
    assert obj["w"].dtype == np.float32
    np.testing.assert_array_equal(obj["w"], expected)
    np.testing.assert_array_equal(obj["nested"][0], np.ones(2, np.float32))
    assert obj["step"].shape == () and obj["step"].dtype == np.int64
    assert int(obj["step"]) == 3 and obj["name"] == "x"

    pt2 = str(tmp_path / "bf16_back.pt")
    TP.tg_to_pt(tg, pt2)
    back = torch.load(pt2, weights_only=True)
    assert back["w"].dtype == torch.float32        # documented dtype loss
    assert torch.equal(back["w"], torch.from_numpy(expected))
    assert back["step"].shape == () and back["step"].dtype == torch.int64
    assert back["name"] == "x"

    tg_strict = str(tmp_path / "bf16_strict.tg")
    with pytest.raises(TypeError, match="bfloat16"):
        TP.pt_to_tg(pt, tg_strict, strict=True)
    assert not os.path.exists(tg_strict)


def test_tg_pt_to_tg_plain_torch_roundtrip_has_no_limitations(tmp_path):
    torch = pytest.importorskip("torch")
    pt = str(tmp_path / "plain.pt")
    tg = str(tmp_path / "plain.tg")
    torch.save({"w": torch.arange(6, dtype=torch.float32).reshape(2, 3),
                "step": torch.tensor(4, dtype=torch.int64), "name": "x"}, pt)
    TP.pt_to_tg(pt, tg)
    inf = tg_inspect(tg)
    assert inf["mode"] == "safe" and inf["limitations"] == []
    obj = tg_load(tg)
    assert obj["step"].shape == () and int(obj["step"]) == 4
    TP.tg_to_pt(tg, str(tmp_path / "plain_back.pt"))
    back = torch.load(str(tmp_path / "plain_back.pt"), weights_only=True)
    assert back["step"].shape == () and int(back["step"]) == 4
    assert torch.equal(back["w"], torch.arange(6, dtype=torch.float32).reshape(2, 3))
