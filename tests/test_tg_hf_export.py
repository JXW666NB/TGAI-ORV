# -*- coding: utf-8 -*-
"""R53 / M1: TG4 → safetensors / dense HF directory export bridge tests."""
import json
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))

from tgai_go import tg4  # noqa: E402
from tgai_go.train import checkpoints as C  # noqa: E402
from tgai_go.train import tg_export_safetensors, tg_export_hf_dir  # noqa: E402

torch = pytest.importorskip("torch")


def _permute_hf_to_tg(a, nh, dh):
    """Inverse of checkpoints._tg_depermute: make load_tg return the HF tensor."""
    perm = C._tg_perm(nh, dh)
    if a.ndim == 1:
        return np.ascontiguousarray(a.reshape(nh, dh)[:, perm].reshape(-1))
    return np.ascontiguousarray(a.reshape(nh, dh, -1)[:, perm, :].reshape(a.shape))


def _tiny_llama_tg(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(1)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=8, max_position_embeddings=128, rms_norm_eps=1e-5,
                      rope_theta=500000.0, tie_word_embeddings=False,
                      attention_bias=False)
    model = LlamaForCausalLM(cfg).eval()
    sd = model.state_dict()
    tensors = {"token_embedding.weight": sd["model.embed_tokens.weight"].numpy(),
               "final_norm.weight": sd["model.norm.weight"].numpy(),
               "lm_head.weight": sd["lm_head.weight"].numpy()}
    for i in range(2):
        p = "blocks.%d." % i
        tensors[p + "ln1.weight"] = sd["model.layers.%d.input_layernorm.weight" % i].numpy()
        tensors[p + "ln2.weight"] = sd["model.layers.%d.post_attention_layernorm.weight" % i].numpy()
        for hf, ours, nh in (("q_proj", "attn.q_proj", 4), ("k_proj", "attn.k_proj", 2),
                             ("v_proj", "attn.v_proj", None), ("o_proj", "attn.out_proj", None)):
            a = sd["model.layers.%d.self_attn.%s.weight" % (i, hf)].numpy()
            tensors[p + ours + ".weight"] = _permute_hf_to_tg(a, nh, 8) if nh else a
        tensors[p + "ffn.w1.weight"] = sd["model.layers.%d.mlp.gate_proj.weight" % i].numpy()
        tensors[p + "ffn.w2.weight"] = sd["model.layers.%d.mlp.up_proj.weight" % i].numpy()
        tensors[p + "ffn.w3.weight"] = sd["model.layers.%d.mlp.down_proj.weight" % i].numpy()
    tg_path = str(tmp_path / "tiny_llama.tg")
    cfg4 = dict(n_layers=2, d_model=32, n_heads=4, head_dim=8, d_ff=64, vocab=64,
                max_seq=128, n_kv_heads=2, n_experts=1, n_activated=1, arch=1,
                weight_dtype=tg4.DT_FP32, rope_theta=500000.0)
    tg4.write_tg4(tg_path, tensors, cfg4, arc={"eps": 1e-5})
    return tg_path, model


def test_generic_safetensors_export_roundtrip(tmp_path):
    from safetensors.numpy import load_file
    p = str(tmp_path / "x.tg")
    c = dict(n_layers=1, d_model=8, n_heads=1, head_dim=8, d_ff=16, vocab=32,
             max_seq=16, n_kv_heads=1, n_experts=1, n_activated=1, arch=0,
             weight_dtype=tg4.DT_FP32)
    tensors = {"alpha": np.arange(6, dtype=np.float32).reshape(2, 3),
               "beta": np.array([1.5, -2.0], dtype=np.float32)}
    tg4.write_tg4(p, tensors, c)
    out = str(tmp_path / "x.safetensors")
    ret = tg_export_safetensors(p, out, metadata={"run": "unit"})
    assert ret == out and os.path.isfile(out)
    got = load_file(out)
    assert set(got) == set(tensors)
    for k in tensors:
        assert got[k].dtype == tensors[k].dtype
        np.testing.assert_array_equal(got[k], tensors[k])


def test_tg_to_hf_dir_llama_loads_and_matches_logits(tmp_path):
    from transformers import AutoModelForCausalLM
    tg_path, model = _tiny_llama_tg(tmp_path)
    out_dir = str(tmp_path / "hf_out")
    # eps comes from TG4 ARC now (Llama uses 1e-5; not in header)
    info = tg_export_hf_dir(tg_path, out_dir)
    assert info["arch"] == "llama" and info["n_tensors"] == 3 + 2 * 9
    with open(os.path.join(out_dir, "config.json"), encoding="utf-8") as f:
        conf = json.load(f)
    assert conf["model_type"] == "llama" and conf["architectures"] == ["LlamaForCausalLM"]
    assert conf["num_hidden_layers"] == 2 and conf["head_dim"] == 8
    assert conf["num_key_value_heads"] == 2 and conf["rms_norm_eps"] == 1e-5
    assert conf["max_position_embeddings"] == 128

    ref = AutoModelForCausalLM.from_pretrained(out_dir).eval()
    sd0, sd1 = model.state_dict(), ref.state_dict()
    for k in sd0:
        if k in sd1 and sd0[k].shape == sd1[k].shape and k != "rotary_emb.inv_freq":
            assert torch.equal(sd0[k].float(), sd1[k].float()), k
    ids = torch.randint(0, 64, (2, 12), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        a = model(ids).logits.float().numpy()
        b = ref(ids).logits.float().numpy()
    rel = float(np.abs(a - b).max()) / max(1e-9, float(np.abs(a).max()))
    assert rel <= 1e-5, "HF 导出后 logits 不一致 rel=%.2e" % rel


def test_hf_export_rejects_non_dense_tg4(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM
    # Take the dense file and add a router tensor: HF export must refuse, not drop it.
    tg_path, _ = _tiny_llama_tg(tmp_path)
    from tgai_go import tg4 as T4
    r = T4.TG4(tg_path)
    names = r.names()
    tensors = {n: r.get(n) for n in names}
    r.close()
    tensors["blocks.0.ffn.router.weight"] = np.zeros((4, 32), np.float32)
    p2 = str(tmp_path / "moe_like.tg")
    cfg4 = dict(n_layers=2, d_model=32, n_heads=4, head_dim=8, d_ff=64, vocab=64,
                max_seq=128, n_kv_heads=2, n_experts=1, n_activated=1, arch=1,
                weight_dtype=tg4.DT_FP32, rope_theta=500000.0)
    tg4.write_tg4(p2, tensors, cfg4)
    with pytest.raises(NotImplementedError, match="dense HF 映射之外"):
        tg_export_hf_dir(p2, str(tmp_path / "hf_bad"))


def test_tg_to_hf_dir_qwen2_with_qkv_bias(tmp_path):
    """Qwen2 (arch=3, q/k/v biases) end-to-end → AutoModelForCausalLM logits."""
    from transformers import Qwen2Config, Qwen2ForCausalLM, AutoModelForCausalLM
    torch.manual_seed(2)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=8, max_position_embeddings=128, rms_norm_eps=1e-6,
                      rope_theta=1000000.0, attention_bias=True, tie_word_embeddings=False)
    model = Qwen2ForCausalLM(cfg).eval()
    sd = model.state_dict()
    t = {"token_embedding.weight": sd["model.embed_tokens.weight"].numpy(),
         "final_norm.weight": sd["model.norm.weight"].numpy(),
         "lm_head.weight": sd["lm_head.weight"].numpy()}
    for i in range(2):
        p = "blocks.%d." % i
        t[p + "ln1.weight"] = sd["model.layers.%d.input_layernorm.weight" % i].numpy()
        t[p + "ln2.weight"] = sd["model.layers.%d.post_attention_layernorm.weight" % i].numpy()
        for hf, ours, nh in (("q_proj", "attn.q_proj", 4), ("k_proj", "attn.k_proj", 2),
                             ("v_proj", "attn.v_proj", None), ("o_proj", "attn.out_proj", None)):
            a = sd["model.layers.%d.self_attn.%s.weight" % (i, hf)].numpy()
            t[p + ours + ".weight"] = _permute_hf_to_tg(a, nh, 8) if nh else a
            bk = "model.layers.%d.self_attn.%s.bias" % (i, hf)
            if bk in sd:
                b = sd[bk].numpy()
                t[p + ours + ".bias"] = _permute_hf_to_tg(b, nh, 8) if nh else b
        t[p + "ffn.w1.weight"] = sd["model.layers.%d.mlp.gate_proj.weight" % i].numpy()
        t[p + "ffn.w2.weight"] = sd["model.layers.%d.mlp.up_proj.weight" % i].numpy()
        t[p + "ffn.w3.weight"] = sd["model.layers.%d.mlp.down_proj.weight" % i].numpy()
    tgp = str(tmp_path / "qwen2.tg")
    tg4.write_tg4(tgp, t, dict(n_layers=2, d_model=32, n_heads=4, head_dim=8, d_ff=64,
                               vocab=64, max_seq=128, n_kv_heads=2, n_experts=1, n_activated=1,
                               arch=3, weight_dtype=tg4.DT_FP32, rope_theta=1000000))
    out = str(tmp_path / "qwen2_hf")
    info = tg_export_hf_dir(tgp, out)
    assert info["arch"] == "qwen2" and info["n_tensors"] == 27
    ref = AutoModelForCausalLM.from_pretrained(out).eval()
    ids = torch.randint(0, 64, (2, 10), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        a = model(ids).logits.float().numpy()
        b = ref(ids).logits.float().numpy()
    rel = float(np.abs(a - b).max()) / max(1e-9, float(np.abs(a).max()))
    assert rel <= 1e-5, "Qwen2 HF 导出 logits 不一致 rel=%.2e" % rel


def test_tg_to_hf_dir_qwen3_with_qk_norm(tmp_path):
    """Qwen3 (q_norm/k_norm, no qkv bias) end-to-end → AutoModelForCausalLM logits."""
    from transformers import Qwen3Config, Qwen3ForCausalLM, AutoModelForCausalLM
    torch.manual_seed(3)
    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=8, max_position_embeddings=128, rms_norm_eps=1e-6,
                      rope_theta=1000000.0, attention_bias=False, tie_word_embeddings=False)
    model = Qwen3ForCausalLM(cfg).eval()
    sd = model.state_dict()
    t = {"token_embedding.weight": sd["model.embed_tokens.weight"].numpy(),
         "final_norm.weight": sd["model.norm.weight"].numpy(),
         "lm_head.weight": sd["lm_head.weight"].numpy()}

    def pq(a, nh):
        p = C._tg_perm(nh, 8)
        if a.ndim == 1:
            return np.ascontiguousarray(a.reshape(nh, 8)[:, p].reshape(a.shape))
        return np.ascontiguousarray(a.reshape(nh, 8, -1)[:, p, :].reshape(a.shape))

    for i in range(2):
        p = "blocks.%d." % i
        t[p + "ln1.weight"] = sd["model.layers.%d.input_layernorm.weight" % i].numpy()
        t[p + "ln2.weight"] = sd["model.layers.%d.post_attention_layernorm.weight" % i].numpy()
        for hf, ours, nh in (("q_proj", "attn.q_proj", 4), ("k_proj", "attn.k_proj", 2),
                             ("v_proj", "attn.v_proj", None), ("o_proj", "attn.out_proj", None)):
            a = sd["model.layers.%d.self_attn.%s.weight" % (i, hf)].numpy()
            t[p + ours + ".weight"] = pq(a, nh) if nh else a
        for hf, ours in (("q_norm", "attn.q_norm"), ("k_norm", "attn.k_norm")):
            a = sd["model.layers.%d.self_attn.%s.weight" % (i, hf)].numpy()
            t[p + ours + ".weight"] = pq(a, 1)  # q/k norm is per-head (nh=1 depermute)
        t[p + "ffn.w1.weight"] = sd["model.layers.%d.mlp.gate_proj.weight" % i].numpy()
        t[p + "ffn.w2.weight"] = sd["model.layers.%d.mlp.up_proj.weight" % i].numpy()
        t[p + "ffn.w3.weight"] = sd["model.layers.%d.mlp.down_proj.weight" % i].numpy()
    tgp = str(tmp_path / "qwen3.tg")
    tg4.write_tg4(tgp, t, dict(n_layers=2, d_model=32, n_heads=4, head_dim=8, d_ff=64,
                               vocab=64, max_seq=128, n_kv_heads=2, n_experts=1, n_activated=1,
                               arch=3, weight_dtype=tg4.DT_FP32, rope_theta=1000000))
    out = str(tmp_path / "qwen3_hf")
    info = tg_export_hf_dir(tgp, out)
    assert info["arch"] == "qwen3" and info["n_tensors"] == 25
    ref = AutoModelForCausalLM.from_pretrained(out).eval()
    ids = torch.randint(0, 64, (2, 10), generator=torch.Generator().manual_seed(6))
    with torch.no_grad():
        a = model(ids).logits.float().numpy()
        b = ref(ids).logits.float().numpy()
    rel = float(np.abs(a - b).max()) / max(1e-9, float(np.abs(a).max()))
    assert rel <= 1e-5, "Qwen3 HF 导出 logits 不一致 rel=%.2e" % rel
