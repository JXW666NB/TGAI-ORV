# -*- coding: utf-8 -*-
"""R54 / M2: LongRoPE scaling parity with HuggingFace transformers."""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
try:
    from transformers import LlamaConfig
    from transformers.modeling_rope_utils import _compute_longrope_parameters
except Exception as exc:
    pytest.skip("transformers 不可用：%s: %s" % (type(exc).__name__, str(exc)[:160]),
                allow_module_level=True)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
from tgai_go.train import qwen as Q  # noqa: E402

DH = 64
SHORT = [1.0 + 0.01 * i for i in range(DH // 2)]
LONG = [2.5 + 0.02 * i for i in range(DH // 2)]


def _hf(case, seq_len):
    kw = dict(case)
    theta = kw.pop("theta")
    rope_parameters = dict(kw, rope_type="longrope", rope_theta=theta)
    cfg = LlamaConfig(hidden_size=DH, num_attention_heads=1, head_dim=DH,
                      max_position_embeddings=max(4096, int(rope_parameters.get(
                          "original_max_position_embeddings", 4096) * 2)),
                      rope_parameters=rope_parameters)
    inv, att = _compute_longrope_parameters(cfg, seq_len=seq_len)
    return inv.numpy(), float(att)


CASES = [
    dict(rope_type="longrope", theta=10000.0, factor=8.0, original_max_position_embeddings=4096,
         short_factor=SHORT, long_factor=LONG),
    dict(rope_type="longrope", theta=1000000.0, factor=16.0,
         original_max_position_embeddings=8192,
         short_factor=SHORT, long_factor=LONG, attention_factor=1.25),
    dict(rope_type="longrope", theta=10000.0, factor=1.0, original_max_position_embeddings=4096,
         short_factor=SHORT, long_factor=LONG),
]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("seq_len", [None, 1024, 4096, 4097, 16384])
def test_longrope_inv_freq_and_attention_match_transformers(case, seq_len):
    s = dict(case)
    theta = float(s.pop("theta"))
    inv, att = Q._longrope_inv_freq_and_scale(DH, theta, s, seq_len=seq_len)
    ref_inv, ref_att = _hf(case, seq_len)
    assert inv.dtype == np.float32 and inv.shape == (DH // 2,)
    np.testing.assert_allclose(inv, ref_inv, rtol=0, atol=1e-7)
    assert abs(att - ref_att) <= 1e-12
    assert np.array_equal(Q.rope_inv_freq(DH, theta, s, seq_len=seq_len), inv)


def test_longrope_rope_tables_use_seq_len_and_attention_factor():
    s = dict(CASES[0])
    theta = float(s.pop("theta"))
    short_inv, att = Q._longrope_inv_freq_and_scale(DH, theta, s, seq_len=128)
    cos_s, sin_s = Q.rope_tables(128, DH, theta, s)       # 128 <= original -> short
    long_inv, _ = Q._longrope_inv_freq_and_scale(DH, theta, s, seq_len=5000)
    cos_l, sin_l = Q.rope_tables(5000, DH, theta, s)      # 5000 > original -> long
    ang_s = np.outer(np.arange(128, dtype=np.float64), short_inv)
    ang_l = np.outer(np.arange(5000, dtype=np.float64), long_inv)
    np.testing.assert_array_equal(cos_s, np.concatenate([np.cos(ang_s) * att] * 2, -1).astype(np.float32))
    np.testing.assert_array_equal(sin_s, np.concatenate([np.sin(ang_s) * att] * 2, -1).astype(np.float32))
    np.testing.assert_array_equal(cos_l, np.concatenate([np.cos(ang_l) * att] * 2, -1).astype(np.float32))
    np.testing.assert_array_equal(sin_l, np.concatenate([np.sin(ang_l) * att] * 2, -1).astype(np.float32))


def test_longrope_validation():
    s = dict(CASES[0]); theta = float(s.pop("theta"))
    with pytest.raises(ValueError, match="original_max_position_embeddings"):
        Q.rope_inv_freq(DH, theta, {"rope_type": "longrope", "short_factor": SHORT,
                                    "long_factor": LONG})
    with pytest.raises(ValueError, match="short/long_factor"):
        Q.rope_inv_freq(DH, theta, {"rope_type": "longrope", "short_factor": [1.0],
                                    "long_factor": LONG, "original_max_position_embeddings": 4096})
    with pytest.raises(ValueError, match="short_factor"):
        Q.rope_inv_freq(DH, theta, {"rope_type": "longrope", "long_factor": LONG,
                                    "original_max_position_embeddings": 4096})
