# -*- coding: utf-8 -*-
"""R53 / M2: YaRN RoPE scaling parity with HuggingFace transformers.

Reference: `transformers.modeling_rope_utils._compute_yarn_parameters` (v5.14.1,
installed locally), using a LlamaConfig with `rope_parameters={'rope_type':'yarn',...}`.
"""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
try:
    from transformers import LlamaConfig
    from transformers.modeling_rope_utils import _compute_yarn_parameters
except Exception as exc:  # environment-only skip (see test_rope_scaling.py)
    pytest.skip("transformers 不可用：%s: %s" % (type(exc).__name__, str(exc)[:160]),
                allow_module_level=True)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
from tgai_go.train import qwen as Q  # noqa: E402


CASES = [
    dict(rope_type="yarn", theta=10000.0, factor=4.0, original_max_position_embeddings=4096),
    dict(rope_type="yarn", theta=1000000.0, factor=8.0, original_max_position_embeddings=32768),
    dict(rope_type="yarn", theta=10000.0, factor=4.0, original_max_position_embeddings=4096,
         beta_fast=16, beta_slow=2, attention_factor=1.23, truncate=False),
    dict(rope_type="yarn", theta=10000.0, factor=8.0, original_max_position_embeddings=8192,
         mscale=1.0, mscale_all_dim=1.0),
    dict(rope_type="yarn", theta=10000.0, factor=4.0, original_max_position_embeddings=2048,
         mscale=0.7, mscale_all_dim=0.4),
]


def _hf_yarn(case):
    kw = dict(case)
    theta = kw.pop("theta")
    rope_parameters = dict(kw, rope_theta=theta)
    old = int(rope_parameters["original_max_position_embeddings"])
    factor = float(rope_parameters["factor"])
    cfg = LlamaConfig(
        hidden_size=64, num_attention_heads=1, head_dim=64,
        max_position_embeddings=int(old * factor),
        rope_parameters=rope_parameters,
    )
    inv, att = _compute_yarn_parameters(cfg)
    return inv.numpy(), float(att)


@pytest.mark.parametrize("case", CASES)
def test_yarn_inv_freq_and_scale_match_transformers(case):
    scaling = dict(case)
    theta = float(scaling.pop("theta"))
    inv, att = Q._yarn_inv_freq_and_scale(64, theta, scaling)
    ref_inv, ref_att = _hf_yarn(case)
    assert inv.dtype == np.float32 and inv.shape == (32,)
    assert np.array_equal(inv, ref_inv), "YaRN inv_freq 应与 HF 逐位一致"
    assert att == ref_att
    # public rope_inv_freq returns the same table
    assert np.array_equal(Q.rope_inv_freq(64, theta, scaling), inv)


def test_yarn_rope_tables_apply_attention_factor():
    case = CASES[0]
    scaling = dict(case)
    theta = float(scaling.pop("theta"))
    cos, sin = Q.rope_tables(12, 64, theta, scaling)
    inv, att = Q._yarn_inv_freq_and_scale(64, theta, scaling)
    ang = np.outer(np.arange(12, dtype=np.float64), inv)
    want_c = np.concatenate([np.cos(ang) * att] * 2, axis=-1).astype(np.float32)
    want_s = np.concatenate([np.sin(ang) * att] * 2, axis=-1).astype(np.float32)
    np.testing.assert_array_equal(cos, want_c)
    np.testing.assert_array_equal(sin, want_s)
    assert cos.shape == (12, 64) and sin.shape == (12, 64)


def test_yarn_errors_are_explicit():
    with pytest.raises(ValueError, match="original_max_position_embeddings"):
        Q.rope_inv_freq(64, 10000.0, {"rope_type": "yarn", "factor": 4.0})
    with pytest.raises(ValueError, match="factor"):
        Q.rope_inv_freq(64, 10000.0, {"rope_type": "yarn", "factor": 0,
                                      "original_max_position_embeddings": 4096})
    # non-yarn unsupported types still raise with fix guidance
    for stype in ("longrope", "dynamic", "mrope"):
        with pytest.raises(ValueError, match="修法"):
            Q.rope_inv_freq(64, 10000.0, {"rope_type": stype, "factor": 4.0})
