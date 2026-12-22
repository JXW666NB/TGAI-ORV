# -*- coding: utf-8 -*-
"""R60 / M2: ALiBi slopes/bias parity with HF BLOOM build_alibi_tensor (CPU)."""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
try:
    from transformers.models.bloom.modeling_bloom import build_alibi_tensor
except Exception as exc:
    pytest.skip("HF BLOOM alibi 参考不可用: %s" % (exc,), allow_module_level=True)
import torch.nn.functional as TF  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402
from tgai_go.train.qwen import alibi_slopes, alibi_bias  # noqa: E402


@pytest.mark.parametrize("nh", [1, 2, 3, 4, 6, 8, 12, 16, 24])
def test_alibi_slopes_match_hf_bloom(nh):
    S = 5
    ref = build_alibi_tensor(torch.ones(1, S, dtype=torch.long), nh, torch.float32).numpy()
    ref_slopes = ref[:, 0, 1] - ref[:, 0, 0]     # slope * (pos 1 - pos 0)
    np.testing.assert_allclose(alibi_slopes(nh), ref_slopes, rtol=0, atol=1e-7)


def test_alibi_bias_structure_and_non_causal():
    H, S = 4, 5
    b = alibi_bias(S, H, causal=True)
    assert b.shape == (H, S, S) and b.dtype == np.float32
    sl = alibi_slopes(H)
    for h in range(H):
        for i in range(S):
            for j in range(S):
                if j > i:
                    assert b[h, i, j] == -1e9
                else:
                    np.testing.assert_allclose(b[h, i, j], -sl[h] * (i - j), atol=1e-8)
    nc = alibi_bias(S, H, causal=False)
    assert float(nc[:, np.triu_indices(S, 1)[0], np.triu_indices(S, 1)[1]].max()) <= 0.0
    with pytest.raises(ValueError):
        alibi_slopes(0)
    with pytest.raises(ValueError):
        alibi_bias(0, 2)


def test_alibi_bias_works_as_sdpa_additive_mask():
    rng = np.random.default_rng(0)
    H, S, D = 2, 5, 4
    q = rng.normal(0, 1, (H, S, D)).astype(np.float32)
    k = rng.normal(0, 1, (H, S, D)).astype(np.float32)
    v = rng.normal(0, 1, (H, S, D)).astype(np.float32)
    bias = alibi_bias(S, H, causal=True)
    ours = T.functional.scaled_dot_product_attention(
        T.tensor(q), T.tensor(k), T.tensor(v), causal=False,
        attn_mask=T.tensor(bias)).to_numpy()
    ref = TF.scaled_dot_product_attention(
        torch.from_numpy(q)[None], torch.from_numpy(k)[None], torch.from_numpy(v)[None],
        is_causal=False, attn_mask=torch.from_numpy(bias)[None]).numpy()[0]
    np.testing.assert_allclose(ours, ref, rtol=1e-5, atol=1e-5)
