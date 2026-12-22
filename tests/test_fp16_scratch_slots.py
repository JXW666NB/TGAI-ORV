# -*- coding: utf-8 -*-
"""R94 regression: `_fp16_scratch` must key by (element_count, slot), not just count.

Why: the fp16 backward for `dW = g^T @ a` needs g16 and a16 alive simultaneously.
With the old single-key cache, a square matmul (output dim N == input dim K, e.g.
q/k/v/out_proj at D=512) made `_fp16_scratch(a)` hand back the same buffer as g16;
the cast then overwrote g with a and dW became `a^T @ a`.  V100 R94 measured
q/k_proj dW blowing up from 2.3e-3 (fp32) to 6.3e2 before the fix, and back to
~2e-3 after (see docs/measurements/ROUND94_V100_AMP_AUTOCAST_FULL_20261223.md).

This test checks the cache-key contract with a stub runtime, so it runs on CPU
(CUDA is not required).
"""
import tgai_go.train as T


class _Buf(object):
    def __init__(self, n):
        self.n = n


class _FakeRT(object):
    def __init__(self):
        self.calls = []

    def empty(self, shape, dtype=None):
        rec = {"shape": tuple(int(s) for s in shape), "dtype": dtype}
        self.calls.append(rec)
        return rec


def test_fp16_scratch_slot0_and_slot1_are_distinct_for_equal_sizes(monkeypatch):
    T._FP16_SCRATCH.clear()
    rt = _FakeRT()
    monkeypatch.setattr(T, "_cuda", lambda: rt)
    try:
        g = _Buf(131072)          # [256, 512] gradient
        a = _Buf(131072)          # [256, 512] activation (same element count!)
        s_g = T._fp16_scratch(g)              # slot 0 (default)
        s_a = T._fp16_scratch(a, 1)           # slot 1
        assert s_g is not s_a, "g16/a16 must not alias for N==K matmuls"
        # same slot + same size -> reused (no new allocation)
        assert T._fp16_scratch(g) is s_g
        assert T._fp16_scratch(a, 1) is s_a
        assert len(rt.calls) == 2
        # different size -> own buffer
        s_other = T._fp16_scratch(_Buf(4096))
        assert s_other is not s_g and s_other is not s_a
        assert len(rt.calls) == 3
    finally:
        T._FP16_SCRATCH.clear()


def test_fp16_scratch_slot0_used_for_forward_activation_and_backward_grad(monkeypatch):
    """Forward activation (slot 0) and backward g (slot 0) may share: never alive together."""
    T._FP16_SCRATCH.clear()
    rt = _FakeRT()
    monkeypatch.setattr(T, "_cuda", lambda: rt)
    try:
        act = _Buf(2048)
        grad = _Buf(2048)
        assert T._fp16_scratch(act) is T._fp16_scratch(grad)
        assert len(rt.calls) == 1
    finally:
        T._FP16_SCRATCH.clear()
