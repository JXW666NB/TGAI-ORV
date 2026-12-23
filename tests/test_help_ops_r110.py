# -*- coding: utf-8 -*-
"""R110: T.help 自省回归 —— 3 个 NaN 辅助 CUDA 内核要在 T.help(tag='内核') 里带说明可见。"""
import tgai_go.train as T


def test_r110_nan_kernels_in_help():
    out = T.help(tag="内核", s="nan_to_zero", print=False)
    for nm in ("ewise_nan_to_zero", "ewise_nan_to_zero_bwd"):
        assert nm in out, "T.help(tag='内核') 里找不到 %s" % nm
    assert "NaN → 0" in out
    out2 = T.help(tag="内核", s="ewise_notnan", print=False)
    assert "ewise_notnan" in out2 and "非 NaN" in out2
