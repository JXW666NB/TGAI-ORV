# -*- coding: utf-8 -*-
"""R109: T.help 自省回归 —— 6 个 diag CUDA 内核要在 T.help(tag='内核') 里带说明可见。"""
import tgai_go.train as T


def test_r109_diag_kernels_in_help():
    out = T.help(tag="内核", s="diag_", print=False)
    for nm in ("diag_1d_fwd", "diag_1d_bwd", "diag_2d_fwd", "diag_2d_bwd",
               "diag_embed_fwd", "diag_embed_bwd"):
        assert nm in out, "T.help(tag='内核') 里找不到 %s" % nm
    assert "第 k 条对角线" in out
    assert "diagonal" in out.lower() or "diag" in out.lower()
