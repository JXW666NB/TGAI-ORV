# -*- coding: utf-8 -*-
"""R111: T.help 自省回归 —— 4 个比较/逻辑 CUDA 内核要在 T.help(tag='内核') 里带说明可见。"""
import tgai_go.train as T


def test_r111_cmp_logical_kernels_in_help():
    for nm in ("ewise_cmp_tt", "ewise_cmp_ts", "ewise_logical_tt", "ewise_logical_not"):
        out = T.help(tag="内核", s=nm, print=False)
        assert nm in out, "T.help(tag='内核') 里找不到 %s" % nm
    out = T.help(tag="内核", s="ewise_cmp", print=False)
    assert "逐元素比较" in out
    out = T.help(tag="内核", s="ewise_logical_not", print=False)
    assert "逻辑非" in out
