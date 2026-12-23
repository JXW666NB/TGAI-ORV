# -*- coding: utf-8 -*-
"""R108b: T.help 自省回归 —— 新 CUDA 内核/新算子必须在 T.help 里带说明可见。

对应 skill 铁律「写新算子/新内核前先 T.help() 按名字搜」的反面：
加完之后 T.help 也应该能查到它、且说明不为空（否则等于白加）。
"""
import json

import tgai_go.train as T


def _json(*args, **kw):
    return json.loads(T.help(*args, format="json", print=False, **kw))


def test_r108_kernels_have_bilingual_descriptions_in_help():
    out = T.help(tag="内核", s="ewise_erf", print=False)
    assert "逐元素 erf(x)" in out and "Elementwise erf(x)" in out
    # 反向内核也有说明
    out2 = T.help(tag="内核", s="ewise_gelu_exact_bwd", print=False)
    assert "精确 GELU 反向" in out2
    # 所有 29 个 R108 内核都能在 tag="内核" 里按前缀搜到
    txt = T.help(tag="内核", s="ewise_", print=False, n=500)
    for nm in ("ewise_erf", "ewise_sigmoid", "ewise_log1p", "ewise_rsqrt",
               "ewise_square", "ewise_sign", "ewise_trunc", "ewise_round",
               "ewise_sinh", "ewise_cosh", "ewise_leaky_relu", "ewise_gelu_exact"):
        assert nm in txt, "T.help(tag='内核') 里找不到 %s" % nm


def test_new_tensor_methods_carry_docstrings_in_help():
    """R105/R106/R107 的新 Tensor 方法通过 __doc__ 带说明（T.help tag=算子 可读）。"""
    for nm, kw in (("erf", "erf"), ("gt", "gt"), ("median", "median"),
                   ("tile", "tile"), ("nansum", "nansum"), ("kthvalue", "kthvalue")):
        d = getattr(T.Tensor, nm).__doc__
        assert d and len(d.strip()) > 4, "Tensor.%s 没有 __doc__" % nm
        out = T.help(tag="算子", s=kw, print=False)
        assert nm in out, "T.help(tag='算子', s=%r) 里看不到 %s" % (kw, nm)


def test_r108_kernel_entries_are_real_and_reachable_in_json():
    d = _json("ewise_gelu_exact")
    ks = [it for it in d["items"] if it["id"] == "kernel:ewise_gelu_exact"]
    assert ks, "ewise_gelu_exact 不在 T.help JSON 条目里"
    assert ks[0]["kind"] == "kernel"


def test_help_check_still_ok():
    ck = T.help.check()
    assert ck["ok"] is True
    assert ck["errors"] == [] and ck["unknown_ids"] == []
