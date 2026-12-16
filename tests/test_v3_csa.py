# -*- coding: utf-8 -*-
"""CSA 的两个高风险步骤：按文档分段池化、因果深度卷积。

参考实现里这两处都记录过**真实泄漏**（P0-A），且都"不报错、只掉分"，所以必须由测试钉住：

1. **固定 chunk 池化会把两篇文档混进同一个 chunk** ⇒ 文档 B 的 token 看不到自己文档开头
   （它们被一起屏蔽了）。修法：按文档边界分段池化。
2. **卷积双向填充**（`padding=k-1` 后再切前 Tc 个位置）⇒ 每个位置还看得见未来 2 个 chunk。
   实测：把 chunk 0..7 的输入全换掉，chunk 8 的卷积输出变化 **1.450e+00**（它自己输入没动）。

这里的测试直接断言"扰动某个位置，它之前的位置必须**逐位不变**"。
"""
import math
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))

from tgai_go.train import v3_ops as V  # noqa: E402


def test_compress_length_is_ceil_T_over_c():
    rng = np.random.default_rng(0)
    for T, c in [(10, 4), (12, 4), (13, 4), (7, 2)]:
        h = rng.normal(0, 1, (2, T, 3)).astype(np.float32)
        out = V.csa_compress(h, c)
        assert out.shape == (2, int(math.ceil(T / float(c))), 3)


def test_fixed_chunk_pooling_averages_within_chunk():
    h = np.arange(1, 13, dtype=np.float32).reshape(1, 12, 1)   # 1..12
    out = V.csa_compress(h, 4)
    want = np.array([[[2.5], [6.5], [10.5]]], np.float32)      # (1+2+3+4)/4 等
    assert np.allclose(out, want), "out=%s want=%s" % (out.ravel(), want.ravel())


def test_seg_pooling_does_not_mix_documents():
    """**核心断言**：跨文档的 chunk 不允许出现。

    构造：文档 A = 位置 0..5（值 100），文档 B = 位置 6..11（值 1）。
    按 c=4 池化时，固定 chunk 会把 A/B 混进 chunk 1；分段池化则每个 chunk 只含单一文档的值。
    """
    T, c = 12, 4
    h = np.zeros((1, T, 1), np.float32)
    h[0, :6, 0] = 100.0
    h[0, 6:, 0] = 1.0
    seg = np.array([[0] * 6 + [1] * 6], np.int32)

    out = V.csa_compress(h, c, seg=seg)
    vals = out[0, :, 0].tolist()
    # 每个非零 chunk 的值必须是"纯 100"或"纯 1"，不能出现中间值
    for v in vals:
        assert v in (0.0,) or abs(v - 100.0) < 1e-5 or abs(v - 1.0) < 1e-5, \
            "出现混合值 %.3f ⇒ 跨文档池化" % v
    assert any(abs(v - 100.0) < 1e-5 for v in vals)
    assert any(abs(v - 1.0) < 1e-5 for v in vals)


def test_seg_pooling_pads_tail_with_zeros():
    T, c = 7, 4
    h = np.ones((1, T, 2), np.float32)
    seg = np.zeros((1, T), np.int32)          # 单文档、T 不是 c 的倍数
    out = V.csa_compress(h, c, seg=seg)
    assert out.shape[1] == 2
    assert np.allclose(out[0, 1], 1.0), "该文档只有 3 个 token，第二 chunk 仍是均值 1"
    assert out.shape[1] <= 2


def test_conv_is_causal_no_lookahead():
    """**泄漏回归**：扰动位置 p，则所有 < p 的输出必须逐位不变。"""
    rng = np.random.default_rng(1)
    B, Tc, L, k = 1, 8, 3, 3
    x = rng.normal(0, 1, (B, Tc, L)).astype(np.float32)
    w = rng.normal(0, 1, (L, k)).astype(np.float32)
    y0 = V.csa_conv_causal(x, w)

    for p in range(Tc):
        x2 = x.copy()
        x2[0, p] += 10.0
        y1 = V.csa_conv_causal(x2, w)
        assert np.array_equal(y0[:, :p], y1[:, :p]), \
            "扰动位置 %d 却改变了它之前的位置 ⇒ 卷积在偷看未来" % p
        # 扰动必须确实影响了它自己（否则测试可能无效）
        assert not np.array_equal(y0[:, p], y1[:, p])


def test_conv_matches_naive_loop():
    rng = np.random.default_rng(2)
    B, Tc, L, k = 2, 6, 4, 3
    x = rng.normal(0, 1, (B, Tc, L)).astype(np.float32)
    w = rng.normal(0, 1, (L, k)).astype(np.float32)
    got = V.csa_conv_causal(x, w)

    want = np.zeros_like(got)
    for b in range(B):
        for t in range(Tc):
            for j in range(k):
                if t - j >= 0:
                    want[b, t] += w[:, j] * x[b, t - j]
    assert np.abs(got - want).max() < 1e-6

def test_chunk_layout_handles_many_short_documents():
    """回归测试：分段模式下 chunk 数可远超 ceil(T/c)。

    真语料分片（多文档、大量短文档）上实测崩过：
    旧实现按 ceil(T/c) 分配槽位，但每个文档边界都会新开 chunk，
    于是 `np.bincount(..., minlength=B*Tc)` 因越界 slot 返回更长的数组，
    随后 `slot_doc` 与 `new_doc` 长度不一致：
        ValueError: could not broadcast input array from shape (128,) into shape (127,)
    """
    import numpy as np

    from tgai_go.train import v3_csa as C

    B, T, c = 1, 32, 4
    # 每个 token 自成一个文档 ⇒ chunk 数 = T = 32，而 ceil(T/c) = 8
    seg = np.arange(T, dtype=np.int32)[None, :]
    out = C._chunk_layout(seg, c)

    assert int(out["n_chunk"].max()) == T, "每个 token 一篇文档时应产生 T 个 chunk"
    assert int(out["Tc"]) >= T, "Tc 必须放大到实际 chunk 数，否则槽位越界"
    assert out["cnt"].shape[0] == B * int(out["Tc"]), "cnt 长度必须等于 B*Tc"
    assert out["slot_doc"].shape[0] == B * int(out["Tc"]), "slot_doc 长度必须等于 B*Tc"


# ---------------------------------------------------------------------------
# 回归：`slot_doc` 必须存 seg 的值（2026-11-19 的真实 bug，影响 9/12 层注意力）
# ---------------------------------------------------------------------------

def test_chunk_layout_slot_doc_stores_seg_values_not_ordinals():
    """回归：`slot_doc` 必须存**数据里的文档号**（`seg` 的值），不是窗口内序号。

    实测过的真实 bug：旧实现存 `doc_ord`（1 起），而 `_mask_global_seg` /
    `_mask_local_seg` 拿它跟原始 `seg` 比（`cseg[b,k] == seg[b,i]`）。
    两个不同的量一比，只要文档号不等于序号（例如 seg 全 0、或文档号是 5/9），
    掩码就全变成 `NEG_BIG` ⇒ **9 个 CSA 层的注意力输出恒 0、梯度恒 0**，
    但每层 12 次 GEMM 照跑（白付算力）。

    bench 数据没有 `seg_id`（`v3_pretrain` 填 `seg=zeros`）正是这种情形，
    所以这个 bug 在很长一段时间里没被发现：注意力"看起来在跑"。
    参考实现 `model_v3.py:908-911` 是 `cseg_ext.scatter_(0, take_ok, seg)`
    —— 同样存 seg 的原始值。
    """
    from tgai_go.train import v3_csa as C

    B, T, c = 1, 16, 4
    # 关键：这几个取值都 != 序号 1,2,3...，旧实现会全部不匹配
    for seg_val in (0, 5, 9):
        seg = np.full((B, T), seg_val, np.int32)
        lay = C._chunk_layout(seg, c)
        sd = np.asarray(lay["slot_doc"])
        occ = sd[sd >= 0]
        assert occ.size > 0, "seg 全 %d 时应至少有一个有效 chunk" % seg_val
        assert set(occ.tolist()) == {seg_val}, (
            "slot_doc 必须存 seg 的值 %r，实际 %r（存成序号就是那个 bug）"
            % (seg_val, sorted(set(occ.tolist()))))


def test_global_seg_mask_not_dead_for_single_document_window():
    """回归：整窗单文档（`seg` 全 0）时掩码不能全 `NEG_BIG`。

    这是 bench 数据的真实情形（没有 seg_id ⇒ `seg=zeros`）。
    掩码全 `NEG_BIG` 会让 softmax 之后全 0，注意力输出、梯度都为 0。
    """
    from tgai_go.train import v3_csa as C

    B, T, c = 1, 16, 4
    seg = np.zeros((B, T), np.int32)
    lay = C._chunk_layout(seg, c)
    Tc = int(lay["Tc"])

    m, row = C._mask_global_seg(seg, lay, Tc)
    m = np.asarray(m)
    row = np.asarray(row).reshape(B, T)

    assert m.shape == (B, 1, T, Tc)
    frac_dead = float((m < -1e29).mean())
    assert frac_dead < 1.0, "掩码全部是 NEG_BIG ⇒ 注意力恒 0（就是那个 bug）"
    assert float(row.sum()) > 0, "row mask 全 0 ⇒ 该位置输出恒 0"
    # 同一文档且因果 ⇒ 每个 token 至少能看到 chunk 0
    assert (row > 0).all(), "整窗单文档时每个 token 都应可见至少一个 chunk"


def test_local_seg_mask_matches_pytorch_seg_branch_no_right_align():
    """回归：seg 路径局部分支掩码只按 `key_chunk <= tok_chunk`（无右对齐）。

    参考实现 `model_v3.py:929-943` 的 seg 分支没有无 seg 分支的
    `j <= i - (lq-lk)` 右对齐条件；旧 ORV 多叠加了该条件，导致 seg 路径
    前 T-lk 个 token 局部输出恒 0，与 PyTorch seg 路径 loss 差 3.5e-3。
    无 seg 分支仍保持右对齐（`_mask_local_fixed`）。
    """
    from tgai_go.train import v3_csa as C

    B, T, c = 1, 16, 4
    # 单文档：chunk 数 Tc=4，token i 的 chunk = i//4
    seg = np.zeros((B, T), np.int32)
    lay = C._chunk_layout(seg, c)
    Tc = int(lay["Tc"])
    m, row = C._mask_local_seg(seg, lay, Tc, Tc)
    vis = np.asarray(m)[0, 0] > -1e29
    for i in range(T):
        want = [int(k <= i // c) for k in range(Tc)]
        assert vis[i].astype(int).tolist() == want, (i, vis[i].tolist(), want)
    assert (np.asarray(row).reshape(B, T) > 0).all()
    # 两文档（seg 0*8 + 1*8）：只可见同文档且因果的 chunk
    seg2 = np.array([[0] * 8 + [1] * 8], np.int32)
    lay2 = C._chunk_layout(seg2, c)
    Tc2 = int(lay2["Tc"])
    m2, _ = C._mask_local_seg(seg2, lay2, Tc2, Tc2)
    vis2 = np.asarray(m2)[0, 0] > -1e29
    cid = np.asarray(lay2["cid"])[0]
    cseg = np.asarray(lay2["slot_doc"]).reshape(B, Tc2)
    for i in range(T):
        for k in range(Tc2):
            want = bool(cseg[0, k] == seg2[0, i] and k <= cid[i])
            assert bool(vis2[i, k]) == want, (i, k, vis2[i, k], want)


def test_slot_pos_resets_at_batch_boundary_when_doc_label_repeats():
    """回归：B>1 且相邻 batch 文档号相同时 slot_pos 必须在 batch 边界重置。

    旧实现只按 slot_doc 变化判断新文档；seg 全 0（每样本单文档）时 batch0 末
    chunk 与 batch1 首 chunk 的 slot_doc 都是 0 ⇒ batch1 的 slot_pos 从 Tc 开始
    （而非 0），分段卷积取源行错位。实测 B=2 seg 全 0 时 CSA 层输出差 0.035。
    """
    from tgai_go.train import v3_csa as C

    B, T, c = 2, 16, 4
    seg = np.zeros((B, T), np.int32)
    lay = C._chunk_layout(seg, c)
    Tc = int(lay["Tc"])
    pos = np.asarray(lay["slot_pos"]).reshape(B, Tc)
    assert pos[0].tolist() == list(range(Tc))
    assert pos[1].tolist() == list(range(Tc)), (
        "batch1 slot_pos 必须在 batch 边界从 0 开始，实际 %r" % (pos[1].tolist(),))
    # 不同 batch 的文档号相同时，分段卷积取源行不能跨 batch
    idx = C._conv_seg_idx(lay, 3)
    nslot = B * Tc
    # j=1 时 batch1 的第一个 chunk（槽位 Tc）必须取 dummy 行（b=1 的零行 = 2*Tc+1?）
    assert int(idx[1][Tc]) == Tc + (Tc + 1) or int(idx[1][Tc]) == B * Tc + 1
