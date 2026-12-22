# -*- coding: utf-8 -*-
"""Group-limited MoE routing reference (M2 / R79).

DeepSeek-V3-style node/group-limited top-k selection on router logits:

1. experts are split into ``n_groups`` contiguous groups of E/n_groups;
2. each group score = max / top2-sum / mean of its expert logits;
3. keep the best ``topk_groups`` groups (ties: smaller group id);
4. mask all experts outside selected groups to -inf, then take ``top_k``
   experts by logit (ties: smaller expert id).

This module only returns indices and the masked logits; the caller computes
gate weights (e.g. softmax over selected logits).  Pure numpy helper (routing
indices are non-differentiable); not wired into ``T.nn.MoE`` yet.
"""
import numpy as np

__all__ = ["group_limited_topk"]


def group_limited_topk(logits, top_k, n_groups, topk_groups, score="max"):
    """Return (indices [T,top_k] int64, masked_logits [T,E] float32).

    logits: [T,E] float32/float64; E divisible by n_groups.
    score: "max" | "top2sum" | "mean".  topk_groups must be in [1,n_groups].
    """
    z = np.asarray(logits, np.float32)
    if z.ndim != 2:
        raise ValueError("group_limited_topk 需要 logits [T,E]，收到 %s" % (z.shape,))
    T, E = int(z.shape[0]), int(z.shape[1])
    top_k = int(top_k); n_groups = int(n_groups); topk_groups = int(topk_groups)
    if top_k < 1 or top_k > E:
        raise ValueError("top_k=%d 必须在 [1,%d]" % (top_k, E))
    if n_groups < 1 or E % n_groups != 0:
        raise ValueError("n_groups=%d 必须能整除 E=%d" % (n_groups, E))
    if topk_groups < 1 or topk_groups > n_groups:
        raise ValueError("topk_groups=%d 必须在 [1,%d]" % (topk_groups, n_groups))
    if top_k > topk_groups * (E // n_groups):
        raise ValueError("top_k=%d 超过选中 %d 组的可用专家数 %d"
                         % (top_k, topk_groups, topk_groups * (E // n_groups)))
    if score not in ("max", "top2sum", "mean"):
        raise ValueError("score 只支持 'max'/'top2sum'/'mean'，收到 %r" % (score,))
    G = n_groups
    S = E // G
    zg = z.reshape(T, G, S)
    if score == "max":
        gs = zg.max(axis=2)
    elif score == "mean":
        gs = zg.mean(axis=2)
    else:                                     # top2sum (group size 1 → that value)
        kk = 2 if S >= 2 else 1
        part = np.sort(zg, axis=2)[:, :, -kk:]
        gs = part.sum(axis=2)
    # stable descending: ties choose smaller group id
    g_order = np.argsort(-gs, axis=1, kind="stable")[:, :topk_groups]
    keep = np.zeros((T, G), bool)
    rows = np.arange(T)[:, None]
    keep[rows, g_order] = True
    mask = np.repeat(keep, S, axis=1)          # [T,E]
    masked = np.where(mask, z, np.float32(-np.inf)).astype(np.float32)
    # stable descending: ties choose smaller expert id
    idx = np.argsort(-masked, axis=1, kind="stable")[:, :top_k].astype(np.int64)
    return idx, masked
