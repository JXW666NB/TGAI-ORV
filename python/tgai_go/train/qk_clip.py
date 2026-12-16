# -*- coding: utf-8 -*-
"""通用 QK-Clip / QKmax 遥测（Kimi K2 / MuonClip，arXiv:2507.20534）。

数学（与 PyTorch 参考 `model_v3.py::_sdpa_with_max` + `optim_v3.py::apply_qk_clip`
逐项一致）：

  · 逐 head 记录 pre-softmax 最大分数 S_max^h
    （PyTorch 参考里是 ``q·k^T`` **未乘 1/sqrt(d_k)** 的 raw score + 加性掩码，
     掩码位置为 -inf；batch/query/key 维全部取 max）
  · γ_h = min(1, τ / max(S_max^h, 1e-6))
  · W_q ← γ^α W_q,  W_k ← γ^(1−α) W_k（按 head 的行切片；GQA 时每个 KV 头取
    它覆盖的 Q 头里**最小**的 γ）
  · 在 optimizer.step() 之后执行（用本步 forward 的统计）

本模块只依赖传入的权重对象（ORV ``Tensor`` / numpy ndarray / 带 ``.data`` 的对象），
不含任何 V3/TGAI 特化；V3 训练器只是调用方（见 `apply_qk_clip` 的 entries 约定）。
"""
from __future__ import annotations

import numpy as np

__all__ = ["compute_gammas", "kv_gammas", "scale_rows", "apply_qk_clip"]


def compute_gammas(qk_max_row, tau=100.0, n_heads=None):
    """γ = min(1, τ / max(S_max, 1e-6))，按 PyTorch float32 口径计算。"""
    row = np.asarray(qk_max_row, np.float32).reshape(-1)
    n = int(row.size if n_heads is None else min(int(n_heads), row.size))
    s = np.maximum(row[:n], np.float32(1e-6))
    g = np.float32(tau) / s
    g = np.minimum(g, np.float32(1.0)).astype(np.float32)
    return g


def kv_gammas(g_q, n_q, n_kv):
    """KV 头的 γ：KV 头数 == Q 头数时逐头；GQA 时取覆盖 Q 头里最小的 γ。"""
    g_q = np.asarray(g_q, np.float32).reshape(-1)
    n_q, n_kv = int(n_q), int(n_kv)
    if n_kv <= 0:
        return np.zeros((0,), np.float32)
    if n_kv != n_q:
        rep = max(1, n_q // n_kv)
        gk = g_q[:n_kv * rep].reshape(n_kv, rep).min(axis=1)
        return np.asarray(gk, np.float32)
    return np.asarray(g_q[:max(1, n_kv)], np.float32)


def scale_rows(weight, r0, r1, factor):
    """就地缩放 weight 的 [r0, r1) 行（float32）；factor==1.0 不碰内存。

    支持：
      · ORV CUDA Tensor（`_gpu` + runtime `qk_scale_rows` 内核）
      · ORV CPU Tensor / numpy ndarray（直接就地改 `.data` / 数组）
    """
    s = np.float32(factor)
    if s == 1.0 or int(r1) <= int(r0):
        return False
    dev = getattr(weight, "device", None)
    if dev == "cuda" and hasattr(weight, "_gpu"):
        import tgai_go.train as T
        rt = T._cuda()
        rt.qk_scale_rows(weight._gpu, int(r0), int(r1), float(s))
        return True
    if hasattr(weight, "data") and weight.data is not None:
        arr = weight.data
        arr[int(r0):int(r1)] = (arr[int(r0):int(r1)] * s).astype(arr.dtype)
        return True
    if isinstance(weight, np.ndarray):
        weight[int(r0):int(r1)] *= s
        return True
    raise TypeError("scale_rows 不支持 %s（需要 ORV Tensor 或 numpy ndarray）"
                    % type(weight).__name__)


def _empty_stats():
    return {"clipped_layers": 0, "clipped_heads": 0, "max_seen": 0.0,
            "gammas": [], "per_layer": {}}


def apply_qk_clip(entries, qk_max, tau=100.0, alpha=0.5, verbose=False):
    """按 head 缩放 Q/K 权重（原地）。

    ``entries``：按层顺序的序列，每项是 dict：
        {"q": Q 权重 (n_q*d_k, in),
         "k": K 权重 (n_kv*d_k, k_in) 或 None,
         "n_q": Q 头数, "n_kv": KV 头数, "d_k": head_dim}
      （V3 的 Global 用 ``wq/wk``；CSA 用 ``csa["wq"]/csa["wk"]``）
    ``qk_max``：ORV Tensor 或 numpy，(n_layers, n_q_heads)，未缩放 raw max。
    ``tau<=0`` 或 ``qk_max is None`` 时不动作，返回空 stats。

    返回 stats（与 PyTorch 参考同键）：clipped_layers / clipped_heads /
    max_seen / gammas / per_layer{li: {"q": n, "k": n, "max": S}}。
    """
    stats = _empty_stats()
    if tau is None or float(tau) <= 0 or qk_max is None:
        return stats
    arr = qk_max
    if hasattr(arr, "to_numpy"):
        arr = arr.to_numpy()
    arr = np.asarray(arr, np.float32)
    if arr.size == 0:
        return stats
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    stats["max_seen"] = float(np.max(arr))
    tau = float(tau)
    alpha = float(alpha)
    for li, e in enumerate(entries):
        if li >= arr.shape[0]:
            break
        q_w = e.get("q")
        if q_w is None:
            continue
        d_k = int(e["d_k"])
        n_q = int(e["n_q"])
        n_kv = int(e.get("n_kv", 0) or 0)
        row = arr[li]
        n_l = min(n_q, int(row.size))
        g_q = compute_gammas(row, tau, n_l)
        k_w = e.get("k")
        if k_w is not None and n_kv > 0:
            g_k = kv_gammas(g_q, n_l, n_kv)
        else:
            g_k = np.zeros((0,), np.float32)
        n_cq = int((g_q < np.float32(1.0)).sum())
        n_ck = int((g_k < np.float32(1.0)).sum()) if g_k.size else 0
        if n_cq == 0 and n_ck == 0:
            continue
        cq = 0
        for h in range(n_l):
            if g_q[h] < np.float32(1.0):
                s = float(g_q[h]) ** alpha
                scale_rows(q_w, h * d_k, (h + 1) * d_k, s)
                cq += 1
        ck = 0
        if k_w is not None and g_k.size:
            for h in range(int(g_k.size)):
                if g_k[h] < np.float32(1.0):
                    s = float(g_k[h]) ** (1.0 - alpha)
                    scale_rows(k_w, h * d_k, (h + 1) * d_k, s)
                    ck += 1
        stats["clipped_layers"] += 1
        stats["clipped_heads"] += cq
        stats["gammas"].extend([float(x) for x in g_q if x < np.float32(1.0)])
        stats["per_layer"][li] = {"q": cq, "k": ck, "max": float(row.max())}
    if verbose and stats["clipped_heads"]:
        print("[QK-Clip] 层 %d / head %d 被裁剪，最大分数 %.2f（τ=%.1f）"
              % (stats["clipped_layers"], stats["clipped_heads"],
                 stats["max_seen"], tau), flush=True)
    return stats

