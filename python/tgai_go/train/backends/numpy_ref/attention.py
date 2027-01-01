# -*- coding: utf-8 -*-
"""softmax / log_softmax / attention（参考实现）。

attn_nop_* 的数学契约来自 `training/kernels/tgai_attn_nop.cu`：
q/k/v 形状 [seq, nh, dh]，S = (Q·Kᵀ)·scale，因果 j<=i；
m = 行最大有效 logit，l = Σexp(S-m)（**不是** logsumexp），O = (Σexp(S-m)·V)/l。
本模块用 float64 物化计算，只做数值参考；设备端在线 softmax / 融合 attention 属于
[NEEDS_HARDWARE_CHECK]。
"""
import numpy as np

from .buffer import NpBuf, arr_of


class AttentionMixin:
    # ---------------- softmax / log_softmax（最后一维） ----------------
    def softmax_lastdim(self, x):
        a = x.arr.astype(np.float64)
        a = a - a.max(axis=-1, keepdims=True)
        e = np.exp(a)
        return NpBuf((e / e.sum(axis=-1, keepdims=True)).astype(np.float32))

    def softmax_lastdim_bwd(self, g, y):
        """y 是 softmax 输出：dx = y * (g - Σ(g*y))。"""
        ga = arr_of(g).astype(np.float64)
        ya = arr_of(y).astype(np.float64)
        dot = (ga * ya).sum(axis=-1, keepdims=True)
        return NpBuf((ya * (ga - dot)).astype(np.float32), np.float32)

    def log_softmax_lastdim(self, x):
        """y = x - logsumexp(x)，沿最后一维。"""
        a = arr_of(x).astype(np.float64)
        m = a.max(axis=-1, keepdims=True)
        lse = m + np.log(np.exp(a - m).sum(axis=-1, keepdims=True))
        return NpBuf((a - lse).astype(np.float32), np.float32)

    def log_softmax_lastdim_bwd(self, g, y):
        """y 是 log_softmax 输出：dx = g - exp(y) * Σ(g)。"""
        ga = arr_of(g).astype(np.float64)
        ya = arr_of(y).astype(np.float64)
        sg = ga.sum(axis=-1, keepdims=True)
        return NpBuf((ga - np.exp(ya) * sg).astype(np.float32), np.float32)

    # ---------------- 因果 attention（nop / flash 的参考版） ----------------
    def attn_nop_fwd_stats(self, q, k, v, scale):
        """因果 attention 前向参考。返回 (o, m, l)。

        q/k/v 形状 [seq, nh, dh]（注意不是 [nh, seq, dh]）。
        o [seq, nh, dh]；m 每行有效位最大缩放 logit；l = Σexp(S-m)，形状 [seq, nh]。
        设备端该内核限定 dh==64 且用在线 softmax；本参考实现在 float64 下做等价物化计算。
        """
        Qa, Ka, Va = arr_of(q), arr_of(k), arr_of(v)
        if Qa.ndim != 3 or Qa.shape != Ka.shape or Qa.shape != Va.shape:
            raise ValueError(
                "attn_nop_fwd_stats: 需要同形状 3D [seq, nh, dh]，收到 %s %s %s"
                % (Qa.shape, Ka.shape, Va.shape))
        seq, nh, dh = (int(s) for s in Qa.shape)
        if seq == 0:
            return (NpBuf(np.zeros((seq, nh, dh), np.float32), np.float32),
                    NpBuf(np.zeros((seq, nh), np.float32), np.float32),
                    NpBuf(np.zeros((seq, nh), np.float32), np.float32))
        Qd = Qa.astype(np.float64)
        Kd = Ka.astype(np.float64)
        Vd = Va.astype(np.float64)
        S = np.einsum("shd,thd->sht", Qd, Kd) * float(scale)
        mask = np.tril(np.ones((seq, seq), dtype=bool))            # j <= i（对角必有效）
        S = np.where(mask[:, None, :], S, -np.inf)                  # S 是 (seq, nh, seq)
        m = S.max(axis=-1)                                          # (seq, nh)
        E = np.where(mask[:, None, :], np.exp(S - m[..., None]), 0.0)
        l = E.sum(axis=-1)
        O = np.einsum("sht,thd->shd", E / l[..., None], Vd)
        return (NpBuf(O.astype(np.float32), np.float32),
                NpBuf(m.astype(np.float32), np.float32),
                NpBuf(l.astype(np.float32), np.float32))

    def attn_nop_bwd_flash(self, do, q, k, v, o, m, lse, scale):
        """flash 反向参考；返回 (dq, dk, dv)，形状同 q。

        入参 m / lse 来自 `attn_nop_fwd_stats`（该函数的 l，即 Σexp(S-m)，**不是** log(l)）。
        D = Σ(dO⊙O)；P = exp(S-m)/l；dS = P⊙(dP-D)；
        dQ = scale·dS·K，dK = scale·dSᵀ·Q，dV = Pᵀ·dO。
        """
        dOa, Qa, Ka, Va, Oa = arr_of(do), arr_of(q), arr_of(k), arr_of(v), arr_of(o)
        ma, la = arr_of(m), arr_of(lse)
        if (Qa.ndim != 3 or Qa.shape != Ka.shape or Qa.shape != Va.shape
                or Qa.shape != dOa.shape or Qa.shape != Oa.shape):
            raise ValueError(
                "attn_nop_bwd_flash: 形状不一致 dO%s Q%s K%s V%s O%s"
                % (dOa.shape, Qa.shape, Ka.shape, Va.shape, Oa.shape))
        seq, nh, dh = (int(s) for s in Qa.shape)
        if tuple(ma.shape) != (seq, nh) or tuple(la.shape) != (seq, nh):
            raise ValueError(
                "attn_nop_bwd_flash: m/l 应为 [%d,%d]，收到 %s %s" % (seq, nh, ma.shape, la.shape))
        dO = dOa.astype(np.float64)
        Q = Qa.astype(np.float64)
        K = Ka.astype(np.float64)
        V = Va.astype(np.float64)
        O = Oa.astype(np.float64)
        m_ = ma.astype(np.float64)
        l_ = la.astype(np.float64)
        S = np.einsum("shd,thd->sht", Q, K) * float(scale)
        mask = np.tril(np.ones((seq, seq), dtype=bool))
        S = np.where(mask[:, None, :], S, -np.inf)
        P = np.where(mask[:, None, :], np.exp(S - m_[..., None]), 0.0) / l_[..., None]
        D = (dO * O).sum(axis=-1)                                   # (seq, nh)
        dP = np.einsum("shd,thd->sht", dO, V)
        dS = P * (dP - D[..., None])
        dq = np.einsum("sht,thd->shd", dS, K) * float(scale)
        dk = np.einsum("sht,shd->thd", dS, Q) * float(scale)
        dv = np.einsum("sht,shd->thd", P, dO)
        return (NpBuf(dq.astype(np.float32), np.float32),
                NpBuf(dk.astype(np.float32), np.float32),
                NpBuf(dv.astype(np.float32), np.float32))

    def ensure_attn_nop(self):
        """参考后端没有编译产物：返回 True 表示「具备数学参考实现」。

        CUDA 上会用 NVRTC 编译并加载 tgai_attn_nop.cu；ROCm/国产卡对应 hipRTC/厂商编译器，
        属于 [NEEDS_HARDWARE_CHECK]，必须真机验证。本方法不声称任何设备可用性。
        """
        return True
