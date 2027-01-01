# -*- coding: utf-8 -*-
"""融合核（fallback 组）的 numpy 参考实现，语义对齐 `cuda.py` 同名内核。

等价关系（cuda.py 内核 → 这里）：
* silu_mul_fwd/inplace/bwd_da/mul_bwd → silu32_pair 及其反向
* fused_rope_/bwd                       → 交错配对（GPT-2 interleaved）原地旋转
* attn_mask_softmax_/bwd                → 因果掩码 + 行 softmax / dS = P⊙(dP-Σ dP⊙P)
全部为组合实现（非逐位）；设备上的融合核编译/发射属于 [NEEDS_HARDWARE_CHECK]。
"""
import numpy as np

from .buffer import NpBuf, arr_of


def _silu(v):
    return v / (1.0 + np.exp(-v))


def _dsilu(v):
    """silu'(v) = s + v*s*(1-s)，s = sigmoid(v)。"""
    s = 1.0 / (1.0 + np.exp(-v))
    return s + v * s * (1.0 - s)


class FusionMixin:
    # ---------------- SiLU / SwiGLU ----------------
    def silu_mul_fwd(self, a, b):
        """原地：a = silu(a) * b，返回 a（调用方负责先 clone）。"""
        if int(a.n) != int(b.n):
            raise ValueError("silu_mul_fwd: 长度不同 %d vs %d" % (a.n, b.n))
        av = a.arr.reshape(-1)
        bv = b.arr.reshape(-1)
        av[...] = (_silu(av.astype(np.float64)) * bv.astype(np.float64)).astype(np.float32)
        return a

    def silu_fwd_inplace(self, a):
        """原地：a = silu(a)，返回 a。"""
        av = a.arr.reshape(-1)
        av[...] = _silu(av.astype(np.float64)).astype(np.float32)
        return a

    def silu_bwd_da(self, g, a):
        """da = g * silu'(a)。"""
        if int(g.n) != int(a.n):
            raise ValueError("silu_bwd_da: 长度不同 %d vs %d" % (g.n, a.n))
        da = arr_of(g).reshape(-1).astype(np.float64) * _dsilu(arr_of(a).reshape(-1).astype(np.float64))
        return NpBuf(da.reshape(g.shape).astype(np.float32), np.float32)

    def silu_mul_bwd(self, g, a, b):
        """返回 (da, db)：da = g*b*silu'(a)，db = g*silu(a)。"""
        ga = arr_of(g).reshape(-1).astype(np.float64)
        av = arr_of(a).reshape(-1).astype(np.float64)
        bv = arr_of(b).reshape(-1).astype(np.float64)
        sil = _silu(av)
        da = (ga * bv * _dsilu(av)).astype(np.float32).reshape(g.shape)
        db = (ga * sil).astype(np.float32).reshape(g.shape)
        return NpBuf(da, np.float32), NpBuf(db, np.float32)

    # ---------------- RoPE（交错配对） ----------------
    def fused_rope_(self, x, cos, sin):
        """原地：y[2k]=x[2k]*cos[2k]-x[2k+1]*sin[2k]，y[2k+1]=x[2k]*sin[2k+1]+x[2k+1]*cos[2k+1]。"""
        n = int(x.n)
        if int(cos.n) != n or int(sin.n) != n:
            raise ValueError("fused_rope_: 长度不同 x=%d cos=%d sin=%d" % (n, cos.n, sin.n))
        if n % 2:
            raise ValueError("fused_rope_: 要求元素个数为偶数（交错配对），收到 %d" % n)
        xv = x.arr.reshape(-1)
        cv = arr_of(cos).reshape(-1).astype(np.float64)
        sv = arr_of(sin).reshape(-1).astype(np.float64)
        x0 = xv[0::2].astype(np.float64).copy()
        x1 = xv[1::2].astype(np.float64).copy()
        xv[0::2] = (x0 * cv[0::2] - x1 * sv[0::2]).astype(np.float32)
        xv[1::2] = (x0 * sv[1::2] + x1 * cv[1::2]).astype(np.float32)
        return x

    def fused_rope_bwd(self, g, cos, sin):
        """返回 dx（新缓冲）：dx[2k]=g[2k]*cos[2k]+g[2k+1]*sin[2k+1]，dx[2k+1]=g[2k+1]*cos[2k+1]-g[2k]*sin[2k]。"""
        n = int(g.n)
        if int(cos.n) != n or int(sin.n) != n:
            raise ValueError("fused_rope_bwd: 长度不同 g=%d cos=%d sin=%d" % (n, cos.n, sin.n))
        if n % 2:
            raise ValueError("fused_rope_bwd: 要求元素个数为偶数（交错配对），收到 %d" % n)
        gv = arr_of(g).reshape(-1).astype(np.float64)
        cv = arr_of(cos).reshape(-1).astype(np.float64)
        sv = arr_of(sin).reshape(-1).astype(np.float64)
        g0, g1 = gv[0::2], gv[1::2]
        dx = np.empty(gv.shape, np.float32)
        dx[0::2] = (g0 * cv[0::2] + g1 * sv[1::2]).astype(np.float32)
        dx[1::2] = (g1 * cv[1::2] - g0 * sv[0::2]).astype(np.float32)
        return NpBuf(dx.reshape(tuple(g.shape)), np.float32)

    # ---------------- 因果掩码 + softmax ----------------
    def attn_mask_softmax_(self, s, causal=True, want_lse=False):
        """原地 causal-mask + softmax（行主序 [..., k]，第 r 行 query 位置 = r % k）。

        causal 时只对 j <= pos 归约、j > pos 写 0；want_lse 时额外返回每行 lse（m + log(Σexp)）。
        返回 (s, lse_buf | None)。
        """
        sa = s.arr
        if sa.ndim < 2:
            raise ValueError("attn_mask_softmax_: 需要至少 2 维，收到 %s" % (sa.shape,))
        k = int(sa.shape[-1])
        rows = int(sa.size // k) if k else 0
        lse = None
        if rows and k:
            A = sa.reshape(rows, k).astype(np.float64)
            col = np.arange(k, dtype=np.int64)[None, :]
            if causal:
                pos = (np.arange(rows, dtype=np.int64) % k)[:, None]
            else:
                pos = np.full((rows, 1), k - 1, dtype=np.int64)
            valid = col <= pos
            Am = np.where(valid, A, -np.inf)
            m = Am.max(axis=-1, keepdims=True)
            E = np.where(valid, np.exp(Am - m), 0.0)
            ls = E.sum(axis=-1, keepdims=True)
            denom = np.where(ls > 0, ls, 1.0)
            sa.reshape(rows, k)[...] = np.where(valid, E / denom, 0.0).astype(np.float32)
            if want_lse:
                lse = np.where(ls[:, 0] > 0, m[:, 0] + np.log(np.maximum(ls[:, 0], 1e-300)), m[:, 0])
                lse = lse.astype(np.float32)
        if want_lse:
            return s, NpBuf(lse if lse is not None else np.zeros((rows,), np.float32), np.float32)
        return s, None

    def attn_mask_softmax_bwd(self, dp, p):
        """dS = P * (dP - Σ_lastdim(dP*P))，新缓冲。"""
        dpa, pa = arr_of(dp), arr_of(p)
        if dpa.shape != pa.shape:
            raise ValueError("attn_mask_softmax_bwd: 形状不一致 %s vs %s" % (dpa.shape, pa.shape))
        k = int(dpa.shape[-1]) if dpa.ndim else 0
        rows = int(dpa.size // k) if k else 0
        ds = np.zeros(dpa.shape, np.float32)
        if rows and k:
            DP = dpa.reshape(rows, k).astype(np.float64)
            P = pa.reshape(rows, k).astype(np.float64)
            dot = (DP * P).sum(axis=-1, keepdims=True)
            ds.reshape(rows, k)[...] = (P * (DP - dot)).astype(np.float32)
        return NpBuf(ds, np.float32)
