# -*- coding: utf-8 -*-
"""DeepSeek-style Multi-head Latent Attention (MLA) block — R56 / M2.

Generic block, not model-specific:
  x [B,S,D]
  q:  optional low-rank q_lora_rank path (W_dq → RMSNorm → W_uq), else W_uq directly
  kv: W_dkv → [kv_lora_rank + qk_rope_head_dim]; RMSNorm(kv_lora) → W_ukv →
      per-head (qk_nope_head_dim, v_head_dim)
  RoPE is applied only to the shared qk_rope_head_dim slices (q_pe / k_pe)
  attention: scaled dot product, causal, over concat(q_nope,q_pe) and
      concat(k_nope, k_pe broadcast per head)
  output: W_o (n_heads*v_head_dim → out_dim)

All weights are fp32 `T.nn.Parameter`; forward is differentiable with the
existing ORV primitives (matmul, RMSNorm, rope_tables, cat, SDPA).  The module
is a correctness-first reference block; no fused MLA kernel yet.
"""
import numpy as np

from . import Tensor, _as_tensor

__all__ = ["MLA"]


class MLA(object):
    def __init__(self, d_model, n_heads, kv_lora_rank=32, q_lora_rank=None,
                 qk_nope_head_dim=32, qk_rope_head_dim=16, v_head_dim=32,
                 out_dim=None, rope_theta=10000.0, eps=1e-6, init_std=0.02,
                 seed=0, gated=False, sink=False):
        import tgai_go.train as T
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.kv_lora_rank = int(kv_lora_rank)
        self.q_lora_rank = None if q_lora_rank is None else int(q_lora_rank)
        self.qk_nope_head_dim = int(qk_nope_head_dim)
        self.qk_rope_head_dim = int(qk_rope_head_dim)
        self.v_head_dim = int(v_head_dim)
        self.out_dim = int(out_dim or d_model)
        self.rope_theta = float(rope_theta)
        self.eps = float(eps)
        self.gated = bool(gated)
        self.sink = bool(sink)
        rng = np.random.default_rng(seed)

        def w(shape):
            return T.nn.Parameter((rng.normal(0, init_std, shape)).astype(np.float32))

        dn, dr, dv = self.qk_nope_head_dim, self.qk_rope_head_dim, self.v_head_dim
        self.W_dq = w((self.q_lora_rank, self.d_model)) if self.q_lora_rank else None
        self.q_a_ln = T.nn.RMSNorm(self.q_lora_rank, eps=eps) if self.q_lora_rank else None
        self.W_uq = w((self.n_heads * (dn + dr),
                       self.q_lora_rank if self.q_lora_rank else self.d_model))
        self.W_dkv = w((self.kv_lora_rank + dr, self.d_model))
        self.kv_a_ln = T.nn.RMSNorm(self.kv_lora_rank, eps=eps)
        self.W_ukv = w((self.n_heads * (dn + dv), self.kv_lora_rank))
        self.W_o = w((self.out_dim, self.n_heads * dv))
        # optional sigmoid output gate: sigmoid(x @ W_gate.T) elementwise on
        # the attention output [B,S,H*dv] before W_o (generic gated-attention
        # variant; not claiming a specific model's exact formula).
        self.W_gate = w((self.n_heads * dv, self.d_model)) if self.gated else None
        # optional per-head attention sink logit (0-init): appended to the
        # softmax logits with zero value contribution (sink=True → manual
        # attention path; sink=False keeps SDPA).
        self.sink_logits = T.nn.Parameter(np.zeros(self.n_heads, np.float32)) if self.sink else None

    def parameters(self):
        ps = [self.W_uq, self.W_dkv, self.W_ukv, self.W_o]
        if self.W_dq is not None:
            ps.append(self.W_dq)
        if self.W_gate is not None:
            ps.append(self.W_gate)
        if self.sink_logits is not None:
            ps.append(self.sink_logits)
        return ps + [m.weight for m in (self.q_a_ln, self.kv_a_ln) if m is not None]

    def __call__(self, x):
        import tgai_go.train as T
        from .qwen import rope_tables
        x = _as_tensor(x)
        if x.ndim != 3:
            raise ValueError("MLA 期望 x [B,S,D]，收到 shape=%s" % (x.shape,))
        B, S, D = [int(v) for v in x.shape]
        if D != self.d_model:
            raise ValueError("MLA: 输入 D=%d != d_model=%d" % (D, self.d_model))
        H = self.n_heads
        dn, dr, dv = self.qk_nope_head_dim, self.qk_rope_head_dim, self.v_head_dim
        h = x.reshape(B * S, D)

        # ---- queries ----
        if self.q_lora_rank is not None:
            q_lat = self.q_a_ln(h @ self.W_dq.T)
            q = q_lat @ self.W_uq.T
        else:
            q = h @ self.W_uq.T
        q = q.reshape(B, S, H, dn + dr)
        q_nope = q[:, :, :, :dn]
        q_pe = q[:, :, :, dn:]

        # ---- kv latent + shared rope key ----
        kv = h @ self.W_dkv.T
        kv_lat = self.kv_a_ln(kv[:, :self.kv_lora_rank])
        k_pe = kv[:, self.kv_lora_rank:]
        kv_b = kv_lat @ self.W_ukv.T
        kv_b = kv_b.reshape(B, S, H, dn + dv)
        k_nope = kv_b[:, :, :, :dn]
        v = kv_b[:, :, :, dn:]

        # ---- RoPE (half-split) on q_pe per head and shared k_pe ----
        cos, sin = rope_tables(S, dr, self.rope_theta)
        cos_rows = np.tile(np.repeat(cos, H, axis=0), (B, 1)).astype(np.float32)
        sin_rows = np.tile(np.repeat(sin, H, axis=0), (B, 1)).astype(np.float32)
        qpf = q_pe.reshape(B * S * H, dr)
        ct = _as_tensor(cos_rows).to(x.device)
        st = _as_tensor(sin_rows).to(x.device)
        qh = dr // 2
        qrot = T.cat([-qpf[:, qh:], qpf[:, :qh]], dim=-1)
        q_pe_r = (qpf * ct + qrot * st).reshape(B, S, H, dr)

        kpf = k_pe.reshape(B * S, dr)
        cos_b = _as_tensor(np.tile(cos, (B, 1)).astype(np.float32)).to(x.device)
        sin_b = _as_tensor(np.tile(sin, (B, 1)).astype(np.float32)).to(x.device)
        krot = T.cat([-kpf[:, qh:], kpf[:, :qh]], dim=-1)
        k_pe_r = (kpf * cos_b + krot * sin_b).reshape(B, S, dr)
        k_pe_r = k_pe_r.reshape(B, S, 1, dr).repeat_interleave(H, dim=2)

        q_cat = T.cat([q_nope, q_pe_r], dim=-1)          # [B,S,H,dn+dr]
        k_cat = T.cat([k_nope, k_pe_r], dim=-1)          # [B,S,H,dn+dr]
        q_cat = q_cat.permute(0, 2, 1, 3).reshape(B * H, S, dn + dr)
        k_cat = k_cat.permute(0, 2, 1, 3).reshape(B * H, S, dn + dr)
        vv = v.permute(0, 2, 1, 3).reshape(B * H, S, dv)
        if self.sink_logits is not None:
            scores = (q_cat @ k_cat.permute(0, 2, 1)) * (1.0 / np.sqrt(float(dn + dr)))
            causal = np.triu(np.full((S, S), -1e9, np.float32), 1)
            mt = _as_tensor(np.tile(causal, (B * H, 1, 1))).to(x.device)
            scores = scores + mt
            # order of q_cat is (b, h) flattened: H repeated for each b
            svec = self.sink_logits.reshape(1, H)
            svec = T.cat([svec] * B, dim=0).reshape(B * H, 1, 1)
            scol = T.cat([svec] * S, dim=1)                    # [BH, S, 1]
            probs = T.functional.softmax(T.cat([scores, scol], dim=-1), axis=-1)  # [BH,S,S+1]
            vz = _as_tensor(np.zeros((B * H, 1, dv), np.float32)).to(x.device)
            o = probs @ T.cat([vv, vz], dim=1)                 # [BH,S,dv]
        else:
            o = T.functional.scaled_dot_product_attention(q_cat, k_cat, vv, is_causal=True)
        o = o.reshape(B, H, S, dv).permute(0, 2, 1, 3).reshape(B * S, H * dv)
        if self.W_gate is not None:
            _g = (h @ self.W_gate.T) * -1.0
            o = o * (1.0 / (1.0 + _g.exp()))
        y = (o @ self.W_o.T).reshape(B, S, self.out_dim)
        return y
