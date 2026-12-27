# -*- coding: utf-8 -*-
"""R190 — 最小 DiT（diffusion transformer）图像生成基建：AdaLN-Zero block + ε 训练 + DDIM 采样。

在 R117 的扩散原语（NoiseSchedule / sinusoidal_timestep_embedding）与 R189 的 patchify 之上，
补上「图像扩散」的第一块可训骨架（优先级：多模态 > 图像生成 > 扩散语言模型）：

  * ``TimestepEmbedder``      t → sinusoidal → 2 层 MLP → d_model
  * ``DiTBlock``              自适应 LayerNorm（adaLN 6 份：shift/scale/gate × attn/mlp）的 Transformer block
  * ``DiT``                   patchify → Linear → +pos → depth 个 DiTBlock → 末 adaLN → Linear → unpatchify → ε
  * ``make_diffusion_batch``  q_sample: x_t = √ᾱ_t·x₀ + √(1-ᾱ_t)·ε（numpy）
  * ``ddim_sample``           从噪声用 DDIM（eta=0，确定性）采样出图像

所有算子都是 ORV 已有算子（Linear / LayerNorm / SDPA / gelu / chunk）。
"""
import numpy as np

import tgai_go.train as T
from tgai_go.train import functional as Fn
from tgai_go.train.diffusion import sinusoidal_timestep_embedding
from tgai_go.train.multimodal import patchify

__all__ = ["TimestepEmbedder", "DiTBlock", "DiT", "unpatchify",
           "make_diffusion_batch", "ddim_sample"]


def unpatchify(tokens, patch_size, img_size, in_ch):
    """[B, N, C*P*P] → [B, C, H, W]（patchify 的逆）。"""
    B, N, D = int(tokens.shape[0]), int(tokens.shape[1]), int(tokens.shape[2])
    P = int(patch_size)
    H = W = int(img_size)
    gh, gw = H // P, W // P
    if gh * gw != N or in_ch * P * P != D:
        raise ValueError("unpatchify 尺寸不符: N=%d D=%d vs img=%d P=%d C=%d"
                         % (N, D, img_size, P, in_ch))
    return (tokens.reshape(B, gh, gw, in_ch, P, P)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(B, in_ch, H, W))


class TimestepEmbedder(T.nn.Module):
    """t（整数索引）→ sinusoidal → 2 层 MLP → [B, d_model]。"""

    def __init__(self, d_model, hidden=None, max_period=10000.0):
        super().__init__()
        self.d_model = int(d_model)
        self.max_period = float(max_period)
        h = int(hidden or d_model)
        self.fc1 = T.nn.Linear(self.d_model, h)
        self.fc2 = T.nn.Linear(h, self.d_model)

    def forward(self, t):
        # t: numpy int 数组（或可转 numpy 的）→ sinusoidal Tensor [B,d]
        emb = sinusoidal_timestep_embedding(np.asarray(t).reshape(-1), self.d_model,
                                             self.max_period)
        # R227: sinusoidal 是在 CPU 上算的常量；模型搬到 CUDA 后要先把 emb 搬过去，
        # 否则 fc1(emb) 混用 CPU/CUDA 张量报错。
        if getattr(self.fc1.weight, "device", "cpu") == "cuda":
            emb = emb.cuda()
        return self.fc2(Fn.gelu(self.fc1(emb)))


class DiTBlock(T.nn.Module):
    """AdaLN（shift/scale/gate）条件的 Transformer block（双向注意力）。"""

    def __init__(self, d_model, n_heads, mlp_ratio=4.0, eps=1e-5):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model=%d 不能被 n_heads=%d 整除" % (d_model, n_heads))
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.ln1 = T.nn.LayerNorm(self.d_model, eps=eps, elementwise_affine=False)
        self.q_proj = T.nn.Linear(self.d_model, self.d_model)
        self.k_proj = T.nn.Linear(self.d_model, self.d_model)
        self.v_proj = T.nn.Linear(self.d_model, self.d_model)
        self.o_proj = T.nn.Linear(self.d_model, self.d_model)
        self.ln2 = T.nn.LayerNorm(self.d_model, eps=eps, elementwise_affine=False)
        h = int(self.d_model * mlp_ratio)
        self.fc1 = T.nn.Linear(self.d_model, h)
        self.fc2 = T.nn.Linear(h, self.d_model)
        # 6 份调制：shift/scale/gate for attn + shift/scale/gate for mlp
        self.ada = T.nn.Linear(self.d_model, 6 * self.d_model)

    def forward(self, x, c):
        """c: [B, d_model]（2D 时间条件）→ 6 份调制各自 reshape 成 [B,1,D]。"""
        B, S, D = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        H, Dh = self.n_heads, self.d_head
        sh1, sc1, ga1, sh2, sc2, ga2 = T.chunk(self.ada(c), 6, dim=1)   # [B, D] each
        sh1 = sh1.reshape(B, 1, D); sc1 = sc1.reshape(B, 1, D); ga1 = ga1.reshape(B, 1, D)
        sh2 = sh2.reshape(B, 1, D); sc2 = sc2.reshape(B, 1, D); ga2 = ga2.reshape(B, 1, D)

        h = self.ln1(x) * (1.0 + sc1) + sh1

        def split(t):
            return t.reshape(B, S, H, Dh).permute(0, 2, 1, 3).reshape(B * H, S, Dh)

        q = split(self.q_proj(h.reshape(B * S, D)))
        k = split(self.k_proj(h.reshape(B * S, D)))
        v = split(self.v_proj(h.reshape(B * S, D)))
        o = Fn.scaled_dot_product_attention(q, k, v, causal=False)
        o = o.reshape(B, H, S, Dh).permute(0, 2, 1, 3).reshape(B * S, D)
        x = x + ga1 * self.o_proj(o).reshape(B, S, D)

        h2 = self.ln2(x) * (1.0 + sc2) + sh2
        y = self.fc2(Fn.gelu(self.fc1(h2.reshape(B * S, D)))).reshape(B, S, D)
        return x + ga2 * y


class DiT(T.nn.Module):
    """最小 DiT：输入带噪图 x_t 与时间 t，预测噪声 ε（与 x_t 同形）。"""

    def __init__(self, in_ch=3, img_size=16, patch_size=8, d_model=64,
                 depth=2, n_heads=4, mlp_ratio=4.0, eps=1e-5):
        super().__init__()
        if int(img_size) % int(patch_size):
            raise ValueError("img_size 必须能被 patch_size 整除")
        self.in_ch = int(in_ch)
        self.img_size = int(img_size)
        self.patch_size = int(patch_size)
        self.d_model = int(d_model)
        self.n_tokens = (self.img_size // self.patch_size) ** 2
        self.patch_dim = self.in_ch * self.patch_size ** 2
        self.patch_embed = T.nn.Linear(self.patch_dim, self.d_model)
        self.pos_embed = T.nn.Parameter(
            np.random.default_rng(0).normal(0.0, 0.02, (1, self.n_tokens, self.d_model)).astype(np.float32))
        self.t_embed = TimestepEmbedder(self.d_model)
        self.blocks = T.nn.ModuleList(
            [DiTBlock(self.d_model, n_heads, mlp_ratio, eps) for _ in range(int(depth))])
        self.ln_f = T.nn.LayerNorm(self.d_model, eps=eps, elementwise_affine=False)
        self.final_ada = T.nn.Linear(self.d_model, 2 * self.d_model)
        self.final_linear = T.nn.Linear(self.d_model, self.patch_dim)

    def forward(self, x_t, t):
        B = int(x_t.shape[0])
        p = self.patch_embed(patchify(x_t, self.patch_size).reshape(B * self.n_tokens, self.patch_dim))
        x = p.reshape(B, self.n_tokens, self.d_model) + self.pos_embed
        c = self.t_embed(t)                     # [B,d_model]
        for blk in self.blocks:
            x = blk(x, c)
        sh, sc = T.chunk(self.final_ada(c), 2, dim=1)     # [B, D] each
        x = self.ln_f(x) * (1.0 + sc.reshape(B, 1, self.d_model)) + sh.reshape(B, 1, self.d_model)
        out = self.final_linear(x.reshape(B * self.n_tokens, self.d_model))
        return unpatchify(out.reshape(B, self.n_tokens, self.patch_dim),
                          self.patch_size, self.img_size, self.in_ch)


def make_diffusion_batch(sched, x0, rng, timesteps=None):
    """给一个 batch 的干净图 x0（np [B,C,H,W]）→ (x_t, t, eps)（numpy float32 / int64）。"""
    x0 = np.asarray(x0, dtype=np.float32)
    B = int(x0.shape[0])
    Tn = int(sched.timesteps)
    t = (rng.integers(0, Tn, size=B).astype(np.int64) if timesteps is None
         else np.asarray(timesteps, dtype=np.int64).reshape(B))
    eps = rng.normal(size=x0.shape).astype(np.float32)
    ab = np.asarray(sched.alphas_cumprod, dtype=np.float32)[t]
    ab = ab.reshape((B,) + (1,) * (x0.ndim - 1))
    xt = np.sqrt(ab) * x0 + np.sqrt(1.0 - ab) * eps
    return xt.astype(np.float32), t, eps


def ddim_sample(model, sched, shape, steps=8, seed=0, t_start=None):
    """DDIM（eta=0，确定性）采样：返回 (x_out[np], 轨迹 list[np])。

    `shape` = (B, C, H, W)。`steps` 为采样步数；时间索引在 [0, t_start] 上等距取。
    """
    rng = np.random.default_rng(int(seed))
    Tn = int(sched.timesteps)
    t_start = Tn - 1 if t_start is None else int(t_start)
    # 等距时间表（从大到小），最后一步到 0
    ts = np.linspace(t_start, 0, int(steps) + 1).round().astype(np.int64)
    ts = [int(v) for v in ts]
    x = rng.normal(size=shape).astype(np.float32)
    hist = [x.copy()]
    for i in range(len(ts) - 1):
        t, t_prev = ts[i], ts[i + 1]
        xt = T.tensor(x)
        with T.no_grad():
            eps = model(xt, np.full((shape[0],), t, dtype=np.int64))
        eps = np.asarray(eps.to_numpy(), dtype=np.float32)
        x = sched.ddim_step(x, t, t_prev, eps, eta=0.0)
        hist.append(np.asarray(x, dtype=np.float32))
    return np.asarray(x, dtype=np.float32), hist
