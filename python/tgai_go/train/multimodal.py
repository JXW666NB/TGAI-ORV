# -*- coding: utf-8 -*-
"""R189 — 最小多模态（视觉-语言）基建：patchify → ViT → 投影 → 图文拼接 → LM。

目标：给「多模态 > 图像生成 > 扩散语言模型」这条优先线补上第一块可训地基。
只用 ORV 已有算子（Conv2d/Linear/LayerNorm/SDPA/cat），不引入新后端/新内核。

提供的部件
----------
``patchify(images, patch_size)``      [B,C,H,W] → [B,N,C*P*P]（N=(H/P)*(W/P)）
``PatchEmbed``                        patchify + Linear（Conv2d 也可，但 Linear 更简单可控）
``ViTBlock``                          预 LN 的 Transformer 编码块（**双向** SDPA，无因果 mask）
``VisionTransformer``                 PatchEmbed + 可学习位置编码 + 若干 ViTBlock + 末 LN
``ImageProjector``                    vision d → LM d 的 2 层 MLP（gelu）
``build_image_text_sequence``         图像 token + 文本 embedding → 拼接序列 + 模态 mask
``TinyVLM``                           端到端最小 VLM：images + ids → 文本位置 logits

约定：本模块的 forward 都是「整批、无 mask」的最小形态；序列长度/注意力 mask 的扩展
留给上层（VLM 训练循环）。
"""

import numpy as np

import tgai_go.train as T
from tgai_go.train import functional as Fn

__all__ = ["patchify", "PatchEmbed", "ViTBlock", "VisionTransformer",
           "ImageProjector", "build_image_text_sequence", "TinyVLM"]


def patchify(images, patch_size):
    """[B, C, H, W] → [B, N, C*P*P]，N = (H/P)*(W/P)。

    和 torch 的 `unfold`/`Conv2d(kernel=stride=P)` 同语义：按 raster 顺序切 patch。
    """
    shp = tuple(int(s) for s in images.shape)
    if len(shp) != 4:
        raise ValueError("patchify 需要 [B,C,H,W]，收到 %r" % (shp,))
    B, C, H, W = shp
    P = int(patch_size)
    if P < 1 or H % P or W % P:
        raise ValueError("patch_size=%d 不能整除 H=%d / W=%d" % (P, H, W))
    gh, gw = H // P, W // P
    # [B,C,gh,P,gw,P] → [B,gh,gw,C,P,P] → [B,N,C*P*P]
    return (images.reshape(B, C, gh, P, gw, P)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(B, gh * gw, C * P * P))


class PatchEmbed(T.nn.Module):
    """图像 → patch tokens：[B,C,H,W] → [B,N,d]。"""

    def __init__(self, in_ch=3, patch_size=8, d_model=128):
        super().__init__()
        self.in_ch = int(in_ch)
        self.patch_size = int(patch_size)
        self.d_model = int(d_model)
        self.proj = T.nn.Linear(self.in_ch * self.patch_size ** 2, self.d_model)

    def forward(self, images):
        B = int(images.shape[0])
        p = patchify(images, self.patch_size)       # [B,N,C*P*P]
        N = int(p.shape[1])
        return self.proj(p.reshape(B * N, self.in_ch * self.patch_size ** 2)).reshape(B, N, self.d_model)


class ViTBlock(T.nn.Module):
    """预 LN、双向注意力的 Transformer 编码块（ViT 风格）。"""

    def __init__(self, d_model, n_heads, mlp_ratio=4.0, eps=1e-5):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model=%d 不能被 n_heads=%d 整除" % (d_model, n_heads))
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.ln1 = T.nn.LayerNorm(self.d_model, eps=eps)
        self.q_proj = T.nn.Linear(self.d_model, self.d_model)
        self.k_proj = T.nn.Linear(self.d_model, self.d_model)
        self.v_proj = T.nn.Linear(self.d_model, self.d_model)
        self.o_proj = T.nn.Linear(self.d_model, self.d_model)
        self.ln2 = T.nn.LayerNorm(self.d_model, eps=eps)
        h = int(self.d_model * mlp_ratio)
        self.fc1 = T.nn.Linear(self.d_model, h)
        self.fc2 = T.nn.Linear(h, self.d_model)

    def forward(self, x):
        B, S, D = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        H, Dh = self.n_heads, self.d_head

        def split(t):
            return t.reshape(B, S, H, Dh).permute(0, 2, 1, 3).reshape(B * H, S, Dh)

        h = self.ln1(x)
        q = split(self.q_proj(h.reshape(B * S, D)))
        k = split(self.k_proj(h.reshape(B * S, D)))
        v = split(self.v_proj(h.reshape(B * S, D)))
        o = Fn.scaled_dot_product_attention(q, k, v, causal=False)
        o = o.reshape(B, H, S, Dh).permute(0, 2, 1, 3).reshape(B * S, D)
        x = x + self.o_proj(o).reshape(B, S, D)
        h2 = self.ln2(x).reshape(B * S, D)
        x = x + self.fc2(Fn.gelu(self.fc1(h2))).reshape(B, S, D)
        return x


class VisionTransformer(T.nn.Module):
    """最小 ViT 编码器：PatchEmbed + 可学习 1D 位置编码 + depth 个 ViTBlock + 末 LN。

    forward(images) → [B, N, d_model]；`pooled` 可取 `mean over tokens` 给分类/投影用。
    """

    def __init__(self, img_size=32, patch_size=8, in_ch=3, d_model=128,
                 depth=2, n_heads=4, mlp_ratio=4.0, eps=1e-5):
        super().__init__()
        if int(img_size) % int(patch_size):
            raise ValueError("img_size=%d 不能被 patch_size=%d 整除" % (img_size, patch_size))
        self.img_size = int(img_size)
        self.patch_size = int(patch_size)
        self.d_model = int(d_model)
        self.n_tokens = (self.img_size // self.patch_size) ** 2
        self.patch_embed = PatchEmbed(in_ch, patch_size, d_model)
        self.pos_embed = T.nn.Parameter(
            (np.random.default_rng(0).normal(0.0, 0.02, (1, self.n_tokens, self.d_model))
             ).astype(np.float32))
        # 必须 ModuleList：ORV 的 Module 只把直接赋值的 Module/Parameter 收进 _mods/_params（普通 list 不注册）
        self.blocks = T.nn.ModuleList(
            [ViTBlock(d_model, n_heads, mlp_ratio, eps) for _ in range(int(depth))])
        self.ln = T.nn.LayerNorm(self.d_model, eps=eps)

    def forward(self, images):
        x = self.patch_embed(images) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.ln(x)

    def pooled(self, images):
        """图像级向量：[B, d_model]（token 均值池化）。"""
        x = self.forward(images)
        B = int(x.shape[0])
        N, D = int(x.shape[1]), int(x.shape[2])
        return x.reshape(B, N, D).mean(axis=1)


class ImageProjector(T.nn.Module):
    """vision d → LM d 的 2 层 MLP（gelu）+ 末 LN（LLaVA 式 connector 的最小形态）。"""

    def __init__(self, d_vision, d_lm, hidden=None):
        super().__init__()
        h = int(hidden or d_vision)
        self.ln = T.nn.LayerNorm(d_vision)
        self.fc1 = T.nn.Linear(d_vision, h)
        self.fc2 = T.nn.Linear(h, d_lm)

    def forward(self, v):
        v = self.ln(v)
        return self.fc2(Fn.gelu(self.fc1(v)))


def build_image_text_sequence(image_tokens, text_embeds, text_mask=None):
    """把图像 token [B,Ni,d] 拼到文本 embedding [B,Nt,d] 前面 → (seq [B,Ni+Nt,d], info dict)。

    info: ``n_image``、``n_text``、``image_mask``（np bool [B, Ni+Nt]）、
    ``text_mask``（np bool，把 text_mask 补到前面 Ni 个 False）。
    """
    a = image_tokens
    b = text_embeds
    if len(tuple(a.shape)) != 3 or len(tuple(b.shape)) != 3:
        raise ValueError("image_tokens/text_embeds 都要是 [B,N,d]")
    if int(a.shape[0]) != int(b.shape[0]) or int(a.shape[2]) != int(b.shape[2]):
        raise ValueError("image_tokens %r 与 text_embeds %r 的 B/d 不一致"
                         % (tuple(a.shape), tuple(b.shape)))
    B, Ni, D = int(a.shape[0]), int(a.shape[1]), int(a.shape[2])
    Nt = int(b.shape[1])
    seq = T.cat([a, b], dim=1)
    info = {"n_image": Ni, "n_text": Nt,
            "image_mask": np.concatenate(
                [np.ones((B, Ni), dtype=bool), np.zeros((B, Nt), dtype=bool)], axis=1)}
    if text_mask is not None:
        tm = np.asarray(text_mask, dtype=bool)
        info["text_mask"] = np.concatenate(
            [np.zeros((B, Ni), dtype=bool), tm], axis=1)
    return seq, info


class TinyVLM(T.nn.Module):
    """最小端到端 VLM：ViT → ImageProjector → 拼在文本 embedding 前 → LM head。

    forward(images, ids) → logits [B, Ni+Nt, vocab]（前 Ni 个位置是图像 token 的输出）。
    ``text_logits`` 取后 Nt 个位置的 logits 供 CE 用。
    """

    def __init__(self, vocab_size=256, d_lm=128, img_size=32, patch_size=8,
                 in_ch=3, d_vision=128, depth=2, n_heads=4, mlp_ratio=4.0,
                 depth_fusion=1):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_lm = int(d_lm)
        self.vision = VisionTransformer(img_size=img_size, patch_size=patch_size,
                                        in_ch=in_ch, d_model=d_vision, depth=depth,
                                        n_heads=n_heads, mlp_ratio=mlp_ratio)
        self.projector = ImageProjector(d_vision, d_lm, hidden=d_vision)
        self.embed = T.nn.Embedding(self.vocab_size, d_lm)
        # 图文拼接后的「融合 Transformer」：文本位置通过双向注意力看到图像 token
        # （没有它，text logits 只依赖文本 embedding，vision 塔拿不到梯度）
        self.fusion = T.nn.ModuleList(
            [ViTBlock(d_lm, n_heads, mlp_ratio) for _ in range(int(depth_fusion))])
        self.head = T.nn.Linear(d_lm, self.vocab_size, bias=False)
        self.n_image = self.vision.n_tokens

    def forward(self, images, ids):
        if len(tuple(images.shape)) == 5:
            # 多图： [B,N,C,H,W] → 每张图各出 Ni 个 token → 拼成 [B, N*Ni, d_lm]
            # （注意：padding 图目前也会产生 token；attention mask 留给上层，见 multimodal_data）
            B, N = int(images.shape[0]), int(images.shape[1])
            v = self.projector(self.vision(images.reshape(B * N, *images.shape[2:])))
            vt = v.reshape(B, N * self.n_image, self.d_lm)
        else:
            vt = self.projector(self.vision(images))     # [B,Ni,d_lm]
        tt = self.embed(ids)                          # [B,Nt,d_lm]
        seq, info = build_image_text_sequence(vt, tt)
        for blk in self.fusion:
            seq = blk(seq)
        B, S, D = int(seq.shape[0]), int(seq.shape[1]), int(seq.shape[2])
        logits = self.head(seq.reshape(B * S, D)).reshape(B, S, self.vocab_size)
        return logits

    def text_logits(self, images, ids):
        logits = self.forward(images, ids)
        ni = int(self.n_image) * (int(images.shape[1]) if len(tuple(images.shape)) == 5 else 1)
        nt = int(ids.shape[1])
        B = int(ids.shape[0])
        return logits.reshape(B, ni + nt, self.vocab_size)[:, ni:, :]
