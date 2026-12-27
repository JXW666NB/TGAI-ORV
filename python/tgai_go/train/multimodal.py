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


def _seq_key_mask(image_mask, attention_mask, B, n_img, n_patch, n_text):
    """把 image_mask [B,N] / attention_mask [B,T] 拼成 token 级 key mask [B, N*n_patch+T]。

    True = 有效 key（参与注意力）；False = padding（被 mask 掉，不参与 softmax）。
    给 None 时该模态视为全部有效。
    """
    parts = []
    if n_img > 0:
        if image_mask is None:
            im = np.ones((B, n_img), dtype=bool)
        else:
            im = np.asarray(image_mask, dtype=bool)
            if im.ndim == 1:
                im = im.reshape(B, -1)
            if im.shape != (B, n_img):
                raise ValueError("image_mask 形状 %r 与 (B=%d, N=%d) 不符。修法：检查上面给出的形状："
                                 "左边最后一维要等于右边倒数第二维；需要广播时先 reshape"
                                 % (tuple(im.shape), B, n_img))
        parts.append(np.repeat(im, int(n_patch), axis=1))
    if attention_mask is None:
        tm = np.ones((B, n_text), dtype=bool)
    else:
        tm = np.asarray(attention_mask, dtype=bool)
        if tm.shape != (B, n_text):
            raise ValueError("attention_mask 形状 %r 与 (B=%d, T=%d) 不符。修法：检查上面给出的形状："
                             "左边最后一维要等于右边倒数第二维；需要广播时先 reshape"
                             % (tuple(tm.shape), B, n_text))
    parts.append(tm)
    return np.concatenate(parts, axis=1)


def _additive_key_mask(key_mask, n_heads):
    """bool [B,S]（True=可见）→ 加性 0/-inf，形状 [B*H, 1, S]（可广播到 SDPA 的 [BH,S,S]）。

    整行都被 mask（该样本没有任何有效 key）时把该行改成全可见：softmax 全 -inf 出 NaN；
    这些位置本来就不会进 loss（labels=ignore_index），保数值安全优先。
    """
    km = np.asarray(key_mask, dtype=bool)
    if km.ndim != 2:
        raise ValueError("key_mask 需要 [B,S] bool，收到 %r" % (tuple(km.shape),))
    B, S = km.shape
    empty = ~km.any(axis=1)
    if bool(empty.any()):
        km = km.copy()
        km[empty] = True
    add = np.where(km, np.float32(0.0), np.float32(-np.inf)).astype(np.float32)
    out = np.broadcast_to(add[:, None, None, :], (B, int(n_heads), 1, S))
    return np.ascontiguousarray(out.reshape(B * int(n_heads), 1, S))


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

    def forward(self, x, attn_mask=None):
        """x: [B,S,D]。attn_mask: 可选加性掩码（可广播到 [B*H,S,S]），R227 起用于 padding mask。"""
        B, S, D = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        H, Dh = self.n_heads, self.d_head

        def split(t):
            return t.reshape(B, S, H, Dh).permute(0, 2, 1, 3).reshape(B * H, S, Dh)

        h = self.ln1(x)
        q = split(self.q_proj(h.reshape(B * S, D)))
        k = split(self.k_proj(h.reshape(B * S, D)))
        v = split(self.v_proj(h.reshape(B * S, D)))
        am = None
        if attn_mask is not None:
            am = (attn_mask if isinstance(attn_mask, T.Tensor)
                  else T.tensor(np.ascontiguousarray(attn_mask, np.float32)))
            if getattr(am, "device", "cpu") != getattr(x, "device", "cpu"):
                am = am.to(x.device)
        o = Fn.scaled_dot_product_attention(q, k, v, causal=False, attn_mask=am)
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

    def forward(self, images, ids, image_mask=None, attention_mask=None):
        """images: [B,C,H,W] 或 [B,N,C,H,W]；ids: [B,T]（Tensor 或 numpy）。

        image_mask [B,N]（True=该图有效）与 attention_mask [B,T]（True=该文本 token 有效）
        用来把 padding 图/文本 token 从注意力 key 里 mask 掉（R227）；None = 全有效。
        """
        shp = tuple(int(s) for s in images.shape)
        if len(shp) == 5:
            # 多图： [B,N,C,H,W] → 每张图各出 Ni 个 token → 拼成 [B, N*Ni, d_lm]
            B, N = shp[0], shp[1]
            n_img = N
            v = self.projector(self.vision(images.reshape(B * N, *shp[2:])))
            vt = v.reshape(B, N * self.n_image, self.d_lm)
        elif len(shp) == 4:
            B = shp[0]
            n_img = 1
            vt = self.projector(self.vision(images))     # [B,Ni,d_lm]
        else:
            raise ValueError("TinyVLM: images 需要 4D [B,C,H,W] 或 5D [B,N,C,H,W]，收到 %r" % (shp,))
        ids_np = ids.to_numpy() if isinstance(ids, T.Tensor) else np.asarray(ids)
        if ids_np.ndim != 2 or int(ids_np.shape[0]) != B:
            raise ValueError("TinyVLM: ids 需要 [B,T] 且 B=%d，收到 %r" % (B, tuple(ids_np.shape)))
        n_text = int(ids_np.shape[1])
        tt = self.embed(ids)                          # [B,Nt,d_lm]
        seq, info = build_image_text_sequence(vt, tt)
        seq_mask = _seq_key_mask(image_mask, attention_mask, B, n_img,
                                 self.n_image, n_text)
        am = None
        if not bool(seq_mask.all()):
            am = T.tensor(_additive_key_mask(seq_mask, self.fusion[0].n_heads))
            if getattr(vt, "device", "cpu") != "cpu":
                am = am.to(vt.device)
        for blk in self.fusion:
            seq = blk(seq, attn_mask=am)
        B, S, D = int(seq.shape[0]), int(seq.shape[1]), int(seq.shape[2])
        logits = self.head(seq.reshape(B * S, D)).reshape(B, S, self.vocab_size)
        return logits

    def text_logits(self, images, ids, image_mask=None, attention_mask=None):
        logits = self.forward(images, ids, image_mask=image_mask,
                              attention_mask=attention_mask)
        ni = int(self.n_image) * (int(images.shape[1]) if len(tuple(images.shape)) == 5 else 1)
        nt = int(ids.shape[1])
        B = int(ids.shape[0])
        return logits.reshape(B, ni + nt, self.vocab_size)[:, ni:, :]
