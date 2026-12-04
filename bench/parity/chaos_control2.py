# -*- coding: utf-8 -*-
"""混沌对照 v2：对 PyT 全部参数加不同幅度相对噪声，测「第0步偏差 → 20步放大」。
若某一档扰动使 step0 loss 偏差 ≈ ORV 对拍时的 1.4e-5，而 20 步偏差达到 ~1e-2，
则 ORV 的 AttnRes 轨迹分歧属于浮点混沌放大，而不是系统性数学错误。"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.environ.get("PYT_DIR", "/home/featurize/orvbench/ref_pyt"))
import model_v3 as M


def build(seq=256, d=512, layers=4, E=4, n_q=8, d_ff=2048, vocab=96000):
    cfg = M.TGAIV3Config(
        vocab_size=vocab, d_model=d, n_layers=layers, n_heads=n_q,
        n_kv_heads=0, d_ff=d_ff, n_experts=E, n_activated=2,
        n_shared_experts=1, max_seq_len=seq, csa_compress=4,
        csa_conv_kernel=3, csa_local_window=0, csa_latent=0,
        attn_global_every=1, rope_theta=500000.0, attn_qk_norm=True,
        tie_embeddings=True, moe_post_norm=True, moe_balance="sign",
        attn_res_enabled=True, attn_res_block=4, pad_token_id=256)
    torch.manual_seed(1234)
    mod = M.TGAIV3Model(cfg).cuda()
    mod.eval()
    return mod


def run(mod, data, steps=20, lr=3e-4):
    opt = torch.optim.AdamW(mod.parameters(), lr=lr, betas=(0.9, 0.999),
                            eps=1e-8, weight_decay=0.1)
    losses = []
    for i in range(steps):
        x = torch.tensor(data[i][:-1].reshape(1, -1), device="cuda")
        y = torch.tensor(data[i][1:].reshape(1, -1), device="cuda")
        out = mod(x)
        logits = out[0] if isinstance(out, tuple) else out
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.shape[-1]).float(),
            y[:, :-1].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach().cpu()))
    return losses


def main():
    seq = 256
    rng = np.random.default_rng(42)
    data = rng.integers(0, 96000, (20, seq + 1)).astype(np.int64)

    torch.manual_seed(0)
    base = run(build(), data)

    print("%-12s %14s %14s %14s" % ("perturb(rel)", "step0 dLoss", "max20 dLoss", "final dLoss"))
    for scale in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
        torch.manual_seed(0)
        mod = build()
        g = torch.Generator(device="cuda").manual_seed(7)
        with torch.no_grad():
            for p in mod.parameters():
                p.add_(torch.randn(p.shape, generator=g, device="cuda") * scale
                        * p.abs().mean().clamp_min(1e-3))
        cur = run(mod, data)
        d = np.abs(np.array(cur) - np.array(base))
        print("%-12.0e %14.3e %14.3e %14.3e" % (scale, d[0], d.max(), d[-1]))


if __name__ == "__main__":
    main()
