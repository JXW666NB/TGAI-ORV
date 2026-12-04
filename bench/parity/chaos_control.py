# -*- coding: utf-8 -*-
"""混沌对照：PyT 自身在 1e-8 级参数扰动下，20 步 loss 会偏离多少？
用来判断 ORV vs PyT 的 AttnRes 轨迹分歧（~6.7e-2）是浮点混沌还是系统性差异。"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.environ.get("PYT_DIR", "/home/featurize/orvbench/ref_pyt"))
import model_v3 as M


def build(d=512, layers=4, E=4, n_q=8, d_ff=2048, vocab=96000, seq=256):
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
    mod_a = build()
    la = run(mod_a, data)

    torch.manual_seed(0)
    mod_b = build()
    # 1e-8 级扰动（只动 embedding 的一个元素，幅度远小于训练信号）
    with torch.no_grad():
        mod_b.embed.weight[0, 0] += 1e-8
    lb = run(mod_b, data)

    d = np.abs(np.array(la) - np.array(lb))
    print("baseline loss:", ["%.6f" % x for x in la[:3]], "...", ["%.6f" % x for x in la[-3:]])
    print("perturbed    :", ["%.6f" % x for x in lb[:3]], "...", ["%.6f" % x for x in lb[-3:]])
    print("chaos control: max|Δloss|=%.3e  median=%.3e  final=%.3e"
          % (d.max(), np.median(d), d[-1]))
    print("relative: max=%.2e" % (d.max() / np.abs(np.array(lb)).min()))


if __name__ == "__main__":
    main()
