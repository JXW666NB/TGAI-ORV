# -*- coding: utf-8 -*-
"""Round 34: grad_ckpt + MoE aux/z-loss must match no-ckpt gradients (aux captured in checkpoint bw)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import tgai_go.train as T


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v3_grad_ckpt_aux_matches_nockpt():
    from tgai_go.train import v3_csa as C
    from tgai_go.train import v3_pretrain as VP
    from tgai_go.train import v3_train_cli as CLI
    T.set_default_device("cuda")
    try:
        ap = VP.build_arg_parser()
        a = ap.parse_args([
            "--data", "x", "--csa", "4", "--d", "128", "--layers", "2", "--E", "2",
            "--n_q", "4", "--d_ff", "128", "--vocab", "512", "--top_k", "2",
            "--tie-embeddings", "--moe-balance", "quantile", "--pad-id", "256",
            "--z-loss", "1e-4", "--aux-alpha", "1e-4", "--moe-bias-lr", "1e-3",
            "--attn-res", "--attn-res-block", "2", "--moe-post-norm", "--qk-norm",
            "--n-kv-heads", "1", "--csa-compress", "4", "--csa-latent", "16",
            "--csa-local-window", "8", "--sliding-window", "8", "--rope-theta", "10000",
            "--hetero-rope", "--rope-theta-global", "160000", "--rope-theta-local", "10000",
            "--partial-rotary-global", "0.25", "--partial-rotary-local", "1.0",
            "--max-seq", "32"])
        cfg = VP._expand_cfg(a)
        cfg["_csa_mod"] = C
        kinds = CLI.layer_kinds(cfg)
        P = CLI.build(cfg, np.random.default_rng(3))
        rng = np.random.default_rng(7)
        ids = rng.integers(0, 256, (2, 32)).astype(np.int32)
        seg = np.zeros((2, 32), np.int32)
        tables = VP.make_rope_tables(cfg, 32)
        named = VP._named_params_pyt(P)
        params = CLI.params_of(P)

        def run(ckpt):
            for _, p in named:
                p.grad = None
            c2 = dict(cfg)
            c2["grad_ckpt"] = bool(ckpt)
            c2["grad_ckpt_layers"] = 0
            ms = {"bias": {}, "scores": {}, "usage": {}}
            loss, _ = VP.forward_loss(P, c2, kinds, tables, tables["local"][1], ids, ids, seg,
                                      top_k=2, shared=True, use_seg=True, moe_state=ms,
                                      include_aux=True, return_qk_max=False)
            lt = float(loss.to_numpy().reshape(-1)[0])
            loss.backward()
            gn = float(T.clip_grad_norm_(params, 1e30))
            g = {n: np.asarray(p.grad.to_numpy(), np.float32).copy()
                 for n, p in named if getattr(p, "grad", None) is not None}
            return lt, gn, g

        l0, g0, gr0 = run(False)
        l1, g1, gr1 = run(True)
        assert l0 == l1
        assert abs(g1 - g0) / max(abs(g0), 1e-12) < 1e-6
        keys = [k for k in gr0 if k in gr1]
        assert len(keys) == len(gr0)
        mx = max(float(np.abs(gr1[k] - gr0[k]).max()) for k in keys)
        assert mx < 1e-6, mx
    finally:
        T.set_default_device("cpu")
