# -*- coding: utf-8 -*-
"""Muon+AdamW 混合优化器、按名路由、非 AdamW 状态存档往返的 CPU 单测。"""
import os

import numpy as np
import pytest

import tgai_go.train as T
from tgai_go.train import v3_pretrain as VP
from tgai_go.train import v3_train_cli as CLI
from tgai_go.train import optim_muon as OM


class _FakeP(object):
    def __init__(self, shape):
        self.shape = tuple(shape)
        self.numel_ = int(np.prod(shape))


def test_split_rule_matches_pytorch():
    named = [
        ("embed.weight", _FakeP((100, 16))),               # 2D 但强制 AdamW
        ("lm_head.weight", _FakeP((100, 16))),             # 2D 但强制 AdamW
        ("norm.weight", _FakeP((16,))),                    # 1D
        ("layers.0.ln1.weight", _FakeP((16,))),            # 1D
        ("layers.0.attn.csa_conv.weight", _FakeP((32, 3))),# ORV 2D conv → AdamW
        ("layers.0.attn.q_proj.weight", _FakeP((64, 16))), # 2D → Muon
        ("layers.0.ffn.router.weight", _FakeP((4, 16))),   # 2D → Muon
        ("layers.0.ffn.experts.0.w1.weight", _FakeP((32, 16))),
        ("layers.0.attn.csa_gate", _FakeP((1,))),
        ("layers.0.attn_res.w_attn", _FakeP((16,))),
        ("layers.0.attn.some_2d_gate", _FakeP((8, 8))),
        ("layers.0.attn.some_2d_singleton", _FakeP((1, 8))),
    ]
    mu, ad, st = OM.split_params_for_muon(named)
    # 逐项核对哪些名字进了 Muon（按对象 identity）
    mu_ids = set(id(p) for p in mu)
    ad_ids = set(id(p) for p in ad)
    want_muon = {"layers.0.attn.q_proj.weight", "layers.0.ffn.router.weight",
                 "layers.0.ffn.experts.0.w1.weight"}
    got_muon = {n for n, p in named if id(p) in mu_ids}
    assert got_muon == want_muon
    assert len(mu) == 3 and len(ad) == len(named) - 3
    assert st["muon_tensors"] == 3
    assert st["muon_numel"] == 64 * 16 + 4 * 16 + 32 * 16
    assert st["adamw_numel"] + st["muon_numel"] == (
        100 * 16 * 2 + 16 * 2 + 32 * 3 + 1 + 16 + 8 * 8 + 1 * 8
        + 64 * 16 + 4 * 16 + 32 * 16)


def test_muon_scale_modes():
    s_m = T._muon_scale(8, 4, "match_rms_adamw")
    assert abs(s_m - 0.2 * np.sqrt(8.0)) < 1e-12
    s_o = T._muon_scale(8, 4, "original")
    assert abs(s_o - np.sqrt(2.0)) < 1e-12
    assert T._muon_scale(8, 4, "none") == 1.0


def test_muon_ns_dtype_fp16_explicit_error():
    p = T.nn.Parameter(np.zeros((4, 4), np.float32))
    with pytest.raises((NotImplementedError, ValueError)):
        T.optim.Muon([p], lr=0.01, ns_dtype="fp16")


def test_mixed_lr_scaling_and_parser_aliases():
    ap = VP.build_arg_parser()
    a = ap.parse_args(["--data", "x", "--opt", "muon", "--lr-muon", "0.03",
                       "--momentum", "0.9", "--muon-adjust", "original",
                       "--muon-state-dtype", "fp32", "--ns-steps", "3",
                       "--muon-beta2", "0.95"])
    assert a.muon_lr == 0.03 and a.muon_momentum == 0.9
    assert a.muon_adjust == "original" and a.muon_state_dtype == "fp32"
    assert a.ns_steps == 3 and a.muon_beta2 == 0.95
    p = T.nn.Parameter(np.zeros((4, 4), np.float32))
    opt = OM.MixedMuonAdamW([p], [], lr_muon=0.04, lr_adamw=1e-3,
                            adjust_mode="match_rms_adamw", ns_steps=5)
    assert opt.lr == 1e-3
    assert abs(opt.muon.lr - 0.04) < 1e-15
    opt.lr = 5e-4
    assert abs(opt.muon.lr - 0.02) < 1e-15


def test_main_rejects_muon_ns_fp16_before_data():
    with pytest.raises(SystemExit, match="ns-dtype"):
        VP.main(["--data", "does_not_exist.npz", "--opt", "muon", "--ns-dtype", "fp16"])


def test_mixed_and_adafactor_state_roundtrip_cpu():
    ap = VP.build_arg_parser()
    a = ap.parse_args(["--data", "x", "--csa", "2", "--d", "64", "--layers", "2",
                       "--E", "2", "--n_q", "4", "--d_ff", "128", "--vocab", "512",
                       "--qk-norm", "--moe-post-norm", "--tie-embeddings",
                       "--attn-res", "--attn-res-block", "2"])
    cfg = VP._expand_cfg(a)
    P = CLI.build(cfg, np.random.default_rng(0))
    params = CLI.params_of(P)
    named = VP._named_params_pyt(P)
    mu, ad, st = OM.split_params_for_muon(named)
    # 路由覆盖全部参数且无重复
    assert set(map(id, mu)) | set(map(id, ad)) == set(map(id, params))
    assert len(mu) + len(ad) == len(set(map(id, params)))
    opt = OM.MixedMuonAdamW(mu, ad, lr_muon=0.02, lr_adamw=3e-4,
                            weight_decay=0.1, betas=(0.9, 0.95), ns_steps=5,
                            adjust_mode="match_rms_adamw", state_dtype="fp32")
    for p in opt.params:
        p.grad = np.ones(tuple(p.shape), np.float32) * 0.01
    opt.step()
    d = os.path.join(os.environ.get("TEMP", "/tmp"), "orv_test_opt_state")
    os.makedirs(d, exist_ok=True)
    opt2 = OM.MixedMuonAdamW(mu, ad, lr_muon=0.02, lr_adamw=3e-4,
                             weight_decay=0.1, betas=(0.9, 0.95), ns_steps=5,
                             adjust_mode="match_rms_adamw", state_dtype="fp32")
    n1 = VP.save_optimizer(os.path.join(d, "mixed"), opt)
    n2 = VP.load_optimizer(os.path.join(d, "mixed"), opt2)
    assert n1 == n2 == len(opt.params)
    assert opt2.t == opt.t == 1
    for i in range(len(opt.muon.buf)):
        x1 = VP._buffer_to_np_raw(opt.muon.buf[i])
        x2 = VP._buffer_to_np_raw(opt2.muon.buf[i])
        assert x1.dtype == x2.dtype and np.array_equal(x1, x2)
    for i in range(len(opt.adamw.m)):
        x1 = VP._buffer_to_np_raw(opt.adamw.m[i])
        x2 = VP._buffer_to_np_raw(opt2.adamw.m[i])
        assert np.array_equal(x1, x2)

    af = T.optim.Adafactor(params, lr=1e-3, weight_decay=0.1)
    for p in af.params:
        p.grad = np.ones(tuple(p.shape), np.float32) * 0.005
    af.step()
    af2 = T.optim.Adafactor(params, lr=1e-3, weight_decay=0.1)
    VP.save_optimizer(os.path.join(d, "af"), af)
    VP.load_optimizer(os.path.join(d, "af"), af2)
    assert af2._t == af._t
    for tag in ("row", "col", "sq", "mom"):
        l1, l2 = getattr(af, tag), getattr(af2, tag)
        for i in range(len(l1)):
            if l1[i] is None:
                assert l2[i] is None
                continue
            assert np.array_equal(VP._buffer_to_np_raw(l1[i]),
                                  VP._buffer_to_np_raw(l2[i]))
