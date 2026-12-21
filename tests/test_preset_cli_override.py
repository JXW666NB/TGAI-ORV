# -*- coding: utf-8 -*-
"""Round 49: explicit CLI args must win over --preset (e.g. --z-loss 0, --aux-alpha 0, --pad-id)."""
import pytest

from tgai_go.train import v3_pretrain as VP


def test_explicit_cli_overrides_preset_but_other_preset_fields_remain():
    argv = ["--data", "x", "--preset", "save_v3_1_5b", "--seq", "1024",
            "--z-loss", "0", "--aux-alpha", "0", "--pad-id", "999", "--qk-clip-tau", "50"]
    ap = VP.build_arg_parser()
    a = ap.parse_args(argv)
    VP.apply_preset(a, a.preset, explicit=VP._explicit_cli_dests(ap, argv))
    assert a.z_loss == 0.0
    assert a.aux_alpha == 0.0
    assert a.pad_id == 999
    assert a.qk_clip_tau == 50.0
    # non-explicit preset fields still applied
    p = VP.PRESETS["save_v3_1_5b"]
    assert a.n_kv_heads == p["n_kv_heads"]
    assert a.attn_res == p["attn_res"]
    assert a.moe_post_norm == p["moe_post_norm"]


def test_preset_without_explicit_still_overrides():
    argv = ["--data", "x", "--preset", "save_v3_1_5b", "--seq", "1024"]
    ap = VP.build_arg_parser()
    a = ap.parse_args(argv)
    VP.apply_preset(a, a.preset, explicit=VP._explicit_cli_dests(ap, argv))
    p = VP.PRESETS["save_v3_1_5b"]
    assert a.z_loss == p["z_loss"] and a.z_loss != 0.0
    assert a.aux_alpha == p["aux_alpha"] and a.aux_alpha != 0.0
    assert a.pad_id == p["pad_id"]
