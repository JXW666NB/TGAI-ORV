# -*- coding: utf-8 -*-
"""--accum 参数/配置兼容性 CPU 单测（真实累积数值由 V100 accum_parity.py 验证）。"""
import pytest

from tgai_go.train import v3_pretrain as VP


def test_accum_arg_parse_and_validation():
    ap = VP.build_arg_parser()
    assert ap.parse_args(["--data", "x"]).accum == 1
    assert ap.parse_args(["--data", "x", "--accum", "48"]).accum == 48
    with pytest.raises(SystemExit, match="--accum"):
        VP.main(["--data", "x", "--accum", "0"])
    with pytest.raises(SystemExit, match="--accum"):
        VP.main(["--data", "x", "--accum", "-2"])


def test_accum_not_in_model_cfg():
    """accum 只影响训练循环，不写入模型 cfg（避免旧 checkpoint 续训因它失配）。"""
    ap = VP.build_arg_parser()
    base = ["--data", "x", "--csa", "2", "--d", "128", "--layers", "2",
            "--E", "2", "--n_q", "4", "--d_ff", "256", "--vocab", "512"]
    c1 = VP._expand_cfg(ap.parse_args(base))
    c2 = VP._expand_cfg(ap.parse_args(base + ["--accum", "48"]))
    assert c1 == c2
    assert "accum" not in c1

