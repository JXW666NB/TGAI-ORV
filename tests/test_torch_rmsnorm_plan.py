# -*- coding: utf-8 -*-
"""PyTorch 2.6 CUDA `x.pow(2).mean(-1)` / RMSNorm 归约计划的 CPU 单测。"""
from tgai_go.train.cuda import _torch_rmsnorm_plan


def test_production_and_edge_plans():
    # V100 wheel 2.6：d>128 向量化；d=128 及以下非向量化；
    # block_width 依赖 rows（set_block_dimension(dim0, dim1=rows)）。
    assert _torch_rmsnorm_plan(128, 1024) == (32, 1)   # 生产 ln1/ln2/post_norm
    assert _torch_rmsnorm_plan(2048, 64) == (32, 0)   # 生产 qk_norm
    assert _torch_rmsnorm_plan(1, 1024) == (256, 1)
    assert _torch_rmsnorm_plan(8, 1024) == (64, 1)   # rows<16 时 block_height=8 → bw=64
    assert _torch_rmsnorm_plan(128, 128) == (32, 0)
    assert _torch_rmsnorm_plan(8, 128) == (64, 0)
    assert _torch_rmsnorm_plan(1, 128) == (128, 0)
    assert _torch_rmsnorm_plan(64, 1664) == (32, 1)
    assert _torch_rmsnorm_plan(128, 256) == (32, 1)
    assert _torch_rmsnorm_plan(128, 132) == (32, 1)
    assert _torch_rmsnorm_plan(128, 32) == (32, 0)
    assert _torch_rmsnorm_plan(128, 16) == (16, 0)
    assert _torch_rmsnorm_plan(100, 100) == (32, 0)
    assert _torch_rmsnorm_plan(0, 1024) == (0, 0)
    assert _torch_rmsnorm_plan(128, 16384) == (0, 0)  # 超大 d 回退 legacy
