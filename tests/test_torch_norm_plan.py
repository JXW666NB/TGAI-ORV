# -*- coding: utf-8 -*-
"""PyTorch 2.6 CUDA L2 norm 归约计划的 CPU 单测（来源：Reduce.cuh）。"""
from tgai_go.train.cuda import _torch_norm_plan


def _ref_plan(n, num_mp=80, max_thr=2048):
    """setReduceConfig 的逐行参考实现（浮点版，独立于 cuda.py 的写法）。"""
    if n < 128:
        return 0, 0
    dim0 = n // 4
    bw = 1 << (dim0.bit_length() - 1)
    bw = min(bw, 512)
    vpt = -(-n // bw)
    ctas = 1
    if vpt >= 16:
        target = num_mp * (max_thr // bw)
        if vpt >= 256 and target >= 1:
            c2 = -(-vpt // 16)
            c3 = -(-vpt // 256)
            ctas = min(max(target, c3), c2)
    return bw, ctas


def test_known_shapes():
    # V100: 80 SM, 2048 threads/SM
    assert _torch_norm_plan(1024, 80, 2048) == (256, 1)      # 32x32
    assert _torch_norm_plan(128, 80, 2048) == (32, 1)
    assert _torch_norm_plan(496, 80, 2048) == (64, 1)        # 16x31
    assert _torch_norm_plan(32768, 80, 2048) == (512, 1)     # 256x128
    assert _torch_norm_plan(262144, 80, 2048) == (512, 32)   # 1024x256
    assert _torch_norm_plan(1048576, 80, 2048) == (512, 128) # 1024x1024
    assert _torch_norm_plan(1703936, 80, 2048) == (512, 208) # 1664x1024
    assert _torch_norm_plan(64, 80, 2048) == (0, 0)          # n<128 回退
    # n%4 != 0（尾部路径）
    assert _torch_norm_plan(169, 80, 2048) == (32, 1)        # 13x13
    assert _torch_norm_plan(527, 80, 2048) == (128, 1)       # 17x31
    assert _torch_norm_plan(4141, 80, 2048) == (512, 1)      # 101x41
    assert _torch_norm_plan(13117, 80, 2048) == (512, 1)     # 13x1009


def test_cross_check_reference_over_shapes():
    shapes = [128, 256, 496, 512, 1024, 2048, 4096, 8192, 16384, 32768,
              65536, 131072, 262144, 524288, 1048576, 1703936, 2097152,
              169, 527, 1023, 4141, 13117, 524287]
    for n in shapes:
        for num_mp, max_thr in ((80, 2048), (108, 2048), (84, 1536), (20, 1024)):
            assert _torch_norm_plan(n, num_mp, max_thr) == _ref_plan(n, num_mp, max_thr)
