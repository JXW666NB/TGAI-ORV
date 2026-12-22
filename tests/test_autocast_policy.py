# -*- coding: utf-8 -*-
"""R86 / M3: PyTorch-style autocast per-op dtype policy contract (CPU, no CUDA needed)."""
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402


def test_autocast_default_fp32_outside_scope():
    assert T.autocast_dtype_for("matmul") == "fp32"
    assert T.autocast_dtype_for("softmax") == "fp32"


def test_autocast_low_precision_ops_and_fp32_ops_in_scope():
    with T.autocast_policy(dtype="fp16"):
        for op in ("matmul", "mm", "bmm", "addmm", "linear", "gemm",
                   "conv1d", "conv2d", "conv3d", "conv_transpose2d"):
            assert T.autocast_dtype_for(op) == "fp16", op
        for op in ("softmax", "log_softmax", "layer_norm", "group_norm",
                   "rms_norm", "cross_entropy", "logsumexp", "sum", "mean",
                   "norm", "var", "std", "exp", "log", "sqrt", "sigmoid", "tanh"):
            assert T.autocast_dtype_for(op) == "fp32", op
        # 未在表内的算子按 PyT promote-to-widest 精神保持 fp32
        assert T.autocast_dtype_for("unknown_custom_op") == "fp32"


def test_autocast_bf16_and_disabled_and_fp32_scope():
    with T.autocast_policy(dtype="bf16"):
        assert T.autocast_dtype_for("matmul") == "bf16"
        assert T.autocast_dtype_for("softmax") == "fp32"
    with T.autocast_policy(enabled=False, dtype="fp16"):
        assert T.autocast_dtype_for("matmul") == "fp32"
    with T.autocast_policy(dtype="fp32"):
        assert T.autocast_dtype_for("matmul") == "fp32"
    # explicit dtype overrides scope
    with T.autocast_policy(dtype="fp16"):
        assert T.autocast_dtype_for("matmul", dtype="bf16") == "bf16"
        assert T.autocast_dtype_for("softmax", dtype="fp16") == "fp32"


def test_autocast_nesting_and_exit_restores():
    assert T.autocast_dtype_for("matmul") == "fp32"
    with T.autocast_policy(dtype="fp16"):
        assert T.autocast_dtype_for("matmul") == "fp16"
        with T.autocast_policy(dtype="bf16"):
            assert T.autocast_dtype_for("matmul") == "bf16"
        assert T.autocast_dtype_for("matmul") == "fp16"
    assert T.autocast_dtype_for("matmul") == "fp32"
    # exception inside scope restores stack
    with pytest.raises(RuntimeError):
        with T.autocast_policy(dtype="fp16"):
            raise RuntimeError("boom")
    assert T.autocast_dtype_for("matmul") == "fp32"


def test_autocast_dtype_validation():
    for bad in ("int8", "q4", "float8"):
        with pytest.raises(ValueError):
            T.autocast_policy(dtype=bad)
    with pytest.raises(ValueError):
        T.autocast_dtype_for("matmul", dtype="int4")
    for alias in ("float16", "half", "fp16", "F16"):
        assert T.autocast_dtype_for("matmul", dtype=alias) == "fp16"
