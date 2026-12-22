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


def test_autocast_policy_matches_torch_autocast_cpu_oracle():
    """Empirically verified on torch 2.13 CPU autocast(bf16): matmul/mm/bmm/addmm/
    linear/matvec(@ with 1D)/conv1d/conv2d/conv_transpose2d → low precision; softmax/log_softmax/
    layer_norm/group_norm/exp/log/sqrt/sigmoid/tanh/sum/mean/softplus/gelu/silu/
    cross_entropy → fp32."""
    torch = pytest.importorskip("torch")
    x = torch.randn(2, 3)
    w = torch.randn(4, 3)
    x3 = torch.randn(2, 3, 4)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        probes_low = {
            "matmul": lambda: x @ w.T,
            "mm": lambda: torch.mm(x, w.T),
            "bmm": lambda: torch.bmm(x.unsqueeze(0), w.T.unsqueeze(0)),
            "addmm": lambda: torch.addmm(torch.zeros(2, 4), x, w.T),
            "linear": lambda: torch.nn.functional.linear(x, w),
            "matvec": lambda: torch.randn(4, 3) @ torch.randn(3),
            "conv1d": lambda: torch.nn.functional.conv1d(torch.randn(1, 2, 8), torch.randn(3, 2, 3)),
            "conv2d": lambda: torch.nn.functional.conv2d(torch.randn(1, 2, 5, 5), torch.randn(3, 2, 3, 3)),
            "conv_transpose2d": lambda: torch.nn.functional.conv_transpose2d(
                torch.randn(1, 2, 5, 5), torch.randn(2, 3, 3, 3)),
        }
        probes_fp32 = {
            "softmax": lambda: torch.softmax(x, -1),
            "log_softmax": lambda: torch.log_softmax(x, -1),
            "layer_norm": lambda: torch.nn.functional.layer_norm(x, (3,)),
            "group_norm": lambda: torch.nn.functional.group_norm(x.unsqueeze(0).unsqueeze(0), 1),
            "exp": lambda: torch.exp(x),
            "log": lambda: torch.log(x.abs() + 1e-3),
            "sqrt": lambda: torch.sqrt(x.abs()),
            "sigmoid": lambda: torch.sigmoid(x),
            "tanh": lambda: torch.tanh(x),
            "sum": lambda: x.sum(),
            "mean": lambda: x.mean(),
            "softplus": lambda: torch.nn.functional.softplus(x),
            "gelu": lambda: torch.nn.functional.gelu(x),
            "silu": lambda: torch.nn.functional.silu(x),
            "cross_entropy": lambda: torch.nn.functional.cross_entropy(x, torch.tensor([0, 1])),
        }
        for name, fn in probes_low.items():
            out = fn()
            assert out.dtype == torch.bfloat16, (name, out.dtype)
            with T.autocast_policy(dtype="bf16"):
                assert T.autocast_dtype_for(name) == "bf16", name
        for name, fn in probes_fp32.items():
            out = fn()
            assert out.dtype == torch.float32, (name, out.dtype)
            with T.autocast_policy(dtype="bf16"):
                assert T.autocast_dtype_for(name) == "fp32", name
