# -*- coding: utf-8 -*-
"""Tensor-parallel linear-layer math on top of ProcessGroup (M4 seed 2) — R62.

Reference (numpy) implementations for the two standard TP linear patterns,
used to lock the same-math contract of the ProcessGroup interface before
building ORV-autograd / engine wrappers:

* column parallel: weight [out,in] split along out dim; input replicated.
  forward: local y_r = x @ W_r.T (+b_r); full y = concat_r(y_r, last dim).
  backward: grad_x = sum_r (g_r @ W_r)   [all_reduce]
            grad_W_r = g_r.T @ x; grad_b_r = sum_rows(g_r).
* row parallel: weight [out,in] split along in dim; input split along last dim.
  forward: partial_r = x_r @ W_r.T; y = sum_r partial_r (+bias on rank 0) [all_reduce].
  backward: grad_x_r = g @ W_r (local chunk); grad_W_r = g.T @ x_r;
            grad_b = sum_rows(g) (rank 0).

These functions do NOT attach ORV autograd; they are protocol/math references
(numpy + ProcessGroup).  Inputs are numpy arrays; `weight` is the full weight
passed to each rank (it slices its own shard).  Real distributed/GPU execution
and autograd wrappers remain future work.
"""
import numpy as np

__all__ = ["column_parallel_linear", "column_parallel_backward",
           "row_parallel_linear", "row_parallel_backward"]


def _chunk(group, total, what):
    if total % group.world_size != 0:
        raise ValueError("%s 维度 %d 不能被 world_size=%d 整除"
                         % (what, total, group.world_size))
    n = total // group.world_size
    return slice(group.rank * n, (group.rank + 1) * n), n


def column_parallel_linear(x, weight, bias, group):
    """Local output shard [N, out/world] (no communication)."""
    x = np.asarray(x); weight = np.asarray(weight)
    sl, n = _chunk(group, weight.shape[0], "列并行输出")
    y = x @ weight[sl].T
    if bias is not None:
        y = y + np.asarray(bias)[sl]
    return y


def column_parallel_backward(x, weight, grad_local, group, need_bias=True):
    """Returns (grad_x full, grad_weight_local, grad_bias_local or None)."""
    x = np.asarray(x); weight = np.asarray(weight); g = np.asarray(grad_local)
    sl, n = _chunk(group, weight.shape[0], "列并行输出")
    if g.shape[-1] != n:
        raise ValueError("column_parallel_backward: grad_local 最后一维 %d != out/world %d"
                         % (g.shape[-1], n))
    w_local = weight[sl]
    gx_part = g @ w_local
    gx = group.all_reduce(gx_part, op="sum")          # replicated x: sum over output shards
    gw_local = g.T @ x
    gb_local = g.sum(axis=0) if need_bias else None
    return gx, gw_local, gb_local


def row_parallel_linear(x_local, weight_local, bias, group):
    """Return full output [N, out] on all ranks (all_reduce sum of partials)."""
    x_local = np.asarray(x_local); weight_local = np.asarray(weight_local)
    if x_local.shape[-1] != weight_local.shape[1]:
        raise ValueError("row_parallel_linear: x_local 最后一维 %d != weight_local in-dim %d"
                         % (x_local.shape[-1], weight_local.shape[1]))
    partial = x_local @ weight_local.T
    out = group.all_reduce(partial, op="sum")
    if bias is not None:          # bias is replicated on every rank
        out = out + np.asarray(bias)
    return out


def row_parallel_backward(x_local, weight_local, grad_out, group, need_bias=True):
    """Returns (grad_x_local, grad_weight_local, grad_bias on rank0 or None)."""
    x_local = np.asarray(x_local); weight_local = np.asarray(weight_local)
    g = np.asarray(grad_out)
    if x_local.shape[-1] != weight_local.shape[1]:
        raise ValueError("row_parallel_backward: x_local 最后一维 %d != weight_local in-dim %d"
                         % (x_local.shape[-1], weight_local.shape[1]))
    gx_local = g @ weight_local
    gw_local = g.T @ x_local
    gb = g.sum(axis=0) if (need_bias and group.rank == 0) else None
    return gx_local, gw_local, gb
