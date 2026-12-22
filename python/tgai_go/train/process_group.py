# -*- coding: utf-8 -*-
"""Backend-agnostic ProcessGroup protocol (M4 seed) — R61.

This is the common collective surface intended for FSDP/ZeRO, tensor/pipeline
parallel and expert parallel.  It is deliberately *not* yet wired into the
existing ``dist.DataParallel`` host/NCCL backend: that remains the verified DP
path.  Two reference implementations live here:

* ``ProcessGroup``      -- abstract interface (rank/world_size + collectives).
* ``ThreadedProcessGroup`` -- in-process multi-thread reference used for
  protocol/algebra tests (2+ ranks, real barrier).  It validates collective
  ordering/math but does NOT exercise sockets/GPC/NCCL or multi-process memory;
  a real multi-process / multi-GPU backend must implement the same interface
  and pass these tests before being claimed.

Collective semantics (numpy arrays, float32/float64/int supported):
  all_reduce(arr, op="sum"|"mean")      -> reduced array (same shape)
  all_gather(arr)                       -> list of per-rank arrays (rank order)
  reduce_scatter(arr, op="sum"|"mean")  -> flat arr is split into world_size
                                            equal chunks; each rank returns the
                                            reduction of its chunk across ranks
  broadcast(arr, src=0)                 -> src's array (same shape all ranks)
  barrier()                             -> blocks until all ranks arrive
"""
import threading

import numpy as np

__all__ = ["ProcessGroup", "ThreadedProcessGroup"]


class ProcessGroup(object):
    """Abstract collective interface; ranks are 0..world_size-1."""

    def __init__(self, rank, world_size):
        self.rank = int(rank)
        self.world_size = int(world_size)
        if self.world_size < 1:
            raise ValueError("ProcessGroup world_size 必须 >= 1，收到 %r" % (world_size,))
        if not (0 <= self.rank < self.world_size):
            raise ValueError("ProcessGroup rank=%d 超出 [0,%d)"
                             % (self.rank, self.world_size))

    def all_reduce(self, arr, op="sum"):
        raise NotImplementedError

    def all_gather(self, arr):
        raise NotImplementedError

    def reduce_scatter(self, arr, op="sum"):
        raise NotImplementedError

    def broadcast(self, arr, src=0):
        raise NotImplementedError

    def barrier(self):
        raise NotImplementedError

    def __repr__(self):
        return "%s(rank=%d, world_size=%d)" % (type(self).__name__, self.rank, self.world_size)


class _ThreadedState(object):
    def __init__(self, world_size):
        self.world_size = int(world_size)
        self.barrier = threading.Barrier(self.world_size)
        self.slots = [None] * self.world_size


def _check_op(op):
    if op not in ("sum", "mean"):
        raise ValueError("collective op 只支持 'sum'/'mean'，收到 %r" % (op,))
    return op


def _reduce(parts, op):
    parts = [np.asarray(p) for p in parts]
    shape = parts[0].shape
    dtype = parts[0].dtype
    for p in parts[1:]:
        if p.shape != shape:
            raise ValueError("collective 输入形状不一致: %s vs %s" % (shape, p.shape))
    if op == "sum":
        out = np.zeros(shape, dtype=dtype)
        for p in parts:
            out = out + p.astype(dtype, copy=False)
        return out
    # mean: avoid int truncation surprises by requiring floating for mean
    if dtype.kind not in "fc":
        raise ValueError("all_reduce mean 需要浮点数组，收到 dtype=%s" % dtype)
    return _reduce(parts, "sum") / dtype.type(len(parts))


class ThreadedProcessGroup(ProcessGroup):
    """In-process threaded reference group (for protocol tests; not a real network backend).

    All ranks must be constructed with the same ``state`` returned by
    ``ThreadedProcessGroup.new_state(world_size)`` and call collectives in the
    same order (standard collective contract).
    """

    def __init__(self, rank, world_size, state):
        ProcessGroup.__init__(self, rank, world_size)
        if not isinstance(state, _ThreadedState) or state.world_size != self.world_size:
            raise ValueError("ThreadedProcessGroup 需要与 world_size 匹配的共享 state")
        self._state = state

    @staticmethod
    def new_state(world_size):
        return _ThreadedState(world_size)

    def _exchange(self, obj):
        self._state.slots[self.rank] = obj
        self._state.barrier.wait()
        got = list(self._state.slots)
        return got

    def barrier(self):
        self._state.barrier.wait()

    def all_reduce(self, arr, op="sum"):
        _check_op(op)
        arr = np.asarray(arr)
        if self.world_size == 1:
            return arr.copy()
        parts = self._exchange(arr.copy())
        return _reduce(parts, op)

    def all_gather(self, arr):
        arr = np.asarray(arr)
        if self.world_size == 1:
            return [arr.copy()]
        return [np.asarray(p).copy() for p in self._exchange(arr.copy())]

    def reduce_scatter(self, arr, op="sum"):
        _check_op(op)
        arr = np.asarray(arr)
        if self.world_size == 1:
            return arr.copy()
        if arr.shape[0] % self.world_size != 0:
            raise ValueError("reduce_scatter 需要第 0 维可被 world_size=%d 整除，收到 %s"
                             % (self.world_size, arr.shape))
        parts = self._exchange(arr.copy())
        chunk = arr.shape[0] // self.world_size
        sl = slice(self.rank * chunk, (self.rank + 1) * chunk)
        return _reduce([p[sl] for p in parts], op)

    def broadcast(self, arr, src=0):
        if not (0 <= int(src) < self.world_size):
            raise ValueError("broadcast src=%r 超出 [0,%d)" % (src, self.world_size))
        arr = np.asarray(arr)
        if self.world_size == 1:
            return arr.copy()
        parts = self._exchange(arr.copy())
        return np.asarray(parts[int(src)]).copy()
