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
import multiprocessing as mp
import threading

import numpy as np

__all__ = ["ProcessGroup", "ThreadedProcessGroup", "MultiProcessGroup",
           "run_multiprocess_selftest"]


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
        # 第二次 barrier：确保所有 rank 都复制完 slots 后再进入下一轮 collective
        # （否则连续 collective 时，快线程会覆盖慢线程尚未读的 slot）。
        self._state.barrier.wait()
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


class MultiProcessGroup(ProcessGroup):
    """Real multi-process CPU reference group (spawn, multiprocessing queues + barrier).

    Each rank runs in its own OS process; small numpy arrays are pickled through
    per-rank queues (every rank sends its object to every queue).  This validates
    collective ordering/math across processes; it is **not** a GPU/NCCL backend
    and copies via host memory.  Collective contract is the same as
    ``ThreadedProcessGroup``.  Queues/barrier are supplied by the caller (see
    ``run_multiprocess_selftest``).
    """

    def __init__(self, rank, world_size, queues, barrier, timeout=30.0):
        ProcessGroup.__init__(self, rank, world_size)
        if len(queues) != self.world_size:
            raise ValueError("MultiProcessGroup 需要 world_size 个队列")
        self._queues = queues
        self._barrier = barrier
        self._timeout = float(timeout)

    def barrier(self):
        self._barrier.wait(timeout=self._timeout)

    def _exchange(self, obj):
        for q in self._queues:
            q.put((self.rank, obj))
        self._barrier.wait(timeout=self._timeout)
        mine = self._queues[self.rank]
        got = [mine.get(timeout=self._timeout) for _ in range(self.world_size)]
        got.sort(key=lambda kv: kv[0])
        self._barrier.wait(timeout=self._timeout)
        return [v for _, v in got]

    def all_reduce(self, arr, op="sum"):
        _check_op(op)
        arr = np.asarray(arr)
        if self.world_size == 1:
            return arr.copy()
        return _reduce(self._exchange(arr.copy()), op)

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
        return np.asarray(self._exchange(arr.copy())[int(src)]).copy()


def _mp_selftest_worker(rank, world, queues, barrier, out_q):
    try:
        g = MultiProcessGroup(rank, world, queues, barrier)
        res = {}
        res["sum"] = g.all_reduce(np.full((2, 2), rank + 1, np.float32), "sum").tolist()
        res["mean"] = g.all_reduce(np.full((2, 2), rank + 1, np.float32), "mean").tolist()
        res["gather"] = [x.tolist() for x in
                         g.all_gather(np.array([rank, rank + 10], np.int64))]
        res["bcast"] = g.broadcast(np.array([rank, -1.0], np.float32), src=1).tolist()
        rs_in = np.arange(world * 2 * 2, dtype=np.float32).reshape(world * 2, 2) + rank
        res["rs"] = g.reduce_scatter(rs_in, "sum").tolist()
        g.barrier()
        res["ok"] = True
        out_q.put((rank, res))
    except BaseException as exc:                     # noqa: BLE001
        out_q.put((rank, {"ok": False, "err": "%s: %s" % (type(exc).__name__, str(exc)[:200])}))


def run_multiprocess_selftest(world_size=2, timeout=60.0):
    """Spawn `world_size` CPU processes and run the collective self-test.

    Returns a rank-ordered list of dicts (sum/mean/gather/bcast/rs/ok).  Raises
    RuntimeError on child timeout/crash; terminates children on timeout.
    """
    world_size = int(world_size)
    if world_size < 1:
        raise ValueError("world_size 必须 >= 1")
    ctx = mp.get_context("spawn")
    queues = [ctx.Queue() for _ in range(world_size)]
    barrier = ctx.Barrier(world_size)
    out_q = ctx.Queue()
    ps = [ctx.Process(target=_mp_selftest_worker,
                      args=(r, world_size, queues, barrier, out_q)) for r in range(world_size)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout)
    alive = [p for p in ps if p.is_alive()]
    if alive:
        for p in alive:
            p.terminate()
        for p in alive:
            p.join(5)
        raise RuntimeError("MultiProcessGroup selftest 超时（%ss），已终止子进程" % timeout)
    out = {}
    for _ in range(world_size):
        try:
            r, v = out_q.get(timeout=5)
        except Exception as exc:                     # noqa: BLE001
            raise RuntimeError("MultiProcessGroup selftest 未收到结果: %r；exitcodes=%s"
                               % (exc, [p.exitcode for p in ps]))
        out[int(r)] = v
    return [out[r] for r in range(world_size)]
